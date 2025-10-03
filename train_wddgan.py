import argparse
import os
import shutil
import nibabel as nib
import numpy as np
import torch
import pytorch_ssim
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from datasets_prep.dataset import create_dataset
from diffusion import sample_from_model, sample_posterior, \
    q_sample_pairs, get_time_schedule, \
    Posterior_Coefficients, Diffusion_Coefficients
from DWT_IDWT.DWT_IDWT_layer import DWT_3D, IDWT_3D
from pytorch_wavelets import DWTForward, DWTInverse
from torch.multiprocessing import Process
from utils import init_processes, copy_source, broadcast_params

def normalize_image(image):
    return (image - torch.min(image)) / (torch.max(image) - torch.min(image))

def grad_penalty_call(args, D_real, x_t):
    grad_real = torch.autograd.grad(
        outputs=D_real.sum(), inputs=x_t, create_graph=True
    )[0]
    grad_penalty = (
        grad_real.view(grad_real.size(0), -1).norm(2, dim=1) ** 2
    ).mean()

    grad_penalty = args.r1_gamma / 2 * grad_penalty
    grad_penalty.backward()


# %%
def train(rank, gpu, args):
    from EMA import EMA
    from score_sde.models.discriminator import Discriminator_large, Discriminator_small
    from score_sde.models.ncsnpp_generator_adagn import NCSNpp, WaveletNCSNpp

    #torch.manual_seed(args.seed + rank)
    #torch.cuda.manual_seed(args.seed + rank)
    #torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device('cuda:{}'.format(gpu))

    batch_size = args.batch_size

    nz = args.nz  # latent dimension

    dataset = create_dataset(args,train = True)
    data_loader = torch.utils.data.DataLoader(dataset,
                                              batch_size=batch_size,
                                              shuffle=True,
                                              num_workers=4,
                                              pin_memory=True,
                                              drop_last=True)
    
    test_dataset = create_dataset(args,train = False)
    testdata_loader = torch.utils.data.DataLoader(test_dataset,
                                              batch_size=1,
                                              shuffle=False,
                                              num_workers=1,
                                              pin_memory=True,
                                              drop_last=True)
    args.ori_image_size = args.image_size
    args.image_size = args.current_resolution
    G_NET_ZOO = {"normal": NCSNpp, "wavelet": WaveletNCSNpp}
    gen_net = G_NET_ZOO[args.net_type]
    disc_net = [Discriminator_small, Discriminator_large]
    print("GEN: {}, DISC: {}".format(gen_net, disc_net))
    netG = gen_net(args).to(device)
    print(netG)
    if args.dataset in ['nii']:
        netD = disc_net[1](nc=2 * args.num_channels, ngf=args.ngf,
                           t_emb_dim=args.t_emb_dim,
                           act=nn.LeakyReLU(0.2), num_layers=args.num_disc_layers).to(device)
    else:
        netD = disc_net[0](nc=2 * args.num_channels, ngf=args.ngf,
                           t_emb_dim=args.t_emb_dim,
                           act=nn.LeakyReLU(0.2), num_layers=args.num_disc_layers).to(device)

    #broadcast_params(netG.parameters())
    #broadcast_params(netD.parameters())
    #print(netD)
    optimizerD = optim.Adam(filter(lambda p: p.requires_grad, netD.parameters(
    )), lr=args.lr_d, betas=(args.beta1, args.beta2))
    optimizerG = optim.Adam(filter(lambda p: p.requires_grad, netG.parameters(
    )), lr=args.lr_g, betas=(args.beta1, args.beta2))

    if args.use_ema:
        optimizerG = EMA(optimizerG, ema_decay=args.ema_decay)

    schedulerG = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizerG, args.num_epoch, eta_min=1e-5)
    schedulerD = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizerD, args.num_epoch, eta_min=1e-5)

    # ddp
    #netG = nn.parallel.DistributedDataParallel(
    #    netG, device_ids=[gpu], find_unused_parameters=True)
    #netD = nn.parallel.DistributedDataParallel(netD, device_ids=[gpu])

    # Wavelet Pooling
    if not args.use_pytorch_wavelet:
        dwt = DWT_3D("haar")
        iwt = IDWT_3D("haar")
    else:
        dwt = DWTForward(J=1, mode='zero', wave='haar').cuda()
        iwt = DWTInverse(mode='zero', wave='haar').cuda()

    num_levels = int(np.log2(args.ori_image_size // args.current_resolution))

    exp = args.exp
    parent_dir = "/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/{}".format(args.dataset)

    exp_path = os.path.join(parent_dir, exp)
    if rank == 0:
        if not os.path.exists(exp_path):
            os.makedirs(exp_path)
            copy_source(__file__, exp_path)
            shutil.copytree('score_sde/models',
                            os.path.join(exp_path, 'score_sde/models'))

    coeff = Diffusion_Coefficients(args, device)
    pos_coeff = Posterior_Coefficients(args, device)
    T = get_time_schedule(args, device)

    if args.resume or os.path.exists(os.path.join(exp_path, 'content.pth')):
        checkpoint_file = os.path.join(exp_path, 'content.pth')
        checkpoint = torch.load(checkpoint_file, map_location=device)
        init_epoch = checkpoint['epoch']
        epoch = init_epoch
        # load G
        netG.load_state_dict(checkpoint['netG_dict'])
        optimizerG.load_state_dict(checkpoint['optimizerG'])
        schedulerG.load_state_dict(checkpoint['schedulerG'])
        # load D
        netD.load_state_dict(checkpoint['netD_dict'])
        optimizerD.load_state_dict(checkpoint['optimizerD'])
        schedulerD.load_state_dict(checkpoint['schedulerD'])

        global_step = checkpoint['global_step']
        print("=> loaded checkpoint (epoch {})"
              .format(checkpoint['epoch']))
    else:
        global_step, epoch, init_epoch = 0, 0, 0

    for epoch in range(init_epoch, args.num_epoch + 1):
        for iteration, ((y, x), labels, ages, sexs) in enumerate(data_loader):
            for p in netD.parameters():
                p.requires_grad = True
            netD.zero_grad()

            for p in netG.parameters():
                p.requires_grad = False

            # sample from p(x_0)
            x0 = x.to(device, non_blocking=True)

            #for i in range(num_levels):
            xlll, xlhl, xhll, xhhl,xllh, xlhh, xhlh, xhhh = dwt(x0)

            real_data = torch.cat([xlll, xlhl, xhll, xhhl,xllh, xlhh, xhlh, xhhh], dim=1)  # [b, 12, h, w]
            
            

            # normalize real_data
            real_data = real_data / 3.0  # [-1, 1]
            
            assert -1 <= real_data.min() < 0
            assert 0 < real_data.max() <= 1

            # sample t
            t = torch.randint(0, args.num_timesteps,
                              (real_data.size(0),), device=device)

            x_t, x_tp1 = q_sample_pairs(coeff, real_data, t)
            x_t.requires_grad = True

            # train with real
            D_real = netD(x_t, t, x_tp1.detach()).view(-1)
            errD_real = F.softplus(-D_real).mean()

            errD_real.backward(retain_graph=True)

            if args.lazy_reg is None:
                grad_penalty_call(args, D_real, x_t)
            else:
                if global_step % args.lazy_reg == 0:
                    grad_penalty_call(args, D_real, x_t)

            # train with fake
            #latent_z = torch.randn(batch_size, nz, device=device)
            source = y.to(device)
            label = labels[:,1].to(device)
            age = ages[:,1].to(device)
            sex = sexs[:,1].to(device)
            x_0_predict = netG(x_tp1.detach(), t, [source,label, age, sex])
            x_pos_sample = sample_posterior(pos_coeff, x_0_predict, x_tp1, t)

            output = netD(x_pos_sample, t, x_tp1.detach()).view(-1)
            errD_fake = F.softplus(output).mean()

            errD_fake.backward()

            errD = errD_real + errD_fake
            # Update D
            optimizerD.step()

            # update G
            for p in netD.parameters():
                p.requires_grad = False

            for p in netG.parameters():
                p.requires_grad = True
            netG.zero_grad()

            t = torch.randint(0, args.num_timesteps,
                              (real_data.size(0),), device=device)
            x_t, x_tp1 = q_sample_pairs(coeff, real_data, t)

            #latent_z = torch.randn(batch_size, nz, device=device)
            x_0_predict = netG(x_tp1.detach(), t, [source,label, age, sex])
            x_pos_sample = sample_posterior(pos_coeff, x_0_predict, x_tp1, t)

            output = netD(x_pos_sample, t, x_tp1.detach()).view(-1)
            errG = F.softplus(-output).mean()

            # reconstructior loss
            if args.rec_loss:
                rec_loss = F.l1_loss(x_0_predict, real_data)
                errG1 = errG + rec_loss

            errG.backward()
            optimizerG.step()

            global_step += 1
            if iteration % 100 == 0:
                if rank == 0:
                    print('epoch {} iteration{}, G_all Loss: {},G Loss: {}, D Loss: {},rec_loss:{}'.format(
                        epoch, iteration,errG1.item(), errG.item(), errD.item(),rec_loss.item()))

        if not args.no_lr_decay:

            schedulerG.step()
            schedulerD.step()

        if rank == 0:
            #if epoch % 100 == 0:
            x_t_1 = torch.randn_like(real_data)
            fake_sample = sample_from_model(
                pos_coeff, netG, args.num_timesteps, x_t_1, T, args,[source,label, age, sex])
            fake_sample *= 3
            real_data *= 3
            fake_sample = iwt(
                fake_sample[:,0,:,:,:].unsqueeze(1),fake_sample[:,1,:,:,:].unsqueeze(1), fake_sample[:,2,:,:,:].unsqueeze(1), fake_sample[:,3,:,:,:].unsqueeze(1), fake_sample[:,4,:,:,:].unsqueeze(1),fake_sample[:,5,:,:,:].unsqueeze(1),fake_sample[:,6,:,:,:].unsqueeze(1),fake_sample[:,7,:,:,:].unsqueeze(1))
            real_data = iwt(
                real_data[:,0,:,:,:].unsqueeze(1),real_data[:,1,:,:,:].unsqueeze(1), real_data[:,2,:,:,:].unsqueeze(1), real_data[:,3,:,:,:].unsqueeze(1), real_data[:,4,:,:,:].unsqueeze(1),real_data[:,5,:,:,:].unsqueeze(1),real_data[:,6,:,:,:].unsqueeze(1),real_data[:,7,:,:,:].unsqueeze(1))
            contrast_input = normalize_image(fake_sample)
            predictions_hc = normalize_image(real_data)
            img1 = contrast_input.cuda()
            img2 = predictions_hc.cuda()
            test_ssim3d = pytorch_ssim.ssim3D(img1, img2,window_size = 40)
            print('test_ssim3d',test_ssim3d)

            #fake_sample = (torch.clamp(fake_sample, -1, 1) + 1) / 2  # 0-1
            #real_data = (torch.clamp(real_data, -1, 1) + 1) / 2  # 0-1

            for i in range(batch_size):
    # 获取当前 batch 中的单个样本，并去掉不必要的维度 (channels)
                    single_sample = fake_sample[i].squeeze(0).detach().cpu().numpy()  # 从 [1, 96, 96, 96] 变为 [96, 96, 96]
                    file_path = '/data1/zzli/ADNI_all_WM_train/002_S_0782/rwm002_S_0782_20070919063859_ADNI_12M4_TS_2_2_83_0_1.nii'  # 替换为你的 NIfTI 文件路径
                    nii_image = nib.load(file_path)

                    # 获取仿射矩阵
                    affine = nii_image.affine
                    # 创建仿射矩阵 (可以使用单位矩阵)

                    # 创建 NIfTI 图像
                    nii_image = nib.Nifti1Image(single_sample, affine)

                    # 设置输出文件路径
                    output_file = os.path.join(exp_path, f'fake_sample_w_{i+1}.nii')

                    # 保存 NIfTI 图像为 .nii.gz 文件
                    nib.save(nii_image, output_file)
            '''
            SSIM0 =[]
            for iteration, ((y_test, x_test), labels_test, ages_test, sexs_test) in enumerate(testdata_loader):
                source_test = y_test.to(device)
                label_test = labels_test[:,1].to(device)
                age_test = ages_test[:,1].to(device)
                sex_test = sexs_test[:,1].to(device)
                x_t_1 = torch.randn(args.batch_size, 8,
                                    48, 48, 48).to(device)
                fake_sample = sample_from_model(
                    pos_coeff, netG, args.num_timesteps, x_t_1, T, args,[source_test,label_test, age_test, sex_test])

                fake_sample *= 3
                if not args.use_pytorch_wavelet:
                    fake_sample = iwt(
                        fake_sample[:,0,:,:,:].unsqueeze(1),fake_sample[:,1,:,:,:].unsqueeze(1), fake_sample[:,2,:,:,:].unsqueeze(1), fake_sample[:,3,:,:,:].unsqueeze(1), fake_sample[:,4,:,:,:].unsqueeze(1),fake_sample[:,5,:,:,:].unsqueeze(1),fake_sample[:,6,:,:,:].unsqueeze(1),fake_sample[:,7,:,:,:].unsqueeze(1))

            # 获取当前 batch 中的单个样本，并去掉不必要的维度 (channels)
                    single_sample = fake_sample[0].squeeze(0).detach().cpu().numpy()  # 从 [1, 96, 96, 96] 变为 [96, 96, 96]
                    #all_fake_samples.append(single_sample)
                    file_path = '/data1/zzli/ADNI_all_WM_train/002_S_0782/rwm002_S_0782_20070919063859_ADNI_12M4_TS_2_2_83_0_1.nii'  # 替换为你的 NIfTI 文件路径
                    nii_image = nib.load(file_path)

                    # 获取仿射矩阵
                    affine = nii_image.affine
                    # 创建仿射矩阵 (可以使用单位矩阵)

                    # 创建 NIfTI 图像
                    nii_image = nib.Nifti1Image(single_sample, affine)
                    file_index = iteration + 1
                    # 设置输出文件路径
                    #output_file = os.path.join('/data/home/zzli/lzz/DIT/WaveDiff-main/wddgan/test_result',f'AD_AD_72_{file_index:03d}.nii')
                    output_file = os.path.join('/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/nii/experiment_cifar_default_4/test_result',f'MCI_AD_{file_index:03d}.nii')
                # 保存 NIfTI 图像为 .nii.gz 文件
                    nib.save(nii_image, output_file)
                    contrast_input = normalize_image(fake_sample)
                    predictions_hc = normalize_image(x_test)
                    img1 = contrast_input.cuda()
                    img2 = predictions_hc.cuda()
                    test_ssim3d = pytorch_ssim.ssim3D(img1, img2,window_size = 40)
                    SSIM0.append(test_ssim3d)
                    print('test_ssim3d',test_ssim3d)
                SSIM0_tensor = torch.tensor(SSIM0, dtype=torch.float32)
                SSIM_mean = torch.mean(SSIM0_tensor)
                SSIM_var = torch.var(SSIM0_tensor)
                print('SSIM Mean:', SSIM_mean)
                print('SSIM Variance:', SSIM_var)
            '''
            if args.save_content:
                if epoch % args.save_content_every == 0:
                    print('Saving content.')
                    content = {'epoch': epoch + 1, 'global_step': global_step, 'args': args,
                               'netG_dict': netG.state_dict(), 'optimizerG': optimizerG.state_dict(),
                               'schedulerG': schedulerG.state_dict(), 'netD_dict': netD.state_dict(),
                               'optimizerD': optimizerD.state_dict(), 'schedulerD': schedulerD.state_dict()}
                    torch.save(content, os.path.join(exp_path, 'content.pth'))

            if epoch % args.save_ckpt_every == 0:
                if args.use_ema:
                    optimizerG.swap_parameters_with_ema(
                        store_params_in_ema=True)

                torch.save(netG.state_dict(), os.path.join(
                    exp_path, 'netG_{}.pth'.format(epoch)))
                if args.use_ema:
                    optimizerG.swap_parameters_with_ema(
                        store_params_in_ema=True)


# %%
if __name__ == '__main__':
    parser = argparse.ArgumentParser('ddgan parameters')
    parser.add_argument('--seed', type=int, default=1024,
                        help='seed used for initialization')

    parser.add_argument('--resume', action='store_true', default=False)

    parser.add_argument('--image_size', type=int, default=96,
                        help='size of image')
    parser.add_argument('--num_channels', type=int, default=8,
                        help='channel of wavelet subbands')
    parser.add_argument('--centered', action='store_false', default=True,
                        help='-1,1 scale')
    parser.add_argument('--use_geometric', action='store_true', default=False)
    parser.add_argument('--beta_min', type=float, default=0.1,
                        help='beta_min for diffusion')
    parser.add_argument('--beta_max', type=float, default=20.,
                        help='beta_max for diffusion')

    parser.add_argument('--patch_size', type=int, default=1,
                        help='Patchify image into non-overlapped patches')
    parser.add_argument('--num_channels_dae', type=int, default=64,
                        help='number of initial channels in denosing model')
    parser.add_argument('--n_mlp', type=int, default=3,
                        help='number of mlp layers for z')
    parser.add_argument('--ch_mult', type=int,default=[1,1,2,2,4],
                        help='channel multiplier')
    parser.add_argument('--num_res_blocks', type=int, default=1,
                        help='number of resnet blocks per scale')
    parser.add_argument('--attn_resolutions', default=(16,), nargs='+', type=int,
                        help='resolution of applying attention')
    parser.add_argument('--dropout', type=float, default=0.,
                        help='drop-out rate')
    parser.add_argument('--resamp_with_conv', action='store_false', default=True,
                        help='always up/down sampling with conv')
    parser.add_argument('--conditional', action='store_false', default=True,
                        help='noise conditional')
    parser.add_argument('--fir', action='store_false', default=True,
                        help='FIR')
    parser.add_argument('--fir_kernel', default=[1, 3, 3, 3, 1],
                        help='FIR kernel')
    parser.add_argument('--skip_rescale', action='store_false', default=True,
                        help='skip rescale')
    parser.add_argument('--resblock_type', default='biggan',
                        help='tyle of resnet block, choice in biggan and ddpm')
    parser.add_argument('--progressive', type=str, default='none', choices=['none', 'output_skip', 'residual'],
                        help='progressive type for output')
    parser.add_argument('--progressive_input', type=str, default='none', choices=['none', 'input_skip', 'residual'],
                        help='progressive type for input')
    parser.add_argument('--progressive_combine', type=str, default='sum', choices=['sum', 'cat'],
                        help='progressive combine method.')

    parser.add_argument('--embedding_type', type=str, default='positional', choices=['positional', 'fourier'],
                        help='type of time embedding')
    parser.add_argument('--fourier_scale', type=float, default=16.,
                        help='scale of fourier transform')
    parser.add_argument('--not_use_tanh', action='store_true', default=False)

    # generator and training
    parser.add_argument(
        '--exp', default='experiment_cifar_default_4', help='name of experiment')
    parser.add_argument('--dataset', default='nii', help='nii')
    parser.add_argument('--datadir', default='/data1/zzli/ADNI_all_WM_train')
    parser.add_argument('--nz', type=int, default=100)
    parser.add_argument('--num_timesteps', type=int, default=4)

    parser.add_argument('--z_emb_dim', type=int, default=256)
    parser.add_argument('--t_emb_dim', type=int, default=256)
    parser.add_argument('--batch_size', type=int,
                        default=1, help='input batch size')
    parser.add_argument('--num_epoch', type=int, default=1200)
    parser.add_argument('--ngf', type=int, default=32)

    parser.add_argument('--lr_g', type=float,
                        default=1.5e-4, help='learning rate g')
    parser.add_argument('--lr_d', type=float, default=1e-4,
                        help='learning rate d')
    parser.add_argument('--beta1', type=float, default=0.5,
                        help='beta1 for adam')
    parser.add_argument('--beta2', type=float, default=0.9,
                        help='beta2 for adam')
    parser.add_argument('--no_lr_decay', action='store_true', default=False)

    parser.add_argument('--use_ema', action='store_true', default=False,
                        help='use EMA or not')
    parser.add_argument('--ema_decay', type=float,
                        default=0.9999, help='decay rate for EMA')

    parser.add_argument('--r1_gamma', type=float,
                        default=0.05, help='coef for r1 reg')
    parser.add_argument('--lazy_reg', type=int, default=None,
                        help='lazy regulariation.')

    # wavelet GAN
    parser.add_argument("--current_resolution", type=int, default=6)
    parser.add_argument("--use_pytorch_wavelet", action="store_true")
    parser.add_argument("--rec_loss", action="store_true",default=True)
    parser.add_argument("--net_type", default="wavelet")
    parser.add_argument("--num_disc_layers", default=4, type=int)
    parser.add_argument("--no_use_fbn", action="store_true")
    parser.add_argument("--no_use_freq", action="store_true")
    parser.add_argument("--no_use_residual", action="store_true")

    parser.add_argument('--save_content', action='store_true', default=False)
    parser.add_argument('--save_content_every', type=int, default=50,
                        help='save content for resuming every x epochs')
    parser.add_argument('--save_ckpt_every', type=int,
                        default=25, help='save ckpt every x epochs')

    # ddp
    parser.add_argument('--num_proc_node', type=int, default=1,
                        help='The number of nodes in multi node env.')
    parser.add_argument('--num_process_per_node', type=int, default=1,
                        help='number of gpus')
    parser.add_argument('--node_rank', type=int, default=0,
                        help='The index of node.')
    parser.add_argument('--local_rank', type=int, default=0,
                        help='rank of process in the node')
    parser.add_argument('--master_address', type=str, default='127.0.0.1',
                        help='address for master')
    parser.add_argument('--master_port', type=str, default='6002',
                        help='port for master')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='num_workers')

    args = parser.parse_args()

    args.world_size = args.num_proc_node * args.num_process_per_node
    size = args.num_process_per_node

    if size > 1:
        processes = []
        for rank in range(size):
            args.local_rank = rank
            global_rank = rank + args.node_rank * args.num_process_per_node
            global_size = args.num_proc_node * args.num_process_per_node
            args.global_rank = global_rank
            print('Node rank %d, local proc %d, global proc %d' %
                  (args.node_rank, rank, global_rank))
            p = Process(target=init_processes, args=(
                global_rank, global_size, train, args))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        print('starting in debug mode')

        init_processes(0, size, train, args)