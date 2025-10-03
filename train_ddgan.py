# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------


import argparse
import os
import shutil

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from datasets_prep.dataset import create_dataset
from torch.multiprocessing import Process
from torchinfo import summary
import nibabel as nib
import logging

# 配置日志记录器，指定日志文件的名称和格式
logging.basicConfig(
    filename='/data/home/zzli/lzz/DIT/WaveDiff-main/model_forward_pass.log',  # 这里指定日志文件的名字
    level=logging.INFO,  # 记录级别为 INFO，确保记录所有输出
    format='%(asctime)s - %(message)s',  # 日志格式
)

# 现在将日志输出到文件中，并在 console 中看到
logger = logging.getLogger()

# 可以选择将日志也输出到控制台
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


def copy_source(file, output_dir):
    shutil.copyfile(file, os.path.join(output_dir, os.path.basename(file)))


def broadcast_params(params):
    for param in params:
        dist.broadcast(param.data, src=0)


# %% Diffusion coefficients
def var_func_vp(t, beta_min, beta_max):
    log_mean_coeff = -0.25 * t ** 2 * \
        (beta_max - beta_min) - 0.5 * t * beta_min
    var = 1. - torch.exp(2. * log_mean_coeff)
    return var


def var_func_geometric(t, beta_min, beta_max):
    return beta_min * ((beta_max / beta_min) ** t)


def extract(input, t, shape):
    out = torch.gather(input, 0, t)
    reshape = [shape[0]] + [1] * (len(shape) - 1)
    out = out.reshape(*reshape)

    return out


def get_time_schedule(args, device):
    n_timestep = args.num_timesteps
    eps_small = 1e-3
    t = np.arange(0, n_timestep + 1, dtype=np.float64)
    t = t / n_timestep
    t = torch.from_numpy(t) * (1. - eps_small) + eps_small
    return t.to(device)


def get_sigma_schedule(args, device):
    n_timestep = args.num_timesteps
    beta_min = args.beta_min
    beta_max = args.beta_max
    eps_small = 1e-3

    t = np.arange(0, n_timestep + 1, dtype=np.float64)
    t = t / n_timestep
    t = torch.from_numpy(t) * (1. - eps_small) + eps_small

    if args.use_geometric:
        var = var_func_geometric(t, beta_min, beta_max)
    else:
        var = var_func_vp(t, beta_min, beta_max)
    alpha_bars = 1.0 - var
    betas = 1 - alpha_bars[1:] / alpha_bars[:-1]

    first = torch.tensor(1e-8)
    betas = torch.cat((first[None], betas)).to(device)
    betas = betas.type(torch.float32)
    sigmas = betas**0.5
    a_s = torch.sqrt(1 - betas)
    return sigmas, a_s, betas


class Diffusion_Coefficients():
    def __init__(self, args, device):

        self.sigmas, self.a_s, _ = get_sigma_schedule(args, device=device)
        self.a_s_cum = np.cumprod(self.a_s.cpu())
        self.sigmas_cum = np.sqrt(1 - self.a_s_cum ** 2)
        self.a_s_prev = self.a_s.clone()
        self.a_s_prev[-1] = 1

        self.a_s_cum = self.a_s_cum.to(device)
        self.sigmas_cum = self.sigmas_cum.to(device)
        self.a_s_prev = self.a_s_prev.to(device)


def q_sample(coeff, x_start, t, *, noise=None):
    """
    Diffuse the data (t == 0 means diffused for t step)
    """
    if noise is None:
        noise = torch.randn_like(x_start)

    x_t = extract(coeff.a_s_cum, t, x_start.shape) * x_start + \
        extract(coeff.sigmas_cum, t, x_start.shape) * noise

    return x_t


def q_sample_pairs(coeff, x_start, t):
    """
    Generate a pair of disturbed images for training
    :param x_start: x_0
    :param t: time step t
    :return: x_t, x_{t+1}
    """
    noise = torch.randn_like(x_start)
    x_t = q_sample(coeff, x_start, t)
    x_t_plus_one = extract(coeff.a_s, t + 1, x_start.shape) * x_t + \
        extract(coeff.sigmas, t + 1, x_start.shape) * noise

    return x_t, x_t_plus_one
# %% posterior sampling


class Posterior_Coefficients():
    def __init__(self, args, device):

        _, _, self.betas = get_sigma_schedule(args, device=device)

        # we don't need the zeros
        self.betas = self.betas.type(torch.float32)[1:]

        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, 0)
        self.alphas_cumprod_prev = torch.cat(
            (torch.tensor([1.], dtype=torch.float32,
             device=device), self.alphas_cumprod[:-1]), 0
        )
        self.posterior_variance = self.betas * \
            (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.rsqrt(self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(
            1 / self.alphas_cumprod - 1)

        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1 - self.alphas_cumprod))
        self.posterior_mean_coef2 = (
            (1 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1 - self.alphas_cumprod))

        self.posterior_log_variance_clipped = torch.log(
            self.posterior_variance.clamp(min=1e-20))


def sample_posterior(coefficients, x_0, x_t, t):

    def q_posterior(x_0, x_t, t):
        mean = (
            extract(coefficients.posterior_mean_coef1, t, x_t.shape) * x_0
            + extract(coefficients.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        var = extract(coefficients.posterior_variance, t, x_t.shape)
        log_var_clipped = extract(
            coefficients.posterior_log_variance_clipped, t, x_t.shape)
        return mean, var, log_var_clipped

    def p_sample(x_0, x_t, t):
        mean, _, log_var = q_posterior(x_0, x_t, t)

        noise = torch.randn_like(x_t)

        nonzero_mask = (1 - (t == 0).type(torch.float32))

        return mean + nonzero_mask[:, None, None, None,None] * torch.exp(0.5 * log_var) * noise

    sample_x_pos = p_sample(x_0, x_t, t)

    return sample_x_pos


def sample_from_model(coefficients, generator, n_time, x_init, T, opt, latent_z):
    x = x_init
    with torch.no_grad():
        for i in reversed(range(n_time)):
            t = torch.full((x.size(0),), i, dtype=torch.int64).to(x.device)

            t_time = t
            #latent_z = torch.randn(x.size(0), opt.nz, device=x.device)
            x_0 = generator(x, t_time, latent_z)
            x_new = sample_posterior(coefficients, x_0, x, t)
            x = x_new.detach()

    return x

def hook_fn(module, input, output):
    # 处理 input 列表中的每个元素，判断是否有 shape 属性
    input_shapes = []
    for i in input:
        if isinstance(i, torch.Tensor):
            input_shapes.append(i.shape)
        else:
            input_shapes.append(type(i))  # 如果不是张量，打印它的类型
    
    logger.info(f"Layer: {module.__class__.__name__}")
    logger.info(f"Input: {input_shapes}")
    
    # 确保 output 是张量，并获取它的形状
    if isinstance(output, torch.Tensor):
        logger.info(f"Output: {output.shape}\n")
    else:
        logger.info(f"Output type: {type(output)}\n")

# %%
def sobel_3d(image):
    # 定义3D Sobel算子核
    device = image.device
    sobel_x = torch.tensor([
        [[-1, 0, 1], [-3, 0, 3], [-1, 0, 1]],
        [[-3, 0, 3], [-6, 0, 6], [-3, 0, 3]],
        [[-1, 0, 1], [-3, 0, 3], [-1, 0, 1]]
    ], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    sobel_y = torch.tensor([
        [[-1, -3, -1], [0, 0, 0], [1, 3, 1]],
        [[-3, -6, -3], [0, 0, 0], [3, 6, 3]],
        [[-1, -3, -1], [0, 0, 0], [1, 3, 1]]
    ], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    sobel_z = torch.tensor([
        [[-1, -3, -1], [-3, -6, -3], [-1, -3, -1]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[1, 3, 1], [3, 6, 3], [1, 3, 1]]
    ], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    # 进行卷积操作
    grad_x = F.conv3d(image, sobel_x, padding=1)
    grad_y = F.conv3d(image, sobel_y, padding=1)
    grad_z = F.conv3d(image, sobel_z, padding=1)

    # 计算梯度幅值
    gradient_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + grad_z**2+1e-8).sum()

    return gradient_magnitude


def edge_loss(original_image, synthesized_image):
    # 计算原始图像和合成图像的Sobel边缘
    original_edges = sobel_3d(original_image)
    synthesized_edges = sobel_3d(synthesized_image)

    # 计算边缘损失
    loss = F.mse_loss(synthesized_edges, original_edges)
    return loss

def train(rank, gpu, args):
    from EMA import EMA
    from score_sde.models.discriminator import Discriminator_large, Discriminator_small
    from score_sde.models.ncsnpp_generator_adagn import NCSNpp

    #torch.manual_seed(args.seed + rank)
    #torch.cuda.manual_seed(args.seed + rank)
    #torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device('cuda:{}'.format(gpu))

    batch_size = args.batch_size

    nz = args.nz  # latent dimension

    dataset = create_dataset(args)
    data_loader = torch.utils.data.DataLoader(dataset,
                                              batch_size=batch_size,
                                              shuffle=True,
                                              num_workers=4,
                                              pin_memory=True,
                                              drop_last=True)

    netG = NCSNpp(args).to(device)
    print('netg',netG)
    #for name, layer in netG.named_modules():
    #    layer.register_forward_hook(hook_fn)
        
    if args.dataset in ['nii']:
        print(args.dataset)
        netD = Discriminator_small(nc=2 * args.num_channels, ngf=args.ngf,
                                   t_emb_dim=args.t_emb_dim,
                                   act=nn.LeakyReLU(0.2), patch_size=args.patch_size,
                                   use_local_loss=args.use_local_loss).to(device)
    else:
        netD = Discriminator_large(nc=2 * args.num_channels, ngf=args.ngf,
                                   t_emb_dim=args.t_emb_dim,
                                   act=nn.LeakyReLU(0.2), patch_size=args.patch_size,
                                   use_local_loss=args.use_local_loss).to(device)

    #broadcast_params(netG.parameters())
    #broadcast_params(netD.parameters())
    #print('netd',netD)
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr_d,
                            betas=(args.beta1, args.beta2))

    optimizerG = optim.Adam(netG.parameters(), lr=args.lr_g,
                            betas=(args.beta1, args.beta2))

    if args.use_ema:
        optimizerG = EMA(optimizerG, ema_decay=args.ema_decay)

    schedulerG = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizerG, args.num_epoch, eta_min=1e-5)
    schedulerD = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizerD, args.num_epoch, eta_min=1e-5)

    # ddp
    #netG = nn.parallel.DistributedDataParallel(netG, device_ids=[gpu])
    #netD = nn.parallel.DistributedDataParallel(netD, device_ids=[gpu])

    exp = args.exp
    parent_dir = "/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/{}".format(args.dataset)

    exp_path = os.path.join(parent_dir, exp)
    '''
    if rank == 0:
        if not os.path.exists(exp_path):
            os.makedirs(exp_path)
            copy_source(__file__, exp_path)
            shutil.copytree('score_sde/models',
                            os.path.join(exp_path, 'score_sde/models'))
    '''
    coeff = Diffusion_Coefficients(args, device)
    pos_coeff = Posterior_Coefficients(args, device)
    T = get_time_schedule(args, device)

    if args.resume:
        checkpoint_file = os.path.join(exp_path, 'content.pth')
        checkpoint = torch.load(checkpoint_file, map_location=device)
        init_epoch = checkpoint['epoch']
        epoch = init_epoch
        netG.load_state_dict(checkpoint['netG_dict'])
        # load G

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

            # sample from p(x_0)
            real_data = x.to(device)

            # sample t
            t = torch.randint(0, args.num_timesteps,
                              (real_data.size(0),), device=device)

            x_t, x_tp1 = q_sample_pairs(coeff, real_data, t)
            x_t.requires_grad = True

            # train with real
            D_real = netD(x_t, t, x_tp1.detach())
            if isinstance(D_real, tuple):
                Dp_real = D_real
                # D_real = Dg_real
                # errD_real = F.softplus(-Dg_real).mean() + F.softplus(-Dp_real.view(-1)).mean()
                D_real = Dp_real
                errD_real = F.softplus(-Dp_real.view(-1)).mean()
            else:
                errD_real = F.softplus(-D_real)
                errD_real = errD_real.mean()

            errD_real.backward(retain_graph=True)

            if args.lazy_reg is None:
                grad_real = torch.autograd.grad(
                    outputs=D_real.sum(), inputs=x_t, create_graph=True
                )[0]
                grad_penalty = (
                    grad_real.view(grad_real.size(0), -1).norm(2, dim=1) ** 2
                ).mean()

                grad_penalty = args.r1_gamma / 2 * grad_penalty
                grad_penalty.backward()
            else:
                if global_step % args.lazy_reg == 0:
                    grad_real = torch.autograd.grad(
                        outputs=D_real.sum(), inputs=x_t, create_graph=True
                    )[0]
                    grad_penalty = (
                        grad_real.view(grad_real.size(
                            0), -1).norm(2, dim=1) ** 2
                    ).mean()

                    grad_penalty = args.r1_gamma / 2 * grad_penalty
                    grad_penalty.backward()

            # train with fake
            #latent_z = torch.randn(batch_size, nz, device=device)
            source = y.to(device)
            label = labels[:,1].to(device)
            age = ages[:,1].to(device)
            source_age = ages[:,0].to(device)
            sex = sexs[:,1].to(device)
            x_0_predict = netG(x_tp1.detach(), t, [source,label, age, sex])
            x_pos_sample = sample_posterior(pos_coeff, x_0_predict, x_tp1, t)

            output = netD(x_pos_sample, t, x_tp1.detach())

            if isinstance(output, tuple):
                Dp_fake = output
                # errD_fake = F.softplus(Dg_fake).mean() + F.softplus(Dp_fake.view(-1)).mean()
                errD_fake = F.softplus(Dp_fake.view(-1)).mean()

            else:
                errD_fake = F.softplus(output)
                errD_fake = errD_fake.mean()
            errD_fake.backward()

            errD = errD_real + errD_fake
            # Update D
            optimizerD.step()

            # update G
            for p in netD.parameters():
                p.requires_grad = False
            netG.zero_grad()

            t = torch.randint(0, args.num_timesteps,
                              (real_data.size(0),), device=device)

            x_t, x_tp1 = q_sample_pairs(coeff, real_data, t)

            #latent_z = torch.randn(batch_size, nz, device=device)
            x_0_predict = netG(x_tp1.detach(), t, [source,label, age, sex])
            x_pos_sample = sample_posterior(pos_coeff, x_0_predict, x_tp1, t)

            output = netD(x_pos_sample, t, x_tp1.detach())

            if isinstance(output, tuple):
                Gp = output
                # errG = F.softplus(-Gg).mean() + F.softplus(-Gp.view(-1)).mean()
                errG = F.softplus(-Gp.view(-1)).mean()
                
            else:
                errG = F.softplus(-output)
                errG = errG.mean()
            rec_loss = F.l1_loss(x_0_predict, real_data)
            rec_loss1 = F.l1_loss(x_0_predict, source)*torch.exp(-1*torch.abs(source_age-age)/100)
            
            y_true_freq = torch.fft.fftn(real_data, dim=(2, 3, 4))  # 对 (depth, height, width) 维度进行傅里叶变换
            y_pred_freq = torch.fft.fftn(x_0_predict, dim=(2, 3, 4))
            freq_loss = torch.mean(torch.abs(torch.abs(y_true_freq) - torch.abs(y_pred_freq)))

            
            errG = errG + rec_loss
            errG.backward()
            optimizerG.step()

            global_step += 1
            if iteration % 100 == 0:
                if rank == 0:
                    print('epoch {} iteration{}, G Loss: {}, D Loss: {},freq_loss:{},rec_loss:{},res_loss1:{}'.format(
                        epoch, iteration, errG.item(), errD.item(), freq_loss.item(),rec_loss.item(),rec_loss1.item()))

        if not args.no_lr_decay:

            schedulerG.step()
            schedulerD.step()

        if rank == 0:
            if epoch % 1 == 0:
                x_t_1 = torch.randn_like(real_data)
                fake_sample = sample_from_model(
                    pos_coeff, netG, args.num_timesteps, x_t_1, T, args, [source,label, age, sex])
                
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
                    output_file = os.path.join(exp_path, f'fake_samplet4_rec{i+1}.nii')

                    # 保存 NIfTI 图像为 .nii.gz 文件
                    nib.save(nii_image, output_file)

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
                    exp_path, 'netG_t4_rec{}.pth'.format(epoch)))
                if args.use_ema:
                    optimizerG.swap_parameters_with_ema(
                        store_params_in_ema=True)


def init_processes( fn, args):
    """ Initialize the distributed environment. """
    torch.cuda.set_device(0)
    fn(0, 0, args)

# 示例函数 fn 的定义，执行实际的操作
def fn(rank, gpu, args):
    # 在这里进行实际的操作，比如模型训练、推理等
    print(f"Running on GPU {gpu} with arguments: {args}")  


# %%
if __name__ == '__main__':
    parser = argparse.ArgumentParser('ddgan parameters')
    parser.add_argument('--seed', type=int, default=1024,
                        help='seed used for initialization')

    parser.add_argument('--resume', action='store_true', default=False)

    parser.add_argument('--image_size', type=int, default=96,
                        help='size of image')
    parser.add_argument('--num_channels', type=int, default=1,
                        help='channel of image')
    parser.add_argument('--centered', action='store_false', default=True,
                        help='-1,1 scale')
    parser.add_argument('--use_geometric', action='store_true', default=False)
    parser.add_argument('--beta_min', type=float, default=0.1,
                        help='beta_min for diffusion')
    parser.add_argument('--beta_max', type=float, default=20.,
                        help='beta_max for diffusion')

    parser.add_argument('--patch_size', type=int, default=1,
                        help='Patchify image into non-overlapped patches')
    parser.add_argument('--use_local_loss', action='store_true')
    parser.add_argument('--num_channels_dae', type=int, default=64,
                        help='number of initial channels in denosing model')
    parser.add_argument('--n_mlp', type=int, default=3,
                        help='number of mlp layers for z')
    parser.add_argument('--ch_mult', type=int, default=[1,1,2,2,4],
                        help='channel multiplier')#[1,1,2,2,4]
    parser.add_argument('--num_res_blocks', type=int, default=1,
                        help='number of resnet blocks per scale')
    parser.add_argument('--attn_resolutions', default=(16,),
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
    parser.add_argument('--progressive_input', type=str, default='residual', choices=['none', 'input_skip', 'residual'],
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
    parser.add_argument('--num_epoch', type=int, default=100)
    parser.add_argument('--ngf', type=int, default=32)

    parser.add_argument('--lr_g', type=float,
                        default=2e-4, help='learning rate g')
    parser.add_argument('--lr_d', type=float, default=5e-4,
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

    parser.add_argument('--save_content', action='store_true', default=True)
    parser.add_argument('--save_content_every', type=int, default=4,
                        help='save content for resuming every x epochs')
    parser.add_argument('--save_ckpt_every', type=int,
                        default=25, help='save ckpt every x epochs')

    # ddp
    parser.add_argument('--num_proc_node', type=int, default=1,
                        help='The number of nodes in multi node env.')
    parser.add_argument('--num_process_per_node', type=int, default=1,
                        help='number of gpus')
    parser.add_argument('--local_rank', type=int, default=0,
                        help='rank of process in the node')
    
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

        init_processes(train, args)
