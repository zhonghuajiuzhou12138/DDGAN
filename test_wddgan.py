import argparse
import os

import numpy as np
import torch
import torchvision
from diffusion import get_time_schedule, Posterior_Coefficients, \
    sample_from_model
from datasets_prep.dataset import create_dataset
from DWT_IDWT.DWT_IDWT_layer import IDWT_3D
#from pytorch_fid.fid_score import calculate_fid_given_paths
#from pytorch_wavelets import DWTInverse
from score_sde.models.ncsnpp_generator_adagn import NCSNpp, WaveletNCSNpp
import nibabel as nib

# %%
def sample_and_test(args):
    torch.manual_seed(args.seed)
    #device = 'cuda:0'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = args.batch_size
    dataset = create_dataset(args)
    data_loader = torch.utils.data.DataLoader(dataset,
                                              batch_size=batch_size,
                                              shuffle=True,
                                              num_workers=4,
                                              pin_memory=True,
                                              drop_last=True)


    args.ori_image_size = args.image_size
    args.image_size = args.current_resolution
    print(args.image_size, args.ch_mult, args.attn_resolutions)

    G_NET_ZOO = {"normal": NCSNpp, "wavelet": WaveletNCSNpp}
    gen_net = G_NET_ZOO[args.net_type]
    print("GEN: {}".format(gen_net))

    netG = gen_net(args).to(device)
    weight_path = r'/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/nii/experiment_cifar_default_1/netG_100.pth'
    netG.load_state_dict(torch.load(weight_path, map_location='cuda' if torch.cuda.is_available() else 'cpu'), strict=False)
    netG.eval()


    if not args.use_pytorch_wavelet:
        iwt = IDWT_3D("haar")
    T = get_time_schedule(args, device)

    pos_coeff = Posterior_Coefficients(args, device)
    all_fake_samples = []
    for iteration, ((y, x), labels, ages, sexs) in enumerate(data_loader):
        print(iteration)
        source = y.to(device)
        label = labels[:,1].to(device)
        age = ages[:,1].to(device)
        sex = sexs[:,1].to(device)
        x_t_1 = torch.randn(args.batch_size, args.num_channels,
                            args.image_size, args.image_size, args.image_size).to(device)
        fake_sample = sample_from_model(
            pos_coeff, netG, args.num_timesteps, x_t_1, T, args,[source,label, age, sex])

        fake_sample *= 3
        if not args.use_pytorch_wavelet:
            fake_sample = iwt(
                fake_sample[:,0,:,:,:].unsqueeze(1),fake_sample[:,1,:,:,:].unsqueeze(1), fake_sample[:,2,:,:,:].unsqueeze(1), fake_sample[:,3,:,:,:].unsqueeze(1), fake_sample[:,4,:,:,:].unsqueeze(1),fake_sample[:,5,:,:,:].unsqueeze(1),fake_sample[:,6,:,:,:].unsqueeze(1),fake_sample[:,7,:,:,:].unsqueeze(1))
            single_sample = fake_sample[0].squeeze(0).detach().cpu().numpy()  # 从 [1, 96, 96, 96] 变为 [96, 96, 96]
            all_fake_samples.append(single_sample)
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
            output_file = os.path.join('/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/nii/experiment_cifar_default_1/test_result',f'MCI_AD_{file_index:03d}.nii')
        # 保存 NIfTI 图像为 .nii.gz 文件
            nib.save(nii_image, output_file)
        output_npy_path = '/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/nii/experiment_cifar_default_1/MCI_AD.npy'  # 替换为你的目标路径
        np.save(output_npy_path, np.array(all_fake_samples))    



if __name__ == '__main__':
    parser = argparse.ArgumentParser('ddgan parameters')
    parser.add_argument('--seed', type=int, default=42,
                        help='seed used for initialization')
    parser.add_argument('--compute_fid', action='store_true', default=False,
                        help='whether or not compute FID')
    parser.add_argument('--measure_time', action='store_true', default=False,
                        help='whether or not measure time')
    parser.add_argument('--epoch_id', type=int, default=1000)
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
    parser.add_argument('--ch_mult', nargs='+', type=int,default=[1,1,2,2,4],
                        help='channel multiplier')

    parser.add_argument('--num_res_blocks', type=int, default=1,
                        help='number of resnet blocks per scale')
    parser.add_argument('--attn_resolutions', default=(16,), type=int, nargs='+',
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
    parser.add_argument('--exp', default='test', help='name of experiment')

    parser.add_argument('--dataset', default='test', help='name of dataset')
    parser.add_argument('--image_size', type=int, default=96,
                        help='size of image')

    parser.add_argument('--nz', type=int, default=100)
    parser.add_argument('--num_timesteps', type=int, default=1)

    parser.add_argument('--z_emb_dim', type=int, default=256)
    parser.add_argument('--t_emb_dim', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=1,
                        help='sample generating batch size')

    # wavelet GAN
    parser.add_argument("--use_pytorch_wavelet", action="store_true")
    parser.add_argument("--current_resolution", type=int, default=48)
    parser.add_argument("--net_type", default="wavelet")
    parser.add_argument("--no_use_fbn", action="store_true")
    parser.add_argument("--no_use_freq", action="store_true")
    parser.add_argument("--no_use_residual", action="store_true")

    args = parser.parse_args()

    sample_and_test(args)
