# ---------------------------------------------------------------
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for Denoising Diffusion GAN. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------
import argparse
import os

import numpy as np
import torch
#import torchvision
#from pytorch_fid.fid_score import calculate_fid_given_paths
from score_sde.models.ncsnpp_generator_adagn import NCSNpp
from datasets_prep.dataset import create_dataset
import nibabel as nib
import pytorch_ssim
import torch.nn.functional as F

def normalize_image(image):
    return (image - torch.min(image)) / (torch.max(image) - torch.min(image))

def calculate_psnr(img1, img2, max_pixel_value=1.0):
    """
    计算3D图像的PSNR
    :param img1: 原始图像 (B, C, D, H, W)
    :param img2: 重建图像 (B, C, D, H, W)
    :param max_pixel_value: 图像像素的最大值，默认255.0
    :return: PSNR值
    """
    # 确保输入图像维度相同
    assert img1.shape == img2.shape, "两个图像的尺寸不一致"

    # 计算均方误差 (MSE)
    mse = F.mse_loss(img1, img2)

    # 计算PSNR
    psnr = 10 * torch.log10((max_pixel_value ** 2) / mse)
    return psnr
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

        return mean + nonzero_mask[:, None, None, None, None] * torch.exp(0.5 * log_var) * noise

    sample_x_pos = p_sample(x_0, x_t, t)

    return sample_x_pos


def sample_from_model(coefficients, generator, n_time, x_init, T, opt,age,sex,label,source):
    x = x_init
    with torch.no_grad():
        for i in reversed(range(n_time)):
            t = torch.full((x.size(0),), i, dtype=torch.int64).to(x.device)

            t_time = t
            latent_z = torch.randn(x.size(0), opt.nz, device=x.device)  # .to(x.device)
            x_0 = generator(x, t_time, latent_z,age,sex,label,source)
            x_new = sample_posterior(coefficients, x_0, x, t)
            x = x_new.detach()

    return x

# %%


def sample_and_test(args):
    torch.manual_seed(args.seed)
    #device = 'cuda:0'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = args.batch_size
    test_dataset = create_dataset(args,train = False)
    testdata_loader = torch.utils.data.DataLoader(test_dataset,
                                              batch_size=1,
                                              shuffle=False,
                                              num_workers=1,
                                              pin_memory=True,
                                              drop_last=True)


    netG = NCSNpp(args).to(device)
    weight_path = r'/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/nii/experiment_cifar_default_4/netG_t4_rectiaocan25.pth'
    netG.load_state_dict(torch.load(weight_path, map_location='cuda' if torch.cuda.is_available() else 'cpu'), strict=False)
    netG.eval()

    T = get_time_schedule(args, device)

    pos_coeff = Posterior_Coefficients(args, device)
    all_fake_samples = []
    SSIM0=[]
    PSNR0=[]
    file_path = r'/data/home/zzli/lzz/DIT/code/compete_method/cDPM/rmni_icbm152_t1_tal_nlin_sym_09c_mask.nii'
# 使用 nibabel 读入 NIfTI 文件
    mask = nib.load(file_path)
    mask_data = mask.get_fdata()  # 得到的是一个 NumPy 数组

# 将 NumPy 数组转换为 PyTorch tensor
    mask_tensor = torch.tensor(mask_data)
    mask_tensor = mask_tensor.to(device)
    for iteration, ((y, x), labels, ages, sexs,(max_val, min_val)) in enumerate(testdata_loader):
        print(iteration)
        source = y.to(device)
        
        x = x.to(device)
        label = labels[:,1].to(device)
        age = ages[:,1].to(device)
        sex = sexs[:,1].to(device)
        max_val = max_val.to(device)
        min_val = min_val.to(device)
        x_t_1 = torch.randn(args.batch_size, args.num_channels,
                            args.image_size, args.image_size, args.image_size).to(device)
        fake_sample = sample_from_model(pos_coeff, netG, args.num_timesteps, x_t_1, T, args,age,sex,label,source)
        fake_sample0 = (fake_sample+1)*(max_val-min_val)/2+min_val
        all_fake_samples.append(fake_sample0[0].squeeze(0).detach().cpu().numpy())
    # 获取当前 batch 中的单个样本，并去掉不必要的维度 (channels)
        contrast_input = normalize_image(fake_sample)
        predictions_hc = normalize_image(x)
        img1 = contrast_input.cuda()
        img2 = predictions_hc.cuda()
        test_ssim3d = pytorch_ssim.ssim3D(img1, img2,window_size = 40)
        SSIM0.append(test_ssim3d)
        print('test_ssim3d',test_ssim3d)
        test_psnr3d = calculate_psnr(img1, img2)
        PSNR0.append(test_psnr3d)
        print('test_psnr3d',test_psnr3d)
        single_sample = fake_sample0[0].squeeze(0).detach().cpu().numpy()  # 从 [1, 96, 96, 96] 变为 [96, 96, 96]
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
        output_file = os.path.join('/data1/zzli/AIBL_TEST/test/573/MCI',f'573_MCI_{file_index:03d}.nii')
    # 保存 NIfTI 图像为 .nii.gz 文件
        #nib.save(nii_image, output_file)
    SSIM0_tensor = torch.tensor(SSIM0, dtype=torch.float32)
    SSIM_mean = torch.mean(SSIM0_tensor)
    SSIM_var = torch.var(SSIM0_tensor)
    PSNR0_tensor = torch.tensor(PSNR0, dtype=torch.float32)
    PSNR_mean = torch.mean(PSNR0_tensor)
    PSNR_var = torch.var(PSNR0_tensor)
    print('SSIM Mean:', SSIM_mean)
    print('SSIM Variance:', SSIM_var)
    print('PSNR Mean:', PSNR_mean)
    print('PSNR Variance:', PSNR_var)
    output_npy_path = '/data1/zzli/AIBL_TEST/test/573/AD/573_MCI.npy'  # 替换为你的目标路径
    #np.save(output_npy_path, np.array(all_fake_samples))



if __name__ == '__main__':
    parser = argparse.ArgumentParser('ddgan parameters')
    parser.add_argument('--seed', type=int, default=1024,
                        help='seed used for initialization')
    parser.add_argument('--compute_fid', action='store_true', default=False,
                        help='whether or not compute FID')
    parser.add_argument('--measure_time', action='store_true', default=False,
                        help='whether or not measure time')
    #parser.add_argument('--epoch_id', type=int, default=1000)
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
    parser.add_argument('--num_channels_dae', type=int, default=64,
                        help='number of initial channels in denosing model')
    parser.add_argument('--n_mlp', type=int, default=3,
                        help='number of mlp layers for z')
    parser.add_argument('--ch_mult', nargs='+', type=int,default=[1,1,2,2,4],
                        help='channel multiplier')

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
        '--exp', default='test', help='name of experiment')

    parser.add_argument('--dataset', default='test', help='name of dataset')
    parser.add_argument('--image_size', type=int, default=96,
                        help='size of image')

    parser.add_argument('--nz', type=int, default=100)
    parser.add_argument('--num_timesteps', type=int, default=4)

    parser.add_argument('--z_emb_dim', type=int, default=256)
    parser.add_argument('--t_emb_dim', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=1,
                        help='sample generating batch size')

    args = parser.parse_args()

    sample_and_test(args)
