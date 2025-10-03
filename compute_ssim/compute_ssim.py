import ssim
import numpy as np
import tensorflow_addons as tfa
import os
import nibabel as nib

def normalize_image(image):
    return (image - np.min(image)) / (np.max(image) - np.min(image))

def normalize_image1(x):
    x = 2*(x - np.min(x)) / (np.max(x) - np.min(x))-1
    return x

org = np.load(r'/data/home/zzli/lzz/DIT/code/compete_method/long_data/CN_CN_month18.npy')
#print(np.min(org),np.max(org))
org[org>1.1]=1.1
org = normalize_image1(org)
res = np.load(r'/data/home/zzli/lzz/DIT/WaveDiff_latest/WaveDiff-main/result/nii/experiment_cifar_default_1/CN_CN_18.npy')
res = np.expand_dims(res,axis=-1)
PSNR0 =[]
SSIM0 =[]
for i in range(org.shape[0]):    
    contrast_input = normalize_image(org[i])
    predictions_hc = normalize_image(res[i])
    test_ssim3d = ssim.ssim3d(contrast_input,predictions_hc,1, filter_size=40,name='ssim3d')
    SSIM0.append(test_ssim3d)
    test_psnr3d = ssim.psnr3d(contrast_input,predictions_hc,1,name='psnr3d')
    PSNR0.append(test_psnr3d)
    print('test_ssim3d',test_ssim3d)
    print('test_psnr3d',test_psnr3d)
    #all_generated_images = np.concatenate(generated_images, axis=0)
    #np.save(output_file_path, all_generated_images)
    PSNR_mean = np.mean(PSNR0)
    PSNR_var = np.var(PSNR0)
    SSIM_mean = np.mean(SSIM0)
    SSIM_var = np.var(SSIM0)
# Output the results
print('PSNR Mean:', PSNR_mean)
print('PSNR Variance:', PSNR_var)
print('SSIM Mean:', SSIM_mean)
print('SSIM Variance:', SSIM_var)