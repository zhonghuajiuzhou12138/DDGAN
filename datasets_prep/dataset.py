import os

import torch
import torchvision.transforms as transforms
from .nii import NiiDataset
from .test import TestDataset


def create_dataset(args,train=True):
    if train:
    # List all folders in the directory
        data_folder = r'/data1/zzli/ADNI_all_WM_train'
        folders = [os.path.join(data_folder, folder) for folder in os.listdir(data_folder) if os.path.isdir(os.path.join(data_folder, folder))]
        
        # Create dataset
        dataset = NiiDataset(folders, args.batch_size, train = True)
    else:
        data_folder = r'/data1/zzli/AIBL_TEST/CN_CN/Month18'
        #data_folder = r'/data1/zzli/AIBL_TEST/test/573/MCI'
        folders = [os.path.join(data_folder, folder) for folder in os.listdir(data_folder) if os.path.isdir(os.path.join(data_folder, folder))]
        folders.sort()
        # Create dataset
        print(folders)
        dataset = TestDataset(folders, args.batch_size, train=False)
    return dataset