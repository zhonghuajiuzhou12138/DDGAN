import os
import random
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader

def min_max1(x):
    min_val = np.min(x)
    max_val = np.max(x)
    if max_val - min_val == 0:
        return np.zeros_like(x)
    return (x - min_val) / (max_val - min_val)

# Normalize the image
def normalize_image(x):
    x = 2*(x - np.min(x)) / (np.max(x) - np.min(x))-1
    return x

# Read and normalize NIfTI files
def read_and_normalize_nii(file_path):
    nii_data = nib.load(file_path).get_fdata()
    nii_data = np.nan_to_num(nii_data)
    nii_data[nii_data>1.1]=1.1
    max_val = np.max(nii_data)
    min_val = np.min(nii_data)
    nii_data = np.expand_dims(nii_data, axis=0)
    nii_data_normalized = normalize_image(nii_data)
    return nii_data_normalized, max_val, min_val

# PyTorch Dataset
class TestDataset(Dataset):
    def __init__(self, folders, batch_size, train = True):
        self.folders = folders
        self.batch_size = batch_size
        self.data, self.labels, self.ages, self.sexs = self.prepare_data()
        self.train = train
        
    def prepare_data(self):
        data = []
        labels = []
        ages = []
        sexs = []
        for folder in self.folders:
            files = self.choose_random_nii_files(folder)
            first_file, second_file, age1, age2, sex1, sex2, label1, label2 = self.process_file_name(files[0], files[1])
            data.append((os.path.join(folder, first_file), os.path.join(folder, second_file)))
            labels.append((label1, label2))
            ages.append((age1, age2))
            sexs.append((sex1, sex2))
        return data, np.array(labels), np.array(ages), np.array(sexs)

    def choose_random_nii_files(self, folder):
        files = [file for file in os.listdir(folder) if file.endswith('.nii')]
        return random.sample(files, 2)

    def process_file_name(self, file_name1, file_name2):
        prefix1 = file_name1.split('_')[1]
        prefix2 = file_name2.split('_')[1]
        if int(prefix1[:4]) < int(prefix2[:4]):
            first_file = file_name1
            age1 = int(first_file[-10:-8])
            sex1 = int(first_file[-7])
            label1 = int(first_file[-5])
            second_file = file_name2
            age2 = int(second_file[-10:-8])
            sex2 = int(second_file[-7])
            label2 = int(second_file[-5])
        else:
            first_file = file_name2
            second_file = file_name1
            age1 = int(first_file[-10:-8])
            sex1 = int(first_file[-7])
            label1 = int(first_file[-5])
            age2 = int(second_file[-10:-8])
            sex2 = int(second_file[-7])
            label2 = int(second_file[-5])
        return first_file, second_file, age1, age2, sex1, sex2, label1, label2

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        files = self.data[idx]
        #print(files)
        nii_data1, max_val1, min_val1 = read_and_normalize_nii(files[0])
        nii_data2, max_val2, min_val2 = read_and_normalize_nii(files[1])
        labels = self.labels[idx]
        ages = self.ages[idx]
        sexs = self.sexs[idx]
        # Convert to PyTorch tensors
        nii_data1 = torch.from_numpy(nii_data1).float()
        nii_data2 = torch.from_numpy(nii_data2).float()
        labels = torch.tensor(labels).float()
        ages = torch.tensor(ages).float()
        sexs = torch.tensor(sexs).float()
        return (nii_data1, nii_data2), labels, ages, sexs,(max_val2, min_val2)


