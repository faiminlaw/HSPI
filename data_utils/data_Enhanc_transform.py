import os
import gc
import random
import numpy as np
import torch
from torch.utils.data import Dataset  
from scipy.io import loadmat
from tqdm import tqdm
from torchvision import transforms


def add_gaussian_noise(img, noise_level):
    noise = torch.randn_like(img) * noise_level
    return torch.clamp(img, 0, 1)

def apply_noise(x):
    return add_gaussian_noise(x, 0.01)

def apply_gamma_transform(img, gamma_range=(0.5, 1.5)):
  
    gamma = np.random.uniform(gamma_range[0], gamma_range[1])
    img_min, img_max = img.min(), img.max()
    if img_max == img_min:
        return img
    img_normalized = (img - img_min) / (img_max - img_min + 1e-6)
    img_transformed = torch.pow(img_normalized, gamma)
    img_transformed = img_transformed * (img_max - img_min) + img_min
    return torch.clamp(img_transformed, 0, 1)

def apply_gamma(x):
    return apply_gamma_transform(x, gamma_range=(0.5, 1.5))


data_transforms = transforms.Compose([
    transforms.RandomApply([transforms.ColorJitter(brightness=0, contrast=0.3)], p=0.4),
    transforms.RandomApply([transforms.Lambda(apply_gamma)], p=0.3),
    transforms.RandomApply([transforms.Lambda(apply_noise)], p=0.3),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))
])

class spectrum_dataset(Dataset):  
    def __init__(self, file_list, input_dir, target_dir, transform=False, preload=True):
        self.file_list = file_list
        self.input_dir = input_dir
        self.target_dir = target_dir
        self.transform = data_transforms if transform else None
        self.preload = preload
        self.inputs = []
        self.targets = []

        if preload:
            print("Preloading dataset into memory...")
            for base_name in tqdm(self.file_list):
                input_path = os.path.join(self.input_dir, f'{base_name}_input.mat')
                target_path = os.path.join(self.target_dir, f'{base_name}_target.mat')
                
                
                input_data = loadmat(input_path)['input_image'].astype(np.float32)
                input_tensor = torch.from_numpy(input_data).unsqueeze(0)  
                
               
                target_data = loadmat(target_path)['polarization_and_spectrum'].astype(np.float32)
                
                target_tensor = torch.from_numpy(target_data)  
                
                self.inputs.append(input_tensor)
                self.targets.append(target_tensor)
            print("Preloading completed.")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        if self.preload:
            input_tensor = self.inputs[idx] 
            target_tensor = self.targets[idx] 
        else:
            base_name = self.file_list[idx]
            input_path = os.path.join(self.input_dir, f'{base_name}_input.mat')
            target_path = os.path.join(self.target_dir, f'{base_name}_target.mat')
            
         
            input_data = loadmat(input_path)['input_image'].astype(np.float32)
            input_tensor = torch.from_numpy(input_data).unsqueeze(0)  # 1×512×512
            
          
            target_data = loadmat(target_path)['polarization_and_spectrum'].astype(np.float32)
            #target_data = target_data.reshape(128, 128, 501 * 4)  # 512×512×2004
            target_tensor = torch.from_numpy(target_data)  # 512×512×2004

        if self.transform:
            input_tensor = self.transform(input_tensor.clone())
        
        return input_tensor, target_tensor

def generate_file_list(input_dir):
    files = [f for f in os.listdir(input_dir) if f.endswith('_input.mat')]
    return [f.replace('_input.mat', '') for f in files]

def clear_gpu_memory():
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()