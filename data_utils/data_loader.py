import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from data_utils.data_Enhanc_transform import spectrum_dataset, generate_file_list, data_transforms


def seed_worker(worker_id):

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def prepare_data(config):
   
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

    file_list = generate_file_list(config.input_dir)
    total_samples = len(file_list)
    print(f'找到 {total_samples} 个样本')

    if config.selected_samples > total_samples:
        raise ValueError('选取样本超过总数')

    if config.order_tag == 'order':
        file_list = file_list[:config.selected_samples]
        print(f'使用前 {config.selected_samples} 个样本')
    elif config.order_tag == 'random':
       
        random.seed(seed)
        file_list = random.sample(file_list, config.selected_samples)
        print(f'随机选取 {config.selected_samples} 个样本')
    
  
    random.seed(seed)
    random.shuffle(file_list)

    
    train_count = int(config.selected_samples * config.train_ratio)
    train_files, val_files = file_list[:train_count], file_list[train_count:]

    train_dataset = spectrum_dataset(
        train_files, 
        config.input_dir, 
        config.target_dir, 
        transform=None, 
        preload=None
    )
    val_dataset = spectrum_dataset(
        val_files, 
        config.input_dir, 
        config.target_dir, 
        transform=None, 
        preload=None
    )

    
    generator = torch.Generator().manual_seed(seed)


    train_loader = DataLoader(
        train_dataset,
        batch_size=config.mini_batch_size,
        shuffle=True,
        num_workers=10,
        pin_memory=True,
        generator=generator,
        worker_init_fn=seed_worker  
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.mini_batch_size,
        num_workers=10,
        pin_memory=True,
        generator=generator,
        worker_init_fn=seed_worker     
    )

    return train_loader, val_loader 
