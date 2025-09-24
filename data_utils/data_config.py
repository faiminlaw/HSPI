import os
import torch

class config:
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    
    selected_samples = 97344
    train_ratio = 0.8
    order_tag = 'random'
    input_dir = r'G:\HSPimaging\HSP_UC\inputs'
    target_dir = r'G:\HSPimaging\HSP_UC\targets2'
    mini_batch_size = 3

    
    initial_learn_rate = 0.001
    min_lr = 1e-8 
    max_epochs = 1000
    validation_frequency = 1
    patience = 50
    checkpoint_save_frequency = 1  
    checkpoint_dir = 'checkpoints'


  
    os.makedirs(checkpoint_dir, exist_ok=True)