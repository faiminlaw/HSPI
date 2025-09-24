import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from torchsummary import summary
from data_utils.data_Enhanc_transform import clear_gpu_memory


class trainer:
    def __init__(self, model, config, train_loader, val_loader, train_dataset=None, val_dataset=None):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs!")
            self.model = nn.DataParallel(self.model)
        self.model = self.model.to(self.device)
        print(model)
        summary(self.model, input_size=(1, 512, 512))

        self.criterion = nn.SmoothL1Loss()  
           
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.initial_learn_rate)       
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.max_epochs, eta_min=1e-5)       
        self.scaler = torch.amp.GradScaler()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)        
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.checkpoint_path = os.path.join(config.checkpoint_dir, 'checkpoint_latest.pth')
        self.load_checkpoint()    
                      
    def get_current_lr(self):       
        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            return self.optimizer.param_groups[0]['lr']
        elif hasattr(self.scheduler, 'get_last_lr') and callable(self.scheduler.get_last_lr):
            return self.scheduler.get_last_lr()[0]
        else:
            return self.optimizer.param_groups[0]['lr']
                
    def load_checkpoint(self):
        if os.path.exists(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.start_epoch = checkpoint['epoch']
            self.best_val_loss = checkpoint['best_val_loss']
            print(f"Loaded checkpoint from epoch {self.start_epoch}")   

    def train_epoch(self, train_loader):
        self.model.train()
        train_loss = 0.0
        for inputs, targets in tqdm(train_loader, desc=f'Epoch {self.start_epoch+1}/{self.config.max_epochs}'):
            inputs = inputs.to(self.device, non_blocking=True)  # Shape: [B, 1, 512, 512]
            targets = targets.to(self.device, non_blocking=True)  # Shape: [B, 512, 512, 2004]
            
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                outputs = self.model(inputs)  # Shape: [B, 2004, 512, 512]
             
                outputs = outputs.permute(0, 2, 3, 1)
                loss = self.criterion(outputs, targets)  # Shapes now match
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            train_loss += loss.detach().item()
           

        avg_loss = train_loss / len(train_loader)
        current_lr = self.get_current_lr()
       
        return avg_loss

    def validate(self, val_loader):
        self.model.eval()
        total_val_loss = 0.0
        total_samples = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(self.device, non_blocking=True)  # Shape: [B, 1, 512, 512]
                targets = targets.to(self.device, non_blocking=True)  # Shape: [B, 512, 512, 2004]
                outputs = self.model(inputs)  # Shape: [B, 2004, 512, 512]
                
                outputs = outputs.permute(0, 2, 3, 1)
                loss = self.criterion(outputs, targets)  # Shapes now match
                total_val_loss += loss.item() * inputs.size(0)
                total_samples += inputs.size(0)
                del inputs, targets, outputs, loss
        avg_val_loss = total_val_loss / total_samples
        current_lr = self.get_current_lr()
        
        return avg_val_loss

    def save_checkpoint(self, epoch, train_loss, val_loss):
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'train_loss': train_loss,
            'val_loss': val_loss
        }
        torch.save(checkpoint, self.checkpoint_path)
        print(f'Checkpoint saved at epoch {epoch+1}')

    def save_best_model(self):
        torch.save(self.model.state_dict(), os.path.join(self.config.checkpoint_dir, 'best_model.pth'))
        print(f'New best model saved with loss: {self.best_val_loss:.8f}')


    def save_final_model(self):
        torch.save(self.model.state_dict(), 'model_final.pth')
        print('模型已保存')