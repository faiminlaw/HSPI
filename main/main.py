import sys
import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"  

from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent  
sys.path.append(str(PROJECT_ROOT))  


import torch.optim as optim
from net_model.HSPI import CompactHyperspectralPolarizationNet

from data_utils.data_config import config
from data_utils.data_loader import prepare_data
from trainer.train_strategy import trainer
from visualizer.visualizer import visualizer
from data_utils.data_Enhanc_transform import clear_gpu_memory



def main():
    config_instance = config()
    print(f'Using device: {config_instance.device}')
   

    train_loader, val_loader = prepare_data(config_instance)

       
    model = CompactHyperspectralPolarizationNet()
            
    #trainer_instance = trainer(model, config_instance)
    trainer_instance = trainer(model, config_instance, train_loader, val_loader)
  
    visualizer_instance = visualizer()

 
    for epoch in range(trainer_instance.start_epoch, config_instance.max_epochs):
        avg_train_loss = trainer_instance.train_epoch(train_loader)
        trainer_instance.start_epoch = epoch + 1
        visualizer_instance.train_losses.append(avg_train_loss)
        current_lr = trainer_instance.get_current_lr()
        print(f'Epoch {epoch+1} Completed, Avg Train Loss: {avg_train_loss:.8f}, LR: {current_lr:.6f}')

        if current_lr > config_instance.min_lr:
          
            if not isinstance(trainer_instance.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                trainer_instance.scheduler.step()

        
        if (epoch + 1) % config_instance.validation_frequency == 0:
            avg_val_loss = trainer_instance.validate(val_loader)
            visualizer_instance.val_losses.extend([avg_val_loss] * config_instance.validation_frequency)
            print(f'Validation Loss: {avg_val_loss:.8f}')

           
            if avg_val_loss < trainer_instance.best_val_loss:
                trainer_instance.best_val_loss = avg_val_loss
                trainer_instance.patience_counter = 0
                trainer_instance.save_best_model()
            else:
                trainer_instance.patience_counter += config_instance.validation_frequency  
                if trainer_instance.patience_counter >= config_instance.patience: 
                    print(f'Early stopping triggered after epoch {epoch+1}')
                    break
                
            if current_lr > config_instance.min_lr:
                
                if isinstance(trainer_instance.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    trainer_instance.scheduler.step(avg_val_loss)

        
        current_val_loss = (
            avg_val_loss if (epoch + 1) % config_instance.validation_frequency == 0
            else visualizer_instance.val_losses[-1] if visualizer_instance.val_losses 
            else float('inf')
        )

        if (epoch + 1) % config_instance.checkpoint_save_frequency == 0:
            trainer_instance.save_checkpoint(epoch, avg_train_loss, current_val_loss)

        visualizer_instance.update_plot()

    visualizer_instance.finalize_plot()
    trainer_instance.save_final_model()
    clear_gpu_memory()

if __name__ == '__main__':
    main()