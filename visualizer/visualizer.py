import matplotlib.pyplot as plt
from scipy.io import savemat  

class visualizer:
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
      
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlabel('Epoch')
        self.ax.set_ylabel('Loss')
        self.ax.set_title('Training and Validation Loss')
        self.ax.set_yscale('log')
       
        self.train_line, = self.ax.plot([], label='Train Loss')
        self.val_line, = self.ax.plot([], label='Validation Loss')
        self.ax.legend()
        

    def update_plot(self):
       
        self.train_line.set_data(range(len(self.train_losses)), self.train_losses)
        self.val_line.set_data(range(len(self.val_losses)), self.val_losses)
       
        self.ax.relim()
        self.ax.autoscale_view()
      
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        self.fig.savefig('loss.png')
        
        savemat('loss_data.mat', {'train_losses': self.train_losses,'val_losses': self.val_losses})

    def finalize_plot(self):
        
        self.fig.savefig('loss_curve.png')      
      


if __name__ == '__main__':
    visualizer