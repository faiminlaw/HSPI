import torch
import torch.nn as nn

class SpectralAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.sa = SpectralAttention(channels)
    
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.sa(out)
        out += residual
        return self.relu(out)

class CompactHyperspectralPolarizationNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2004):
        super().__init__()
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64)
        )
        self.pool1 = nn.MaxPool2d(2)  # 256x256
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            ResidualBlock(128)
        )
        self.pool2 = nn.MaxPool2d(2)  # 128x128
        
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            ResidualBlock(256)
        )
        self.pool3 = nn.MaxPool2d(2)  # 64x64
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            ResidualBlock(512)
        )
        
        # Decoder
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)  # 128x128
        self.dec1 = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            ResidualBlock(256)
        )
        
        # Spectral expansion (step-wise)
        self.spectral1 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            ResidualBlock(512)
        )
        self.spectral2 = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            ResidualBlock(1024)
        )
        self.spectral3 = nn.Sequential(
            nn.Conv2d(1024, out_channels, 1),
            nn.Tanh()  # Output range [-1, 1]
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        # Bottleneck
        b = self.bottleneck(p3)
        
        # Decoder
        d1 = self.up1(b)
        d1 = torch.cat([d1, e3], dim=1)
        d1 = self.dec1(d1)
        
        # Spectral expansion
        s1 = self.spectral1(d1)
        s2 = self.spectral2(s1)
        out = self.spectral3(s2)
        
        return out

# Example usage
if __name__ == "__main__":
    model = CompactHyperspectralPolarizationNet()
    x = torch.randn(1, 1, 512, 512)
    y = model(x)
    print(f"Output shape: {y.shape}")  # Should be [1, 2004, 128, 128]