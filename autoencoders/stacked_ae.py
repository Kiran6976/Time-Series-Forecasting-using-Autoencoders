import torch
import torch.nn as nn

class StackedAutoencoder(nn.Module):
    """
    Stacked Autoencoder (SAE) utilizes deeper layers, allowing it to 
    extract more complex and hierarchical features from raw technical indicators.
    """
    def __init__(self, input_dim: int, latent_dim: int):
        super(StackedAutoencoder, self).__init__()
        
        self.encoder1 = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU())
        self.encoder2 = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        self.encoder3 = nn.Sequential(nn.Linear(64, latent_dim), nn.ReLU())
        
        self.decoder1 = nn.Sequential(nn.Linear(latent_dim, 64), nn.ReLU())
        self.decoder2 = nn.Sequential(nn.Linear(64, 128), nn.ReLU())
        self.decoder3 = nn.Linear(128, input_dim)
        
    def forward(self, x: torch.Tensor):
        # Forward pass through encoder hierarchy
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        encoded = self.encoder3(e2)
        
        # Forward pass through decoder hierarchy
        d1 = self.decoder1(encoded)
        d2 = self.decoder2(d1)
        decoded = self.decoder3(d2)
        
        return decoded, encoded
