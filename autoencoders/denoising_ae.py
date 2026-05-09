import torch
import torch.nn as nn
from .base_ae import BaseAutoencoder

class DenoisingAutoencoder(BaseAutoencoder):
    """
    Denoising Autoencoder (DAE) builds upon the basic AE by adding noise 
    to the input during training. This forces the model to learn to reconstruct 
    the original, uncorrupted input, thereby filtering out market noise.
    """
    def __init__(self, input_dim: int, latent_dim: int, noise_factor: float = 0.1):
        super(DenoisingAutoencoder, self).__init__(input_dim, latent_dim)
        self.noise_factor = noise_factor
        
    def forward(self, x: torch.Tensor):
        if self.training:
            # Add Gaussian noise
            noise = torch.randn_like(x) * self.noise_factor
            noisy_x = x + noise
            # Assuming inputs are scaled using MinMaxScaler between 0 and 1
            # We clip values to maintain valid boundaries, though in standard scaling it might not be strictly bounded.
            # No clipping is generally safer for Standard Scaling.
        else:
            noisy_x = x
            
        return super().forward(noisy_x)
