import torch
import torch.nn as nn
from autoencoders.variational_ae import VariationalAutoencoder

class HybridForecastingModel(nn.Module):
    """
    End-to-end Hybrid Architecture.
    
    Data Flow:
    Input Features (Batch, Seq_len, Features)
    -> Flattened -> Autoencoder Encoder
    -> Latent Vectors (Batch, Seq_len, Latent_Dim)
    -> Sequence Forecaster (LSTM / Transformer)
    -> Prediction
    
    This architecture excels for financial data because:
    1. Financial data is noisy and highly correlated (multicollinearity).
    2. Autoencoders effectively distill noise and redundant technical indicators 
       into a dense, non-linear latent vector.
    3. The sequence forecaster (LSTM/Transformer) can then focus purely on the 
       temporal dynamics of these clean, robust latent features without being 
       distracted by raw market noise.
    """
    def __init__(self, autoencoder: nn.Module, forecaster: nn.Module):
        super(HybridForecastingModel, self).__init__()
        self.autoencoder = autoencoder
        self.forecaster = forecaster
        
    def forward(self, x: torch.Tensor):
        # x shape: (batch_size, seq_len, input_dim)
        batch_size, seq_len, input_dim = x.shape
        
        # Flatten time and batch dimensions to pass through spatial Autoencoder
        x_flat = x.view(-1, input_dim)
        
        # Extract latent representations
        if isinstance(self.autoencoder, VariationalAutoencoder):
            # VAE forward returns: decoded, mu, logvar, z
            _, _, _, latent = self.autoencoder(x_flat)
        else:
            # Standard AE returns: decoded, encoded
            _, latent = self.autoencoder(x_flat)
            
        # Reshape back to sequence format
        latent_dim = latent.shape[-1]
        latent_seq = latent.view(batch_size, seq_len, latent_dim)
        
        # Forecast based on the sequence of latent representations
        prediction = self.forecaster(latent_seq)
        return prediction
