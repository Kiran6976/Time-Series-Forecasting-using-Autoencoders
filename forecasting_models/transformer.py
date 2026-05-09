import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Injects information about the relative or absolute position of the tokens in the sequence.
    """
    def __init__(self, d_model: int, max_len: int = 500):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0) # shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor):
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x


class TimeSeriesTransformer(nn.Module):
    """
    Transformer-based model for time series forecasting. Employs multi-head self-attention
    to capture long-range dependencies in the sequence data.
    """
    def __init__(self, input_dim: int, d_model: int, nhead: int, num_layers: int, output_dim: int = 1, dropout: float = 0.2):
        super(TimeSeriesTransformer, self).__init__()
        
        self.input_linear = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.decoder = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim)
        )
        
    def forward(self, x: torch.Tensor):
        # x shape: (batch_size, seq_len, input_dim)
        
        # Project input to d_model dimension
        x = self.input_linear(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Pass through Transformer encoder layers
        # For forecasting, standard transformer encoder processes full sequence
        encoded = self.transformer_encoder(x)
        
        # Take the output generated at the last time step
        last_out = encoded[:, -1, :]
        
        predicted = self.decoder(last_out)
        return predicted
