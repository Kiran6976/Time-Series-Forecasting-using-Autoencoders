import torch
import torch.nn as nn

class LSTMForecaster(nn.Module):
    """
    Standard LSTM network for time series forecasting.
    Takes sequences of features (or extracted latent features) and predicts 
    the next time step.
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int = 1, dropout: float = 0.2):
        super(LSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_dim)
        )
        
    def forward(self, x: torch.Tensor):
        # x shape: (batch_size, seq_len, input_dim)
        lstm_out, (hn, cn) = self.lstm(x)
        
        # We only care about the prediction after seeing the full sequence
        # Take the output of the last time step
        last_out = lstm_out[:, -1, :] 
        
        out = self.fc(last_out)
        return out


class GRUForecaster(nn.Module):
    """
    GRU network for time series forecasting. Similar to LSTM but with less parameters.
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int = 1, dropout: float = 0.2):
        super(GRUForecaster, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_dim)
        )
        
    def forward(self, x: torch.Tensor):
        # x shape: (batch_size, seq_len, input_dim)
        gru_out, hn = self.gru(x)
        
        last_out = gru_out[:, -1, :]
        out = self.fc(last_out)
        return out
