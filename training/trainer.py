import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import os
from utils.logger import get_logger

logger = get_logger(__name__)

class ModelTrainer:
    """
    Professional training pipeline implementing mini-batch training, Adam optimization,
    learning rate scheduling, early stopping, and gradient clipping for robust
    deep learning over noisy financial data.
    """
    def __init__(self, model: nn.Module, learning_rate: float = 1e-3, patience: int = 15, grad_clip: float = 1.0):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        
        # Loss and Optimizer
        self.criterion = nn.HuberLoss()  # Huber is better for volatile stocks than MSE
        self.optimizer = Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        
        # Reduce LR only after 10 epochs of no improvement; don't go below 1e-6
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
        )
        
        self.patience = patience
        self.grad_clip = grad_clip
        self.min_epochs = 20   # Never stop before this many epochs
        self.min_delta = 1e-5  # Minimum improvement to count as progress
        
    def train(self, train_loader, val_loader, epochs: int = 100, save_path: str = 'best_model.pth'):
        logger.info(f"Starting training on {self.device} for {epochs} epochs...")
        
        best_val_loss = float('inf')
        epochs_no_improve = 0
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            # Training Phase
            self.model.train()
            train_loss_accum = 0.0
            
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward pass
                predictions = self.model(batch_x).squeeze()
                
                # Check for dimensional matching: if prediction is scalar and target is scalar
                if predictions.dim() == 0:
                    predictions = predictions.unsqueeze(0)
                    batch_y = batch_y.unsqueeze(0)
                    
                loss = self.criterion(predictions, batch_y)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping to prevent exploding gradients (common in LSTMs/Transformers)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                self.optimizer.step()
                
                train_loss_accum += loss.item() * batch_x.size(0)
                
            epoch_train_loss = train_loss_accum / len(train_loader.dataset)
            
            # Validation Phase
            self.model.eval()
            val_loss_accum = 0.0
            
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    predictions = self.model(batch_x).squeeze()
                    if predictions.dim() == 0:
                        predictions = predictions.unsqueeze(0)
                        batch_y = batch_y.unsqueeze(0)
                        
                    loss = self.criterion(predictions, batch_y)
                    val_loss_accum += loss.item() * batch_x.size(0)
                    
            epoch_val_loss = val_loss_accum / len(val_loader.dataset)
            
            # Update learning rate schedule
            self.scheduler.step(epoch_val_loss)
            
            history['train_loss'].append(epoch_train_loss)
            history['val_loss'].append(epoch_val_loss)
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} | Train Loss: {epoch_train_loss:.6f} | Val Loss: {epoch_val_loss:.6f}")
                
            # Early stopping check — only after min_epochs warmup
            if epoch_val_loss < best_val_loss - self.min_delta:
                best_val_loss = epoch_val_loss
                epochs_no_improve = 0
                torch.save(self.model.state_dict(), save_path)
            else:
                if epoch >= self.min_epochs:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.patience:
                        logger.info(f"Early stopping triggered after {epoch+1} epochs. Best Val Loss: {best_val_loss:.6f}")
                        break
                else:
                    # Still in warmup — save if best so far but don't count patience
                    if epoch_val_loss < best_val_loss:
                        best_val_loss = epoch_val_loss
                        torch.save(self.model.state_dict(), save_path)
                    
        # Load the best model weights back
        if os.path.exists(save_path):
            try:
                self.model.load_state_dict(torch.load(save_path, weights_only=True))
                logger.info("Restored best model weights.")
            except Exception as e:
                logger.error(f"Failed to load best weights: {e}")
                
        return history
        
    def predict(self, data_loader) -> np.ndarray:
        """
        Runs inference on a set of data.
        """
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for batch_x, _ in data_loader:
                batch_x = batch_x.to(self.device)
                preds = self.model(batch_x).squeeze()
                
                if preds.dim() == 0:
                    preds = preds.unsqueeze(0)
                predictions.extend(preds.cpu().numpy())
                
        return np.array(predictions)
