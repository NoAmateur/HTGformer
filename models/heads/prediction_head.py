"""Prediction Head for HTGformer."""

import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """Generic MLP head for task-specific predictions.
    
    Maps Transformer output to task-specific output.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        """Initialize prediction head.
        
        Args:
            input_dim: Input feature dimension (flattened Transformer output)
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension (task-specific)
            dropout: Dropout probability
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Transformer output tensor
               Shape: (seq_len, feature_dim) or (batch, seq_len, feature_dim)
               
        Returns:
            Prediction tensor
        """
        # Flatten if needed
        if x.dim() == 2:
            x = x.flatten()
        elif x.dim() == 3:
            x = x.flatten(start_dim=1)
        
        return self.mlp(x)

