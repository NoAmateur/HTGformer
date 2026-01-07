"""Temporal encoding utilities."""

import math
import torch


def get_temporal_encoding(
    time_index: int,
    embedding_dim: int,
    device: torch.device = None,
) -> torch.Tensor:
    """Encode time index into vector using sinusoidal positional encoding.
    
    Args:
        time_index: Time step index (0, 1, 2, ...)
        embedding_dim: Output embedding dimension
        device: Target device (default: CPU)
        
    Returns:
        Time encoding vector of shape (embedding_dim,)
    """
    encoding = torch.zeros(embedding_dim, device=device)
    
    for i in range(0, embedding_dim, 2):
        div_term = math.exp(i * (-math.log(10000.0) / embedding_dim))
        encoding[i] = math.sin(time_index * div_term)
        if i + 1 < embedding_dim:
            encoding[i + 1] = math.cos(time_index * div_term)
    
    return encoding


def get_spatio_temporal_encoding(
    node_type_embedding: torch.Tensor,
    time_index: int,
) -> torch.Tensor:
    """Combine node type embedding with temporal encoding.
    
    Args:
        node_type_embedding: Node type embedding from LLM
        time_index: Time step index
        
    Returns:
        Combined spatio-temporal encoding vector
    """
    embedding_dim = node_type_embedding.shape[0]
    device = node_type_embedding.device
    temporal_encoding = get_temporal_encoding(time_index, embedding_dim, device=device)
    
    # Combine via addition (as per architecture.md)
    return node_type_embedding + temporal_encoding
