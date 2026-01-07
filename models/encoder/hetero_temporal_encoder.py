"""Hetero-Temporal Encoder for HTGformer."""

from typing import Dict, List
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils.time_encoding import get_spatio_temporal_encoding


def build_transformer_token(
    graph_feature: torch.Tensor,
    spatio_temporal_encoding: torch.Tensor,
) -> torch.Tensor:
    """Build final Transformer input token by concatenation.
    
    Args:
        graph_feature: Graph embedding feature (feature_dim,)
        spatio_temporal_encoding: Combined type + temporal encoding (encoding_dim,)
        
    Returns:
        Concatenated feature vector (feature_dim + encoding_dim,)
    """
    return torch.cat([graph_feature, spatio_temporal_encoding], dim=-1)


def build_transformer_input_sequence(
    graph_embeddings: torch.Tensor,
    node_types: List[str],
    type_embeddings: Dict[str, torch.Tensor],
    num_time_steps: int,
) -> torch.Tensor:
    """Assemble all tokens into Transformer input sequence.
    
    Args:
        graph_embeddings: Tensor of shape (seq_len, feature_dim)
                         where seq_len = num_time_steps * num_node_types
        node_types: List of node type names in order
        type_embeddings: Dict of {node_type: embedding}
        num_time_steps: Number of time steps
        
    Returns:
        Tensor of shape (sequence_length, feature_dim + encoding_dim)
    """
    tokens = []
    idx = 0
    
    for t in range(num_time_steps):
        for ntype in node_types:
            # Get graph embedding for this (time, type) pair
            graph_feat = graph_embeddings[idx]
            
            # Get spatio-temporal encoding
            type_emb = type_embeddings[ntype]
            st_encoding = get_spatio_temporal_encoding(type_emb, t)
            
            # Build token
            token = build_transformer_token(graph_feat, st_encoding)
            tokens.append(token)
            idx += 1
    
    return torch.stack(tokens, dim=0)

