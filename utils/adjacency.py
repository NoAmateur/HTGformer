"""Adjacency-based aggregation utilities."""

from typing import Dict
import torch


def aggregate_neighbors(
    adj: torch.Tensor,
    features: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Aggregate neighbor features using adjacency matrix.
    
    Non-parametric mean aggregation over neighbors.
    
    Args:
        adj: Edge index tensor of shape (2, num_edges), 
             where adj[0] is source and adj[1] is target
        features: Node feature tensor of shape (num_source_nodes, feature_dim)
        num_nodes: Number of target nodes
        
    Returns:
        Aggregated features of shape (num_nodes, feature_dim)
    """
    device = features.device
    feature_dim = features.shape[1]
    
    # Initialize output
    output = torch.zeros(num_nodes, feature_dim, device=device)
    
    # Count neighbors for normalization
    degree = torch.zeros(num_nodes, device=device)
    
    src, dst = adj[0], adj[1]
    
    # Aggregate: sum neighbor features
    output.index_add_(0, dst, features[src])
    
    # Count degree
    degree.index_add_(0, dst, torch.ones(src.shape[0], device=device))
    
    # Normalize by degree (avoid division by zero)
    degree = degree.clamp(min=1)
    output = output / degree.unsqueeze(1)
    
    return output


def aggregate_by_relation(
    adjacency: Dict[str, torch.Tensor],
    node_features: Dict[str, torch.Tensor],
    relation_to_types: Dict[str, tuple],
) -> Dict[str, torch.Tensor]:
    """Aggregate neighbors separately per relation.
    
    Args:
        adjacency: Dict of {relation: edge_index}
        node_features: Dict of {node_type: features}
        relation_to_types: Dict of {relation: (src_type, dst_type)}
        
    Returns:
        Dict of {relation: aggregated_features}
    """
    result = {}
    
    for relation, adj in adjacency.items():
        src_type, dst_type = relation_to_types[relation]
        src_features = node_features[src_type]
        num_dst = node_features[dst_type].shape[0]
        
        result[relation] = aggregate_neighbors(adj, src_features, num_dst)
    
    return result

