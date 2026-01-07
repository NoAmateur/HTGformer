"""Task-specific loss functions for HTGformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinkPredictionLoss(nn.Module):
    """Link Prediction Loss based on paper Eq.8.
    
    L = -Σ log(σ(H_i^T · H_j)) - Σ log(σ(-H_i'^T · H_j'))
    
    Uses Binary Cross-Entropy with dot product scores.
    """
    
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        pos_edges: torch.Tensor,
        neg_edges: torch.Tensor,
    ) -> torch.Tensor:
        """Compute link prediction loss.
        
        Args:
            node_embeddings: Node representations [num_nodes, embed_dim]
            pos_edges: Positive edge indices [2, num_pos_edges]
            neg_edges: Negative edge indices [2, num_neg_edges]
            
        Returns:
            Scalar loss value
        """
        # Get embeddings for positive edges
        pos_src = node_embeddings[pos_edges[0]]  # [num_pos, dim]
        pos_dst = node_embeddings[pos_edges[1]]  # [num_pos, dim]
        pos_scores = (pos_src * pos_dst).sum(dim=-1)  # [num_pos]
        
        # Get embeddings for negative edges
        neg_src = node_embeddings[neg_edges[0]]  # [num_neg, dim]
        neg_dst = node_embeddings[neg_edges[1]]  # [num_neg, dim]
        neg_scores = (neg_src * neg_dst).sum(dim=-1)  # [num_neg]
        
        # Combine scores and labels
        scores = torch.cat([pos_scores, neg_scores], dim=0)
        labels = torch.cat([
            torch.ones(pos_scores.size(0), device=scores.device),
            torch.zeros(neg_scores.size(0), device=scores.device),
        ])
        
        return self.bce(scores, labels)


def compute_link_scores(
    node_embeddings: torch.Tensor,
    edges: torch.Tensor,
    batch_size: int = 50000,
) -> torch.Tensor:
    """Compute link prediction scores for edges (with mini-batch support).
    
    Args:
        node_embeddings: Node representations [num_nodes, embed_dim]
        edges: Edge indices [2, num_edges]
        batch_size: Batch size for computing scores (避免 OOM)
        
    Returns:
        Edge scores [num_edges]
    """
    num_edges = edges.size(1)
    
    if num_edges <= batch_size:
        # 小规模直接计算
        src = node_embeddings[edges[0]]
        dst = node_embeddings[edges[1]]
        return (src * dst).sum(dim=-1)
    
    # 大规模分批计算
    scores_list = []
    for i in range(0, num_edges, batch_size):
        end_idx = min(i + batch_size, num_edges)
        batch_edges = edges[:, i:end_idx]
        src = node_embeddings[batch_edges[0]]
        dst = node_embeddings[batch_edges[1]]
        batch_scores = (src * dst).sum(dim=-1)
        scores_list.append(batch_scores)
    
    return torch.cat(scores_list, dim=0)


def get_loss_fn(task_type: str) -> nn.Module:
    """Get loss function for specified task type.
    
    Args:
        task_type: One of 'link_prediction', 'node_classification', 'node_regression'
        
    Returns:
        Loss function module
    """
    if task_type == "link_prediction":
        return nn.BCEWithLogitsLoss()
    elif task_type == "node_classification":
        return nn.CrossEntropyLoss()
    elif task_type == "node_regression":
        return nn.L1Loss()  # MAE
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def compute_loss(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    task_type: str,
) -> torch.Tensor:
    """Compute loss for predictions.
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        task_type: Task type string
        
    Returns:
        Scalar loss value
    """
    loss_fn = get_loss_fn(task_type)
    return loss_fn(predictions, labels)

