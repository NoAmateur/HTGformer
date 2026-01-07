"""Dummy dataset generator for testing."""

from typing import List
import torch
from .snapshot import Snapshot


def create_dummy_snapshots(
    num_snapshots: int = 3,
    num_authors: int = 10,
    num_papers: int = 20,
    feature_dim: int = 64,
) -> List[Snapshot]:
    """Create synthetic temporal graph snapshots for testing.
    
    Args:
        num_snapshots: Number of time steps
        num_authors: Number of author nodes
        num_papers: Number of paper nodes
        feature_dim: Feature dimension
        
    Returns:
        List of Snapshot objects ordered by time
    """
    snapshots = []
    
    for t in range(num_snapshots):
        snapshot = Snapshot(
            time_step=t,
            node_features={
                "author": torch.randn(num_authors, feature_dim),
                "paper": torch.randn(num_papers, feature_dim),
            },
            adjacency={
                "writes": torch.randint(0, num_authors, (2, 30)),
                "cites": torch.randint(0, num_papers, (2, 50)),
            },
        )
        snapshots.append(snapshot)
    
    return snapshots

