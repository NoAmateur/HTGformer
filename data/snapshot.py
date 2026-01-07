"""Snapshot data structure for heterogeneous temporal graphs."""

from dataclasses import dataclass, field
from typing import Dict
import torch


@dataclass
class Snapshot:
    """Represents a single graph snapshot at one time step.
    
    Attributes:
        time_step: The time index of this snapshot
        node_features: Node features grouped by node type
                       {node_type: tensor of shape (num_nodes, feature_dim)}
        adjacency: Adjacency matrices grouped by relation type
                   {relation: sparse tensor or edge_index}
    """
    time_step: int
    node_features: Dict[str, torch.Tensor] = field(default_factory=dict)
    adjacency: Dict[str, torch.Tensor] = field(default_factory=dict)
    
    def __repr__(self) -> str:
        node_types = list(self.node_features.keys())
        relations = list(self.adjacency.keys())
        return (
            f"Snapshot(time_step={self.time_step}, "
            f"node_types={node_types}, relations={relations})"
        )

