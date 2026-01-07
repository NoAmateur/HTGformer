"""Type indexing for heterogeneous graphs."""

from typing import List, Dict, Tuple
from .snapshot import Snapshot


def build_type_indices(
    snapshots: List[Snapshot],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Build consistent type indices from snapshots.
    
    Args:
        snapshots: List of Snapshot objects
        
    Returns:
        Tuple of (node_type_to_id, relation_type_to_id)
    """
    node_types = set()
    relation_types = set()
    
    for snapshot in snapshots:
        node_types.update(snapshot.node_features.keys())
        relation_types.update(snapshot.adjacency.keys())
    
    # Sort for deterministic ordering
    node_type_to_id = {t: i for i, t in enumerate(sorted(node_types))}
    relation_type_to_id = {r: i for i, r in enumerate(sorted(relation_types))}
    
    return node_type_to_id, relation_type_to_id

