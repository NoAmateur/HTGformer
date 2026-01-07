"""Dataset loader for real datasets."""

from pathlib import Path
from typing import List, Tuple, Dict
import torch

from .snapshot import Snapshot
from .type_index import build_type_indices


def load_processed_dataset(
    data_path: str,
    num_snapshots: int = 5,
) -> Tuple[List[Snapshot], Dict[str, int], Dict[str, int], Dict]:
    """Load preprocessed dataset from disk.
    
    Args:
        data_path: Path to processed data directory
        num_snapshots: Number of time steps to load
        
    Returns:
        Tuple of (snapshots, node_type_to_id, relation_type_to_id, metadata)
    """
    data_path = Path(data_path)
    snapshot_path = data_path / "snapshots"
    
    if not snapshot_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {snapshot_path}. "
            "Please run preprocessing first: python scripts/preprocess.py --dataset <name>"
        )
    
    # Load metadata if exists
    metadata_file = data_path / "metadata.pt"
    if metadata_file.exists():
        metadata = torch.load(metadata_file)
    else:
        metadata = {}
    
    # Load snapshots
    # First, count available snapshot files
    available_files = list(snapshot_path.glob("snapshot_*.pt"))
    num_available = len(available_files)
    
    if num_available == 0:
        raise FileNotFoundError(f"No snapshot files found at {snapshot_path}")
    
    snapshots = []
    for t in range(num_snapshots):
        # If requested more snapshots than available, cycle through existing ones
        actual_t = t % num_available
        snapshot_file = snapshot_path / f"snapshot_{actual_t}.pt"
        
        if not snapshot_file.exists():
            raise FileNotFoundError(f"Snapshot {actual_t} not found at {snapshot_file}")
        
        data = torch.load(snapshot_file)
        snapshot = Snapshot(
            time_step=t,  # Use requested time step, not actual file index
            node_features=data["node_features"],
            adjacency=data["adjacency"],
        )
        snapshots.append(snapshot)
    
    if num_snapshots > num_available:
        print(f"  注意: 只有 {num_available} 个快照文件，通过循环复制扩展到 {num_snapshots} 个")
    
    # Build type indices
    node_type_to_id, relation_type_to_id = build_type_indices(snapshots)
    
    return snapshots, node_type_to_id, relation_type_to_id, metadata


def load_dataset(
    dataset_name: str,
    data_path: str,
    num_snapshots: int = 5,
) -> Tuple[List[Snapshot], Dict[str, int], Dict[str, int], Dict]:
    """Load dataset by name.
    
    Args:
        dataset_name: Name of dataset ('ogbn-mag', 'aminer', 'yelp', etc.)
        data_path: Path to processed data directory
        num_snapshots: Number of time steps
        
    Returns:
        Tuple of (snapshots, node_type_to_id, relation_type_to_id, metadata)
    """
    return load_processed_dataset(data_path, num_snapshots)


def get_dataset_config(dataset_name: str) -> Dict:
    """Get dataset-specific configuration.
    
    Args:
        dataset_name: Name of dataset
        
    Returns:
        Configuration dictionary
    """
    configs = {
        "ogbn-mag": {
            "node_types": ["paper", "author"],
            "relation_types": ["cites", "writes"],
            "relation_to_types": {
                "cites": ("paper", "paper"),
                "writes": ("author", "paper"),
            },
            "feature_dim": 128,
            "task_type": "node_classification",
            "target_node_type": "paper",
            "num_classes": 349,  # MAG paper classes
        },
        "dblp": {
            "node_types": ["author", "paper", "term", "conference"],
            "relation_types": ["author_paper", "paper_term", "paper_conference"],
            "relation_to_types": {
                "author_paper": ("author", "paper"),
                "paper_term": ("paper", "term"),
                "paper_conference": ("paper", "conference"),
            },
            "feature_dim": 128,
            "task_type": "node_classification",
            "target_node_type": "author",
            "num_classes": 4,  # 4 research areas
        },
        "imdb": {
            "node_types": ["movie", "director", "actor"],
            "relation_types": ["movie_director", "movie_actor"],
            "relation_to_types": {
                "movie_director": ("movie", "director"),
                "movie_actor": ("movie", "actor"),
            },
            "feature_dim": 128,
            "task_type": "node_classification",
            "target_node_type": "movie",
            "num_classes": 3,  # 3 movie genres
        },
        # 保留原始配置用于兼容性
        "aminer": {
            "node_types": ["author", "paper"],
            "relation_types": ["writes", "cites"],
            "relation_to_types": {
                "writes": ("author", "paper"),
                "cites": ("paper", "paper"),
            },
            "feature_dim": 64,
            "task_type": "node_classification",
            "note": "Use 'dblp' as alternative",
        },
        "yelp": {
            "node_types": ["user", "business"],
            "relation_types": ["reviews"],
            "relation_to_types": {
                "reviews": ("user", "business"),
            },
            "feature_dim": 64,
            "task_type": "node_classification",
            "note": "Use 'imdb' as alternative",
        },
    }
    
    if dataset_name not in configs:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(configs.keys())}")
    
    return configs[dataset_name]


def snapshots_to_device(snapshots: List[Snapshot], device: str) -> List[Snapshot]:
    """Move all snapshot tensors to the specified device.
    
    Args:
        snapshots: List of Snapshot objects
        device: Target device ('cuda', 'cpu', etc.)
        
    Returns:
        List of Snapshot objects with tensors on the target device
    """
    device_snapshots = []
    for snapshot in snapshots:
        node_features = {
            k: v.to(device) for k, v in snapshot.node_features.items()
        }
        adjacency = {
            k: v.to(device) for k, v in snapshot.adjacency.items()
        }
        device_snapshots.append(Snapshot(
            time_step=snapshot.time_step,
            node_features=node_features,
            adjacency=adjacency,
        ))
    return device_snapshots


def load_labels(data_path: str, num_snapshots: int = 5) -> Dict[str, torch.Tensor]:
    """Load labels from processed dataset.
    
    Args:
        data_path: Path to processed data directory
        num_snapshots: Number of snapshots to load labels from
        
    Returns:
        Dictionary mapping node types to label tensors
    """
    data_path = Path(data_path)
    snapshot_path = data_path / "snapshots"
    
    # Load labels from each snapshot
    all_labels = {}
    for t in range(num_snapshots):
        snapshot_file = snapshot_path / f"snapshot_{t}.pt"
        if snapshot_file.exists():
            data = torch.load(snapshot_file)
            if "labels" in data:
                for node_type, labels in data["labels"].items():
                    if labels is not None:
                        all_labels[node_type] = labels
    
    return all_labels
