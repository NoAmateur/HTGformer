"""HTGformer evaluation script."""

import sys
import yaml
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn

from utils.config import validate_config
from data.dataset_loader import load_dataset, get_dataset_config
from data.dummy_dataset import create_dummy_snapshots
from data.type_index import build_type_indices
from data.snapshot import Snapshot
from llm.llm_encoder import get_or_create_type_embeddings
from models.htgformer import HTGformer
from trainer.evaluator import evaluate, print_metrics


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_device(gpu_id: int = 0) -> torch.device:
    """Get device for evaluation."""
    if gpu_id >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        print(f"Using GPU: {torch.cuda.get_device_name(gpu_id)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def snapshots_to_device(snapshots: list, device: torch.device) -> list:
    """Move snapshot data to device."""
    new_snapshots = []
    for s in snapshots:
        node_features = {k: v.to(device) for k, v in s.node_features.items()}
        adjacency = {k: v.to(device) for k, v in s.adjacency.items()}
        new_snapshots.append(Snapshot(
            time_step=s.time_step,
            node_features=node_features,
            adjacency=adjacency,
        ))
    return new_snapshots


def main():
    parser = argparse.ArgumentParser(description="Evaluate HTGformer")
    parser.add_argument("--config", type=str, default="configs/ogbn_mag.yaml",
                        help="Path to config file")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--use_dummy", action="store_true",
                        help="Use dummy data for testing")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device ID (-1 for CPU)")
    args = parser.parse_args()
    
    print("=" * 50)
    print("HTGformer Evaluation")
    print("=" * 50)
    
    # Setup device
    device = get_device(args.gpu)
    
    # Load configuration
    config_path = Path(__file__).parent.parent / args.config
    config = load_config(config_path)
    config = validate_config(config)
    print(f"Dataset: {config['dataset']}")
    print(f"Task: {config['task_type']}")
    
    # Get dataset-specific config
    try:
        dataset_config = get_dataset_config(config['dataset'])
    except ValueError:
        dataset_config = {
            "node_types": ["author", "paper"],
            "relation_to_types": {
                "writes": ("author", "paper"),
                "cites": ("paper", "paper"),
            },
            "feature_dim": 64,
        }
    
    feature_dim = dataset_config.get("feature_dim", 64)
    encoding_dim = config["hidden_dim"]
    num_time_steps = config["time_steps"]
    node_types = dataset_config["node_types"]
    relation_to_types = dataset_config["relation_to_types"]
    
    # Determine output dimension based on task
    if config["task_type"] == "node_classification":
        output_dim = 10
    elif config["task_type"] == "link_prediction":
        output_dim = 1
    else:
        output_dim = 1
    
    # Load data
    print()
    if args.use_dummy:
        print("Using dummy data...")
        snapshots = create_dummy_snapshots(
            num_snapshots=num_time_steps,
            feature_dim=feature_dim,
        )
        metadata = {}
    else:
        print(f"Loading {config['dataset']} dataset...")
        data_path = Path(__file__).parent.parent / "data" / "processed" / config["dataset"]
        try:
            snapshots, _, _, metadata = load_dataset(
                config["dataset"], str(data_path), num_time_steps
            )
            # Update config from metadata
            if metadata:
                node_types = metadata.get("node_types", node_types)
                relation_to_types = metadata.get("relation_to_types", relation_to_types)
                if "num_classes" in metadata:
                    output_dim = metadata["num_classes"]
            first_type = list(snapshots[0].node_features.keys())[0]
            feature_dim = snapshots[0].node_features[first_type].shape[1]
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return
    
    # Move data to device
    snapshots = snapshots_to_device(snapshots, device)
    print(f"Loaded {len(snapshots)} snapshots")
    
    # Load type embeddings (use cached)
    cache_pattern = Path(__file__).parent.parent / "llm" / "cache" / f"{config['dataset']}_*_type_embeddings.pt"
    cache_files = list(cache_pattern.parent.glob(f"{config['dataset']}_*_type_embeddings.pt"))
    
    if not cache_files:
        print("Error: No cached type embeddings found. Run training first.")
        return
    
    cache_path = cache_files[0]
    print(f"Loading type embeddings from {cache_path}")
    type_embeddings = torch.load(cache_path)
    type_embeddings = {k: v.to(device) for k, v in type_embeddings.items()}
    
    # Create model
    model = HTGformer(
        relation_to_types=relation_to_types,
        node_types=node_types,
        type_embeddings=type_embeddings,
        feature_dim=feature_dim,
        encoding_dim=encoding_dim,
        num_time_steps=num_time_steps,
        output_dim=output_dim,
        hidden_dim=config["hidden_dim"],
    ).to(device)
    
    # Load checkpoint
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        checkpoint_path = Path(__file__).parent.parent / "checkpoints" / f"{config['dataset']}_model.pt"
    
    if checkpoint_path.exists():
        print(f"Loading checkpoint from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Using randomly initialized model for evaluation")
    
    model.eval()
    
    # Evaluate
    print()
    print("Evaluating...")
    
    with torch.no_grad():
        # Forward pass
        predictions = model(snapshots)
        
        # Create dummy labels for demonstration
        # TODO: Replace with actual test labels
        if config["task_type"] == "node_classification":
            labels = torch.randint(0, output_dim, (1,)).to(device)
            # Expand predictions if needed
            if predictions.dim() == 1:
                predictions = predictions.unsqueeze(0)
        elif config["task_type"] == "link_prediction":
            labels = torch.randint(0, 2, (1,)).float().to(device)
        else:
            labels = torch.randn(1).to(device)
        
        # Compute metrics
        metrics = evaluate(predictions, labels, config["task_type"])
    
    print()
    print("=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print_metrics(metrics)
    
    print()
    print("Note: Using dummy labels. Replace with actual test data for real evaluation.")


if __name__ == "__main__":
    main()

