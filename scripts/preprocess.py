"""Preprocess raw data into snapshots."""

import argparse
from pathlib import Path
import torch
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dummy_dataset import create_dummy_snapshots


def preprocess_ogbn_mag(output_path: str, num_snapshots: int = 5):
    """Preprocess OGBN-MAG dataset.
    
    OGBN-MAG is a heterogeneous academic graph with:
    - Node types: paper, author, institution, field_of_study
    - Edge types: cites, writes, affiliated_with, has_topic
    - Papers have year information (2010-2019) for temporal splitting
    
    Args:
        output_path: Output directory path
        num_snapshots: Number of time snapshots to create
    """
    try:
        from ogb.nodeproppred import PygNodePropPredDataset
    except ImportError:
        raise ImportError(
            "Please install OGB first: pip install ogb"
        )
    
    print("Loading OGBN-MAG dataset...")
    dataset = PygNodePropPredDataset(name="ogbn-mag", root="data/raw")
    data = dataset[0]
    
    # Get paper years for temporal splitting
    # OGBN-MAG papers span from 2010 to 2019
    paper_years = data.node_year['paper'].squeeze()
    
    # Define year ranges for snapshots
    min_year = 2019 - num_snapshots + 1
    max_year = 2019
    
    output_path = Path(output_path)
    snapshot_path = output_path / "snapshots"
    snapshot_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating {num_snapshots} snapshots (years {min_year}-{max_year})...")
    print(f"Total papers: {data.x_dict['paper'].shape[0]}")
    print(f"Total authors: {data.num_nodes_dict['author']}")
    
    # Get all data (keep global indexing consistent across snapshots)
    paper_features = data.x_dict["paper"].float()
    num_papers = paper_features.size(0)
    num_authors = data.num_nodes_dict["author"]

    # Paper labels and official splits (for node classification experiments)
    paper_labels = None
    if hasattr(data, "y_dict") and "paper" in data.y_dict:
        paper_labels = data.y_dict["paper"]
    elif hasattr(data, "y") and data.y is not None:
        paper_labels = data.y
    if paper_labels is not None and paper_labels.dim() == 2 and paper_labels.size(1) == 1:
        paper_labels = paper_labels.squeeze(1)

    split_idx = None
    try:
        split_idx = dataset.get_idx_split()
    except Exception:
        split_idx = None

    def _get_split(split_name: str):
        if split_idx is None or split_name not in split_idx:
            return None
        split = split_idx[split_name]
        if isinstance(split, dict):
            return split.get("paper")
        return split

    paper_split = {
        "train": _get_split("train"),
        "valid": _get_split("valid"),
        "test": _get_split("test"),
    }

    # Create author features once (MAG doesn't provide author features)
    # Use a fixed random seed for determinism.
    gen = torch.Generator()
    gen.manual_seed(42)
    author_features = torch.randn(num_authors, 128, generator=gen)
    
    # Edge indices from data (keep global indices; filter per snapshot)
    cites_edge = data.edge_index_dict[("paper", "cites", "paper")]
    writes_edge = data.edge_index_dict[("author", "writes", "paper")]
    
    for t, year in enumerate(range(min_year, max_year + 1)):
        print(f"  Processing year {year} (snapshot {t})...")
        
        # Filter papers by year (cumulative: all papers up to this year)
        paper_mask = paper_years <= year
        num_papers_in_snapshot = paper_mask.sum().item()

        # Paper features: keep full matrix; zero out papers not yet appeared
        paper_feat_snapshot = paper_features.clone()
        paper_feat_snapshot[~paper_mask] = 0

        # Filter edges to only include papers available up to this year (global indices)
        src_valid = paper_mask[cites_edge[0]]
        dst_valid = paper_mask[cites_edge[1]]
        cites_mask = src_valid & dst_valid
        cites_filtered = cites_edge[:, cites_mask]

        paper_valid = paper_mask[writes_edge[1]]
        writes_filtered = writes_edge[:, paper_valid]
        
        snapshot_data = {
            "node_features": {
                "paper": paper_feat_snapshot,
                "author": author_features,
            },
            "adjacency": {
                "cites": cites_filtered,
                "writes": writes_filtered,
            },
            "labels": {
                "paper": paper_labels,
            } if paper_labels is not None else {},
            "metadata": {
                "year": year,
                "num_papers": num_papers_in_snapshot,
                "num_authors": num_authors,
                "num_cites_edges": cites_filtered.size(1),
                "num_writes_edges": writes_filtered.size(1),
                "paper_mask_sum": num_papers_in_snapshot,
                "num_papers_total": num_papers,
            }
        }
        
        save_path = snapshot_path / f"snapshot_{t}.pt"
        torch.save(snapshot_data, save_path)
        print(f"    Papers: {num_papers_in_snapshot}, Cites: {cites_filtered.size(1)}, Writes: {writes_filtered.size(1)}")
    
    # Save dataset metadata
    metadata = {
        "dataset": "ogbn-mag",
        "node_types": ["paper", "author"],
        "relation_types": ["cites", "writes"],
        "relation_to_types": {
            "cites": ("paper", "paper"),
            "writes": ("author", "paper"),
        },
        "num_snapshots": num_snapshots,
        "year_range": (min_year, max_year),
        "feature_dim": 128,
        "task_type": "node_classification",
        "target_node_type": "paper",
        "num_classes": 349,
        "split_idx": {"paper": paper_split} if any(v is not None for v in paper_split.values()) else {},
    }
    torch.save(metadata, output_path / "metadata.pt")
    
    print("Preprocessing complete!")


def preprocess_dblp(output_path: str, num_snapshots: int = 5):
    """Preprocess DBLP dataset (替代 AMiner).
    
    DBLP是一个学术异质图:
    - Node types: author, paper, term, conference
    - Edge types: author-paper, paper-term, paper-conference
    - Labels: 作者分类 (4个研究领域)
    
    由于DBLP没有时间信息，我们通过随机采样模拟时间快照。
    
    Args:
        output_path: Output directory path
        num_snapshots: Number of time snapshots to create
    """
    try:
        from torch_geometric.datasets import DBLP
    except ImportError:
        raise ImportError(
            "Please install torch_geometric first: pip install torch-geometric"
        )
    
    print("Loading DBLP dataset...")
    dataset = DBLP(root='data/raw/dblp')
    data = dataset[0]
    
    output_path = Path(output_path)
    snapshot_path = output_path / "snapshots"
    snapshot_path.mkdir(parents=True, exist_ok=True)
    
    print(f"DBLP Dataset Info:")
    print(f"  Node types: {data.node_types}")
    print(f"  Edge types: {data.edge_types}")
    for ntype in data.node_types:
        if hasattr(data[ntype], 'x') and data[ntype].x is not None:
            print(f"  {ntype}: {data[ntype].x.shape[0]} nodes, {data[ntype].x.shape[1]} features")
    
    # 获取节点特征
    author_features = data['author'].x.float()
    paper_features = data['paper'].x.float()
    term_features = data['term'].x.float()
    
    # Conference 没有特征，用随机初始化
    num_conferences = data['conference'].num_nodes
    conf_features = torch.randn(num_conferences, 128)
    
    # 统一特征维度到128
    feature_dim = 128
    author_features = _project_features(author_features, feature_dim)
    paper_features = _project_features(paper_features, feature_dim)
    term_features = _project_features(term_features, feature_dim)
    
    # 获取边
    author_paper_edge = data['author', 'to', 'paper'].edge_index
    paper_term_edge = data['paper', 'to', 'term'].edge_index
    paper_conf_edge = data['paper', 'to', 'conference'].edge_index
    
    # 获取标签
    author_labels = data['author'].y
    
    num_authors = author_features.shape[0]
    num_papers = paper_features.shape[0]
    
    print(f"\nCreating {num_snapshots} temporal snapshots...")
    
    # 模拟时间演化：逐步增加节点和边
    for t in range(num_snapshots):
        # 计算当前快照的节点比例 (从60%到100%)
        ratio = 0.6 + 0.4 * (t + 1) / num_snapshots
        
        # 采样节点
        num_authors_t = int(num_authors * ratio)
        num_papers_t = int(num_papers * ratio)
        
        # 使用确定性采样（基于索引）
        author_mask = torch.arange(num_authors) < num_authors_t
        paper_mask = torch.arange(num_papers) < num_papers_t
        
        # 过滤边
        author_paper_valid = author_mask[author_paper_edge[0]] & paper_mask[author_paper_edge[1]]
        author_paper_t = author_paper_edge[:, author_paper_valid]
        
        paper_term_valid = paper_mask[paper_term_edge[0]]
        paper_term_t = paper_term_edge[:, paper_term_valid]
        
        paper_conf_valid = paper_mask[paper_conf_edge[0]]
        paper_conf_t = paper_conf_edge[:, paper_conf_valid]
        
        snapshot_data = {
            "node_features": {
                "author": author_features[:num_authors_t],
                "paper": paper_features[:num_papers_t],
                "term": term_features,  # 术语保持不变
                "conference": conf_features,  # 会议保持不变
            },
            "adjacency": {
                "author_paper": author_paper_t,
                "paper_term": paper_term_t,
                "paper_conference": paper_conf_t,
            },
            "labels": {
                "author": author_labels[:num_authors_t] if author_labels is not None else None,
            },
            "metadata": {
                "time_step": t,
                "num_authors": num_authors_t,
                "num_papers": num_papers_t,
            }
        }
        
        save_path = snapshot_path / f"snapshot_{t}.pt"
        torch.save(snapshot_data, save_path)
        print(f"  Snapshot {t}: {num_authors_t} authors, {num_papers_t} papers, "
              f"{author_paper_t.size(1)} author-paper edges")
    
    # 保存元数据
    metadata = {
        "dataset": "dblp",
        "node_types": ["author", "paper", "term", "conference"],
        "relation_types": ["author_paper", "paper_term", "paper_conference"],
        "relation_to_types": {
            "author_paper": ("author", "paper"),
            "paper_term": ("paper", "term"),
            "paper_conference": ("paper", "conference"),
        },
        "num_snapshots": num_snapshots,
        "task_type": "node_classification",
        "target_node_type": "author",
        "num_classes": 4,
        "feature_dim": feature_dim,
    }
    torch.save(metadata, output_path / "metadata.pt")
    
    print("DBLP preprocessing complete!")


def preprocess_imdb(output_path: str, num_snapshots: int = 5):
    """Preprocess IMDB dataset (替代 Yelp).
    
    IMDB是一个电影异质图:
    - Node types: movie, director, actor
    - Edge types: movie-director, movie-actor
    - Labels: 电影分类 (3个类型)
    
    由于IMDB没有时间信息，我们通过随机采样模拟时间快照。
    
    Args:
        output_path: Output directory path
        num_snapshots: Number of time snapshots to create
    """
    try:
        from torch_geometric.datasets import IMDB
    except ImportError:
        raise ImportError(
            "Please install torch_geometric first: pip install torch-geometric"
        )
    
    print("Loading IMDB dataset...")
    dataset = IMDB(root='data/raw/imdb')
    data = dataset[0]
    
    output_path = Path(output_path)
    snapshot_path = output_path / "snapshots"
    snapshot_path.mkdir(parents=True, exist_ok=True)
    
    print(f"IMDB Dataset Info:")
    print(f"  Node types: {data.node_types}")
    print(f"  Edge types: {data.edge_types}")
    for ntype in data.node_types:
        if hasattr(data[ntype], 'x') and data[ntype].x is not None:
            print(f"  {ntype}: {data[ntype].x.shape[0]} nodes, {data[ntype].x.shape[1]} features")
    
    # 获取节点特征
    movie_features = data['movie'].x.float()
    director_features = data['director'].x.float()
    actor_features = data['actor'].x.float()
    
    # 统一特征维度到128
    feature_dim = 128
    movie_features = _project_features(movie_features, feature_dim)
    director_features = _project_features(director_features, feature_dim)
    actor_features = _project_features(actor_features, feature_dim)
    
    # 获取边
    movie_director_edge = data['movie', 'to', 'director'].edge_index
    movie_actor_edge = data['movie', 'to', 'actor'].edge_index
    
    # 获取标签
    movie_labels = data['movie'].y
    
    num_movies = movie_features.shape[0]
    num_directors = director_features.shape[0]
    num_actors = actor_features.shape[0]
    
    print(f"\nCreating {num_snapshots} temporal snapshots...")
    
    # 模拟时间演化：逐步增加节点和边
    for t in range(num_snapshots):
        # 计算当前快照的节点比例 (从60%到100%)
        ratio = 0.6 + 0.4 * (t + 1) / num_snapshots
        
        # 采样节点
        num_movies_t = int(num_movies * ratio)
        
        # 使用确定性采样（基于索引）
        movie_mask = torch.arange(num_movies) < num_movies_t
        
        # 过滤边并找出相关的director和actor
        movie_director_valid = movie_mask[movie_director_edge[0]]
        movie_director_t = movie_director_edge[:, movie_director_valid]
        
        movie_actor_valid = movie_mask[movie_actor_edge[0]]
        movie_actor_t = movie_actor_edge[:, movie_actor_valid]
        
        # 获取这个快照中涉及的director和actor
        active_directors = torch.unique(movie_director_t[1])
        active_actors = torch.unique(movie_actor_t[1])
        
        snapshot_data = {
            "node_features": {
                "movie": movie_features[:num_movies_t],
                "director": director_features,  # 保持全部导演
                "actor": actor_features,  # 保持全部演员
            },
            "adjacency": {
                "movie_director": movie_director_t,
                "movie_actor": movie_actor_t,
            },
            "labels": {
                "movie": movie_labels[:num_movies_t] if movie_labels is not None else None,
            },
            "metadata": {
                "time_step": t,
                "num_movies": num_movies_t,
                "num_directors": num_directors,
                "num_actors": num_actors,
                "active_directors": len(active_directors),
                "active_actors": len(active_actors),
            }
        }
        
        save_path = snapshot_path / f"snapshot_{t}.pt"
        torch.save(snapshot_data, save_path)
        print(f"  Snapshot {t}: {num_movies_t} movies, "
              f"{movie_director_t.size(1)} movie-director edges, "
              f"{movie_actor_t.size(1)} movie-actor edges")
    
    # 保存元数据
    metadata = {
        "dataset": "imdb",
        "node_types": ["movie", "director", "actor"],
        "relation_types": ["movie_director", "movie_actor"],
        "relation_to_types": {
            "movie_director": ("movie", "director"),
            "movie_actor": ("movie", "actor"),
        },
        "num_snapshots": num_snapshots,
        "task_type": "node_classification",
        "target_node_type": "movie",
        "num_classes": 3,
        "feature_dim": feature_dim,
    }
    torch.save(metadata, output_path / "metadata.pt")
    
    print("IMDB preprocessing complete!")


def _project_features(features: torch.Tensor, target_dim: int) -> torch.Tensor:
    """将特征投影到目标维度。"""
    current_dim = features.shape[1]
    if current_dim == target_dim:
        return features
    elif current_dim > target_dim:
        # 使用PCA或简单截断
        return features[:, :target_dim]
    else:
        # 用零填充
        padding = torch.zeros(features.shape[0], target_dim - current_dim)
        return torch.cat([features, padding], dim=1)


def preprocess_aminer(raw_path: str, output_path: str, num_snapshots: int = 5):
    """Preprocess Aminer dataset.
    
    注意：AMiner数据集下载困难，建议使用DBLP作为替代。
    """
    print("AMiner dataset download failed. Using DBLP as alternative...")
    print("Run: python preprocess.py --dataset dblp")
    return


def preprocess_yelp(raw_path: str, output_path: str, num_snapshots: int = 5):
    """Preprocess YELP dataset.
    
    注意：YELP数据集加载有问题，建议使用IMDB作为替代。
    """
    print("YELP dataset has loading issues. Using IMDB as alternative...")
    print("Run: python preprocess.py --dataset imdb")
    return


def _create_dummy_snapshots(output_path: str, num_snapshots: int = 5):
    """Create dummy snapshots for testing."""
    output_path = Path(output_path)
    snapshot_path = output_path / "snapshots"
    snapshot_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating {num_snapshots} dummy snapshots...")
    snapshots = create_dummy_snapshots(
        num_snapshots=num_snapshots,
        num_authors=100,
        num_papers=200,
        feature_dim=128,
    )
    
    for snapshot in snapshots:
        data = {
            "node_features": snapshot.node_features,
            "adjacency": snapshot.adjacency,
        }
        save_path = snapshot_path / f"snapshot_{snapshot.time_step}.pt"
        torch.save(data, save_path)
        print(f"  Saved {save_path}")
    
    print("Preprocessing complete.")


def main():
    parser = argparse.ArgumentParser(description="Preprocess datasets for HTGformer")
    parser.add_argument("--dataset", type=str, default="ogbn-mag",
                        choices=["ogbn-mag", "dblp", "imdb", "aminer", "yelp", "dummy"],
                        help="Dataset to preprocess (dblp替代aminer, imdb替代yelp)")
    parser.add_argument("--raw_path", type=str, default="data/raw",
                        help="Path to raw data")
    parser.add_argument("--output_path", type=str, default="data/processed",
                        help="Path to save processed data")
    parser.add_argument("--num_snapshots", type=int, default=5,
                        help="Number of temporal snapshots")
    args = parser.parse_args()
    
    # 根据数据集设置输出路径
    dataset_output = Path(args.output_path) / args.dataset
    
    if args.dataset == "ogbn-mag":
        preprocess_ogbn_mag(str(dataset_output), args.num_snapshots)
    elif args.dataset == "dblp":
        preprocess_dblp(str(dataset_output), args.num_snapshots)
    elif args.dataset == "imdb":
        preprocess_imdb(str(dataset_output), args.num_snapshots)
    elif args.dataset == "aminer":
        preprocess_aminer(args.raw_path, str(dataset_output), args.num_snapshots)
    elif args.dataset == "yelp":
        preprocess_yelp(args.raw_path, str(dataset_output), args.num_snapshots)
    elif args.dataset == "dummy":
        _create_dummy_snapshots(str(dataset_output), args.num_snapshots)
    else:
        print(f"Unknown dataset: {args.dataset}")


if __name__ == "__main__":
    main()
