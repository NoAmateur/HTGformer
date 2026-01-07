"""Edge sampler for Link Prediction task.

Samples positive edges from the graph and generates negative edges
by randomly pairing nodes that are not connected.
"""

from typing import Tuple, Optional, Set
import torch
import random


class EdgeSampler:
    """Sampler for positive and negative edges for link prediction.
    
    For each snapshot, samples edges from the next snapshot as positive edges
    and generates random node pairs as negative edges.
    """
    
    def __init__(
        self,
        neg_ratio: float = 1.0,
        seed: Optional[int] = None,
    ):
        """Initialize edge sampler.
        
        Args:
            neg_ratio: Ratio of negative to positive samples
            seed: Random seed for reproducibility
        """
        self.neg_ratio = neg_ratio
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
    
    def sample_edges(
        self,
        edges: torch.Tensor,
        num_nodes: int,
        num_samples: Optional[int] = None,
        existing_edges: Optional[Set[Tuple[int, int]]] = None,
        max_pos_samples: int = 50000,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample positive and negative edges.
        
        Args:
            edges: Positive edge indices [2, num_edges]
            num_nodes: Total number of nodes in the graph
            num_samples: Number of positive samples (None = use all, capped by max_pos_samples)
            existing_edges: Set of existing edges to exclude from negative sampling
            max_pos_samples: Maximum number of positive samples for large datasets
            
        Returns:
            Tuple of (positive_edges, negative_edges), each [2, num_samples]
        """
        device = edges.device
        num_edges = edges.size(1)
        
        # Cap samples for large datasets
        if num_samples is None:
            num_samples = min(num_edges, max_pos_samples)
        else:
            num_samples = min(num_samples, num_edges, max_pos_samples)
        
        # Sample positive edges
        if num_samples < num_edges:
            perm = torch.randperm(num_edges, device=device)[:num_samples]
            pos_edges = edges[:, perm]
        else:
            pos_edges = edges
            num_samples = num_edges
        
        # Build existing edge set if not provided (vectorized)
        if existing_edges is None:
            existing_edges = set()
            if edges.size(1) > 0:
                edge_np = edges.cpu().numpy()
                existing_edges.update(zip(edge_np[0], edge_np[1]))
        
        # Sample negative edges (batch generation for efficiency)
        num_neg = int(num_samples * self.neg_ratio)
        neg_src = []
        neg_dst = []
        
        # Generate in batches for efficiency
        batch_size = min(num_neg * 3, 100000)
        attempts = 0
        max_attempts = 20  # Maximum number of batch attempts
        
        while len(neg_src) < num_neg and attempts < max_attempts:
            # Batch generate random pairs
            src_batch = torch.randint(0, num_nodes, (batch_size,)).numpy()
            dst_batch = torch.randint(0, num_nodes, (batch_size,)).numpy()
            
            # Filter: not self-loop and not existing
            for s, d in zip(src_batch, dst_batch):
                if s != d and (s, d) not in existing_edges:
                    neg_src.append(s)
                    neg_dst.append(d)
                    existing_edges.add((s, d))
                    if len(neg_src) >= num_neg:
                        break
            
            attempts += 1
        
        # If still not enough, fill with random pairs (allow some collision)
        if len(neg_src) < num_neg:
            remaining = num_neg - len(neg_src)
            src_batch = torch.randint(0, num_nodes, (remaining,)).tolist()
            dst_batch = torch.randint(0, num_nodes, (remaining,)).tolist()
            neg_src.extend(src_batch)
            neg_dst.extend(dst_batch)
        
        neg_edges = torch.tensor([neg_src[:num_neg], neg_dst[:num_neg]], dtype=torch.long, device=device)
        
        return pos_edges, neg_edges
    
    def sample_from_relation(
        self,
        adjacency: dict,
        relation_type: str,
        num_nodes: int,
        num_samples: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample edges from a specific relation type.
        
        Args:
            adjacency: Dictionary mapping relation types to edge indices
            relation_type: Relation type to sample from
            num_nodes: Total number of nodes
            num_samples: Number of samples
            
        Returns:
            Tuple of (positive_edges, negative_edges)
        """
        if relation_type not in adjacency:
            raise ValueError(f"Relation type '{relation_type}' not found in adjacency")
        
        edges = adjacency[relation_type]
        
        # Build existing edge set from all relations
        existing_edges = set()
        for rel, edge_index in adjacency.items():
            for i in range(edge_index.size(1)):
                src, dst = edge_index[0, i].item(), edge_index[1, i].item()
                existing_edges.add((src, dst))
        
        return self.sample_edges(edges, num_nodes, num_samples, existing_edges)


def get_future_edges(
    current_adjacency: dict,
    future_adjacency: dict,
    relation_type: str,
) -> torch.Tensor:
    """Get edges that appear in future but not in current snapshot.
    
    Args:
        current_adjacency: Current snapshot adjacency
        future_adjacency: Future snapshot adjacency
        relation_type: Relation type to compare
        
    Returns:
        New edges in future snapshot [2, num_new_edges]
    """
    if relation_type not in current_adjacency or relation_type not in future_adjacency:
        raise ValueError(f"Relation type '{relation_type}' not found")
    
    current_edges = current_adjacency[relation_type]
    future_edges = future_adjacency[relation_type]
    
    # Build set of current edges
    current_set = set()
    for i in range(current_edges.size(1)):
        src, dst = current_edges[0, i].item(), current_edges[1, i].item()
        current_set.add((src, dst))
    
    # Find new edges in future
    new_src = []
    new_dst = []
    
    for i in range(future_edges.size(1)):
        src, dst = future_edges[0, i].item(), future_edges[1, i].item()
        if (src, dst) not in current_set:
            new_src.append(src)
            new_dst.append(dst)
    
    if len(new_src) == 0:
        # Return empty tensor with correct shape
        return torch.zeros((2, 0), dtype=torch.long, device=future_edges.device)
    
    return torch.tensor([new_src, new_dst], dtype=torch.long, device=future_edges.device)


def prepare_link_prediction_data(
    snapshots: list,
    relation_type: str,
    train_ratio: float = 0.8,
    neg_ratio: float = 1.0,
    max_edges: int = 100000,
) -> Tuple[dict, dict]:
    """Prepare data for link prediction task.
    
    Uses edges in later snapshots as prediction targets.
    
    Args:
        snapshots: List of Snapshot objects
        relation_type: Relation type for link prediction
        train_ratio: Ratio of edges for training vs testing
        neg_ratio: Ratio of negative to positive samples
        max_edges: Maximum number of edges to sample (for large datasets)
        
    Returns:
        Tuple of (train_data, test_data) dictionaries with:
            - pos_edges: Positive edge indices
            - neg_edges: Negative edge indices
            - labels: Binary labels (1 for positive, 0 for negative)
    """
    sampler = EdgeSampler(neg_ratio=neg_ratio)
    
    # Use last snapshot for testing, rest for training
    num_snapshots = len(snapshots)
    
    print("  构建边集合...")
    
    # Collect all edges across snapshots (vectorized for speed)
    all_edge_list = []
    for snapshot in snapshots:
        if relation_type in snapshot.adjacency:
            edges = snapshot.adjacency[relation_type]
            all_edge_list.append(edges)
    
    # Use set of tuples for fast lookup (convert via numpy for speed)
    all_edges = set()
    for edges in all_edge_list:
        if edges.size(1) > 0:
            # Convert to numpy for faster iteration
            edge_np = edges.cpu().numpy()
            # Use zip for faster iteration than index access
            all_edges.update(zip(edge_np[0], edge_np[1]))
    
    # Get total number of nodes
    num_nodes = 0
    for node_type, features in snapshots[0].node_features.items():
        num_nodes = max(num_nodes, features.size(0))
    
    # Prepare training data: use edges from middle snapshots
    train_edges_list = []
    for t in range(1, num_snapshots - 1):
        if relation_type in snapshots[t].adjacency:
            edges = snapshots[t].adjacency[relation_type]
            train_edges_list.append(edges)
    
    if train_edges_list:
        train_edges = torch.cat(train_edges_list, dim=1)
    else:
        # Fall back to first non-empty snapshot
        for snapshot in snapshots:
            if relation_type in snapshot.adjacency:
                train_edges = snapshot.adjacency[relation_type]
                break
    
    # Sample training positive/negative edges
    train_pos, train_neg = sampler.sample_edges(
        train_edges, num_nodes, existing_edges=all_edges
    )
    
    train_data = {
        "pos_edges": train_pos,
        "neg_edges": train_neg,
        "num_nodes": num_nodes,
    }
    
    # Prepare test data: use edges from last snapshot
    if relation_type in snapshots[-1].adjacency:
        test_edges = snapshots[-1].adjacency[relation_type]
    else:
        test_edges = train_edges[:, :train_edges.size(1)//5]  # Use 20% of train as test
    
    test_pos, test_neg = sampler.sample_edges(
        test_edges, num_nodes, existing_edges=all_edges
    )
    
    test_data = {
        "pos_edges": test_pos,
        "neg_edges": test_neg,
        "num_nodes": num_nodes,
    }
    
    return train_data, test_data


def prepare_temporal_link_prediction_data(
    snapshots: list,
    relation_type: str,
    neg_ratio: float = 1.0,
    max_pos_samples: int = 50000,
    history_len: Optional[int] = None,
    num_nodes: Optional[int] = None,
) -> Tuple[dict, dict, list, list]:
    """论文 Sec 5.2 (A) 时间感知的边预测数据准备.
    
    训练: 用 snapshots[0:T-2] 作为历史，预测 snapshots[T-2] 的边
    测试: 用 snapshots[0:T-1] 作为历史，预测 snapshots[T-1] 的边
    
    Args:
        snapshots: List of Snapshot objects (至少需要 3 个)
        relation_type: Relation type for link prediction
        neg_ratio: Ratio of negative to positive samples
        max_pos_samples: Maximum number of positive samples
        
    Returns:
        Tuple of:
            - train_data: {pos_edges, neg_edges, num_nodes}
            - test_data: {pos_edges, neg_edges, num_nodes}
            - train_history_snapshots: 训练时使用的历史快照
            - test_history_snapshots: 测试时使用的历史快照
    """
    num_snapshots = len(snapshots)
    
    if num_snapshots < 3:
        raise ValueError(f"Need at least 3 snapshots, got {num_snapshots}")
    
    print(f"  时间感知 Link Prediction 数据准备...")
    print(f"  总快照数: {num_snapshots}")
    
    # 时间划分: 最后一个快照用于测试，倒数第二个用于验证/训练目标
    # 训练目标: snapshot[T-2] (val)
    # 测试目标: snapshot[T-1] (test)
    
    train_target_idx = num_snapshots - 2  # 倒数第二个快照作为训练目标
    test_target_idx = num_snapshots - 1   # 最后一个快照作为测试目标
    
    if history_len is None:
        train_history_snapshots = snapshots[:train_target_idx]  # [0, ..., T-3]
        test_history_snapshots = snapshots[:test_target_idx]    # [0, ..., T-2]
    else:
        if history_len <= 0:
            raise ValueError(f"history_len must be positive, got {history_len}")
        if train_target_idx - history_len < 0:
            raise ValueError(
                f"Not enough snapshots for history_len={history_len} with train_target_idx={train_target_idx}"
            )
        if test_target_idx - history_len < 0:
            raise ValueError(
                f"Not enough snapshots for history_len={history_len} with test_target_idx={test_target_idx}"
            )
        train_history_snapshots = snapshots[train_target_idx - history_len:train_target_idx]
        test_history_snapshots = snapshots[test_target_idx - history_len:test_target_idx]
    
    if history_len is None:
        print(f"  训练历史: snapshots[0:{train_target_idx}], 预测目标: snapshot[{train_target_idx}]")
        print(f"  测试历史: snapshots[0:{test_target_idx}], 预测目标: snapshot[{test_target_idx}]")
    else:
        print(
            f"  训练历史: snapshots[{train_target_idx - history_len}:{train_target_idx}], "
            f"预测目标: snapshot[{train_target_idx}]"
        )
        print(
            f"  测试历史: snapshots[{test_target_idx - history_len}:{test_target_idx}], "
            f"预测目标: snapshot[{test_target_idx}]"
        )
    
    # 获取节点数：用于负采样的节点 id 空间大小。
    # 注意：异构图里每种节点类型都有自己的 id 空间，不能用所有类型的最大值，
    # 否则会为 paper-paper 关系采到 author 范围的 id，导致索引越界。
    if num_nodes is None:
        num_nodes = 0
        for snapshot in snapshots:
            for _, features in snapshot.node_features.items():
                num_nodes = max(num_nodes, features.size(0))
    
    # 构建历史边集合（用于负采样排除）
    def build_edge_set(snapshot_list, rel_type):
        edge_set = set()
        for snapshot in snapshot_list:
            if rel_type in snapshot.adjacency:
                edges = snapshot.adjacency[rel_type]
                if edges.size(1) > 0:
                    edge_np = edges.cpu().numpy()
                    edge_set.update(zip(edge_np[0], edge_np[1]))
        return edge_set
    
    # 训练数据: 预测 train_target_idx 时刻的边
    train_target_snapshot = snapshots[train_target_idx]
    if relation_type not in train_target_snapshot.adjacency:
        raise ValueError(f"Relation '{relation_type}' not found in snapshot {train_target_idx}")
    
    train_target_edges = train_target_snapshot.adjacency[relation_type]
    train_history_edges = build_edge_set(train_history_snapshots, relation_type)
    
    print(f"  训练目标边数: {train_target_edges.size(1):,}")
    print(f"  训练历史边数: {len(train_history_edges):,}")
    
    # 采样训练正样本（从目标快照的边中采样）
    sampler = EdgeSampler(neg_ratio=neg_ratio)
    
    # 限制正样本数量
    num_train_pos = min(train_target_edges.size(1), max_pos_samples)
    if num_train_pos < train_target_edges.size(1):
        perm = torch.randperm(train_target_edges.size(1))[:num_train_pos]
        train_pos_edges = train_target_edges[:, perm]
    else:
        train_pos_edges = train_target_edges
    
    # 生成训练负样本（不在目标快照和历史中的边）
    all_train_edges = build_edge_set([train_target_snapshot] + train_history_snapshots, relation_type)
    
    num_train_neg = int(train_pos_edges.size(1) * neg_ratio)
    train_neg_src, train_neg_dst = [], []
    
    batch_size = min(num_train_neg * 3, 100000)
    attempts = 0
    
    while len(train_neg_src) < num_train_neg and attempts < 20:
        src_batch = torch.randint(0, num_nodes, (batch_size,)).numpy()
        dst_batch = torch.randint(0, num_nodes, (batch_size,)).numpy()
        
        for s, d in zip(src_batch, dst_batch):
            if s != d and (s, d) not in all_train_edges:
                train_neg_src.append(s)
                train_neg_dst.append(d)
                all_train_edges.add((s, d))
                if len(train_neg_src) >= num_train_neg:
                    break
        attempts += 1
    
    # 补充不足的负样本
    if len(train_neg_src) < num_train_neg:
        remaining = num_train_neg - len(train_neg_src)
        train_neg_src.extend(torch.randint(0, num_nodes, (remaining,)).tolist())
        train_neg_dst.extend(torch.randint(0, num_nodes, (remaining,)).tolist())
    
    train_neg_edges = torch.tensor(
        [train_neg_src[:num_train_neg], train_neg_dst[:num_train_neg]], 
        dtype=torch.long
    )
    
    train_data = {
        "pos_edges": train_pos_edges,
        "neg_edges": train_neg_edges,
        "num_nodes": num_nodes,
        "target_snapshot_idx": train_target_idx,
    }
    
    print(f"  训练正样本: {train_pos_edges.size(1):,}, 负样本: {train_neg_edges.size(1):,}")
    
    # 测试数据: 预测 test_target_idx 时刻的边
    test_target_snapshot = snapshots[test_target_idx]
    if relation_type not in test_target_snapshot.adjacency:
        raise ValueError(f"Relation '{relation_type}' not found in snapshot {test_target_idx}")
    
    test_target_edges = test_target_snapshot.adjacency[relation_type]
    
    print(f"  测试目标边数: {test_target_edges.size(1):,}")
    
    # 限制测试正样本数量
    num_test_pos = min(test_target_edges.size(1), max_pos_samples // 4)  # 测试集用更少样本
    if num_test_pos < test_target_edges.size(1):
        perm = torch.randperm(test_target_edges.size(1))[:num_test_pos]
        test_pos_edges = test_target_edges[:, perm]
    else:
        test_pos_edges = test_target_edges
    
    # 生成测试负样本
    all_test_edges = build_edge_set(snapshots, relation_type)  # 使用所有边
    
    num_test_neg = int(test_pos_edges.size(1) * neg_ratio)
    test_neg_src, test_neg_dst = [], []
    
    attempts = 0
    while len(test_neg_src) < num_test_neg and attempts < 20:
        src_batch = torch.randint(0, num_nodes, (batch_size,)).numpy()
        dst_batch = torch.randint(0, num_nodes, (batch_size,)).numpy()
        
        for s, d in zip(src_batch, dst_batch):
            if s != d and (s, d) not in all_test_edges:
                test_neg_src.append(s)
                test_neg_dst.append(d)
                all_test_edges.add((s, d))
                if len(test_neg_src) >= num_test_neg:
                    break
        attempts += 1
    
    if len(test_neg_src) < num_test_neg:
        remaining = num_test_neg - len(test_neg_src)
        test_neg_src.extend(torch.randint(0, num_nodes, (remaining,)).tolist())
        test_neg_dst.extend(torch.randint(0, num_nodes, (remaining,)).tolist())
    
    test_neg_edges = torch.tensor(
        [test_neg_src[:num_test_neg], test_neg_dst[:num_test_neg]], 
        dtype=torch.long
    )
    
    test_data = {
        "pos_edges": test_pos_edges,
        "neg_edges": test_neg_edges,
        "num_nodes": num_nodes,
        "target_snapshot_idx": test_target_idx,
    }
    
    print(f"  测试正样本: {test_pos_edges.size(1):,}, 负样本: {test_neg_edges.size(1):,}")
    
    return train_data, test_data, train_history_snapshots, test_history_snapshots
