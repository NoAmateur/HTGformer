"""HTGformer 完整实验脚本 - 节点级预测版本.

遵循论文 HTGformer_reproduction.md Sec 5.1 要求：
- 使用本地 LLM (LLaMA3/Qwen) 提取节点类型语义向量
- 支持 mini-batch 训练处理大规模数据集
- Early stopping (patience=25)
- 多次重复运行 (5 runs), 输出 mean ± std

论文核心架构实现:
- Graph Embedding: 分离的 self token 和 relation-view tokens
- Hetero-Temporal Encoder: 特征与时空编码 CONCAT (非相加)
- Attention: Q=self tokens, K/V=all tokens (Eq.6-7)
"""

import sys
import yaml
import json
import argparse
from pathlib import Path
from datetime import datetime
import time
import copy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from utils.config import validate_config
from data.dataset_loader import load_dataset, get_dataset_config, load_labels
from data.snapshot import Snapshot
from data.edge_sampler import EdgeSampler, prepare_link_prediction_data, prepare_temporal_link_prediction_data
from llm.llm_encoder import get_or_create_type_embeddings, DEFAULT_MODEL_PATH
from models.htgformer import HTGformer
from trainer.loss import get_loss_fn, LinkPredictionLoss, compute_link_scores
from trainer.evaluator import evaluate, print_metrics, compute_auc, compute_ap


def _ensure_checkpoints_dir() -> Path:
    path = Path(__file__).parent.parent / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    task: str,
    dataset: str,
    config: dict,
    model_info: dict,
    type_embeddings: dict,
):
    payload = {
        "task": task,
        "dataset": dataset,
        "config": config,
        "model_info": model_info,
        "type_embeddings": {k: v.detach().cpu() for k, v in (type_embeddings or {}).items()},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, str(path))


def _first_not_none(mapping: dict, keys: list[str]):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _as_index_tensor(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.long()
    return torch.as_tensor(value, dtype=torch.long)


def _resolve_type_embedding_cache_path(dataset: str, hidden_dim: int) -> Path:
    cache_dir = Path(__file__).parent.parent / "llm" / "cache"
    preferred = cache_dir / f"{dataset}_llm_type_embeddings_{hidden_dim}_last.pt"
    if preferred.exists():
        return preferred

    candidates = [
        cache_dir / f"{dataset}_llm_type_embeddings_{hidden_dim}.pt",
        cache_dir / f"{dataset}_llm_type_embeddings.pt",
        cache_dir / f"{dataset}_llm_type_embeddings_last.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return preferred


def _stratified_subsample(indices: torch.Tensor, labels: torch.Tensor, max_count: int, seed: int = 42) -> torch.Tensor:
    """Subsample indices with per-class proportional sampling."""
    if max_count is None or max_count <= 0 or indices.numel() <= max_count:
        return indices

    rng = np.random.RandomState(seed)
    idx_np = indices.detach().cpu().numpy()
    y_np = labels[indices].detach().cpu().numpy()

    unique, counts = np.unique(y_np, return_counts=True)
    proportions = counts / counts.sum()

    sampled = []
    for cls, prop in zip(unique, proportions):
        cls_idx = idx_np[y_np == cls]
        take = max(1, int(round(max_count * prop)))
        take = min(take, len(cls_idx))
        sampled.extend(rng.choice(cls_idx, size=take, replace=False).tolist())

    sampled = np.array(sampled, dtype=np.int64)
    if sampled.size > max_count:
        sampled = rng.choice(sampled, size=max_count, replace=False)

    return torch.tensor(sampled, dtype=torch.long)


def _subgraph_by_target_nodes(
    snapshots: list,
    target_node_type: str,
    relation_to_types: dict,
    keep_nodes: torch.Tensor,
) -> tuple[list, torch.Tensor]:
    """Restrict snapshots to a subset of target node ids and remap edges accordingly.

    Keeps only `target_node_type` nodes listed in keep_nodes (global ids), and remaps them
    to [0, num_kept). Other node types remain unchanged.
    """
    keep_nodes = torch.unique(keep_nodes.detach().cpu()).long()
    keep_nodes_np = keep_nodes.numpy()
    keep_nodes_np.sort()

    max_old = int(keep_nodes_np[-1]) if keep_nodes_np.size > 0 else -1
    old_to_new = np.full((max_old + 1,), -1, dtype=np.int64)
    old_to_new[keep_nodes_np] = np.arange(keep_nodes_np.size, dtype=np.int64)

    def remap_edge_index(edge_index: torch.Tensor, src_is_target: bool, dst_is_target: bool) -> torch.Tensor:
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return torch.zeros((2, 0), dtype=torch.long)

        src = edge_index[0].detach().cpu().numpy()
        dst = edge_index[1].detach().cpu().numpy()

        if src_is_target:
            src_in = src <= max_old
        else:
            src_in = np.ones_like(src, dtype=bool)

        if dst_is_target:
            dst_in = dst <= max_old
        else:
            dst_in = np.ones_like(dst, dtype=bool)

        in_range = src_in & dst_in
        if in_range.sum() == 0:
            return torch.zeros((2, 0), dtype=torch.long)

        src = src[in_range]
        dst = dst[in_range]

        if src_is_target:
            src = old_to_new[src]
        if dst_is_target:
            dst = old_to_new[dst]

        if src_is_target:
            src_ok = src >= 0
        else:
            src_ok = np.ones_like(src, dtype=bool)
        if dst_is_target:
            dst_ok = dst >= 0
        else:
            dst_ok = np.ones_like(dst, dtype=bool)

        ok = src_ok & dst_ok
        if ok.sum() == 0:
            return torch.zeros((2, 0), dtype=torch.long)

        remapped = np.stack([src[ok], dst[ok]], axis=0)
        return torch.tensor(remapped, dtype=torch.long)

    new_snapshots = []
    for snapshot in snapshots:
        node_features = dict(snapshot.node_features)
        if target_node_type in node_features:
            feat = node_features[target_node_type]
            valid = keep_nodes_np[keep_nodes_np < feat.size(0)]
            if valid.size == 0:
                raise ValueError(f"No keep_nodes exist in snapshot for type={target_node_type}")
            node_features[target_node_type] = feat[torch.tensor(valid, dtype=torch.long)]

        new_adj = {}
        for rel, edge_index in snapshot.adjacency.items():
            src_type, dst_type = relation_to_types.get(rel, (None, None))
            src_is_target = src_type == target_node_type
            dst_is_target = dst_type == target_node_type
            if src_is_target or dst_is_target:
                new_adj[rel] = remap_edge_index(edge_index, src_is_target, dst_is_target)
            else:
                new_adj[rel] = edge_index

        new_snapshots.append(Snapshot(time_step=snapshot.time_step, node_features=node_features, adjacency=new_adj))

    return new_snapshots, torch.tensor(old_to_new, dtype=torch.long)


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """设置随机种子以确保可复现性."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def snapshots_to_device(snapshots: list, device: torch.device) -> list:
    """将快照数据移动到指定设备."""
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


def run_single_experiment(
    snapshots: list,
    labels: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    test_idx: torch.Tensor,
    config: dict,
    node_types: list,
    relation_to_types: dict,
    target_node_type: str,
    type_embeddings: dict,
    feature_dim: int,
    num_classes: int,
    device: torch.device,
    trainable_node_features=None,
    node_counts=None,
    initial_node_features=None,
    run_id: int = 0,
    seed: int = 42,
    lr: float = 0.005,
    weight_decay: float = 5e-4,
    epochs: int = 500,
    patience: int = 25,
    verbose: bool = True,
    save_checkpoint_path: str = None,
) -> dict:
    """运行单次实验.
    
    Args:
        snapshots: 图快照列表
        labels: 节点标签
        train_idx: 训练集索引
        test_idx: 测试集索引
        config: 配置字典
        node_types: 节点类型列表
        relation_to_types: 关系到类型的映射
        target_node_type: 目标节点类型
        type_embeddings: LLM 类型嵌入
        feature_dim: 特征维度
        num_classes: 类别数
        device: 计算设备
        run_id: 运行编号
        seed: 随机种子
        lr: 学习率
        weight_decay: 权重衰减
        epochs: 最大轮数
        patience: Early stopping patience
        verbose: 是否打印详细信息
        
    Returns:
        包含指标的字典
    """
    set_seed(seed + run_id)
    
    # 创建模型
    encoding_dim = config["hidden_dim"]
    
    model = HTGformer(
        relation_to_types=relation_to_types,
        node_types=node_types,
        type_embeddings=type_embeddings,
        feature_dim=feature_dim,
        encoding_dim=encoding_dim,
        num_time_steps=config["time_steps"],
        output_dim=num_classes,
        node_counts=node_counts,
        trainable_node_features=trainable_node_features,
        initial_node_features=initial_node_features,
        target_node_type=target_node_type,
        num_heads=config.get("num_heads", 4),
        hidden_dim=config["hidden_dim"],
        dropout=config.get("dropout", 0.1),
    ).to(device)

    # 大图默认启用更保守的 chunk + checkpoint，并可选择让快照留在 CPU（按 chunk 拷到 GPU）
    def _as_int(value, default=0):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    max_train_nodes_cfg = _as_int(config.get("max_train_nodes"), 0)
    max_val_nodes_cfg = _as_int(config.get("max_val_nodes"), 0)
    max_test_nodes_cfg = _as_int(config.get("max_test_nodes"), 0)
    full_graph = (max_train_nodes_cfg <= 0 and max_val_nodes_cfg <= 0 and max_test_nodes_cfg <= 0)

    model.node_batch_size = int(config.get("node_batch_size", 1000 if full_graph else 5000))
    model.activation_checkpointing = bool(config.get("activation_checkpointing", full_graph))

    keep_snapshots_on_cpu = bool(config.get("keep_snapshots_on_cpu", full_graph))
    if keep_snapshots_on_cpu and getattr(model, "trainable_node_features", None):
        # GraphEmbedding 在 CPU 上做邻居聚合时需要 features/index 在同一设备，
        # 因此把可训练 embedding 留在 CPU，通过 `.to(cuda)` 的 chunk 拷贝参与后续 GPU 计算。
        for emb in model.trainable_node_features.values():
            emb.to("cpu")
    
    # 训练配置 (论文 Sec 5.1)
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=lr, 
        weight_decay=weight_decay  # 论文要求: 5e-4
    )
    loss_fn = get_loss_fn(config["task_type"])
    
    # Early stopping 变量 (基于验证集)
    best_val_f1 = -1
    best_epoch = 0
    no_improve_count = 0
    best_state = None
    
    # 训练节点采样（可选）：用于在 full split 时控制单次 loss 的规模
    train_node_sample = config.get("train_node_sample_per_epoch")
    train_node_sample = _as_int(train_node_sample, 0)
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # 快照在 CPU 上时，HTGformer 会在 forward 内部按 chunk 拷到 GPU 计算
        predictions = model(snapshots) if not keep_snapshots_on_cpu else model(snapshots)

        if train_node_sample and train_node_sample < len(train_idx):
            perm = torch.randperm(len(train_idx), device=train_idx.device)[:train_node_sample]
            effective_train_idx = train_idx[perm]
        else:
            effective_train_idx = train_idx

        train_preds = predictions[effective_train_idx]
        train_labels = labels[effective_train_idx]

        loss = loss_fn(train_preds, train_labels)
        loss.backward()
        optimizer.step()
        epoch_loss = loss.item()
        
        # 每 10 epoch 评估一次 (验证集)
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                predictions = model(snapshots) if not keep_snapshots_on_cpu else model(snapshots)
                val_preds = predictions[val_idx]
                val_labels = labels[val_idx]
                
                metrics = evaluate(val_preds, val_labels, config["task_type"])
                current_f1 = metrics.get("macro_f1", 0)
                
                if current_f1 > best_val_f1:
                    best_val_f1 = current_f1
                    best_epoch = epoch
                    no_improve_count = 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    no_improve_count += 10
                
                if verbose:
                    print(f"  [Run {run_id+1}] Epoch {epoch:3d}: loss={epoch_loss:.4f}, "
                          f"ValF1={metrics['macro_f1']:.4f}, ValAcc={metrics['accuracy']:.4f}")
        
        # Early stopping 检查
        if no_improve_count >= patience:
            if verbose:
                print(f"  [Run {run_id+1}] Early stopping at epoch {epoch} (patience={patience})")
            break
    
    train_time = time.time() - start_time
    
    # 最终评估 (使用最佳验证集模型，在测试集上报告)
    if best_state is not None:
        model.load_state_dict(best_state)

    if save_checkpoint_path:
        save_checkpoint(
            path=Path(save_checkpoint_path),
            model=model,
            task="node_classification",
            dataset=config["dataset"],
            config=config,
            model_info={
                "node_types": node_types,
                "relation_to_types": relation_to_types,
                "target_node_type": target_node_type,
                "feature_dim": int(feature_dim),
                "encoding_dim": int(config["hidden_dim"]),
                "num_time_steps": int(config["time_steps"]),
                "output_dim": int(num_classes),
                "trainable_node_features": trainable_node_features or [],
                "node_counts": node_counts or {},
            },
            type_embeddings=type_embeddings,
        )
    model.eval()
    with torch.no_grad():
        predictions = model(snapshots)
        test_preds = predictions[test_idx]
        test_labels = labels[test_idx]
        final_metrics = evaluate(test_preds, test_labels, config["task_type"])
    
    return {
        "macro_f1": final_metrics["macro_f1"],
        "recall": final_metrics["recall"],
        "accuracy": final_metrics["accuracy"],
        "best_epoch": best_epoch,
        "train_time": train_time,
        "best_val_f1": best_val_f1,
    }


def run_single_link_prediction_experiment(
    train_snapshots: list,
    test_snapshots: list,
    train_pos_edges: torch.Tensor,
    train_neg_edges: torch.Tensor,
    val_pos_edges: torch.Tensor,
    val_neg_edges: torch.Tensor,
    test_pos_edges: torch.Tensor,
    test_neg_edges: torch.Tensor,
    config: dict,
    node_types: list,
    relation_to_types: dict,
    target_node_type: str,
    type_embeddings: dict,
    feature_dim: int,
    device: torch.device,
    trainable_node_features=None,
    node_counts=None,
    initial_node_features=None,
    run_id: int = 0,
    seed: int = 42,
    lr: float = 0.005,
    weight_decay: float = 5e-4,
    epochs: int = 500,
    patience: int = 25,
    verbose: bool = True,
    save_checkpoint_path: str = None,
) -> dict:
    """运行单次 Link Prediction 实验 (论文 Sec 5.2: 时间感知).
    
    Args:
        train_snapshots: 训练时使用的历史快照
        test_snapshots: 测试时使用的历史快照
        train_pos_edges: 训练正样本边 [2, num_edges]
        train_neg_edges: 训练负样本边 [2, num_edges]
        test_pos_edges: 测试正样本边 [2, num_edges]
        test_neg_edges: 测试负样本边 [2, num_edges]
        config: 配置字典
        node_types: 节点类型列表
        relation_to_types: 关系到类型的映射
        target_node_type: 目标节点类型
        type_embeddings: LLM 类型嵌入
        feature_dim: 特征维度
        device: 计算设备
        run_id: 运行编号
        seed: 随机种子
        lr: 学习率
        weight_decay: 权重衰减
        epochs: 最大轮数
        patience: Early stopping patience
        verbose: 是否打印详细信息
        
    Returns:
        包含指标的字典
    """
    set_seed(seed + run_id)
    
    # 清理显存缓存
    torch.cuda.empty_cache()
    
    # 创建模型 - 使用历史快照数作为时间步数
    encoding_dim = config["hidden_dim"]
    num_time_steps = len(train_snapshots)  # 使用训练历史的长度
    
    model = HTGformer(
        relation_to_types=relation_to_types,
        node_types=node_types,
        type_embeddings=type_embeddings,
        feature_dim=feature_dim,
        encoding_dim=encoding_dim,
        num_time_steps=num_time_steps,
        output_dim=1,  # Placeholder, not used for link prediction
        node_counts=node_counts,
        trainable_node_features=trainable_node_features,
        initial_node_features=initial_node_features,
        target_node_type=target_node_type,
        num_heads=config.get("num_heads", 4),
        hidden_dim=config["hidden_dim"],
        dropout=config.get("dropout", 0.1),
    ).to(device)

    # 全量节点训练时，默认启用更保守的 chunk + 激活重计算，避免 OOM
    max_nodes_cfg = config.get("max_nodes", 0)
    try:
        full_graph = int(max_nodes_cfg or 0) <= 0
    except (TypeError, ValueError):
        full_graph = False

    model.node_batch_size = int(config.get("node_batch_size", 1000 if full_graph else 5000))
    model.activation_checkpointing = bool(config.get("activation_checkpointing", full_graph))
    
    # 训练配置
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=lr, 
        weight_decay=weight_decay
    )
    loss_fn = LinkPredictionLoss()
    
    # Early stopping 变量 (基于验证集)
    best_val_auc = -1
    best_epoch = 0
    no_improve_count = 0
    best_state = None
    
    # 移动边到设备
    max_nodes = int(train_snapshots[0].node_features[target_node_type].size(0))
    for name, edges in [
        ("train_pos_edges", train_pos_edges),
        ("train_neg_edges", train_neg_edges),
        ("val_pos_edges", val_pos_edges),
        ("val_neg_edges", val_neg_edges),
        ("test_pos_edges", test_pos_edges),
        ("test_neg_edges", test_neg_edges),
    ]:
        if edges.numel() == 0:
            continue
        min_idx = int(edges.min())
        max_idx = int(edges.max())
        if min_idx < 0 or max_idx >= max_nodes:
            raise ValueError(
                f"{name} has out-of-range indices [{min_idx}, {max_idx}] for "
                f"{target_node_type} nodes (num_nodes={max_nodes})."
            )

    train_pos = train_pos_edges.to(device)
    train_neg = train_neg_edges.to(device)
    val_pos = val_pos_edges.to(device)
    val_neg = val_neg_edges.to(device)
    test_pos = test_pos_edges.to(device)
    test_neg = test_neg_edges.to(device)
    
    # 移动快照到设备
    keep_snapshots_on_cpu = bool(config.get("keep_snapshots_on_cpu", full_graph))
    if keep_snapshots_on_cpu:
        train_snapshots_device = train_snapshots
        test_snapshots_device = test_snapshots
    else:
        train_snapshots_device = snapshots_to_device(train_snapshots, device)
        test_snapshots_device = snapshots_to_device(test_snapshots, device)
    
    # 混合精度训练 (减少约50%显存)
    scaler = torch.cuda.amp.GradScaler()
    use_amp = True
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        
        optimizer.zero_grad()
        
        # 使用混合精度
        with torch.cuda.amp.autocast(enabled=use_amp):
            # 获取节点嵌入 (使用训练历史快照)
            node_embeddings = model.forward_link_prediction(train_snapshots_device)
            
            # 计算损失
            loss = loss_fn(node_embeddings, train_pos, train_neg)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # 每 10 epoch 评估一次 (验证集)
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
                if len(test_snapshots_device) != len(train_snapshots_device):
                    raise ValueError(
                        f"Train/test history length mismatch: "
                        f"{len(train_snapshots_device)} vs {len(test_snapshots_device)}. "
                        f"Set a fixed history_len in config to keep them equal."
                    )

                # 验证：使用训练历史快照，评估 val 边
                node_embeddings = model.forward_link_prediction(train_snapshots_device)

                val_pos_scores = compute_link_scores(node_embeddings, val_pos)
                val_neg_scores = compute_link_scores(node_embeddings, val_neg)

                scores = torch.cat([val_pos_scores, val_neg_scores])
                labels = torch.cat([
                    torch.ones(val_pos_scores.size(0), device=device),
                    torch.zeros(val_neg_scores.size(0), device=device),
                ])
                
                auc = compute_auc(scores, labels)
                ap = compute_ap(scores, labels)
                
                if auc > best_val_auc:
                    best_val_auc = auc
                    best_epoch = epoch
                    no_improve_count = 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    no_improve_count += 10
                
                if verbose:
                    print(f"  [Run {run_id+1}] Epoch {epoch:3d}: loss={loss.item():.4f}, "
                          f"ValAUC={auc:.4f}, ValAP={ap:.4f}")
        
        # Early stopping 检查
        if no_improve_count >= patience:
            if verbose:
                print(f"  [Run {run_id+1}] Early stopping at epoch {epoch} (patience={patience})")
            break
    
    train_time = time.time() - start_time

    # 最终评估 (使用最佳验证集模型，在测试集上报告)
    if best_state is not None:
        model.load_state_dict(best_state)

    if save_checkpoint_path:
        save_checkpoint(
            path=Path(save_checkpoint_path),
            model=model,
            task="link_prediction",
            dataset=config["dataset"],
            config=config,
            model_info={
                "node_types": node_types,
                "relation_to_types": relation_to_types,
                "target_node_type": target_node_type,
                "feature_dim": int(feature_dim),
                "encoding_dim": int(config["hidden_dim"]),
                "num_time_steps": int(num_time_steps),
                "output_dim": 1,
                "trainable_node_features": trainable_node_features or [],
                "node_counts": node_counts or {},
            },
            type_embeddings=type_embeddings,
        )

    model.eval()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
        node_embeddings = model.forward_link_prediction(test_snapshots_device)

        test_pos_scores = compute_link_scores(node_embeddings, test_pos)
        test_neg_scores = compute_link_scores(node_embeddings, test_neg)

        scores = torch.cat([test_pos_scores, test_neg_scores])
        labels = torch.cat([
            torch.ones(test_pos_scores.size(0), device=device),
            torch.zeros(test_neg_scores.size(0), device=device),
        ])

        final_auc = compute_auc(scores, labels)
        final_ap = compute_ap(scores, labels)

    return {
        "auc": final_auc,
        "ap": final_ap,
        "best_epoch": best_epoch,
        "train_time": train_time,
        "best_val_auc": best_val_auc,
    }


def run_link_prediction_experiment(
    dataset_name: str,
    config_path: str,
    target_relation: str = "cites",
    epochs: int = None,
    lr: float = None,
    weight_decay: float = None,
    patience: int = None,
    num_runs: int = None,
    gpu_id: int = 0,
    llm_model_path: str = DEFAULT_MODEL_PATH,
    force_regenerate_embeddings: bool = False,
    save_checkpoint: bool = True,
):
    """运行 Link Prediction 实验.
    
    论文 Sec 5.1: 重复 5 次，报告 mean ± std
    
    Args:
        dataset_name: 数据集名称
        config_path: 配置文件路径
        target_relation: 预测的关系类型
        epochs: 最大训练轮数 (None=从配置读取)
        lr: 学习率 (None=从配置读取)
        weight_decay: 权重衰减 (None=从配置读取)
        patience: Early stopping patience (None=从配置读取)
        num_runs: 重复运行次数 (None=从配置读取)
        gpu_id: GPU ID (-1 表示 CPU)
        llm_model_path: 本地 LLM 模型路径
        force_regenerate_embeddings: 是否强制重新生成 LLM 嵌入
    """
    
    print("=" * 60)
    print(f"HTGformer Link Prediction 实验: {dataset_name}")
    print("=" * 60)
    
    # 设备配置
    device = torch.device(f"cuda:{gpu_id}" if gpu_id >= 0 and torch.cuda.is_available() else "cpu")
    print(f"计算设备: {device}")
    print(f"LLM 模型: {llm_model_path}")
    print(f"目标关系: {target_relation}")
    
    # 加载配置
    config = load_config(config_path)
    config = validate_config(config)
    
    # 命令行参数优先，否则使用配置文件的值
    lr = lr if lr is not None else config.get("learning_rate", 0.005)
    weight_decay = weight_decay if weight_decay is not None else config.get("weight_decay", 5e-4)
    epochs = epochs if epochs is not None else config.get("epochs", 500)
    patience = patience if patience is not None else config.get("early_stopping_patience", 25)
    num_runs = num_runs if num_runs is not None else config.get("num_runs", 5)
    
    print(f"\n论文训练设置 (Sec 5.1):")
    print(f"  Learning rate: {lr}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Max epochs: {epochs}")
    print(f"  Early stopping patience: {patience}")
    print(f"  Repeat runs: {num_runs}")
    
    # 数据集路径
    data_path = Path(__file__).parent.parent / "data" / "processed" / config["dataset"]
    
    print(f"\n加载数据集 {config['dataset']}...")
    snapshots, node_type_to_id, relation_type_to_id, metadata = load_dataset(
        config["dataset"], str(data_path), config["time_steps"]
    )
    
    # 从 metadata 更新配置
    node_types = metadata.get("node_types", ["author", "paper"])
    relation_to_types = metadata.get("relation_to_types", {})
    target_node_type = metadata.get("target_node_type", node_types[0])
    
    first_type = list(snapshots[0].node_features.keys())[0]
    feature_dim = snapshots[0].node_features[first_type].shape[1]
    
    print(f"  节点类型: {node_types}")
    print(f"  关系类型: {list(relation_to_types.keys())}")
    print(f"  目标节点: {target_node_type}")
    print(f"  特征维度: {feature_dim}")

    # 可选：将部分节点类型的特征改为“可训练 embedding”
    trainable_node_features = config.get("trainable_node_features") or []
    node_counts = {}
    initial_node_features = {}
    init_trainable_from_data = bool(config.get("init_trainable_node_features_from_data", False))
    if trainable_node_features:
        for ntype in trainable_node_features:
            if ntype not in snapshots[0].node_features:
                raise ValueError(f"trainable_node_features 包含未知/缺失节点类型: {ntype}")
            init_feat = snapshots[0].node_features[ntype]
            node_counts[ntype] = int(init_feat.shape[0])
            if init_trainable_from_data:
                initial_node_features[ntype] = init_feat
            for s in snapshots:
                s.node_features.pop(ntype, None)
    
    # 检查目标关系是否存在
    if target_relation not in relation_to_types:
        available_relations = list(relation_to_types.keys())
        print(f"  警告: 关系 '{target_relation}' 不存在，使用 '{available_relations[0]}'")
        target_relation = available_relations[0]

    # 当前实现的 link prediction 使用 target_node_type 的节点嵌入做 dot-product，
    # 因此仅支持 src/dst 都是 target_node_type 的关系（例如 cites: paper->paper）。
    rel_src, rel_dst = relation_to_types.get(target_relation, (None, None))
    if rel_src != target_node_type or rel_dst != target_node_type:
        raise ValueError(
            f"Link prediction currently supports only {target_node_type}->{target_node_type} relations, "
            f"but got {target_relation}: {rel_src}->{rel_dst}"
        )
    
    # 准备 Link Prediction 数据 (论文 Sec 5.2: 时间感知)
    print(f"\n准备 Link Prediction 数据 (关系: {target_relation})...")
    
    # 使用时间感知的边采样：用历史预测未来
    history_len = config.get("history_len")
    neg_ratio = config.get("neg_ratio", 1.0)
    max_pos_samples = config.get("max_pos_samples", 50000)
    max_nodes = config.get("max_nodes", 0)
    keep_snapshots_on_cpu = bool(config.get("keep_snapshots_on_cpu", int(max_nodes or 0) <= 0))

    # 可选：先对 paper 节点做子图采样，再在子图内采样正负边（避免“先采样边再裁剪节点”导致边数大幅缩水）
    if max_nodes is not None and int(max_nodes) > 0:
        train_target_idx = len(snapshots) - 2
        test_target_idx = len(snapshots) - 1
        train_edges_full = snapshots[train_target_idx].adjacency.get(target_relation)
        test_edges_full = snapshots[test_target_idx].adjacency.get(target_relation)
        if train_edges_full is None or test_edges_full is None:
            raise ValueError(f"Relation '{target_relation}' not found in target snapshots for subgraph sampling")

        involved = torch.unique(torch.cat([train_edges_full.flatten(), test_edges_full.flatten()], dim=0))
        if involved.numel() > int(max_nodes):
            g = torch.Generator()
            g.manual_seed(42)
            perm = torch.randperm(involved.numel(), generator=g)[:int(max_nodes)]
            involved = involved[perm]
        involved = torch.unique(involved)

        snapshots, _ = _subgraph_by_target_nodes(snapshots, target_node_type, relation_to_types, involved)
    
    target_num_nodes = int(snapshots[0].node_features[target_node_type].size(0))
    train_data, test_data, train_history, test_history = prepare_temporal_link_prediction_data(
        snapshots,
        target_relation,
        neg_ratio=neg_ratio,
        max_pos_samples=max_pos_samples,
        history_len=history_len,
        num_nodes=target_num_nodes,
    )
    
    train_pos_edges = train_data["pos_edges"]
    train_neg_edges = train_data["neg_edges"]
    test_pos_edges = test_data["pos_edges"]
    test_neg_edges = test_data["neg_edges"]
    num_nodes = train_data["num_nodes"]

    # 训练集内部划分出验证边（用于 early stopping），避免测试集泄漏
    val_edge_ratio = config.get("val_edge_ratio", 0.1)
    if not (0.0 < val_edge_ratio < 1.0):
        raise ValueError(f"val_edge_ratio must be in (0,1), got {val_edge_ratio}")

    g = torch.Generator()
    g.manual_seed(42)

    num_pos = train_pos_edges.size(1)
    num_val_pos = max(1, int(num_pos * val_edge_ratio))
    perm_pos = torch.randperm(num_pos, generator=g)
    val_pos_edges = train_pos_edges[:, perm_pos[:num_val_pos]]
    train_pos_edges = train_pos_edges[:, perm_pos[num_val_pos:]]

    num_neg = train_neg_edges.size(1)
    num_val_neg = min(max(1, int(num_neg * val_edge_ratio)), num_neg)
    perm_neg = torch.randperm(num_neg, generator=g)
    val_neg_edges = train_neg_edges[:, perm_neg[:num_val_neg]]
    train_neg_edges = train_neg_edges[:, perm_neg[num_val_neg:]]

    print(f"\n最终数据:")
    print(f"  训练历史快照数: {len(train_history)}")
    print(f"  测试历史快照数: {len(test_history)}")
    print(f"  训练边: {train_pos_edges.size(1):,} 正 / {train_neg_edges.size(1):,} 负")
    print(f"  验证边: {val_pos_edges.size(1):,} 正 / {val_neg_edges.size(1):,} 负")
    print(f"  测试边: {test_pos_edges.size(1):,} 正 / {test_neg_edges.size(1):,} 负")
    
    # 移动数据到设备（全量节点默认保留在 CPU，避免把全图快照/边搬到 GPU 导致 OOM）
    if not keep_snapshots_on_cpu:
        snapshots = snapshots_to_device(snapshots, device)
    
    # LLM 节点类型语义编码
    print(f"\n生成 LLM 节点类型嵌入...")
    
    cache_path = _resolve_type_embedding_cache_path(config["dataset"], int(config["hidden_dim"]))
    
    relation_info = {}
    for ntype in node_types:
        relations = []
        for rel, (src, dst) in relation_to_types.items():
            if src == ntype:
                relations.append(f"{rel} to {dst}")
            elif dst == ntype:
                relations.append(f"{rel} from {src}")
        relation_info[ntype] = relations
    
    llm_device = "cuda:1" if torch.cuda.device_count() > 1 else str(device)
    
    type_embeddings = get_or_create_type_embeddings(
        node_types=node_types,
        relation_info=relation_info,
        embedding_dim=config["hidden_dim"],
        cache_path=str(cache_path),
        model_path=llm_model_path,
        force_recreate=force_regenerate_embeddings,
        device=llm_device,
    )
    type_embeddings = {k: v.to(device) for k, v in type_embeddings.items()}
    
    # 模型维度
    encoding_dim = config["hidden_dim"]
    concat_dim = feature_dim + encoding_dim
    
    print(f"\n模型维度:")
    print(f"  原始特征维度: {feature_dim}")
    print(f"  时空编码维度: {encoding_dim}")
    print(f"  Concat 后维度: {concat_dim}")
    
    # ========================================
    # 多次重复运行 (论文 Sec 5.1: 5 runs)
    # ========================================
    print(f"\n开始训练 ({num_runs} runs, max {epochs} epochs each)...")
    print("-" * 60)
    
    all_results = []
    
    for run_id in range(num_runs):
        print(f"\n--- Run {run_id + 1}/{num_runs} (seed={42 + run_id}) ---")

        ckpt_path = None
        if save_checkpoint:
            ckpt_dir = _ensure_checkpoints_dir()
            ckpt_path = str(ckpt_dir / f"{dataset_name}_linkpred_run{run_id + 1}_best.pt")
        
        result = run_single_link_prediction_experiment(
            train_snapshots=train_history,  # 训练时使用的历史快照
            test_snapshots=test_history,    # 测试时使用的历史快照
            train_pos_edges=train_pos_edges,
            train_neg_edges=train_neg_edges,
            val_pos_edges=val_pos_edges,
            val_neg_edges=val_neg_edges,
            test_pos_edges=test_pos_edges,
            test_neg_edges=test_neg_edges,
            config=config,
            node_types=node_types,
            relation_to_types=relation_to_types,
            target_node_type=target_node_type,
            type_embeddings=type_embeddings,
            feature_dim=feature_dim,
            device=device,
            trainable_node_features=trainable_node_features,
            node_counts=node_counts,
            initial_node_features=initial_node_features if init_trainable_from_data else None,
            run_id=run_id,
            seed=42,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
            verbose=True,
            save_checkpoint_path=ckpt_path,
        )
        
        all_results.append(result)
        print(f"  Run {run_id + 1} 结果: AUC={result['auc']:.4f}, "
              f"AP={result['ap']:.4f}, 最佳epoch={result['best_epoch']}")
    
    # 计算统计量
    auc_scores = [r["auc"] for r in all_results]
    ap_scores = [r["ap"] for r in all_results]
    train_times = [r["train_time"] for r in all_results]
    
    print("\n" + "=" * 60)
    print(f"Link Prediction 实验结果 ({dataset_name}, {num_runs} runs):")
    print("=" * 60)
    print(f"  AUC:       {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")
    print(f"  AP:        {np.mean(ap_scores):.4f} ± {np.std(ap_scores):.4f}")
    print(f"  训练时间:  {np.mean(train_times):.1f}s ± {np.std(train_times):.1f}s")
    
    result = {
        "dataset": dataset_name,
        "task": "link_prediction",
        "target_relation": target_relation,
        "auc_mean": np.mean(auc_scores),
        "auc_std": np.std(auc_scores),
        "ap_mean": np.mean(ap_scores),
        "ap_std": np.std(ap_scores),
        "train_time_mean": np.mean(train_times),
        "config": {
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
            "num_runs": num_runs,
            "hidden_dim": config["hidden_dim"],
        },
        "all_results": all_results,
        "timestamp": datetime.now().isoformat(),
    }
    
    return result


def save_results(results: list, output_dir: str, task: str):
    """保存实验结果到文件.
    
    Args:
        results: 实验结果列表
        output_dir: 输出目录
        task: 任务类型
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存 JSON 格式
    json_file = output_path / f"results_{task}_{timestamp}.json"
    
    # 转换 numpy 类型为 Python 原生类型
    def convert_to_serializable(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(i) for i in obj]
        return obj
    
    serializable_results = convert_to_serializable(results)
    
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {json_file}")
    
    # 保存可读的文本格式
    txt_file = output_path / f"results_{task}_{timestamp}.txt"
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write(f"HTGformer 实验结果 - {task}\n")
        f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")
        
        for r in results:
            f.write(f"数据集: {r['dataset']}\n")
            if task == "link_prediction":
                f.write(f"目标关系: {r.get('target_relation', 'N/A')}\n")
                f.write(f"AUC: {r['auc_mean']:.4f} ± {r['auc_std']:.4f}\n")
                f.write(f"AP:  {r['ap_mean']:.4f} ± {r['ap_std']:.4f}\n")
            else:
                f.write(f"Macro-F1: {r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}\n")
                f.write(f"Recall:   {r['recall_mean']:.4f} ± {r['recall_std']:.4f}\n")
                f.write(f"Accuracy: {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}\n")
            
            f.write(f"训练时间: {r['train_time_mean']:.1f}s\n")
            
            if 'config' in r:
                f.write(f"\n配置:\n")
                for k, v in r['config'].items():
                    f.write(f"  {k}: {v}\n")
            f.write("\n" + "-" * 50 + "\n\n")
    
    print(f"结果已保存到: {txt_file}")
    
    return json_file, txt_file


def run_experiment(
    dataset_name: str,
    config_path: str,
    epochs: int = None,
    lr: float = None,
    weight_decay: float = None,
    patience: int = None,
    num_runs: int = None,
    gpu_id: int = 0,
    llm_model_path: str = DEFAULT_MODEL_PATH,
    force_regenerate_embeddings: bool = False,
    save_checkpoint: bool = True,
):
    """运行完整实验 (多次重复).
    
    论文 Sec 5.1: 重复 5 次，报告 mean ± std
    
    Args:
        dataset_name: 数据集名称
        config_path: 配置文件路径
        epochs: 最大训练轮数 (None=从配置读取)
        lr: 学习率 (None=从配置读取)
        weight_decay: 权重衰减 (None=从配置读取)
        patience: Early stopping patience (None=从配置读取)
        num_runs: 重复运行次数 (None=从配置读取)
        gpu_id: GPU ID (-1 表示 CPU)
        llm_model_path: 本地 LLM 模型路径
        force_regenerate_embeddings: 是否强制重新生成 LLM 嵌入
    """
    
    print("=" * 60)
    print(f"HTGformer 实验: {dataset_name}")
    print("=" * 60)
    
    # 设备配置
    device = torch.device(f"cuda:{gpu_id}" if gpu_id >= 0 and torch.cuda.is_available() else "cpu")
    print(f"计算设备: {device}")
    print(f"LLM 模型: {llm_model_path}")
    
    # 加载配置
    config = load_config(config_path)
    config = validate_config(config)
    
    # 命令行参数优先，否则使用配置文件的值
    lr = lr if lr is not None else config.get("learning_rate", 0.005)
    weight_decay = weight_decay if weight_decay is not None else config.get("weight_decay", 5e-4)
    epochs = epochs if epochs is not None else config.get("epochs", 500)
    patience = patience if patience is not None else config.get("early_stopping_patience", 25)
    num_runs = num_runs if num_runs is not None else config.get("num_runs", 5)
    
    print(f"\n论文训练设置 (Sec 5.1):")
    print(f"  Learning rate: {lr}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Max epochs: {epochs}")
    print(f"  Early stopping patience: {patience}")
    print(f"  Repeat runs: {num_runs}")
    
    # 数据集路径
    data_path = Path(__file__).parent.parent / "data" / "processed" / config["dataset"]
    
    print(f"\n加载数据集 {config['dataset']}...")
    snapshots, node_type_to_id, relation_type_to_id, metadata = load_dataset(
        config["dataset"], str(data_path), config["time_steps"]
    )
    
    # 从 metadata 更新配置
    node_types = metadata.get("node_types", ["author", "paper"])
    relation_to_types = metadata.get("relation_to_types", {})
    target_node_type = metadata.get("target_node_type", node_types[0])
    num_classes = metadata.get("num_classes", 4)
    
    first_type = list(snapshots[0].node_features.keys())[0]
    feature_dim = snapshots[0].node_features[first_type].shape[1]
    
    print(f"  节点类型: {node_types}")
    print(f"  关系类型: {list(relation_to_types.keys())}")
    print(f"  目标节点: {target_node_type}")
    print(f"  类别数: {num_classes}")
    print(f"  特征维度: {feature_dim}")
    
    # 加载标签
    labels_dict = load_labels(str(data_path), config["time_steps"])
    labels = labels_dict.get(target_node_type)
    
    if labels is None:
        print("错误: 无法加载标签")
        return None
    
    num_nodes = len(labels)
    print(f"  标签数量: {num_nodes:,}")

    # 可选：将部分节点类型的特征改为“可训练 embedding”
    # OGBN-MAG 常见设定：paper 有特征，其它类型（如 author）无特征，用可学习 embedding 补齐。
    trainable_node_features = config.get("trainable_node_features") or []
    node_counts = {}
    initial_node_features = {}
    init_trainable_from_data = bool(config.get("init_trainable_node_features_from_data", False))
    if trainable_node_features:
        for ntype in trainable_node_features:
            if ntype not in snapshots[0].node_features:
                raise ValueError(f"trainable_node_features 包含未知/缺失节点类型: {ntype}")
            init_feat = snapshots[0].node_features[ntype]
            node_counts[ntype] = int(init_feat.shape[0])
            if init_trainable_from_data:
                initial_node_features[ntype] = init_feat
            # 为避免“双份占用显存/内存”，删除快照中的固定特征，改由模型注入 trainable embedding
            for s in snapshots:
                s.node_features.pop(ntype, None)
    
    # 训练/验证/测试划分：优先使用 OGB 官方 split（如果在 metadata 中）
    split_idx = metadata.get("split_idx", {}) if isinstance(metadata, dict) else {}
    train_idx = val_idx = test_idx = None
    if isinstance(split_idx, dict) and target_node_type in split_idx:
        s = split_idx.get(target_node_type)
        if not isinstance(s, dict):
            s = {}
        train_idx = _as_index_tensor(_first_not_none(s, ["train"]))
        val_idx = _as_index_tensor(_first_not_none(s, ["valid", "val"]))
        test_idx = _as_index_tensor(_first_not_none(s, ["test"]))

    if train_idx is None or val_idx is None or test_idx is None:
        indices = torch.arange(num_nodes)
        train_idx_np, tmp_idx_np = train_test_split(
            indices.numpy(), test_size=0.3, random_state=42, stratify=labels.numpy()
        )
        val_idx_np, test_idx_np = train_test_split(
            tmp_idx_np, test_size=2/3, random_state=42, stratify=labels.numpy()[tmp_idx_np]
        )
        train_idx = torch.tensor(train_idx_np)
        val_idx = torch.tensor(val_idx_np)
        test_idx = torch.tensor(test_idx_np)

    # 可选：按 split 进行分层采样（仅用于单卡跑通，不改论文超参）
    max_train_nodes = config.get("max_train_nodes")
    max_val_nodes = config.get("max_val_nodes")
    max_test_nodes = config.get("max_test_nodes")
    train_idx = _stratified_subsample(train_idx, labels, int(max_train_nodes) if max_train_nodes is not None else None, seed=42)
    val_idx = _stratified_subsample(val_idx, labels, int(max_val_nodes) if max_val_nodes is not None else None, seed=43)
    test_idx = _stratified_subsample(test_idx, labels, int(max_test_nodes) if max_test_nodes is not None else None, seed=44)

    keep_nodes = torch.unique(torch.cat([train_idx, val_idx, test_idx], dim=0))
    if keep_nodes.numel() < num_nodes:
        snapshots, _ = _subgraph_by_target_nodes(snapshots, target_node_type, relation_to_types, keep_nodes)
        labels = labels[keep_nodes]
        # remap split indices to new [0, num_kept)
        # build mapping via numpy for safety
        keep_np = keep_nodes.detach().cpu().numpy()
        keep_np.sort()
        max_old = int(keep_np[-1])
        mapping = np.full((max_old + 1,), -1, dtype=np.int64)
        mapping[keep_np] = np.arange(keep_np.size, dtype=np.int64)
        train_idx = torch.tensor(mapping[train_idx.detach().cpu().numpy()], dtype=torch.long)
        val_idx = torch.tensor(mapping[val_idx.detach().cpu().numpy()], dtype=torch.long)
        test_idx = torch.tensor(mapping[test_idx.detach().cpu().numpy()], dtype=torch.long)

    print(f"  训练集: {len(train_idx):,}, 验证集: {len(val_idx):,}, 测试集: {len(test_idx):,}")
    
    # 移动数据到设备
    # 大图可选：快照留在 CPU（按 chunk 拷到 GPU），避免把全图特征/边一次性搬到显存
    max_train_nodes_cfg = config.get("max_train_nodes")
    max_val_nodes_cfg = config.get("max_val_nodes")
    max_test_nodes_cfg = config.get("max_test_nodes")
    try:
        full_graph = int(max_train_nodes_cfg or 0) <= 0 and int(max_val_nodes_cfg or 0) <= 0 and int(max_test_nodes_cfg or 0) <= 0
    except (TypeError, ValueError):
        full_graph = False

    keep_snapshots_on_cpu = bool(config.get("keep_snapshots_on_cpu", full_graph))
    if not keep_snapshots_on_cpu:
        snapshots = snapshots_to_device(snapshots, device)
    labels = labels.to(device)
    
    # LLM 节点类型语义编码
    print(f"\n生成 LLM 节点类型嵌入...")
    
    cache_path = _resolve_type_embedding_cache_path(config["dataset"], int(config["hidden_dim"]))
    
    relation_info = {}
    for ntype in node_types:
        relations = []
        for rel, (src, dst) in relation_to_types.items():
            if src == ntype:
                relations.append(f"{rel} to {dst}")
            elif dst == ntype:
                relations.append(f"{rel} from {src}")
        relation_info[ntype] = relations
    
    llm_device = "cuda:1" if torch.cuda.device_count() > 1 else str(device)
    
    type_embeddings = get_or_create_type_embeddings(
        node_types=node_types,
        relation_info=relation_info,
        embedding_dim=config["hidden_dim"],
        cache_path=str(cache_path),
        model_path=llm_model_path,
        force_recreate=force_regenerate_embeddings,
        device=llm_device,
    )
    type_embeddings = {k: v.to(device) for k, v in type_embeddings.items()}
    
    # 模型维度
    encoding_dim = config["hidden_dim"]
    concat_dim = feature_dim + encoding_dim
    
    print(f"\n模型维度:")
    print(f"  原始特征维度: {feature_dim}")
    print(f"  时空编码维度: {encoding_dim}")
    print(f"  Concat 后维度: {concat_dim}")
    
    # ========================================
    # 多次重复运行 (论文 Sec 5.1: 5 runs)
    # ========================================
    print(f"\n开始训练 ({num_runs} runs, max {epochs} epochs each)...")
    print("-" * 60)
    
    all_results = []
    
    for run_id in range(num_runs):
        print(f"\n--- Run {run_id + 1}/{num_runs} (seed={42 + run_id}) ---")

        ckpt_path = None
        if save_checkpoint:
            ckpt_dir = _ensure_checkpoints_dir()
            ckpt_path = str(ckpt_dir / f"{dataset_name}_nodecls_run{run_id + 1}_best.pt")
        
        result = run_single_experiment(
            snapshots=snapshots,
            labels=labels,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            config=config,
            node_types=node_types,
            relation_to_types=relation_to_types,
            target_node_type=target_node_type,
            type_embeddings=type_embeddings,
            feature_dim=feature_dim,
            num_classes=num_classes,
            device=device,
            trainable_node_features=trainable_node_features,
            node_counts=node_counts,
            initial_node_features=initial_node_features if init_trainable_from_data else None,
            run_id=run_id,
            seed=42,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
            verbose=True,
            save_checkpoint_path=ckpt_path,
        )
        
        all_results.append(result)
        print(f"  Run {run_id + 1} 结果: F1={result['macro_f1']:.4f}, "
              f"Acc={result['accuracy']:.4f}, 最佳epoch={result['best_epoch']}")
    
    # 计算统计量
    f1_scores = [r["macro_f1"] for r in all_results]
    recall_scores = [r["recall"] for r in all_results]
    acc_scores = [r["accuracy"] for r in all_results]
    train_times = [r["train_time"] for r in all_results]
    
    print("\n" + "=" * 60)
    print(f"实验结果 ({dataset_name}, {num_runs} runs):")
    print("=" * 60)
    print(f"  Macro-F1:  {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"  Recall:    {np.mean(recall_scores):.4f} ± {np.std(recall_scores):.4f}")
    print(f"  Accuracy:  {np.mean(acc_scores):.4f} ± {np.std(acc_scores):.4f}")
    print(f"  训练时间:  {np.mean(train_times):.1f}s ± {np.std(train_times):.1f}s")
    
    result = {
        "dataset": dataset_name,
        "task": "node_classification",
        "macro_f1_mean": np.mean(f1_scores),
        "macro_f1_std": np.std(f1_scores),
        "recall_mean": np.mean(recall_scores),
        "recall_std": np.std(recall_scores),
        "accuracy_mean": np.mean(acc_scores),
        "accuracy_std": np.std(acc_scores),
        "train_time_mean": np.mean(train_times),
        "config": {
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
            "num_runs": num_runs,
            "hidden_dim": config["hidden_dim"],
        },
        "all_results": all_results,
        "timestamp": datetime.now().isoformat(),
    }
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="HTGformer 实验脚本 (节点分类 & 链接预测, 论文设置)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 在 OGBN-MAG 数据集上运行节点分类 (论文默认设置)
  python experiment.py --dataset ogbn-mag --gpu 0
  
  # 运行链接预测任务
  python experiment.py --dataset ogbn-mag --task link_prediction --gpu 0
  
  # 自定义参数
  python experiment.py --dataset ogbn-mag --lr 0.005 --epochs 500 --patience 25 --num_runs 5
  
  # 单次运行 (快速测试)
  python experiment.py --dataset ogbn-mag --task link_prediction --num_runs 1 --epochs 50
  
  # 强制重新生成 LLM 嵌入
  python experiment.py --dataset ogbn-mag --force_regenerate
"""
    )
    
    parser.add_argument("--dataset", type=str, default="ogbn-mag",
                        choices=["dblp", "imdb", "ogbn-mag", "all"],
                        help="要运行的数据集 (默认: ogbn-mag)")
    parser.add_argument("--config", type=str, default=None,
                        help="显式指定配置文件路径（覆盖 configs/<dataset>.yaml 或 *_link.yaml）")
    parser.add_argument("--task", type=str, default="node_classification",
                        choices=["node_classification", "link_prediction"],
                        help="任务类型 (默认: node_classification)")
    parser.add_argument("--target_relation", type=str, default="cites",
                        help="链接预测的目标关系 (默认: cites)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="最大训练轮数 (默认: 从配置文件读取)")
    parser.add_argument("--lr", type=float, default=None,
                        help="学习率 (默认: 从配置文件读取)")
    parser.add_argument("--weight_decay", type=float, default=None,
                        help="权重衰减 (默认: 从配置文件读取)")
    parser.add_argument("--patience", type=int, default=None,
                        help="Early stopping patience (默认: 从配置文件读取)")
    parser.add_argument("--num_runs", type=int, default=None,
                        help="重复运行次数 (默认: 从配置文件读取)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU ID, -1 表示 CPU (默认: 0)")
    parser.add_argument("--llm_model", type=str, default=DEFAULT_MODEL_PATH,
                        help=f"本地 LLM 模型路径 (默认: {DEFAULT_MODEL_PATH})")
    parser.add_argument("--force_regenerate", action="store_true",
                        help="强制重新生成 LLM 类型嵌入")
    parser.add_argument("--no_save_checkpoint", action="store_true",
                        help="不保存每个 run 的最佳 checkpoint 到 checkpoints/")
    
    args = parser.parse_args()
    
    results = []
    
    if args.config and args.dataset == "all":
        raise ValueError("--config 不能与 --dataset all 同时使用")

    datasets = ["dblp", "imdb", "ogbn-mag"] if args.dataset == "all" else [args.dataset]
    
    for ds in datasets:
        config_dir = Path(__file__).parent.parent / "configs"
        if args.config:
            config_path = Path(args.config)
        else:
            config_name = ds.replace("-", "_")
            if args.task == "link_prediction":
                candidate = config_dir / f"{config_name}_link.yaml"
                config_path = candidate if candidate.exists() else (config_dir / f"{config_name}.yaml")
            else:
                config_path = config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            print(f"警告: 配置文件不存在 {config_path}, 跳过 {ds}")
            continue
        
        # 命令行参数优先，否则用配置文件默认值
        kwargs = {
            "dataset_name": ds,
            "config_path": str(config_path),
            "gpu_id": args.gpu,
            "llm_model_path": args.llm_model,
            "force_regenerate_embeddings": args.force_regenerate,
            "save_checkpoint": not args.no_save_checkpoint,
        }
        
        if args.epochs is not None:
            kwargs["epochs"] = args.epochs
        if args.lr is not None:
            kwargs["lr"] = args.lr
        if args.weight_decay is not None:
            kwargs["weight_decay"] = args.weight_decay
        if args.patience is not None:
            kwargs["patience"] = args.patience
        if args.num_runs is not None:
            kwargs["num_runs"] = args.num_runs
        
        # 根据任务类型选择不同的实验函数
        if args.task == "link_prediction":
            kwargs["target_relation"] = args.target_relation
            result = run_link_prediction_experiment(**kwargs)
        else:
            result = run_experiment(**kwargs)
        
        if result:
            results.append(result)
        print()
    
    # 汇总结果
    if len(results) > 0:
        print("=" * 70)
        print("实验结果汇总 (mean ± std)")
        print("=" * 70)
        
        # 根据任务类型显示不同的指标
        if args.task == "link_prediction":
            print(f"{'数据集':<12} {'AUC':<20} {'AP':<20}")
            print("-" * 52)
            for r in results:
                auc_str = f"{r['auc_mean']:.4f} ± {r['auc_std']:.4f}"
                ap_str = f"{r['ap_mean']:.4f} ± {r['ap_std']:.4f}"
                print(f"{r['dataset']:<12} {auc_str:<20} {ap_str:<20}")
        else:
            print(f"{'数据集':<12} {'Macro-F1':<20} {'Recall':<20} {'Accuracy':<20}")
            print("-" * 70)
            for r in results:
                f1_str = f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}"
                recall_str = f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}"
                acc_str = f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}"
                print(f"{r['dataset']:<12} {f1_str:<20} {recall_str:<20} {acc_str:<20}")
        
        # 保存结果
        output_dir = Path(__file__).parent.parent / "results"
        save_results(results, str(output_dir), args.task)


if __name__ == "__main__":
    main()
