"""HTGformer 训练脚本.

遵循论文要求：
- 使用本地 LLM (LLaMA3/Qwen) 提取节点类型语义向量
- 支持 GPU 加速训练
"""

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
from llm.llm_encoder import get_or_create_type_embeddings, DEFAULT_MODEL_PATH
from models.htgformer import HTGformer
from trainer.trainer import train


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_device(gpu_id: int = 0) -> torch.device:
    """获取训练设备.
    
    Args:
        gpu_id: GPU 设备 ID (-1 表示 CPU)
        
    Returns:
        torch.device
    """
    if gpu_id >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        print(f"使用 GPU: {torch.cuda.get_device_name(gpu_id)}")
        print(f"GPU 显存: {torch.cuda.get_device_properties(gpu_id).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("使用 CPU")
    return device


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


def main():
    parser = argparse.ArgumentParser(
        description="HTGformer 训练脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本训练
  python train.py --config configs/dblp.yaml --epochs 100 --gpu 0
  
  # 指定 LLM 模型路径
  python train.py --config configs/ogbn_mag.yaml --llm_model /path/to/qwen
  
  # 使用测试数据
  python train.py --config configs/dblp.yaml --use_dummy
"""
    )
    
    parser.add_argument("--config", type=str, default="configs/dblp.yaml",
                        help="配置文件路径")
    parser.add_argument("--use_dummy", action="store_true",
                        help="使用模拟数据进行测试")
    parser.add_argument("--epochs", type=int, default=10,
                        help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="学习率")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU 设备 ID (-1 表示 CPU)")
    parser.add_argument("--llm_model", type=str, default=DEFAULT_MODEL_PATH,
                        help=f"本地 LLM 模型路径 (默认: {DEFAULT_MODEL_PATH})")
    parser.add_argument("--force_regenerate", action="store_true",
                        help="强制重新生成 LLM 类型嵌入")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("HTGformer 训练")
    print("=" * 50)
    
    # 设置设备
    device = get_device(args.gpu)
    
    # 加载配置
    config_path = Path(__file__).parent.parent / args.config
    config = load_config(config_path)
    config = validate_config(config)
    
    print(f"数据集: {config['dataset']}")
    print(f"时间步数: {config['time_steps']}")
    print(f"隐藏维度: {config['hidden_dim']}")
    print(f"任务类型: {config['task_type']}")
    print(f"LLM 模型: {args.llm_model}")
    
    # 获取数据集配置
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
    
    # 确定输出维度
    if config["task_type"] == "node_classification":
        output_dim = dataset_config.get("num_classes", 10)
    elif config["task_type"] == "link_prediction":
        output_dim = 1
    elif config["task_type"] == "node_regression":
        output_dim = 1
    else:
        output_dim = 10
    
    # 加载数据
    print()
    if args.use_dummy:
        print("使用模拟数据...")
        snapshots = create_dummy_snapshots(
            num_snapshots=num_time_steps,
            feature_dim=feature_dim,
        )
        node_type_to_id, relation_type_to_id = build_type_indices(snapshots)
    else:
        print(f"加载 {config['dataset']} 数据集...")
        data_path = Path(__file__).parent.parent / "data" / "processed" / config["dataset"]
        try:
            snapshots, node_type_to_id, relation_type_to_id, metadata = load_dataset(
                config["dataset"], str(data_path), num_time_steps
            )
            if metadata:
                dataset_config = metadata
                node_types = metadata.get("node_types", node_types)
                relation_to_types = metadata.get("relation_to_types", relation_to_types)
                if "num_classes" in metadata:
                    output_dim = metadata["num_classes"]
            first_type = list(snapshots[0].node_features.keys())[0]
            feature_dim = snapshots[0].node_features[first_type].shape[1]
        except FileNotFoundError as e:
            print(f"错误: {e}")
            print("回退到模拟数据...")
            snapshots = create_dummy_snapshots(
                num_snapshots=num_time_steps,
                feature_dim=feature_dim,
            )
            node_type_to_id, relation_type_to_id = build_type_indices(snapshots)
    
    # 可选：将部分节点类型特征改为“可训练 embedding”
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

    # 移动数据到设备
    snapshots = snapshots_to_device(snapshots, device)
    
    print(f"加载 {len(snapshots)} 个快照")
    print(f"节点类型: {list(node_type_to_id.keys())}")
    print(f"关系类型: {list(relation_type_to_id.keys())}")
    print(f"特征维度: {feature_dim}")
    
    # ========================================
    # LLM 节点类型语义编码
    # ========================================
    print()
    print("生成 LLM 节点类型嵌入...")
    
    cache_path = Path(__file__).parent.parent / "llm" / "cache" / f"{config['dataset']}_llm_type_embeddings_last.pt"
    
    # 构建关系描述信息
    relation_info = {}
    for ntype in node_types:
        relations = []
        for rel, (src, dst) in relation_to_types.items():
            if src == ntype:
                relations.append(f"{rel} to {dst}")
            elif dst == ntype:
                relations.append(f"{rel} from {src}")
        relation_info[ntype] = relations
    
    type_embeddings = get_or_create_type_embeddings(
        node_types=node_types,
        relation_info=relation_info,
        embedding_dim=encoding_dim,
        cache_path=str(cache_path),
        model_path=args.llm_model,
        force_recreate=args.force_regenerate,
        device=str(device).split(":")[0],
    )
    
    # 移动类型嵌入到设备
    type_embeddings = {k: v.to(device) for k, v in type_embeddings.items()}
    
    # 创建模型
    print()
    target_node_type = dataset_config.get("target_node_type", node_types[0])
    
    model = HTGformer(
        relation_to_types=relation_to_types,
        node_types=node_types,
        type_embeddings=type_embeddings,
        feature_dim=feature_dim,
        encoding_dim=encoding_dim,
        num_time_steps=num_time_steps,
        output_dim=output_dim,
        node_counts=node_counts,
        trainable_node_features=trainable_node_features,
        initial_node_features=initial_node_features if init_trainable_from_data else None,
        target_node_type=target_node_type,
        hidden_dim=config["hidden_dim"],
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型创建完成: {num_params:,} 参数")
    
    # 训练设置
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    if config["task_type"] == "node_classification":
        loss_fn = nn.CrossEntropyLoss()
    elif config["task_type"] == "link_prediction":
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        loss_fn = nn.L1Loss()
    
    # 创建简单数据加载器
    dataloader = [
        {"input": snapshots, "labels": torch.tensor(i % output_dim).to(device)}
        for i in range(10)
    ]
    
    # 训练
    print()
    print(f"开始训练 ({args.epochs} 轮)...")
    print(f"学习率: {args.lr}")
    print("-" * 50)
    train(model, dataloader, optimizer, loss_fn, num_epochs=args.epochs)
    
    # 保存模型
    save_path = Path(__file__).parent.parent / "checkpoints"
    save_path.mkdir(exist_ok=True)
    model_path = save_path / f"{config['dataset']}_model.pt"
    torch.save(model.cpu().state_dict(), model_path)
    print()
    print(f"模型保存到 {model_path}")
    print("训练完成!")


if __name__ == "__main__":
    main()
