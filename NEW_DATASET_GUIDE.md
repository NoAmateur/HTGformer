# 新数据集接入指南

本文档说明如何将新的异质时序图数据集接入 HTGformer 框架。

---

## 快速接入流程

```
1. 准备数据 → 2. 创建配置 → 3. 预处理 → 4. 训练 → 5. 评估
```

---

## 步骤1: 准备数据格式

您的数据需要转换为以下格式:

### 快照格式 (snapshot_{t}.pt)

```python
{
    "node_features": {
        "节点类型1": torch.Tensor,  # shape: (num_nodes, feature_dim)
        "节点类型2": torch.Tensor,
        ...
    },
    "adjacency": {
        "关系类型1": torch.Tensor,  # shape: (2, num_edges), 边索引
        "关系类型2": torch.Tensor,
        ...
    },
    "labels": {
        "目标节点类型": torch.Tensor,  # shape: (num_nodes,), 分类标签
    },
    "metadata": {
        "time_step": t,
        ...
    }
}
```

### 元数据格式 (metadata.pt)

```python
{
    "dataset": "your_dataset_name",
    "node_types": ["type1", "type2", ...],
    "relation_types": ["rel1", "rel2", ...],
    "relation_to_types": {
        "rel1": ("source_type", "target_type"),
        "rel2": ("source_type", "target_type"),
    },
    "num_snapshots": 5,
    "task_type": "node_classification",  # 或 "node_regression"
    "target_node_type": "type1",  # 要预测的节点类型
    "num_classes": 10,  # 分类任务的类别数
    "feature_dim": 128,
}
```

---

## 步骤2: 创建配置文件

在 `configs/` 目录下创建 `your_dataset.yaml`:

```yaml
# configs/your_dataset.yaml
dataset: your_dataset
time_steps: 5
hidden_dim: 128
task_type: node_classification
target_node_type: type1
num_classes: 10

# 模型参数
num_heads: 4
num_layers: 2
dropout: 0.1

# 训练参数
learning_rate: 0.001
epochs: 100
```

---

## 步骤3: 添加预处理函数

在 `scripts/preprocess.py` 中添加:

```python
def preprocess_your_dataset(output_path: str, num_snapshots: int = 5):
    """预处理 your_dataset 数据集."""
    
    # 1. 加载原始数据
    # raw_data = load_your_raw_data()
    
    output_path = Path(output_path)
    snapshot_path = output_path / "snapshots"
    snapshot_path.mkdir(parents=True, exist_ok=True)
    
    # 2. 为每个时间步创建快照
    for t in range(num_snapshots):
        snapshot_data = {
            "node_features": {
                "type1": torch.randn(100, 128),  # 替换为真实数据
                "type2": torch.randn(200, 128),
            },
            "adjacency": {
                "rel1": torch.randint(0, 100, (2, 500)),  # 边索引
            },
            "labels": {
                "type1": torch.randint(0, 10, (100,)),  # 分类标签
            },
        }
        
        torch.save(snapshot_data, snapshot_path / f"snapshot_{t}.pt")
    
    # 3. 保存元数据
    metadata = {
        "dataset": "your_dataset",
        "node_types": ["type1", "type2"],
        "relation_types": ["rel1"],
        "relation_to_types": {
            "rel1": ("type1", "type2"),
        },
        "num_snapshots": num_snapshots,
        "task_type": "node_classification",
        "target_node_type": "type1",
        "num_classes": 10,
        "feature_dim": 128,
    }
    torch.save(metadata, output_path / "metadata.pt")
    
    print("预处理完成!")
```

然后在 `main()` 函数中添加:

```python
elif args.dataset == "your_dataset":
    preprocess_your_dataset(str(dataset_output), args.num_snapshots)
```

---

## 步骤4: 运行预处理

```bash
cd htgformer
python scripts/preprocess.py --dataset your_dataset --num_snapshots 5
```

---

## 步骤5: 训练模型

```bash
# 使用 Mock LLM (测试)
python scripts/experiment.py --dataset your_dataset --epochs 100 --gpu 0 --llm_backend mock

# 使用 OpenAI LLM
python scripts/experiment.py --dataset your_dataset --epochs 100 --gpu 0 \
    --llm_backend openai \
    --openai_api_key "YOUR_KEY" \
    --openai_base_url "YOUR_URL"
```

---

## 步骤6: 评估模型

```bash
python scripts/evaluate.py --config configs/your_dataset.yaml --gpu 0
```

---

## 数据格式要求详解

### 节点特征
- **类型**: `torch.FloatTensor`
- **形状**: `(num_nodes, feature_dim)`
- **说明**: 每个节点的特征向量，feature_dim 需一致

### 边索引 (邻接矩阵)
- **类型**: `torch.LongTensor`
- **形状**: `(2, num_edges)`
- **说明**: 第一行是源节点索引，第二行是目标节点索引

```python
# 示例: 3条边 (0→1, 1→2, 2→0)
edge_index = torch.tensor([
    [0, 1, 2],  # 源节点
    [1, 2, 0],  # 目标节点
])
```

### 标签
- **类型**: `torch.LongTensor` (分类) 或 `torch.FloatTensor` (回归)
- **形状**: `(num_nodes,)`

---

## 常见问题

### Q1: 没有时间信息怎么办?
可以模拟时间演化:
```python
# 方法1: 随机采样节点子集
for t in range(num_snapshots):
    ratio = 0.6 + 0.4 * (t + 1) / num_snapshots
    num_nodes_t = int(total_nodes * ratio)
    # 使用前 num_nodes_t 个节点

# 方法2: 添加噪声模拟变化
for t in range(num_snapshots):
    features_t = features + torch.randn_like(features) * 0.1 * t
```

### Q2: 特征维度不一致怎么办?
统一投影到相同维度:
```python
def project_features(features, target_dim):
    current_dim = features.shape[1]
    if current_dim > target_dim:
        return features[:, :target_dim]  # 截断
    else:
        padding = torch.zeros(features.shape[0], target_dim - current_dim)
        return torch.cat([features, padding], dim=1)  # 填充
```

### Q3: 数据集太大导致 OOM?
在 experiment.py 中会自动采样:
```python
max_nodes = 10000  # 可调整此值
if num_nodes > max_nodes:
    # 自动采样
```

---

## 示例: 完整的预处理函数

```python
def preprocess_my_academic_graph(output_path: str, num_snapshots: int = 5):
    """示例: 预处理学术图数据集."""
    
    import pandas as pd
    
    # 1. 加载原始数据 (假设是CSV格式)
    papers = pd.read_csv('papers.csv')  # columns: id, title, year, features
    authors = pd.read_csv('authors.csv')  # columns: id, name, features
    citations = pd.read_csv('citations.csv')  # columns: src, dst
    writes = pd.read_csv('writes.csv')  # columns: author_id, paper_id
    labels = pd.read_csv('labels.csv')  # columns: paper_id, label
    
    # 2. 转换为张量
    paper_features = torch.tensor(papers['features'].tolist(), dtype=torch.float)
    author_features = torch.tensor(authors['features'].tolist(), dtype=torch.float)
    
    citation_edges = torch.tensor([
        citations['src'].tolist(),
        citations['dst'].tolist()
    ], dtype=torch.long)
    
    write_edges = torch.tensor([
        writes['author_id'].tolist(),
        writes['paper_id'].tolist()
    ], dtype=torch.long)
    
    paper_labels = torch.tensor(labels['label'].tolist(), dtype=torch.long)
    
    # 3. 按年份分割快照
    years = papers['year'].unique()
    years.sort()
    
    output_path = Path(output_path)
    snapshot_path = output_path / "snapshots"
    snapshot_path.mkdir(parents=True, exist_ok=True)
    
    for t, year in enumerate(years[-num_snapshots:]):
        # 筛选该年之前的论文
        mask = papers['year'] <= year
        
        snapshot_data = {
            "node_features": {
                "paper": paper_features[mask],
                "author": author_features,
            },
            "adjacency": {
                "cites": filter_edges(citation_edges, mask),
                "writes": filter_edges_bipartite(write_edges, mask),
            },
            "labels": {
                "paper": paper_labels[mask],
            },
        }
        
        torch.save(snapshot_data, snapshot_path / f"snapshot_{t}.pt")
    
    # 4. 保存元数据
    metadata = {
        "dataset": "my_academic_graph",
        "node_types": ["paper", "author"],
        "relation_types": ["cites", "writes"],
        "relation_to_types": {
            "cites": ("paper", "paper"),
            "writes": ("author", "paper"),
        },
        "num_snapshots": num_snapshots,
        "task_type": "node_classification",
        "target_node_type": "paper",
        "num_classes": len(labels['label'].unique()),
        "feature_dim": paper_features.shape[1],
    }
    torch.save(metadata, output_path / "metadata.pt")
```

---

## 联系支持

如果接入过程中遇到问题，请检查:
1. 数据格式是否正确
2. 特征维度是否一致
3. 边索引是否在有效范围内
4. 标签是否覆盖所有目标节点

*文档版本: 1.0*

