# HTGformer 数据集

本项目支持多个异质时序图数据集，用于节点分类任务。

## 已集成数据集

### 1. OGBN-MAG (原始论文数据集)
**学术引用网络**

- **节点类型**: paper, author
- **关系类型**: cites (论文引用论文), writes (作者撰写论文)
- **任务**: 节点分类 (论文领域分类)
- **类别数**: 349
- **时间信息**: 论文发表年份 (2010-2019)

```bash
# 预处理
python scripts/preprocess.py --dataset ogbn-mag --num_snapshots 5

# 训练
python scripts/train.py --config configs/ogbn_mag.yaml --epochs 100 --gpu 0 \
    --llm_backend openai --openai_api_key YOUR_KEY --openai_base_url YOUR_URL

# 评估
python scripts/evaluate.py --config configs/ogbn_mag.yaml --gpu 0
```

### 2. DBLP (替代 AMiner)
**学术引用网络**

- **节点类型**: author, paper, term, conference
- **关系类型**: author_paper, paper_term, paper_conference
- **任务**: 节点分类 (作者研究领域分类)
- **类别数**: 4 (数据库、数据挖掘、机器学习、信息检索)
- **规模**: ~4K 作者, ~14K 论文

```bash
# 预处理
python scripts/preprocess.py --dataset dblp --num_snapshots 5

# 训练
python scripts/train.py --config configs/dblp.yaml --epochs 100 --gpu 0 \
    --llm_backend openai --openai_api_key YOUR_KEY --openai_base_url YOUR_URL

# 评估
python scripts/evaluate.py --config configs/dblp.yaml --gpu 0
```

### 3. IMDB (替代 Yelp)
**电影评论网络**

- **节点类型**: movie, director, actor
- **关系类型**: movie_director, movie_actor
- **任务**: 节点分类 (电影类型分类)
- **类别数**: 3 (动作、喜剧、剧情)
- **规模**: ~4K 电影, ~2K 导演, ~5K 演员

```bash
# 预处理
python scripts/preprocess.py --dataset imdb --num_snapshots 5

# 训练
python scripts/train.py --config configs/imdb.yaml --epochs 100 --gpu 0 \
    --llm_backend openai --openai_api_key YOUR_KEY --openai_base_url YOUR_URL

# 评估
python scripts/evaluate.py --config configs/imdb.yaml --gpu 0
```

## 数据集替代说明

由于网络原因，以下论文中的数据集无法直接下载：

| 原始数据集 | 替代数据集 | 说明 |
|-----------|-----------|------|
| AMiner | DBLP | 两者都是学术引用网络，结构类似 |
| Yelp | IMDB | IMDB的电影-演员-导演结构可替代Yelp的用户-商家结构 |

## 时间快照模拟

由于DBLP和IMDB原始数据没有时间信息，我们通过以下方式模拟时间演化：

1. **渐进式节点采样**: 从60%到100%逐步增加活跃节点
2. **边过滤**: 只保留当前时间步中存在的节点之间的边
3. **确定性采样**: 使用固定索引确保可重复性

## 添加新数据集

要添加新数据集，需要：

1. **在 `scripts/preprocess.py` 中添加预处理函数**:
```python
def preprocess_your_dataset(output_path: str, num_snapshots: int = 5):
    # 加载原始数据
    # 创建时间快照
    # 保存为 snapshot_{t}.pt 格式
    pass
```

2. **在 `data/dataset_loader.py` 中添加配置**:
```python
"your_dataset": {
    "node_types": [...],
    "relation_types": [...],
    "relation_to_types": {...},
    "feature_dim": 128,
    "task_type": "node_classification",
    "target_node_type": "...",
    "num_classes": N,
}
```

3. **创建配置文件 `configs/your_dataset.yaml`**:
```yaml
dataset: your_dataset
time_steps: 5
hidden_dim: 128
task_type: node_classification
```

## 数据格式

### 快照格式 (snapshot_{t}.pt)
```python
{
    "node_features": {
        "node_type_1": torch.Tensor,  # [num_nodes, feature_dim]
        "node_type_2": torch.Tensor,
    },
    "adjacency": {
        "relation_1": torch.Tensor,  # [2, num_edges]
        "relation_2": torch.Tensor,
    },
    "labels": {
        "target_node_type": torch.Tensor,  # [num_nodes]
    },
    "metadata": {...}
}
```

### 元数据格式 (metadata.pt)
```python
{
    "dataset": "dataset_name",
    "node_types": ["type1", "type2"],
    "relation_types": ["rel1", "rel2"],
    "relation_to_types": {
        "rel1": ("src_type", "dst_type"),
    },
    "num_snapshots": 5,
    "task_type": "node_classification",
    "target_node_type": "...",
    "num_classes": N,
    "feature_dim": 128,
}
```

