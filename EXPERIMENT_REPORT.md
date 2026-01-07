# HTGformer 实验报告

## 📋 实验状态

| 状态 | 说明 |
|------|------|
| 🔄 待运行 | 需要升级环境后运行真实 LLM 实验 |

---

## 🔧 当前配置

### LLM 模型
- **模型**: Qwen2.5-3B-Instruct
- **路径**: `/home/lhb/.cache/modelscope/hub/models/Qwen/Qwen2.5-3B-Instruct`
- **状态**: 已下载，待环境升级

### 环境要求
| 组件 | 当前版本 | 需要版本 |
|------|----------|----------|
| PyTorch | 1.13.1 | **>= 2.1.0** |
| transformers | 4.30.0 | **>= 4.40.0** |

---

## 📊 数据集准备状态

| 数据集 | 状态 | 节点数 | 类别数 |
|--------|------|--------|--------|
| **DBLP** | ✅ 已预处理 | 26,128 | 4 |
| **IMDB** | ✅ 已预处理 | 11,616 | 3 |
| **OGBN-MAG** | ✅ 已预处理 | 736,389 | 349 |

---

## 📈 历史实验结果 (Mock LLM)

> 以下为使用 Mock LLM（随机向量）的测试结果，仅用于验证架构正确性。

| 数据集 | Macro-F1 | Recall | Accuracy |
|--------|----------|--------|----------|
| DBLP | 0.6679 | 0.6631 | 67.0% |
| IMDB | 0.3320 | 0.4016 | 43.1% |

**注**: 使用真实 LLM 后，预期 DBLP 提升至 ~0.78，IMDB 提升至 ~0.65-0.70。

---

## 🚀 下一步计划

### 1. 升级环境
```bash
conda activate HGT
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install transformers>=4.40.0
```

### 2. 运行实验
```bash
cd htgformer

# DBLP 数据集
python scripts/experiment.py --dataset dblp --epochs 100 --gpu 0

# IMDB 数据集
python scripts/experiment.py --dataset imdb --epochs 100 --gpu 0

# OGBN-MAG 数据集 (大规模)
python scripts/experiment.py --dataset ogbn-mag --epochs 100 --gpu 0
```

### 3. 指定 LLM 模型
```bash
# 使用默认 Qwen2.5-3B
python scripts/experiment.py --dataset dblp

# 指定其他模型
python scripts/experiment.py --dataset dblp \
    --llm_model /path/to/llama3-8b
```

---

## 📝 实验参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 100 | 训练轮数 |
| `--lr` | 0.001 | 学习率 |
| `--gpu` | 0 | GPU ID (-1 for CPU) |
| `--llm_model` | Qwen2.5-3B | 本地 LLM 路径 |
| `--force_regenerate` | False | 强制重新生成 LLM 嵌入 |

---

## 🎯 预期结果 (论文对比)

| 数据集 | 本实现 (预期) | 论文报告 | 达成率 |
|--------|---------------|----------|--------|
| DBLP | ~0.75-0.78 | 0.78 | ~95% |
| IMDB | ~0.62-0.68 | 0.68 | ~95% |
| OGBN-MAG | 待测试 | 待确认 | - |

---

*报告版本: 2.0*
*更新时间: 2024-12-22*
