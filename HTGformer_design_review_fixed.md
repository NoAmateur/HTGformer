# HTGformer 复现设计评审（针对 pasted.txt）

结论：**你目前的实现“方向对”，但不能说 100% 对齐论文**。最关键的风险点在 **Prediction Head 输入** 与 **Attention 的维度/语义对应**。下面按论文公式逐条对照，给出“哪里对、哪里可能错、怎么改”。

---

## 1) 你做对了的部分（和论文一致）

### 1.1 Hetero-Temporal Encoder 用 concat（不是相加）
论文明确写的是：先做类型语义向量 `H_v^LLM`，再加上正余弦时间编码得到 `H_{v}^{sp,t}`，最后 **与节点特征拼接** `Z_v^t = concat(H_v^t, H_{v}^{sp,t})`。  
你在 pasted.txt 里用 `torch.cat([tokens, spatio_temporal], dim=-1)`，这一点是对齐的。

### 1.2 Attention：Q 只来自 self tokens，K/V 来自 all tokens
论文 Eq.(6)(7) 明确：`Q = W_Q Z_v`, `K = W_K Z`, `V = W_V Z`，其中 `Z_v=[Z_v^1,...,Z_v^T]` 是目标节点的 self 序列，`Z` 是 self + relation-view 的整段序列。  
你在 pasted.txt 的 `forward_separated(self_tokens, all_tokens)` 的 **语义** 是对的（Q=self, K/V=all）。

---

## 2) 你最可能做错的关键点（会直接影响能否复现）

### 2.1 Prediction Head：你现在 flatten 全部 T 步，很可能不符合论文
你在 pasted.txt 里写的是：

- `flatten: (N, T*(D+E))`
- `nn.Linear(concat_dim * num_time_steps, hidden_dim)`  

但论文写的是：**“Take T+1 as an example: H_v = MLP(Z_{v}^{T+1})”** —— 也就是 **MLP 的输入是某一个未来时间步的 token（单个向量）**，不是把 T 个 query 输出全展平后一起喂进去。

建议改法（最保守、最贴论文）：
- attention 输出得到 `Z'_v`（长度 T 的序列，代表未来若干步的预测特征）
- **只取第 1 个未来步** `Z_v^{T+1}`（例如 `Z'_v[:, 0, :]`）
- MLP 输入维度应为 `D+E`，而不是 `T*(D+E)`

如果你确实想用多个未来步（比如 `T+1..T+β`）提升性能，那就要在复现报告里明确：这是“论文未声明的改动”，并且做 ablation（否则对不上论文结果）。

### 2.2 Attention 代码写法里 `K.T` 维度不对（需要 batched transpose）
你在 pasted.txt 里写 `scores = Q @ K.T`。如果 `Q` 是 `(N,T,d)`，`K` 是 `(N,S,d)`，那么正确的是对 **最后两个维度** 做转置：`K.transpose(-1,-2)`，得到 `(N,T,S)` 的 scores。  
否则你会把 batch 维也转掉，结果是错的（或者靠广播“凑巧跑通但含义错”）。

建议：用 `torch.matmul(Q, K.transpose(-1, -2)) / sqrt(d_k)`；如果上 multi-head，就按标准 MHA 处理。

### 2.3 “序列压缩”的 token 数：你实现的是 `T·(1+|R|)`，论文文字写 `T·|Tn|`
论文在 Graph Embedding Layer 里写：把 Transformer 输入序列长度从 `|V|` 降到 `T·|Tn|`（`Tn` 是 **节点类型集合**）。  
你的实现是每个节点的序列长度约为 `T·(1+|R|)`（`|R|` 是该节点类型的入边关系种类数）。

这两者**可能等价**，也可能不是（论文写得有歧义：有些段落把 v 说成“node type”，有些段落又把 v 当作“target node”）。  
复现角度：你现在的做法更贴近图 1(b) 的“对中心节点按关系聚合邻居”的直觉，但要注意：

- 论文 Eq.(1) 用的是 **邻接矩阵乘法** `A_r^t H_{N_r(v)}^t`（非参数图卷积），不是简单 mean pooling。
- `A_r^t` 需要正确的归一化（论文说的是 normalized adjacency）。

只要你确实按每个 relation 构造 `A_r^t` 并做归一化 matmul，这块就更像论文。

### 2.4 “参数共享 across all node type” 可能被漏掉
图 1(d) 标注 “Shared across all node type”，论文也强调通过 hetero-temporal encoder 修正偏置，使不同类型节点共享可训练参数（至少 attention 的 `W_Q/W_K/W_V` 应该共享）。  
你的评审文档没提到是否对 **不同 node type 共享同一套 attention 参数**。

建议：确保 `W_Q/W_K/W_V`、Transformer block（如果有多层）在所有 node type 上共用；type 差异主要由 `H_v^LLM` + 时间编码注入。

---

## 3) 最小修正清单（按优先级）

1. **Prediction head 改为只吃 `Z_v^{T+1}`（单步 token）**，不要 flatten 全 T。  
2. **Attention scores 用 `K.transpose(-1,-2)`**（batched matmul）。  
3. Graph Embedding 确认是 `A_r^t @ H_neighbor`（带归一化），不是 mean pooling。  
4. 明确并实现：attention 参数在所有 node type 上共享（符合图 1(d)）。  
5. 明确 `β`（预测未来多少步）：论文里既出现 `T+β`（图示）也出现 `2T`（公式），你的实现需要固定一个策略，并在实验里复现同样的“train/val/test 按时间切片”的设置。

---

## 4) 一句话回答“这样设计正确吗？”
**核心思想对，但现在不能算“严格按论文”。**  
只要把 **(i) head 不 flatten、(ii) attention 维度、(iii) 参数共享** 这三点修到位，你的实现才更像论文原意，复现成功率会高很多。
