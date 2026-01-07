"""HTGformer main model - 按论文设计实现节点级预测.

论文核心设计:
1. Graph Embedding Layer: 生成分离的 self token 和 relation-view tokens
2. Hetero-Temporal Encoder: LLM类型编码 + 时间编码, 与特征 CONCAT (非相加)
3. Spatio-Temporal Attention: Q=self tokens, K/V=all tokens
4. Prediction Head: 节点分类
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.graph_embedding.graph_embedding_layer import GraphEmbeddingLayer
from models.attention.spatio_temporal_attention import SpatioTemporalAttention
from utils.time_encoding import get_temporal_encoding


class HTGformer(nn.Module):
    """Heterogeneous Temporal Graph Transformer.
    
    论文核心设计:
    - Graph Embedding Layer: 每个节点每时间步生成 1 + |R| 个独立 tokens
    - Hetero-Temporal Encoder: 时空编码 = type_emb + time_enc, 与特征 CONCAT
    - Spatio-Temporal Attention: Q=self tokens, K/V=all tokens (Eq.6-7)
    - Prediction Head: 2-layer MLP (Sec 3.4)
    """
    
    def __init__(
        self,
        relation_to_types: Dict[str, tuple],
        node_types: List[str],
        type_embeddings: Dict[str, torch.Tensor],
        feature_dim: int,
        encoding_dim: int,
        num_time_steps: int,
        output_dim: int,
        node_counts: Optional[Dict[str, int]] = None,
        trainable_node_features: Optional[List[str]] = None,
        initial_node_features: Optional[Dict[str, torch.Tensor]] = None,
        target_node_type: Optional[str] = None,
        num_heads: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        """Initialize HTGformer.
        
        论文公式:
        - 时空编码: H^{sp,t}_τ = H^{LLM}_τ + p^t (Eq.5)
        - 特征增强: Z = concat(H_token^t, H^{sp,t}_τ) (Sec 3.2.4)
        - Attention: Q=Z_u (self), K/V=Z (all) (Eq.6-7)
        
        Args:
            relation_to_types: {relation: (src_type, dst_type)}
            node_types: List of node type names
            type_embeddings: {node_type: LLM embedding (encoding_dim,)}
            feature_dim: 原始节点特征维度
            encoding_dim: 时空编码维度 (LLM embedding 维度)
            num_time_steps: 时间步数
            output_dim: 输出维度 (分类类别数)
            target_node_type: 目标节点类型
            num_heads: 注意力头数
            hidden_dim: MLP 隐藏层维度
            dropout: Dropout 概率
        """
        super().__init__()
        
        self.node_types = node_types
        self.relation_to_types = relation_to_types
        self.num_time_steps = num_time_steps
        self.feature_dim = feature_dim
        self.encoding_dim = encoding_dim
        self.hidden_dim = hidden_dim
        self.target_node_type = target_node_type or node_types[0]
        self.trainable_node_features = nn.ModuleDict()
        if trainable_node_features:
            if not node_counts:
                raise ValueError("node_counts must be provided when trainable_node_features is set")
            for ntype in trainable_node_features:
                if ntype not in node_counts:
                    raise ValueError(f"Missing node_counts for trainable node type: {ntype}")
                emb = nn.Embedding(int(node_counts[ntype]), feature_dim)
                if initial_node_features and ntype in initial_node_features:
                    init = initial_node_features[ntype]
                    if init.dim() == 2 and init.shape == emb.weight.shape:
                        with torch.no_grad():
                            emb.weight.copy_(init.to(dtype=emb.weight.dtype))
                self.trainable_node_features[ntype] = emb
        
        # 计算目标节点类型的关系数量
        self.num_relations = sum(
            1 for rel, (src, dst) in relation_to_types.items()
            if dst == self.target_node_type
        )
        
        # Register type embeddings as buffers (not trainable)
        self.type_embeddings = {}
        for ntype, emb in type_embeddings.items():
            # 确保是 (encoding_dim,) 形状
            if emb.dim() == 2:
                emb = emb.squeeze(0)
            self.register_buffer(f"type_emb_{ntype}", emb)
            self.type_embeddings[ntype] = emb
        
        # Graph Embedding Layer (no trainable params)
        self.graph_embedding = GraphEmbeddingLayer(relation_to_types)
        
        # 论文设计: concat 后的维度 = feature_dim + encoding_dim
        self.concat_dim = feature_dim + encoding_dim
        
        # Spatio-Temporal Attention
        # 输入维度 = feature_dim + encoding_dim (因为是 concat)
        self.attention = SpatioTemporalAttention(
            feature_dim=self.concat_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        
        # Prediction Head (论文 Sec 3.4: 2-layer MLP)
        # 输入: attended self tokens 展平后的维度
        self.head = nn.Sequential(
            nn.Linear(self.concat_dim * num_time_steps, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        
        # 预计算时间编码 (固定不变)
        self.register_buffer(
            'time_encodings',
            self._build_time_encodings(num_time_steps, encoding_dim)
        )

    def _inject_trainable_node_features(self, snapshots: list) -> list:
        if not self.trainable_node_features:
            return snapshots

        out = []
        for snapshot in snapshots:
            node_features = dict(snapshot.node_features)
            for ntype, emb in self.trainable_node_features.items():
                node_features[ntype] = emb.weight
            out.append(type(snapshot)(
                time_step=snapshot.time_step,
                node_features=node_features,
                adjacency=snapshot.adjacency,
            ))
        return out
    
    def _build_time_encodings(self, num_steps: int, dim: int) -> torch.Tensor:
        """预计算所有时间步的编码."""
        encodings = []
        for t in range(num_steps):
            enc = get_temporal_encoding(t, dim)
            encodings.append(enc)
        return torch.stack(encodings, dim=0)  # (num_steps, dim)
    
    def _enhance_with_spatio_temporal(
        self,
        tokens: torch.Tensor,
        node_type: str,
        device: torch.device,
    ) -> torch.Tensor:
        """为 tokens 添加时空编码 (concat, not add).
        
        论文 Sec 3.2.4:
        Z_token^t = concat(H_token^t, H^{sp,t}_τ)
        其中 H^{sp,t}_τ = H^{LLM}_τ + p^t
        
        Args:
            tokens: (num_nodes, num_time_steps, feature_dim)
            node_type: 节点类型 (用于获取 LLM type embedding)
            device: 设备
            
        Returns:
            Enhanced tokens: (num_nodes, num_time_steps, feature_dim + encoding_dim)
        """
        num_nodes, num_steps, _ = tokens.shape
        
        # 获取类型编码
        type_emb = self.type_embeddings[node_type].to(device)  # (encoding_dim,)
        
        # 构建每个时间步的时空编码
        # H^{sp,t}_τ = H^{LLM}_τ + p^t
        time_enc = self.time_encodings[:num_steps].to(device)  # (num_steps, encoding_dim)
        spatio_temporal = type_emb.unsqueeze(0) + time_enc  # (num_steps, encoding_dim)
        
        # 扩展到所有节点
        spatio_temporal = spatio_temporal.unsqueeze(0).expand(num_nodes, -1, -1)
        # (num_nodes, num_steps, encoding_dim)
        
        # CONCAT (论文核心: 不是相加!)
        enhanced = torch.cat([tokens, spatio_temporal], dim=-1)
        # (num_nodes, num_steps, feature_dim + encoding_dim)
        
        return enhanced
    
    def forward(
        self,
        snapshots: list,
        return_node_embeddings: bool = False,
    ) -> torch.Tensor:
        """Forward pass with node-level predictions.
        
        论文完整流程:
        1. Graph Embedding: 生成分离的 self tokens 和 relation-view tokens
        2. Hetero-Temporal Encoder: 为每个 token 添加时空编码 (CONCAT)
        3. Spatio-Temporal Attention: Q=self, K/V=all (Eq.6-7)
        4. Prediction Head: flatten + MLP
        
        Args:
            snapshots: List of Snapshot objects
            return_node_embeddings: 是否返回节点嵌入
            
        Returns:
            predictions: (num_nodes, output_dim)
        """
        snapshots = self._inject_trainable_node_features(snapshots)

        # 1. Graph Embedding Layer: 获取分离的 tokens
        self_tokens, relation_tokens, relation_order = \
            self.graph_embedding.forward_with_separate_tokens(
            snapshots, self.target_node_type
        )
        # self_tokens: (num_nodes, num_time_steps, feature_dim)
        # relation_tokens: {rel: (num_nodes, num_time_steps, feature_dim)}
        
        num_nodes = self_tokens.shape[0]
        num_steps = self_tokens.shape[1]
        compute_device = self.time_encodings.device
        node_batch_size = int(getattr(self, "node_batch_size", 5000))
        use_ckpt = bool(getattr(self, "activation_checkpointing", False)) and self.training and compute_device.type == "cuda"
        out_dtype = torch.get_autocast_gpu_dtype() if (compute_device.type == "cuda" and torch.is_autocast_enabled()) else self_tokens.dtype
        
        # 2-4. Hetero-Temporal Encoder + Spatio-Temporal Attention (按节点分块，避免构造全量 all_tokens)
        if return_node_embeddings:
            attended = torch.empty(
                (num_nodes, num_steps, self.concat_dim),
                device=compute_device,
                dtype=out_dtype,
            )
            predictions = torch.empty((num_nodes, self.head[-1].out_features), device=compute_device, dtype=out_dtype)
        else:
            attended = None
            predictions = torch.empty((num_nodes, self.head[-1].out_features), device=compute_device, dtype=out_dtype)

        for start in range(0, num_nodes, node_batch_size):
            end = min(start + node_batch_size, num_nodes)

            self_chunk_raw = self_tokens[start:end].to(compute_device, non_blocking=True)
            rel_chunks_raw = [relation_tokens[rel][start:end].to(compute_device, non_blocking=True) for rel in relation_order]

            def _attend(self_raw: torch.Tensor, *rel_raws: torch.Tensor) -> torch.Tensor:
                enhanced_self = self._enhance_with_spatio_temporal(
                    self_raw, self.target_node_type, compute_device
                )
                enhanced_relations = []
                for rel_name, rel_raw in zip(relation_order, rel_raws):
                    src_type, _ = self.relation_to_types[rel_name]
                    enhanced_rel = self._enhance_with_spatio_temporal(rel_raw, src_type, compute_device)
                    enhanced_relations.append(enhanced_rel)

                all_chunk = torch.cat([enhanced_self] + enhanced_relations, dim=1) if enhanced_relations else enhanced_self
                return self.attention.forward_separated(enhanced_self, all_chunk)

            if use_ckpt:
                attended_chunk = checkpoint.checkpoint(_attend, self_chunk_raw, *rel_chunks_raw, use_reentrant=False)
            else:
                attended_chunk = _attend(self_chunk_raw, *rel_chunks_raw)
            preds_chunk = self.head(attended_chunk.reshape(end - start, -1))

            predictions[start:end] = preds_chunk
            if attended is not None:
                attended[start:end] = attended_chunk

        if return_node_embeddings:
            return predictions, attended
        return predictions
    
    def forward_link_prediction(
        self,
        snapshots: list,
    ) -> torch.Tensor:
        """Forward pass for link prediction - returns node embeddings.
        
        论文 Eq.8:
        L = -Σ log(σ(H_i^T · H_j)) - Σ log(σ(-H_i'^T · H_j'))
        
        这里返回 H 用于计算边得分。
        
        Args:
            snapshots: List of Snapshot objects
            
        Returns:
            node_embeddings: (num_nodes, embedding_dim) for computing edge scores
        """
        snapshots = self._inject_trainable_node_features(snapshots)

        # 1. Graph Embedding Layer: 获取分离的 tokens
        self_tokens, relation_tokens, relation_order = self.graph_embedding.forward_with_separate_tokens(
            snapshots, self.target_node_type
        )

        num_nodes = self_tokens.shape[0]
        num_steps = self_tokens.shape[1]
        compute_device = self.time_encodings.device
        node_batch_size = int(getattr(self, "node_batch_size", 5000))
        use_ckpt = bool(getattr(self, "activation_checkpointing", False)) and self.training and compute_device.type == "cuda"
        out_dtype = torch.get_autocast_gpu_dtype() if (compute_device.type == "cuda" and torch.is_autocast_enabled()) else self_tokens.dtype

        # 2-4. 分块构造 tokens + 注意力，避免全量 all_tokens/enhanced_relations
        node_embeddings = torch.empty(
            (num_nodes, num_steps * self.concat_dim),
            device=compute_device,
            dtype=out_dtype,
        )

        for start in range(0, num_nodes, node_batch_size):
            end = min(start + node_batch_size, num_nodes)

            self_chunk_raw = self_tokens[start:end].to(compute_device, non_blocking=True)
            rel_chunks_raw = [relation_tokens[rel][start:end].to(compute_device, non_blocking=True) for rel in relation_order]

            def _attend(self_raw: torch.Tensor, *rel_raws: torch.Tensor) -> torch.Tensor:
                enhanced_self = self._enhance_with_spatio_temporal(
                    self_raw, self.target_node_type, compute_device
                )
                enhanced_relations = []
                for rel_name, rel_raw in zip(relation_order, rel_raws):
                    src_type, _ = self.relation_to_types[rel_name]
                    enhanced_rel = self._enhance_with_spatio_temporal(rel_raw, src_type, compute_device)
                    enhanced_relations.append(enhanced_rel)

                all_chunk = torch.cat([enhanced_self] + enhanced_relations, dim=1) if enhanced_relations else enhanced_self
                return self.attention.forward_separated(enhanced_self, all_chunk)

            if use_ckpt:
                attended_chunk = checkpoint.checkpoint(_attend, self_chunk_raw, *rel_chunks_raw, use_reentrant=False)
            else:
                attended_chunk = _attend(self_chunk_raw, *rel_chunks_raw)

            node_embeddings[start:end] = attended_chunk.reshape(end - start, -1).to(out_dtype)

        return node_embeddings
