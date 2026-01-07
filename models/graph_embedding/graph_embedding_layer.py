"""Graph Embedding Layer for HTGformer.

Based on paper Section 3.1 (Eq.1):
- 为每个目标节点生成独立的 self token 和 relation-view tokens
- Self token: H_u^t (节点自身特征)
- Relation-view tokens: H_{u,r}^t (每个关系的邻居聚合结果)
- No trainable parameters
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils.adjacency import aggregate_by_relation


class GraphEmbeddingLayer(nn.Module):
    """Convert graph snapshot into separate self and relation-view tokens.
    
    论文 Section 3.1 要求:
    - 每个节点每个时间步生成 1 + |R(u)| 个独立 tokens
    - Self token: 节点自身特征
    - Relation-view tokens: 每个关系的邻居聚合结果 (保持分开)
    """
    
    def __init__(self, relation_to_types: Dict[str, tuple]):
        """Initialize graph embedding layer.
        
        Args:
            relation_to_types: Dict of {relation: (src_type, dst_type)}
        """
        super().__init__()
        self.relation_to_types = relation_to_types
        # 获取指向每种节点类型的关系列表
        self.incoming_relations = {}
        for rel, (src_type, dst_type) in relation_to_types.items():
            if dst_type not in self.incoming_relations:
                self.incoming_relations[dst_type] = []
            self.incoming_relations[dst_type].append(rel)
    
    def forward_separate(
        self,
        node_features: Dict[str, torch.Tensor],
        adjacency: Dict[str, torch.Tensor],
        target_node_type: str,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """为单个 snapshot 生成分离的 self token 和 relation-view tokens.
        
        论文 Eq.1: H_{u,r}^t = A_r^t * H_{N_r^t(u)}
        
        Args:
            node_features: Dict of {node_type: features (num_nodes, feature_dim)}
            adjacency: Dict of {relation: edge_index (2, num_edges)}
            target_node_type: 目标节点类型
            
        Returns:
            Tuple of:
            - self_tokens: (num_nodes, feature_dim) - 节点自身特征
            - relation_tokens: {relation: (num_nodes, feature_dim)} - 每个关系的邻居聚合
        """
        # Self token: 节点自身特征
        self_tokens = node_features[target_node_type]
        
        # Relation-view tokens: 每个关系的邻居聚合 (保持分开)
        relation_tokens = {}
        incoming_rels = self.incoming_relations.get(target_node_type, [])
        
        for rel in incoming_rels:
            if rel in adjacency:
                src_type, dst_type = self.relation_to_types[rel]
                src_features = node_features[src_type]
                adj = adjacency[rel]
                
                # 聚合邻居特征
                agg_feat = self._aggregate_neighbors(
                    adj, src_features, self_tokens.shape[0]
                )
                relation_tokens[rel] = agg_feat
        
        return self_tokens, relation_tokens
    
    def _aggregate_neighbors(
        self,
        adj: torch.Tensor,
        features: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """聚合邻居特征 (mean pooling).
        
        Args:
            adj: Edge index (2, num_edges), adj[0]=src, adj[1]=dst
            features: Source node features (num_src_nodes, feature_dim)
            num_nodes: Number of target nodes
            
        Returns:
            Aggregated features (num_nodes, feature_dim)
        """
        device = features.device
        feature_dim = features.shape[1]
        
        output = torch.zeros(num_nodes, feature_dim, device=device)
        degree = torch.zeros(num_nodes, device=device)
        
        if adj.shape[1] == 0:
            return output
        
        src, dst = adj[0], adj[1]
        
        # 过滤有效的边索引
        valid_src = src < features.shape[0]
        valid_dst = dst < num_nodes
        valid_mask = valid_src & valid_dst
        
        if valid_mask.sum() == 0:
            return output
        
        src = src[valid_mask]
        dst = dst[valid_mask]
        
        # 聚合邻居特征
        output.index_add_(0, dst, features[src])
        degree.index_add_(0, dst, torch.ones(src.shape[0], device=device))
        
        # 归一化
        degree = degree.clamp(min=1)
        output = output / degree.unsqueeze(1)
        
        return output
    
    def forward_with_separate_tokens(
        self,
        snapshots: list,
        target_node_type: str,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[str]]:
        """为所有时间步生成分离的 self tokens 和 relation-view tokens.
        
        论文核心设计: 每个节点每个时间步有 1 + |R(u)| 个独立 tokens
        
        Args:
            snapshots: List of Snapshot objects
            target_node_type: 目标节点类型
            
        Returns:
            Tuple of:
            - self_tokens: (num_nodes, num_time_steps, feature_dim)
            - relation_tokens: {rel: (num_nodes, num_time_steps, feature_dim)}
            - relation_order: List of relation names (for consistent ordering)
        """
        num_time_steps = len(snapshots)
        
        # 收集每个时间步的 tokens
        all_self = []
        all_relation = {rel: [] for rel in self.incoming_relations.get(target_node_type, [])}
        num_nodes_per_step = []
        token_dtype = None
        
        for snapshot in snapshots:
            self_tok, rel_toks = self.forward_separate(
                snapshot.node_features,
                snapshot.adjacency,
                target_node_type,
            )
            if token_dtype is None:
                token_dtype = self_tok.dtype
                if self_tok.device.type == "cuda" and torch.is_autocast_enabled():
                    token_dtype = torch.get_autocast_gpu_dtype()

            self_tok = self_tok.to(token_dtype)
            rel_toks = {k: v.to(token_dtype) for k, v in rel_toks.items()}

            all_self.append(self_tok)
            num_nodes_per_step.append(self_tok.shape[0])
            
            for rel in all_relation.keys():
                if rel in rel_toks:
                    all_relation[rel].append(rel_toks[rel])
                else:
                    # 如果某时间步没有这个关系的边，用零填充
                    all_relation[rel].append(
                        torch.zeros_like(self_tok, dtype=token_dtype)
                    )

        # 使用所有时间步中最大的节点数作为基准
        max_num_nodes = max(num_nodes_per_step)
        feature_dim = all_self[-1].shape[1]
        device = all_self[0].device
        token_dtype = token_dtype or all_self[0].dtype

        # 创建填充后的 self tokens
        self_tokens = torch.zeros(
            max_num_nodes, num_time_steps, feature_dim, device=device, dtype=token_dtype
        )
        for t, feat in enumerate(all_self):
            n = feat.shape[0]
            self_tokens[:n, t, :] = feat

        # 创建填充后的 relation tokens
        relation_tokens = {}
        for rel, rel_list in all_relation.items():
            rel_tensor = torch.zeros(
                max_num_nodes, num_time_steps, feature_dim, device=device, dtype=token_dtype
            )
            for t, feat in enumerate(rel_list):
                n = feat.shape[0]
                rel_tensor[:n, t, :] = feat
            relation_tokens[rel] = rel_tensor
        
        # 保持关系顺序一致
        relation_order = sorted(relation_tokens.keys())
        
        return self_tokens, relation_tokens, relation_order
    
    # ==================== Legacy Methods (保持兼容) ====================
    
    def forward(
        self,
        node_features: Dict[str, torch.Tensor],
        adjacency: Dict[str, torch.Tensor],
        target_node_type: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute node embeddings for one snapshot (legacy, 合并版本).
        
        Args:
            node_features: Dict of {node_type: features (num_nodes, feature_dim)}
            adjacency: Dict of {relation: edge_index (2, num_edges)}
            target_node_type: If specified, only return features for this type
            
        Returns:
            Dict of {node_type: enriched_features (num_nodes, feature_dim)}
        """
        # Step 1: Aggregate neighbor features by relation
        relation_features = aggregate_by_relation(
            adjacency, node_features, self.relation_to_types
        )
        
        # Step 2: Combine original features with aggregated features per node type
        enriched_features = {}
        
        for ntype, features in node_features.items():
            # Skip if we only want target type
            if target_node_type is not None and ntype != target_node_type:
                continue
                
            # Start with original features
            combined = features.clone()
            
            # Add aggregated features from relations where this type is destination
            for rel, (src_type, dst_type) in self.relation_to_types.items():
                if dst_type == ntype and rel in relation_features:
                    agg_feat = relation_features[rel]
                    if agg_feat.shape[0] == combined.shape[0]:
                        combined = combined + agg_feat
            
            enriched_features[ntype] = combined
        
        return enriched_features
    
    def forward_node_level(
        self,
        snapshots: list,
        target_node_type: str,
    ) -> Tuple[torch.Tensor, List[int]]:
        """Generate node-level embeddings across time steps.
        
        For node classification: each target node gets embeddings from all time steps.
        
        Args:
            snapshots: List of Snapshot objects
            target_node_type: Node type to extract features for
            
        Returns:
            Tuple of:
            - features: (num_target_nodes, num_time_steps, feature_dim)
            - num_nodes_per_step: List of node counts per time step
        """
        all_features = []
        num_nodes_per_step = []
        
        for snapshot in snapshots:
            # Get enriched features for target node type
            enriched = self.forward(
                snapshot.node_features,
                snapshot.adjacency,
                target_node_type=target_node_type,
            )
            
            if target_node_type in enriched:
                features = enriched[target_node_type]
                all_features.append(features)
                num_nodes_per_step.append(features.shape[0])
        
        # 使用最后一个时间步的节点数作为基准
        # (因为我们的数据是渐进增长的，最后一个时间步有最多节点)
        final_num_nodes = num_nodes_per_step[-1]
        feature_dim = all_features[-1].shape[1]
        num_time_steps = len(all_features)
        
        # 创建填充后的特征张量
        device = all_features[0].device
        padded_features = torch.zeros(
            final_num_nodes, num_time_steps, feature_dim, device=device
        )
        
        for t, feat in enumerate(all_features):
            # 只填充存在的节点
            n = feat.shape[0]
            padded_features[:n, t, :] = feat
        
        return padded_features, num_nodes_per_step
    
    def forward_temporal(
        self,
        snapshots: list,
    ) -> torch.Tensor:
        """Generate graph-level embedding sequence over time steps.
        
        Legacy method for backward compatibility.
        
        Args:
            snapshots: List of Snapshot objects
            
        Returns:
            Tensor of shape (sequence_length, feature_dim)
            where sequence_length = time_steps × node_types
        """
        all_embeddings = []
        
        for snapshot in snapshots:
            enriched = self.forward(
                snapshot.node_features,
                snapshot.adjacency,
            )
            # Mean pool each node type
            for ntype in sorted(enriched.keys()):
                pooled = enriched[ntype].mean(dim=0, keepdim=True)
                all_embeddings.append(pooled)
        
        return torch.cat(all_embeddings, dim=0)
