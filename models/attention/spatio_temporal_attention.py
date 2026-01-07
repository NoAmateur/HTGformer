"""Spatio-Temporal Attention for HTGformer.

论文 Section 3.3, Eq.6-7:
- Q = W_Q * Z_u (Q 只来自 self tokens)
- K = W_K * Z (K 来自所有 tokens)
- V = W_V * Z (V 来自所有 tokens)
- Z'_u = Softmax(Q * K^T / sqrt(d_K)) * V
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SpatioTemporalAttention(nn.Module):
    """实现论文 Eq.6-7 的时空注意力机制.
    
    关键设计:
    - Q 只来自 self tokens (节点自身在各时间步的表示)
    - K, V 来自所有 tokens (self + relation-view tokens)
    - 共享参数的多头注意力
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        """Initialize attention module.
        
        Args:
            feature_dim: Input feature dimension (concat后的维度)
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        assert feature_dim % num_heads == 0, \
            f"feature_dim ({feature_dim}) must be divisible by num_heads ({num_heads})"
        
        # 独立的 Q, K, V 投影层
        self.W_Q = nn.Linear(feature_dim, feature_dim)
        self.W_K = nn.Linear(feature_dim, feature_dim)
        self.W_V = nn.Linear(feature_dim, feature_dim)
        
        # 输出投影
        self.W_O = nn.Linear(feature_dim, feature_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(feature_dim)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.W_Q.weight)
        nn.init.xavier_uniform_(self.W_K.weight)
        nn.init.xavier_uniform_(self.W_V.weight)
        nn.init.xavier_uniform_(self.W_O.weight)
        nn.init.zeros_(self.W_Q.bias)
        nn.init.zeros_(self.W_K.bias)
        nn.init.zeros_(self.W_V.bias)
        nn.init.zeros_(self.W_O.bias)
    
    def forward_separated(
        self,
        self_tokens: torch.Tensor,
        all_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """论文 Eq.6-7 的注意力计算.
        
        Q 来自 self_tokens, K/V 来自 all_tokens
        
        Args:
            self_tokens: (batch, num_time_steps, feature_dim) - self tokens
            all_tokens: (batch, total_seq_len, feature_dim) - all tokens
                        total_seq_len = num_time_steps * (1 + num_relations)
                        
        Returns:
            Output tensor of shape (batch, num_time_steps, feature_dim)
        """
        batch_size = self_tokens.shape[0]
        num_time_steps = self_tokens.shape[1]
        
        # 论文 Eq.6: Q, K, V 投影
        Q = self.W_Q(self_tokens)  # (batch, T, dim)
        K = self.W_K(all_tokens)   # (batch, total_seq, dim)
        V = self.W_V(all_tokens)   # (batch, total_seq, dim)
        
        # 重塑为多头格式
        # Q: (batch, T, num_heads, head_dim) -> (batch, num_heads, T, head_dim)
        Q = Q.view(batch_size, num_time_steps, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 论文 Eq.7: Scaled dot-product attention
        # 使用 PyTorch SDPA（可触发 FlashAttention / memory-efficient kernel），避免显式 materialize scores
        dropout_p = self.dropout.p if self.training else 0.0
        attn_output = F.scaled_dot_product_attention(
            Q,
            K,
            V,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
        )
        
        # 合并多头
        # (batch, T, num_heads, head_dim) -> (batch, T, dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, num_time_steps, self.feature_dim)
        
        # 输出投影
        output = self.W_O(attn_output)
        
        # 残差连接 + LayerNorm
        output = self.norm(self_tokens + output)
        
        return output
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Legacy forward: 标准自注意力 (Q=K=V).
        
        保持向后兼容。
        
        Args:
            x: Input tensor of shape (batch, seq_len, feature_dim)
               or (seq_len, feature_dim) for single sample
               
        Returns:
            Output tensor of same shape as input
        """
        # Handle single sample case
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # 当 Q=K=V 时，退化为标准自注意力
        output = self.forward_separated(x, x)
        
        if squeeze_output:
            output = output.squeeze(0)
        
        return output
