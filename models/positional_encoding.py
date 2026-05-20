""" positional encoding """
import math

import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """ vanilla sin-cos positional encoding """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        """ 初始化位置编码 """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 计算位置编码，pe的形状为 (max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 将pe注册为buffer，它不是模型参数，但需要随模型一起保存和加载
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ 将位置编码添加到输入张量中 """
        # 将位置编码添加到输入张量中，利用广播机制
        x = x + self.pe[:x.size(1)]
        return self.dropout(x)

def rotary_position_embedding(q, k):
    """
    RoPE: 旋转位置编码的实现
    """
    # q,k: (max_len, bs, output_dim)
    # q,k: (bsz, seq_len, d_model)
    bsz, seq_len, d_model = q.shape

    # 计算位置编码，pe的形状为 (max_len, d_model)
    position = torch.arange(seq_len).unsqueeze(1)

    div_term = torch.exp(
        torch.arange(0, d_model, 2)
        *
        (-math.log(10000.0) / d_model)
    )

    # T, C
    pos_emb = torch.zeros(seq_len, d_model)
    pos_emb[:, 0::2] = torch.sin(position * div_term)
    pos_emb[:, 1::2] = torch.cos(position * div_term)

    pos_emb = pos_emb.to(q.device)

    # cos_pos,sin_pos: (bs, seq_len, output_dim)
    cos_pos = pos_emb[...,  1::2].repeat_interleave(2, dim=-1)
    # 将奇数列信息抽取出来也就是cos 拿出来并复制
    sin_pos = pos_emb[..., ::2].repeat_interleave(2, dim=-1)
    # 将偶数列信息抽取出来也就是sin 拿出来并复制

    # q,k: (bs, max_len, output_dim)
    q_2 = torch.stack([-q[..., 1::2], q[..., ::2]], dim=-1)
    q_2 = q_2.reshape(q.shape)  # reshape后就是正负交替了

    # 更新qw, *对应位置相乘
    q = q * cos_pos + q_2 * sin_pos

    k_2 = torch.stack([-k[..., 1::2], k[..., ::2]], dim=-1)
    k_2 = k_2.reshape(k.shape)
    # 更新kw, *对应位置相乘
    k = k * cos_pos + k_2 * sin_pos

    return q, k
