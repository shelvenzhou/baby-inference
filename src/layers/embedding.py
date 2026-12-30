import torch
from torch import nn


class Embedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        # TODO: 用 nn.Parameter 创建 self.weight，形状为 [vocab_size, hidden_size]。

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """输入整数 ID [B, T]，返回每个位置的向量 [B, T, H]。"""
        # TODO: 用 input_ids 在权重矩阵里查表，保留输入的两个维度。
        raise NotImplementedError("请实现 Embedding.forward")
