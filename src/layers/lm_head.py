import torch
from torch import nn


class LMHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        # TODO: 创建 self.weight，形状为 [vocab_size, hidden_size]，无偏置。

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """将 [B, T, H] 投影为词表上的原始得分 logits [B, T, V]。"""
        # TODO: 想想矩阵乘法时哪个维度要对齐。采样留给 Sampler。
        raise NotImplementedError("请实现 LMHead.forward")
