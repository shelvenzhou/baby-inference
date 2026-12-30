import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # TODO: 创建初始值全为 1 的 self.weight，形状为 [hidden_size]。

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """沿最后一维做归一化，输入和输出形状均为 [..., H]。"""
        # TODO: 计算均方根，考虑 eps，再应用可学习的缩放参数。
        raise NotImplementedError("请实现 RMSNorm.forward")
