import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float):
        super().__init__()
        # TODO: 准备旋转频率，考虑哪些张量应该随模块一起移动到目标设备。

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按位置 [B, T] 旋转 Q [B, Nq, T, D] 和 K [B, Nkv, T, D]，形状不变。"""
        # TODO: 用位置和频率得到旋转角度，再分别变换 Q、K。
        raise NotImplementedError("请实现 RotaryEmbedding.forward")
