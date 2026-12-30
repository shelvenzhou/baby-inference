import torch
from torch import nn

from src.config import ModelConfig


class MLP(nn.Module):
    """Qwen3 使用的 SwiGLU 前馈网络。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        # TODO: 根据 hidden_size 和 intermediate_size 定义 gate、up、down 三个投影。

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """逐位置变换，输入和输出均为 [B, T, H]。"""
        # TODO: 合并门控分支和上投影分支，再映射回隐藏维度。
        raise NotImplementedError("请实现 MLP.forward")
