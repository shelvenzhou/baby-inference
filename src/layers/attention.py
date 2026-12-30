import torch
from torch import nn

from src.config import ModelConfig
from src.engine.kv_cache import KVCache


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        # TODO: 定义 Q、K、V 和输出投影。单头跑通后再加 Q/K 归一化和 RoPE。

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """输入和输出为 [B, T, H]，positions 为本轮 token 的绝对位置 [B, T]。"""
        # TODO: 先实现无缓存的单头因果注意力，检查每个位置能看到哪些 token。
        # TODO: 再扩展到多头和 GQA，最后接入当前层的 KV 缓存。
        raise NotImplementedError("请实现 SelfAttention.forward")
