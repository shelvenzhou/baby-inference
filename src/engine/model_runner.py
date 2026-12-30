import torch

from src.engine.kv_cache import KVCache
from src.models.qwen3 import Qwen3ForCausalLM


class ModelRunner:
    """负责一次模型前向。"""

    def __init__(self, model: Qwen3ForCausalLM, device: torch.device | str):
        self.model = model
        self.device = device
        # TODO: 准备模型的设备和推理模式。

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """接收 ID 和位置 [B, T]，返回模型的 logits [B, T, V]。"""
        # TODO: 准备输入，在不记录梯度的情况下调用模型。
        raise NotImplementedError("请实现 ModelRunner.forward")
