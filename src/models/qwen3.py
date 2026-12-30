import torch
from torch import nn

from src.config import ModelConfig
from src.engine.kv_cache import KVCache


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        # TODO: 组装两次 RMSNorm、SelfAttention 和 MLP。将层号传给注意力模块。

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """单个 Transformer 层，输入和输出均为 [B, T, H]。"""
        # TODO: 分别处理注意力和 MLP 的归一化、残差连接。
        raise NotImplementedError("请实现 Qwen3DecoderLayer.forward")


class Qwen3Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        # TODO: 创建 embed_tokens、由 nn.ModuleList 管理的 layers 和最终的 norm。

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """输入 ID 和绝对位置均为 [B, T]，返回隐藏状态 [B, T, H]。"""
        # TODO: 串联基础层，把位置和同一份缓存传给每一层。
        raise NotImplementedError("请实现 Qwen3Model.forward")


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        # TODO: 创建 model 和 lm_head。加载权重时注意 tie_word_embeddings。

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        """返回本轮各位置的 logits [B, T, V]。"""
        raise NotImplementedError("请实现 Qwen3ForCausalLM.forward")
