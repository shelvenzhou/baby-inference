import torch


class KVCache:
    """第一版只处理等长批次，每层分别保存 K 和 V。"""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        # TODO: 为每层准备独立的存储，先让缓存随序列增长。

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """写入本轮 [B, Nkv, T, D]，返回含历史的 K、V [B, Nkv, S, D]。"""
        raise NotImplementedError("请实现 KVCache.update")

    def reset(self) -> None:
        """清空所有层的历史，供下一批请求使用。"""
        raise NotImplementedError("请实现 KVCache.reset")
