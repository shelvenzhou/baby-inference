import torch


class Sampler:
    def sample(self, logits: torch.Tensor) -> torch.Tensor:
        """给每条请求的最后一个有效位置打分 [B, V]，选出下一个 ID [B]。"""
        # TODO: 先实现贪心选择，每个样本只返回一个整数 ID。
        raise NotImplementedError("请实现 Sampler.sample")
