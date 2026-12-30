from src.engine.model_runner import ModelRunner
from src.engine.sampler import Sampler
from src.tokenizer import Tokenizer


class Engine:
    def __init__(self, runner: ModelRunner, sampler: Sampler, tokenizer: Tokenizer):
        self.runner = runner
        self.sampler = sampler
        self.tokenizer = tokenizer

    def generate_ids(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        """接收单条请求，只返回新生成的 ID。"""
        # TODO: 先每轮重算完整序列，选出下一 token，检查结束符和长度上限。
        # TODO: 保留全量路径作为对照，再实现带 KV Cache 的增量生成。
        raise NotImplementedError("请实现 Engine.generate_ids")

    def generate(self, prompt: str, max_new_tokens: int = 32) -> str:
        """将文本编码、生成和解码串起来，只返回续写的文本。"""
        raise NotImplementedError("请实现 Engine.generate")
