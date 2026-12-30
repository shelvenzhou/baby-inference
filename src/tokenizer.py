from pathlib import Path


class Tokenizer:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        # TODO: 加载与模型配套的分词器，记录结束符 ID。

    def encode(self, text: str) -> list[int]:
        """将一段文本转为 token ID 序列。"""
        raise NotImplementedError("请实现 Tokenizer.encode")

    def decode(self, token_ids: list[int]) -> str:
        """将 token ID 序列还原为文本。"""
        raise NotImplementedError("请实现 Tokenizer.decode")
