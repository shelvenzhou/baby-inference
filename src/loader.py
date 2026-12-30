from pathlib import Path

from src.config import ModelConfig
from src.models.qwen3 import Qwen3ForCausalLM


class ModelLoader:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)

    def load_config(self) -> ModelConfig:
        """从本地 config.json 读取模型所需的超参数。"""
        raise NotImplementedError("请实现 ModelLoader.load_config")

    def load_weights(self, model: Qwen3ForCausalLM) -> None:
        """将本地权重写入已有模型，核对参数名、形状和共享权重。"""
        raise NotImplementedError("请实现 ModelLoader.load_weights")
