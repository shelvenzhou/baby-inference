from dataclasses import dataclass


@dataclass
class ModelConfig:
    """默认值用于本地单头实验。加载真实模型时从模型目录读取配置。"""

    vocab_size: int = 16
    hidden_size: int = 8
    intermediate_size: int = 24
    num_hidden_layers: int = 2
    num_attention_heads: int = 1
    num_key_value_heads: int = 1
    head_dim: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
