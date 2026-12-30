import sys
from pathlib import Path

import torch

# 直接运行 src/main.py 时，让 Python 也能找到项目根目录下的 src 包。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ModelConfig
from src.layers.embedding import Embedding
from src.layers.lm_head import LMHead
from src.layers.rmsnorm import RMSNorm


@torch.inference_mode()
def main() -> None:
    if torch.cuda.is_available():
        device = "cuda"  # NVIDIA GPU
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple GPU
    else:
        device = "cpu"

    config = ModelConfig()
    # 前三个 token 不同，最后一个相同。它们最后位置的 logits 会一样吗？
    input_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 3]], device=device)
    print("设备", input_ids.device)
    print("input_ids", input_ids.shape)
    print(input_ids)

    embedding = Embedding(config.vocab_size, config.hidden_size).to(device)
    hidden_states = embedding(input_ids)
    print("Embedding", hidden_states.shape)  # [B, T, H]

    norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    hidden_states = norm(hidden_states)
    print("RMSNorm", hidden_states.shape)  # [B, T, H]

    lm_head = LMHead(config.hidden_size, config.vocab_size).to(device)
    logits = lm_head(hidden_states)
    print("LMHead", logits.shape)  # [B, T, V]
    print("最后一个位置的 logits")
    print(logits[:, -1, :])


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as todo:
        print(f"下一步，{todo}")
