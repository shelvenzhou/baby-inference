# Baby Inference

从一组整数 ID 开始，逐层实现 Qwen3 的前向计算，再用它生成文本。默认配置只用于小张量实验，真实权重和分词器在后面接入。

## 从 Embedding 开始

在 `baby-inference/` 目录运行下面的命令。[main.py](src/main.py) 会依次调用你写的 Embedding、RMSNorm 和 LMHead，打印每层的输出形状。遇到还没填的 `forward` 时，程序会提示下一步。

```sh
uv run python -m src.main
uv run python -m unittest tests.test_layers.TestLayers.test_embedding -v
```

打开 [embedding.py](src/layers/embedding.py)，先在构造函数中定义权重，再填 `forward`。测试会先检查参数注册和形状，再用相同权重与 PyTorch 的结果比较。未填写的练习会失败，可以只运行正在写的那一项。

三层都写完后，再运行一次 `uv run python -m src.main`。两条输入的前三个 token 都不同，最后一个都是 3。先预测最后一个位置的 logits 是否相同，再看输出。加上因果注意力后，重新做一次这个实验。

| 顺序 | 文件 | 达成目标 |
| --- | --- | --- |
| 1 | [Embedding](src/layers/embedding.py) → [RMSNorm](src/layers/rmsnorm.py) → [LMHead](src/layers/lm_head.py) | 把两条长度为 4 的输入变成形状为 `[2, 4, 16]` 的 logits |
| 2 | [SelfAttention](src/layers/attention.py) → [RotaryEmbedding](src/layers/rotary.py) | 先做单头因果注意力，修改末尾 token，检查更早位置的输出不变。再加多头、RoPE 和 GQA |
| 3 | [MLP](src/layers/mlp.py) → [Qwen3](src/models/qwen3.py) | 用 [小配置](src/config.py) 跑通一层，再堆叠多层 |
| 4 | [ModelLoader](src/loader.py) → [Tokenizer](src/tokenizer.py) | 加载本地模型，比较相同输入下自己的 logits 和参考模型的 logits |
| 5 | [ModelRunner](src/engine/model_runner.py) → [Sampler](src/engine/sampler.py) → [Engine](src/engine/engine.py) | 每轮重算整个前缀，连续生成三个 token |
| 6 | [KVCache](src/engine/kv_cache.py) | 对同一前缀，比较增量计算和完整重算的最后一个位置的 logits |
| 7 | [Request、Batch](src/engine/request.py) → [Scheduler](src/engine/scheduler.py) | 两个请求一起生成，其中一个提前结束，另一个的结果仍与单独运行时一致 |

第一步的另外两项测试可以分别运行。

```sh
uv run python -m unittest tests.test_layers.TestLayers.test_rmsnorm -v
uv run python -m unittest tests.test_layers.TestLayers.test_lm_head -v
```

## 读懂接口

- `B` 表示批次大小，`T` 表示本轮输入长度，`S` 表示含历史的总长度。
- `H` 是隐藏维度，`V` 是词表大小，`D` 是每个注意力头的维度。查询头数用 `Nq` 表示，键值头数用 `Nkv` 表示。
- `positions` 是每个输入 token 的绝对位置。举例来说，先输入四个 token，其位置为 `[[0, 1, 2, 3]]`。用缓存再输入一个 token 时，位置为 `[[4]]`。
- 第一版令 `kv_cache=None`。等无缓存生成跑通后，再让各层用自己的层号读写缓存。
