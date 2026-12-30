from dataclasses import dataclass, field


@dataclass
class Request:
    """一条请求在多轮生成之间保留的状态。"""

    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    num_cached_tokens: int = 0


@dataclass
class Batch:
    """本轮一起执行的请求，列表顺序对应张量的批次维度。"""

    requests: list[Request]
