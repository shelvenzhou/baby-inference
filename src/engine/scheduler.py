from src.engine.request import Batch, Request


class Scheduler:
    def __init__(self, max_batch_size: int):
        self.max_batch_size = max_batch_size
        # TODO: 区分等待中的请求和正在生成的请求。

    def add_request(self, request: Request) -> None:
        """接收一条新请求。"""
        raise NotImplementedError("请实现 Scheduler.add_request")

    def schedule(self) -> Batch | None:
        """选择本轮要执行的请求，没有可运行的请求时返回 None。"""
        raise NotImplementedError("请实现 Scheduler.schedule")

    def update(self, batch: Batch, next_ids: list[int], eos_token_id: int) -> None:
        """按批次顺序更新输出、缓存长度和请求的完成状态。"""
        raise NotImplementedError("请实现 Scheduler.update")
