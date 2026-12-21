"""脱离式任务事件总线（eval / case_gen 共用）。

设计目标：
- 任务执行放在后台线程，与 SSE 连接完全解耦：前端切换页面、关闭页签、网络抖动
  都不会中断任务（「确保后端正常运行」）；
- 事件按发布顺序追加进内存缓冲，新连接默认从头回放（replay），前端切换页面再返回
  时可凭回放完整重建实时进度，不再丢失；
- 每个 kind（eval / gen）同一时刻只允许一个活跃任务；任务运行中的新请求直接
  「附着」到该任务（回放+实时跟随），不会重复启动。

生命周期：start_or_attach(kind) 创建/附着 → run_in_background 后台跑事件生成器 →
publish 逐条入总线 → close 结束（订阅者收到哨兵退出）。任务结束后总线保留到同 kind
的下一个任务创建为止（get_active 仅返回未关闭的）。
"""
from __future__ import annotations

import logging
import queue
import threading
import uuid
from typing import Callable, Generator, Optional

logger = logging.getLogger(__name__)

# 订阅队列哨兵：总线关闭时投递，通知订阅生成器退出
_SENTINEL = object()


class TaskBus:
    """单个后台任务的事件总线：publish / close / subscribe(带回放)。"""

    def __init__(self, kind: str, task_id: str):
        self.kind = kind
        self.task_id = task_id
        self._lock = threading.Lock()
        self._events: list[dict] = []
        self._subs: set[queue.Queue] = set()
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def event_count(self) -> int:
        with self._lock:
            return len(self._events)

    def publish(self, ev: dict) -> None:
        """追加事件到缓冲并扇出给所有在线订阅者（关闭后丢弃）。"""
        with self._lock:
            if self._closed:
                return
            self._events.append(ev)
            subs = list(self._subs)
        for q in subs:
            q.put(ev)

    def close(self) -> None:
        """标记结束并通知所有订阅者退出（幂等）。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            subs = list(self._subs)
        for q in subs:
            q.put(_SENTINEL)

    def subscribe(self, replay_from: int = 0) -> queue.Queue:
        """订阅事件：先回放 [replay_from:] 的历史事件，再实时跟随。

        已关闭的总线回放完毕后直接投递哨兵（附着方能立刻拿到完整结果并结束）。
        """
        q: queue.Queue = queue.Queue()
        with self._lock:
            for ev in self._events[replay_from:]:
                q.put(ev)
            if self._closed:
                q.put(_SENTINEL)
            else:
                self._subs.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._subs.discard(q)


_TASKS: dict[str, TaskBus] = {}
_TASKS_LOCK = threading.Lock()


def start_or_attach(kind: str) -> tuple[TaskBus, bool]:
    """返回 (bus, created)。

    created=True 表示新建任务（调用方应启动后台执行线程）；
    created=False 表示同 kind 已有活跃任务，本次为附着（不得重复启动执行）。
    """
    with _TASKS_LOCK:
        bus = _TASKS.get(kind)
        if bus is not None and not bus.closed:
            return bus, False
        new_bus = TaskBus(kind, uuid.uuid4().hex[:12])
        _TASKS[kind] = new_bus
        return new_bus, True


def get_active(kind: str) -> Optional[TaskBus]:
    """返回 kind 下仍在运行的任务总线（无则 None）。"""
    with _TASKS_LOCK:
        bus = _TASKS.get(kind)
        return bus if (bus is not None and not bus.closed) else None


def run_in_background(bus: TaskBus,
                      gen_factory: Callable[[], Generator[dict, None, None]]) -> None:
    """后台线程消费事件生成器：每条事件 publish 进总线，结束/异常时 close。

    异常时补发 error 事件，保证附着方不会无限等待。
    """
    def _worker() -> None:
        try:
            for ev in gen_factory():
                bus.publish(ev)
        except Exception as e:  # noqa: BLE001 - 兜底：任务异常也要通知附着方
            logger.error(f"[{bus.kind}] 后台任务异常：{e}", exc_info=True)
            bus.publish({"type": "error", "message": f"任务异常：{e}"})
        finally:
            bus.close()

    threading.Thread(target=_worker, name=f"task-{bus.kind}-{bus.task_id}",
                     daemon=True).start()


def sse_attach(bus: TaskBus,
               sse: Callable[[dict], bytes],
               heartbeat_sec: float = 15.0) -> Generator[bytes, None, None]:
    """SSE 连接生成器：全量回放 + 实时跟随 + 空闲心跳保活。

    连接断开（前端切页/关闭）仅退出本生成器并退订，不影响后台任务；
    心跳注释行（": heartbeat"）会被标准 SSE 解析器忽略，仅防空闲断连。
    """
    q = bus.subscribe(0)
    try:
        while True:
            try:
                ev = q.get(timeout=heartbeat_sec)
            except queue.Empty:
                yield b": heartbeat\n\n"
                continue
            if ev is _SENTINEL:
                break
            yield sse(ev)
    finally:
        bus.unsubscribe(q)
