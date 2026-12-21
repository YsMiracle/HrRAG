"""
全局速率控制器（滑动窗口）
用于限制 Embedding / VLM 等 API 调用的 RPM，避免触发网关限流。
线程安全，多进程不共享（每个容器独立计数）。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque


class SlidingWindowRateLimiter:
    """滑动窗口速率限流器

    维护一个时间窗口内的调用时间戳队列，acquire() 时清理过期记录，
    若当前窗口内调用数已达上限则阻塞等待，直到有可用配额。
    """

    def __init__(self, rpm: int, window_seconds: float = 60.0):
        self.rpm = max(1, rpm)
        self.window = window_seconds
        self._timestamps: Deque[float] = deque()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)

    def acquire(self, tokens: int = 1) -> None:
        """获取调用配额，阻塞直到有可用额度"""
        with self._cv:
            while True:
                now = time.monotonic()
                # 清理窗口外的过期记录
                cutoff = now - self.window
                while self._timestamps and self._timestamps[0] < cutoff:
                    self._timestamps.popleft()
                # 检查是否还有配额
                if len(self._timestamps) + tokens <= self.rpm:
                    for _ in range(tokens):
                        self._timestamps.append(now)
                    return
                # 计算需要等待的时间：最早一条记录过期的时间
                wait_time = self._timestamps[0] + self.window - now
                if wait_time > 0:
                    self._cv.wait(timeout=wait_time + 0.05)
                else:
                    self._cv.wait(timeout=0.1)

    def try_acquire(self, tokens: int = 1) -> bool:
        """非阻塞获取配额，成功返回 True，失败返回 False"""
        with self._lock:
            now = time.monotonic()
            cutoff = now - self.window
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) + tokens <= self.rpm:
                for _ in range(tokens):
                    self._timestamps.append(now)
                return True
            return False

    def current_usage(self) -> int:
        """返回当前窗口内的已用配额数"""
        with self._lock:
            now = time.monotonic()
            cutoff = now - self.window
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()
            return len(self._timestamps)


# 全局单例：Embedding API 速率限制（RPM 由 config 决定，延迟初始化）
_embed_limiter: SlidingWindowRateLimiter | None = None
_embed_limiter_lock = threading.Lock()


def get_embed_limiter() -> SlidingWindowRateLimiter:
    """获取全局 Embedding 速率限流器单例（延迟初始化，读取 config.RPM）"""
    global _embed_limiter
    if _embed_limiter is not None:
        return _embed_limiter
    with _embed_limiter_lock:
        if _embed_limiter is None:
            try:
                import config as _cfg
                rpm = _cfg.EMBED_RPM_LIMIT
            except Exception:
                rpm = 580
            _embed_limiter = SlidingWindowRateLimiter(rpm=rpm)
        return _embed_limiter


# 全局单例：VLM API 速率限制（RPM 由 config.VLM_RPM_LIMIT 决定，延迟初始化）
# VLM 此前仅靠 page_delay 节流、无硬限流，并发叠加易超模型 RPM/TPM 触发 429
# 限流风暴（重试 sleep 拖慢构建甚至失败），故补上与 Embedding 同款的滑动窗口限流。
_vlm_limiter: SlidingWindowRateLimiter | None = None
_vlm_limiter_lock = threading.Lock()


def get_vlm_limiter() -> SlidingWindowRateLimiter:
    """获取全局 VLM 速率限流器单例（延迟初始化，读取 config.VLM_RPM_LIMIT）"""
    global _vlm_limiter
    if _vlm_limiter is not None:
        return _vlm_limiter
    with _vlm_limiter_lock:
        if _vlm_limiter is None:
            try:
                import config as _cfg
                rpm = _cfg.VLM_RPM_LIMIT
            except Exception:
                rpm = 600
            _vlm_limiter = SlidingWindowRateLimiter(rpm=rpm)
        return _vlm_limiter
