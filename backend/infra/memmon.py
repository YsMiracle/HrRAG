"""
进程内存采样与高压自愈监护（零第三方依赖）
==========================================
背景：服务进程可能因内存渐进膨胀触发 OOM（容器内 exit 137）。本模块提供：
  - get_rss_mb()        : 跨平台 RSS 采样（Linux /proc、Windows ctypes，零依赖）
  - start_mem_guard()   : 后台守护线程，周期采样；超告警水位记 warning，
                          超动作水位自动 gc.collect + 清空进程内缓存（防 OOM 自愈），
                          可选 tracemalloc 输出内存 TOP 分配（默认关闭，按需开启）

环境变量（均可在容器部署 env / Nacos 中覆盖）：
  HRRAG_MEM_CHECK_SEC   采样间隔秒数，默认 60
  HRRAG_MEM_WARN_GB     告警水位（GB），默认 6.0
  HRRAG_MEM_ACTION_GB   自愈动作水位（GB），默认 8.5（建议设为容器内存 limit 的 85%）
  HRRAG_TRACEMALLOC     1 时开启 tracemalloc 并周期输出 TOP8 分配快照
"""
from __future__ import annotations

import gc
import logging
import os
import threading
import time
from typing import Callable

logger = logging.getLogger("HrRAG.memmon")


def get_rss_mb() -> float | None:
    """返回当前进程 RSS（MB）。Linux 读 /proc/self/status，Windows 用 psapi；
    均不可用时返回 None（调用方自行跳过）。"""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            _c = _PROCESS_MEMORY_COUNTERS()
            _c.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            _psapi = ctypes.windll.psapi
            _psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            _h = ctypes.windll.kernel32.GetCurrentProcess()
            if _psapi.GetProcessMemoryInfo(_h, ctypes.byref(_c), _c.cb):
                return _c.WorkingSetSize / (1024.0 * 1024.0)
            return None
        with open("/proc/self/status", "r", encoding="utf-8") as _f:
            for _line in _f:
                if _line.startswith("VmRSS:"):
                    return int(_line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def start_mem_guard(
    interval_sec: int = 60,
    warn_gb: float = 6.0,
    action_gb: float = 8.5,
    tracemalloc_enabled: bool = False,
    on_action: Callable[[], None] | None = None,
) -> threading.Thread:
    """后台内存监护线程。

    - 低于 warn_gb：info 记 RSS；
    - 达 warn_gb：warning 告警；
    - 达 action_gb：执行 on_action（默认由调用方传入清缓存）→ gc.collect() →
      记录回收前后 RSS 与（可选）tracemalloc TOP 快照，防止 OOM。
    """
    import tracemalloc as _tm

    if tracemalloc_enabled:
        try:
            _tm.start(10)
            logger.info("tracemalloc 已开启（内存 TOP 分配快照将在高压时输出）")
        except Exception as e:
            logger.warning(f"tracemalloc 开启失败：{e}")

    def _loop() -> None:
        while True:
            time.sleep(max(10, int(interval_sec)))
            try:
                rss = get_rss_mb()
                if rss is None:
                    logger.debug("内存采样不可用（跳过本轮）")
                    continue
                if rss >= action_gb * 1024:
                    logger.warning(
                        f"内存高压自愈触发：RSS={rss:.0f}MB ≥ {action_gb}GB，"
                        f"执行 gc.collect + 进程内缓存清理")
                    if on_action is not None:
                        try:
                            on_action()
                        except Exception as e:
                            logger.warning(f"内存自愈回调失败：{e}")
                    try:
                        gc.collect()
                    except Exception:
                        pass
                    rss2 = get_rss_mb()
                    if rss2 is not None:
                        logger.warning(
                            f"内存高压自愈完成：RSS {rss:.0f}MB → {rss2:.0f}MB")
                    else:
                        logger.warning(f"内存高压自愈完成：RSS {rss:.0f}MB")
                    if tracemalloc_enabled:
                        try:
                            _snap = _tm.take_snapshot()
                            for _st in _snap.statistics("lineno")[:8]:
                                logger.warning(f"  [tracemalloc] {_st}")
                        except Exception:
                            pass
                elif rss >= warn_gb * 1024:
                    logger.warning(
                        f"内存水位告警：RSS={rss:.0f}MB ≥ {warn_gb}GB"
                        f"（阈值可调 HRRAG_MEM_WARN_GB）")
                else:
                    logger.info(f"内存水位：RSS={rss:.0f}MB")
            except Exception as e:
                logger.warning(f"内存监护采样失败：{e}")

    _t = threading.Thread(target=_loop, daemon=True, name="mem-guard")
    _t.start()
    return _t
