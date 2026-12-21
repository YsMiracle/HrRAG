"""内存水位守卫（memory guard）：容器内存接近满负荷时，自动降并发/延后处理，保障容器安全。

设计目标：
- 不依赖调整容器参数（K8s limits 保持不变），在现有内存配置下稳定运行；
- OSS 批量导入 / 批量构建等高并发场景，文件级并发随内存水位动态收敛；
- 内存高水位时，新任务提交「延后」（阻塞等待内存回落），已运行任务不中断
  （保持逐文件 checkpoint 完整性，避免任务卡死与数据丢失）。

水位来源（按可用性降级）：
1. cgroup v2（K8s 容器内）：/sys/fs/cgroup/memory.max + memory.current
2. cgroup v1：/sys/fs/cgroup/memory/memory.limit_in_bytes + memory.usage_in_bytes
3. psutil.virtual_memory()（本地开发兜底）
"""
import logging
import os
import time

logger = logging.getLogger(__name__)

# 水位阈值（可环境变量覆盖）：
#   MEM_GUARD_HIGH      高水位：达到后并发减半（新任务仍可提交，但收敛并发）
#   MEM_GUARD_CRITICAL  临界水位：并发收敛到 1，新任务延后直至回落
#   MEM_GUARD_WAIT      高水位时单次等待内存回落的最长秒数
PRESSURE_HIGH = float(os.environ.get("MEM_GUARD_HIGH", "0.70"))
PRESSURE_CRITICAL = float(os.environ.get("MEM_GUARD_CRITICAL", "0.85"))
WAIT_HEADROOM_SEC = float(os.environ.get("MEM_GUARD_WAIT", "30"))


def _read_cgroup_file(path: str) -> int | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = f.read().strip()
        if v in ("max", "0", ""):
            return None
        return int(v)
    except Exception:
        return None


def _cgroup_usage() -> tuple[int | None, int | None]:
    """返回 (used, limit)，无法获取时返回 (None, None)。"""
    # cgroup v2
    limit = _read_cgroup_file("/sys/fs/cgroup/memory.max")
    if limit:
        cur = _read_cgroup_file("/sys/fs/cgroup/memory.current")
        if cur is not None:
            return cur, limit
    # cgroup v1
    limit1 = _read_cgroup_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    cur1 = _read_cgroup_file("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if limit1 and cur1 is not None:
        return cur1, limit1
    return None, None


def _psutil_usage() -> tuple[int | None, int | None]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return int(vm.used), int(vm.total)
    except Exception:
        return None, None


def _in_container() -> bool:
    """仅在线上 K8s 容器（cgroup 可用）启用内存保护；本地开发不启用。"""
    return _cgroup_usage()[0] is not None


def memory_pressure() -> float:
    """当前内存水位（0.0 ~ 1.0）。本地/无法获取时返回 0.0（不触发降级）。"""
    cur, limit = _cgroup_usage()
    if cur is None or not limit:
        return 0.0
    return min(1.0, cur / limit)


def allowed_workers(cap: int) -> int:
    """按内存水位收敛并发上限（仅容器内生效；本地直接返回 cap）。

    - 临界水位（>= PRESSURE_CRITICAL）：并发收敛到 1（串行兜底）；
    - 高水位（>= PRESSURE_HIGH）：并发减半（至少 1）；
    - 正常水位：返回配置上限 cap。
    """
    if not _in_container():
        return max(1, int(cap))
    cap = max(1, int(cap))
    p = memory_pressure()
    if p >= PRESSURE_CRITICAL:
        return 1
    if p >= PRESSURE_HIGH:
        return max(1, cap // 2)
    return cap


def wait_for_headroom(timeout: float | None = None,
                      target_pressure: float | None = None,
                      reason: str = "") -> bool:
    """内存高水位时阻塞等待回落（仅容器内生效；本地直接返回 True）。"""
    if not _in_container():
        return True
    timeout = WAIT_HEADROOM_SEC if timeout is None else float(timeout)
    target = PRESSURE_HIGH if target_pressure is None else float(target_pressure)
    if memory_pressure() < target:
        return True
    if reason:
        logger.info(f"[mem-guard] {reason}（水位 {memory_pressure():.0%}，等待回落至 {target:.0%}，最长 {timeout:.0f}s）")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(1.0)
        if memory_pressure() < target:
            return True
    logger.warning(f"[mem-guard] 等待内存回落超时（{timeout:.0f}s，当前 {memory_pressure():.0%}）")
    return False
