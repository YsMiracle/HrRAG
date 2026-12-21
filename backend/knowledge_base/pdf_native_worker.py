"""fitz/PyMuPDF 原生操作子进程隔离 worker（防 SIGSEGV 拖垮主服务）

背景
----
生产容器多次以退出码 139（SIGSEGV）崩溃：fitz（PyMuPDF 的 MuPDF C 库）在解析
损坏 PDF 的内部流（日志「Failed to open stream」）时触发非法内存访问，操作系统
直接 kill 整个 Python 进程——**try/except 无法捕获原生层段错误**，任何 Python
级兜底都救不了主服务。此外 MuPDF 并非线程安全，page_image_service 的线程池并发
fitz 渲染存在竞态崩溃风险。

方案
----
将所有 API 主进程内的 fitz 调用（页面渲染、文本行提取、页数探测）委托给一个
常驻子进程执行：
- 原生崩溃只会终止子进程；client 检测到 EOF/超时后自动重建 worker 并返回 None
  （上层将图片 URL 置空），主问答/构建流程绝不中断；
- 所有请求经全局锁串行进入单一 worker，同时消除线程池并发 fitz 的线程安全问题；
- 连续崩溃达到阈值后进入冷却期，期间快速返回 None，避免崩溃风暴。

协议（stdin/stdout 连续 pickle 流）
----------------------------------
请求: {"op": str, "args": tuple}
响应: {"ok": True, "result": Any}  或  {"ok": False, "error": str}
EOF（worker 死亡）由 reader 线程以 None 哨兵通知 client。

支持的 op：
- "render_page" (pdf_bytes, page_num, dpi) -> jpeg bytes | None（含旋转页扶正）
- "page_lines"  (pdf_bytes, page_num)      -> (lines, w, h) | None（健康文本层行坐标）
- "page_count"  (path_or_bytes,)           -> int | None
- "ping"        ()                         -> True
"""
from __future__ import annotations

import logging
import pickle
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_WORKER_PATH = Path(__file__).resolve()
_BACKEND_DIR = _WORKER_PATH.parent.parent

# ── client 侧状态（全部由 _LOCK 保护）──
_LOCK = threading.Lock()
_proc: subprocess.Popen | None = None
_resp_q: queue.Queue | None = None
_consecutive_crashes = 0
_last_crash_ts = 0.0

_COOLDOWN_MAX_CRASHES = 5      # 连续崩溃达到该次数进入冷却
_COOLDOWN_SECONDS = 120.0      # 冷却期内快速返回 None（不拉起子进程）
_DEFAULT_TIMEOUT = 60.0        # 单次 op 默认超时（渲染大扫描页留足余量）


# ══════════════════════════ client 侧 ══════════════════════════

def _spawn_worker_locked() -> bool:
    """拉起新 worker 子进程（调用方须持有 _LOCK）。成功返回 True。"""
    global _proc, _resp_q
    try:
        q: queue.Queue = queue.Queue(maxsize=64)
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", str(_WORKER_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # MuPDF 原生警告直接丢弃，避免管道塞满死锁
            cwd=str(_BACKEND_DIR),
        )
        _resp_q = q
        _proc = proc
        t = threading.Thread(
            target=_reader_loop, args=(proc, q),
            name="pdf-worker-reader", daemon=True)
        t.start()
        return True
    except Exception as e:
        logger.error(f"[pdf-worker] 子进程拉起失败（图片 URL 将置空）: {e}")
        _proc = None
        _resp_q = None
        return False


def _reader_loop(proc: subprocess.Popen, q: queue.Queue) -> None:
    """持续从 worker stdout 反序列化响应入队；EOF/异常时投递 None 哨兵。"""
    try:
        while True:
            obj = pickle.load(proc.stdout)
            q.put(obj)
    except Exception:
        pass
    finally:
        try:
            q.put(None)  # worker 死亡哨兵
        except Exception:
            pass
        try:
            proc.stdout.close()
        except Exception:
            pass


def _kill_worker_locked() -> None:
    """终止并回收当前 worker（调用方须持有 _LOCK）。"""
    global _proc, _resp_q
    proc = _proc
    _proc = None
    _resp_q = None
    if proc is None:
        return
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def _record_crash_locked(reason: str) -> None:
    global _consecutive_crashes, _last_crash_ts
    _consecutive_crashes += 1
    _last_crash_ts = time.time()
    logger.warning(
        f"[pdf-worker] 子进程异常（{reason}），连续第 {_consecutive_crashes} 次；"
        "本次结果置空，将在下次调用时自动重建")


def run_pdf_op(op: str, args: tuple = (), timeout: float | None = None):
    """在隔离子进程中执行一次 fitz 操作；任何异常/崩溃/超时均返回 None。

        上层约定：None 即「失败，URL/结果置空」，绝不抛出、绝不阻塞主流程。
    崩溃后自动重建 worker 并重试一次；连续崩溃过多时进入冷却期快速失败。
    """
    global _consecutive_crashes
    to = float(timeout or _DEFAULT_TIMEOUT)
    with _LOCK:
        # 冷却期：连续崩溃过多，暂停拉起子进程，快速返回 None
        if _consecutive_crashes >= _COOLDOWN_MAX_CRASHES:
            if time.time() - _last_crash_ts < _COOLDOWN_SECONDS:
                logger.warning(
                    f"[pdf-worker] 冷却期内（连续崩溃 {_consecutive_crashes} 次），"
                    f"op={op} 直接置空")
                return None
            _consecutive_crashes = 0  # 冷却结束，重新给机会

        for attempt in (1, 2):
            # 1) 确保 worker 存活
            if _proc is None or _proc.poll() is not None:
                if _proc is not None:
                    _record_crash_locked(f"worker 已退出 rc={_proc.returncode}")
                    _kill_worker_locked()
                if not _spawn_worker_locked():
                    return None
            # 2) 发送请求
            try:
                payload = pickle.dumps({"op": op, "args": tuple(args)})
                _proc.stdin.write(payload)
                _proc.stdin.flush()
            except Exception as e:
                _record_crash_locked(f"请求写入失败: {e}")
                _kill_worker_locked()
                continue
            # 3) 等待响应
            try:
                item = _resp_q.get(timeout=to)
            except queue.Empty:
                _record_crash_locked(f"响应超时 {to:.0f}s")
                _kill_worker_locked()
                continue
            if item is None:
                # EOF 哨兵：worker 进程死亡（极可能是 fitz 原生 SIGSEGV）
                rc = _proc.poll() if _proc is not None else None
                _record_crash_locked(f"worker 进程死亡 rc={rc}（疑似原生段错误）")
                _kill_worker_locked()
                continue
            if item.get("ok"):
                _consecutive_crashes = 0
                return item.get("result")
            # worker 内 Python 级异常（如 FileDataError）：非崩溃，不重试
            logger.warning(f"[pdf-worker] op={op} 失败: {item.get('error')}")
            return None
        return None


# ══════════════════════════ worker 侧 ══════════════════════════

def _op_render_page(pdf_bytes: bytes, page_num: int, dpi: int = 150):
    """渲染 PDF 指定页为 JPEG 字节（含旋转页扶正，与旧进程内实现口径一致）。"""
    import fitz
    try:
        from .pdf_orientation import apply_upright_rotation  # 作为包导入时
    except ImportError:
        from pdf_orientation import apply_upright_rotation  # 作为脚本运行时
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total = len(doc)
        idx = int(page_num) - 1
        if idx < 0 or idx >= total:
            return None
        page = doc[idx]
        apply_upright_rotation(page)
        pix = page.get_pixmap(dpi=int(dpi))
        return pix.tobytes("jpeg")
    finally:
        doc.close()


import re as _re
import unicodedata as _unicodedata

# 与 page_image_service._norm_text 同口径（worker 独立进程内复制，避免拉起整包依赖）
_NORM_KEEP_RE = _re.compile(r"[^0-9A-Za-z\u4e00-\u9fff%]+")
_CJK_RE = _re.compile(r"[一-鿿]")


def _norm_text(s: str) -> str:
    return _NORM_KEEP_RE.sub("", _unicodedata.normalize("NFKC", s or "")).lower()


def _op_page_lines(pdf_bytes: bytes, page_num: int):
    """提取 PDF 页健康文本层行坐标；乱码/扫描版返回 None（与旧实现口径一致）。"""
    import fitz
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        idx = int(page_num) - 1
        if idx < 0 or idx >= len(doc):
            return None
        page = doc[idx]
        rect = page.rect
        lines = []
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for ln in block.get("lines", []):
                txt = "".join(sp.get("text", "") for sp in ln.get("spans", []))
                n = _norm_text(txt)
                if n:
                    lines.append((n, tuple(ln["bbox"])))
        if not lines:
            return None
        cjk = sum(1 for n, _ in lines if _CJK_RE.search(n))
        if cjk / len(lines) < 0.5:
            return None
        return (lines, float(rect.width), float(rect.height))
    finally:
        doc.close()


def _op_page_count(src):
    """探测 PDF 页数：src 为本地路径 str 或 PDF bytes；失败返回 None。"""
    import fitz
    if isinstance(src, (bytes, bytearray)):
        doc = fitz.open(stream=bytes(src), filetype="pdf")
    else:
        doc = fitz.open(str(src))
    try:
        return len(doc)
    finally:
        doc.close()


def _dispatch(op: str, args: tuple):
    if op == "render_page":
        return _op_render_page(*args)
    if op == "page_lines":
        return _op_page_lines(*args)
    if op == "page_count":
        return _op_page_count(*args)
    if op == "ping":
        return True
    raise ValueError(f"unknown op: {op!r}")


def _worker_main() -> None:
    """worker 主循环：stdin 连续 pickle 请求 → stdout 连续 pickle 响应。"""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    # 抑制 MuPDF 非致命原生告警噪声（stderr 已 DEVNULL，双保险）
    try:
        import fitz
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
    while True:
        try:
            req = pickle.load(stdin)
        except Exception:
            break  # EOF / 协议损坏 → 退出，client 侧感知后重建
        op = req.get("op")
        args = req.get("args") or ()
        try:
            resp = {"ok": True, "result": _dispatch(op, args)}
        except BaseException as e:  # 捕获 Python 级异常回传（原生崩溃则进程直接死）
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        try:
            pickle.dump(resp, stdout)
            stdout.flush()
        except Exception:
            break


if __name__ == "__main__":
    _worker_main()
