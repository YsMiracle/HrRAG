"""PDF 页面朝向检测与扶正渲染（旋转页统一处理）

背景
----
部分国标源文件把横排表格旋转 90° 画在竖版页面上，且**不带 /Rotate 标记**
（如 GB/T 10823-2009 p.5-p.8：/Rotate=0 但文本行方向 99% 为垂直）。
此类页面若按原朝向送 VLM，表格解析会大面积丢列/表头错乱/续表表头混入数据行；
溯源渲染也会得到横躺图片。本模块按文本行方向（以文字长度加权）统计判定页面
朝向，给出统一的「补充顺时针旋转度数」，供各渲染点（vlm_parser 的 VLM 输入图、
page_image_service 的溯源渲染/OCR 高亮）一致地扶正页面。

判定与映射（/Rotate 语义 = 顺时针度数，与 PDF 规范一致）
--------------------------------------------------------
- 垂直方向占比 >0.5 → 旋转页：
  主导 dir=(0,-1)（屏幕上从下往上读）→ 补顺时针 90°；
  主导 dir=(0,+1)（屏幕上从上往下读）→ 补顺时针 270°；
- 水平主导但 dir=(-1,0)（倒置）占比 >0.5 → 补 180°；
- 其余 → 0（正常页）。
无文本层的纯扫描页无方向信息可判，返回 0（调用方保持原朝向，交由 VLM 自行识别）。
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def page_upright_rotation(page) -> int:
    """返回扶正页面正文所需的补充顺时针旋转度数（0/90/180/270）。

    以文本长度加权统计行方向，对页眉/印章/边注等少量异向文字鲁棒。
    只读检测，不修改 page 状态。
    """
    weights = {"H": 0, "H180": 0, "Vdown": 0, "Vup": 0}
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return 0
    for block in blocks:
        for line in block.get("lines", []):
            txt = "".join(s.get("text", "") for s in line.get("spans", []))
            n = len(txt.strip())
            if not n:
                continue
            dx, dy = line.get("dir", (1, 0))
            if abs(dx) >= abs(dy):
                weights["H" if dx > 0 else "H180"] += n
            else:
                weights["Vdown" if dy > 0 else "Vup"] += n
    total = sum(weights.values())
    if not total:
        return 0
    vert = (weights["Vdown"] + weights["Vup"]) / total
    if vert > 0.5:
        return 90 if weights["Vup"] >= weights["Vdown"] else 270
    if weights["H180"] / total > 0.5:
        return 180
    return 0


def apply_upright_rotation(page) -> int:
    """检测并就地对 page 应用扶正旋转，返回实际补充的顺时针度数（0=未旋转）。

    调用后再 get_pixmap 即为正立图片（page.rect 宽高自动互换）。
    set_rotation 仅改内存中的 /Rotate，不落盘、不影响源文件。
    """
    add = page_upright_rotation(page)
    if add:
        page.set_rotation((page.rotation + add) % 360)
        logger.info(
            f"  旋转页 p.{page.number + 1}：检出正文旋转，补顺时针 {add}° 扶正后渲染")
    return add
