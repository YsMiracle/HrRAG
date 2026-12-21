import { useCallback, useEffect, useRef, useState, type MouseEvent as ReactMouseEvent } from 'react';

/**
 * 可折叠 + 可拖拽调整宽度的面板 Hook。
 *
 * 用于主模块（Chat）与图谱模块（GraphRAG）的历史对话列表、溯源信息面板，
 * 保证两个模块的展开/收起与拖动调宽行为一致。
 *
 * - width：当前宽度（px），受 min/max 约束
 * - collapsed：是否折叠（折叠时面板宽度归零，仅保留拖拽手柄作为展开入口）
 * - dragging：是否正在拖拽（供 UI 高亮手柄）
 * - startResize：绑定到拖拽手柄的 onMouseDown
 * - 宽度与折叠状态可持久化到 localStorage（传入 widthKey / collapsedKey）
 */

interface ResizablePanelOptions {
  /** 初始宽度（px） */
  initialWidth: number;
  /** 最小宽度（px） */
  min: number;
  /** 最大宽度（px） */
  max: number;
  /** 拖拽方向：'ltr' 面板在左侧（鼠标右移增大）；'rtl' 面板在右侧（鼠标左移增大） */
  direction?: 'ltr' | 'rtl';
  /** localStorage 键：持久化宽度 */
  widthKey?: string;
  /** localStorage 键：持久化折叠状态 */
  collapsedKey?: string;
}

export interface ResizablePanel {
  width: number;
  collapsed: boolean;
  dragging: boolean;
  setCollapsed: (v: boolean) => void;
  toggleCollapsed: () => void;
  startResize: (e: ReactMouseEvent) => void;
}

function readWidth(key: string | undefined, fallback: number, min: number, max: number): number {
  if (!key) return fallback;
  try {
    const n = parseInt(localStorage.getItem(key) ?? '', 10);
    return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
  } catch {
    return fallback;
  }
}

function readCollapsed(key: string | undefined, fallback: boolean): boolean {
  if (!key) return fallback;
  try {
    const v = localStorage.getItem(key);
    return v == null ? fallback : v === '1';
  } catch {
    return fallback;
  }
}

export function useResizablePanel({
  initialWidth,
  min,
  max,
  direction = 'ltr',
  widthKey,
  collapsedKey,
}: ResizablePanelOptions): ResizablePanel {
  const [width, setWidth] = useState<number>(() => readWidth(widthKey, initialWidth, min, max));
  const [collapsed, setCollapsedState] = useState<boolean>(() => readCollapsed(collapsedKey, false));
  const [dragging, setDragging] = useState(false);

  // 用 ref 保存最新宽度，供拖拽闭包读取，避免 startResize 频繁重建
  const widthRef = useRef(width);
  widthRef.current = width;

  // 持久化宽度
  useEffect(() => {
    if (!widthKey) return;
    try { localStorage.setItem(widthKey, String(width)); } catch { /* ignore */ }
  }, [width, widthKey]);

  const setCollapsed = useCallback((v: boolean) => {
    setCollapsedState(v);
    if (collapsedKey) {
      try { localStorage.setItem(collapsedKey, v ? '1' : '0'); } catch { /* ignore */ }
    }
  }, [collapsedKey]);

  const toggleCollapsed = useCallback(() => {
    setCollapsedState((prev) => {
      const next = !prev;
      if (collapsedKey) {
        try { localStorage.setItem(collapsedKey, next ? '1' : '0'); } catch { /* ignore */ }
      }
      return next;
    });
  }, [collapsedKey]);

  const startResize = useCallback((e: ReactMouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = widthRef.current;
    setDragging(true);

    const prevUserSelect = document.body.style.userSelect;
    const prevCursor = document.body.style.cursor;
    document.body.style.userSelect = 'none';
    document.body.style.cursor = 'col-resize';

    const onMove = (ev: MouseEvent) => {
      const dx = ev.clientX - startX;
      const delta = direction === 'ltr' ? dx : -dx;
      setWidth(Math.min(max, Math.max(min, startW + delta)));
    };
    const onUp = () => {
      setDragging(false);
      document.body.style.userSelect = prevUserSelect;
      document.body.style.cursor = prevCursor;
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  }, [direction, min, max]);

  return { width, collapsed, dragging, setCollapsed, toggleCollapsed, startResize };
}
