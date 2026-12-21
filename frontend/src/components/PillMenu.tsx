// ── 输入栏圆形收起式选择器 ───────────────────────────────────────────────────
// 鼠标不点击时收起为圆形图标按钮（视觉与发送/停止/排队圆形按钮一致），
// 点击后向上弹出选项菜单，选中或点击外部区域自动收起。
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { IconCheck } from './icons';

export interface PillMenuOption {
  value: string;
  /** 选项主文案 */
  label: string;
  /** 次要说明（如 Embedding 模型、模式简介） */
  hint?: string;
  disabled?: boolean;
}

interface PillMenuProps {
  /** 圆形按钮内显示的图标 */
  icon: ReactNode;
  /** 弹出菜单标题（知识库 / 回答模式 / 回答模型） */
  title: string;
  /** 圆形按钮 hover 提示（应包含当前选中项） */
  buttonTitle: string;
  value: string;
  options: PillMenuOption[];
  onChange: (value: string) => void;
  disabled?: boolean;
}

export default function PillMenu({ icon, title, buttonTitle, value, options, onChange, disabled }: PillMenuProps) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  // 点击菜单外部区域时收起
  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', onDocDown);
    return () => document.removeEventListener('mousedown', onDocDown);
  }, [open]);

  // 禁用时强制收起（如发送中禁用的模式选择器）
  useEffect(() => {
    if (disabled && open) setOpen(false);
  }, [disabled, open]);

  return (
    <div className="composer-pill-wrap" ref={wrapRef}>
      <button
        type="button"
        className={`pill-round-btn ${open ? 'active' : ''}`}
        title={buttonTitle}
        aria-label={title}
        disabled={disabled}
        onClick={() => setOpen((v) => !v)}
      >
        {icon}
      </button>
      {open && (
        <div className="pill-menu-pop" role="menu" aria-label={title}>
          <div className="pill-menu-title">{title}</div>
          <div className="pill-menu-list">
            {options.map((opt) => (
              <button
                key={opt.value || '__default__'}
                type="button"
                role="menuitem"
                className={`pill-menu-item ${opt.value === value ? 'selected' : ''}`}
                disabled={opt.disabled}
                onClick={() => { onChange(opt.value); setOpen(false); }}
              >
                <span className="pill-menu-item-text">
                  <span className="pill-menu-item-label" title={opt.label}>{opt.label}</span>
                  {opt.hint && <span className="pill-menu-item-hint" title={opt.hint}>{opt.hint}</span>}
                </span>
                {opt.value === value && (
                  <span className="pill-menu-check"><IconCheck size={13} /></span>
                )}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
