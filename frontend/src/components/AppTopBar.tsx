import { useEffect, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { clearAuth, getStoredUser } from '../auth';
import { useTheme } from '../hooks/useTheme';
import {
  IconChat,
  IconBook,
  IconGraph,
  IconChart,
  IconGear,
  IconQuestion,
  IconSun,
  IconMoon,
  IconLogout,
  IconLogo,
} from './icons';

/** 顶栏导航项 */
const NAV_ITEMS = [
  { path: '/chat', label: '问答', Icon: IconChat },
  { path: '/kb', label: '知识库', Icon: IconBook },
  { path: '/graph', label: '图谱', Icon: IconGraph },
  { path: '/eval', label: '评测', Icon: IconChart },
  { path: '/admin', label: '管理', Icon: IconGear, adminOnly: true },
  { path: '/help', label: '手册', Icon: IconQuestion },
];

function pad(n: number) {
  return n < 10 ? `0${n}` : `${n}`;
}

function formatClock(d: Date) {
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export interface AppTopBarProps {
  /** 自定义退出逻辑；默认清空登录态并跳转 /login */
  onLogout?: () => void;
  /** 品牌名，默认 Epistis */
  brand?: string;
}

/**
 * 全站共享顶栏（参照 cosmos 风格）：
 * 左侧斜切品牌板 + 分段导航 pill；右侧状态胶囊、实时时钟、分段主题开关、用户 chip。
 */
export default function AppTopBar({ onLogout, brand = 'Epistis' }: AppTopBarProps) {
  const navigate = useNavigate();
  const location = useLocation();
  const [theme, toggleTheme] = useTheme();
  const user = getStoredUser();
  const [now, setNow] = useState(() => formatClock(new Date()));

  useEffect(() => {
    const timer = window.setInterval(() => setNow(formatClock(new Date())), 1000);
    return () => window.clearInterval(timer);
  }, []);

  const handleLogout = () => {
    if (onLogout) return onLogout();
    clearAuth();
    navigate('/login');
  };

  const initial = (user?.username || 'U').charAt(0).toUpperCase();

  return (
    <header className="app-topbar">
      <div className="topbar-brand">
        <div className="topbar-brand-inner">
          <span className="topbar-brand-mark">
            <IconLogo size={20} />
          </span>
          <span className="topbar-brand-name">{brand}</span>
        </div>
      </div>

      <nav className="topbar-nav">
        {NAV_ITEMS.filter((it) => !it.adminOnly || user?.role === 'admin').map((it) => {
          const active =
            location.pathname === it.path || location.pathname.startsWith(`${it.path}/`);
          return (
            <button
              key={it.path}
              className={`topbar-nav-item ${active ? 'active' : ''}`}
              onClick={() => navigate(it.path)}
              title={it.label}
            >
              <it.Icon size={16} />
              <span>{it.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="topbar-right">
        <span className="topbar-status">
          <span className="topbar-status-dot" />
          <span>服务正常</span>
        </span>

        <span className="topbar-clock">{now}</span>

        <div className="theme-switch">
          <button
            className={`theme-switch-btn ${theme === 'dark' ? 'active' : ''}`}
            onClick={() => theme !== 'dark' && toggleTheme()}
            title="深色模式"
          >
            <IconMoon size={15} />
          </button>
          <button
            className={`theme-switch-btn ${theme === 'light' ? 'active' : ''}`}
            onClick={() => theme !== 'light' && toggleTheme()}
            title="浅色模式"
          >
            <IconSun size={15} />
          </button>
        </div>

        <div className="topbar-user">
          <span className="topbar-avatar">{initial}</span>
          <span className="topbar-user-name">{user?.username}</span>
          <button className="topbar-icon-btn" onClick={handleLogout} title="退出登录">
            <IconLogout size={16} />
          </button>
        </div>
      </div>
    </header>
  );
}
