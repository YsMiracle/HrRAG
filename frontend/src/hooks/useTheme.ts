import { useEffect, useState, useCallback, useRef } from 'react';

const THEME_STORAGE_KEY = 'epistis_theme';

export type Theme = 'dark' | 'light';

/**
 * 全局主题管理 Hook。
 * - 从 localStorage 初始化主题
 * - 设置 document.documentElement data-theme 属性
 * - 监听 storage 事件（跨标签页）和 themeChanged 自定义事件（同标签页）
 * - 返回 [theme, toggleTheme]
 */
export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    return (localStorage.getItem(THEME_STORAGE_KEY) as Theme) || 'light';
  });
  // 最新主题引用：toggle 在 updater 外读取当前值（避免闭包过期与 render 期派发）
  const themeRef = useRef(theme);
  useEffect(() => { themeRef.current = theme; }, [theme]);

  // 设置 data-theme 属性并持久化
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  // 跨标签页同步
  useEffect(() => {
    const handleStorage = (e: StorageEvent) => {
      if (e.key === THEME_STORAGE_KEY && e.newValue) {
        setTheme(e.newValue as Theme);
      }
    };
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, []);

  // 同标签页同步：其他页面切换主题时通过自定义事件通知
  useEffect(() => {
    const handleThemeChanged = (e: Event) => {
      const newTheme = (e as CustomEvent).detail?.theme;
      if (newTheme === 'dark' || newTheme === 'light') {
        setTheme(newTheme);
      }
    };
    window.addEventListener('themeChanged', handleThemeChanged);
    return () => window.removeEventListener('themeChanged', handleThemeChanged);
  }, []);

  const toggleTheme = useCallback(() => {
    // 事件派发必须在 setState updater 之外：updater 可能在其他组件渲染期执行，
    // 同步 dispatch 会触发别的组件 setState（React「render 期更新」警告）
    const next = themeRef.current === 'dark' ? 'light' : 'dark';
    themeRef.current = next;
    setTheme(next);
    window.dispatchEvent(new CustomEvent('themeChanged', { detail: { theme: next } }));
  }, []);

  return [theme, toggleTheme];
}

export { THEME_STORAGE_KEY };
