import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { login } from '../api';
import { saveAuth } from '../auth';
import { useTheme } from '../hooks/useTheme';
import { IconSun, IconMoon, IconLogo } from '../components/icons';

/**
 * 登录页（本地账号密码登录）
 *
 * 账号密码提交后端 /api/auth/login 验证，签发本系统 JWT。
 * 首次启动自动创建 admin/admin123、demo/demo123（可通过环境变量覆盖初始密码）。
 */
export default function Login() {
  const navigate = useNavigate();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [theme, toggleTheme] = useTheme();

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const res = await login(username, password);
      saveAuth(res.access_token, res.user);
      navigate('/chat');
    } catch (err) {
      setError(err instanceof Error ? err.message : '登录失败');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="login-page">
      <div className="login-theme-area">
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
      </div>
      <div className="login-card">
        <div className="login-brand">
          <span className="login-brand-mark"><IconLogo size={26} /></span>
          <span className="login-brand-name">Epistis</span>
        </div>
        <h1>欢迎回来</h1>
        <p>面向非结构化工业用品文档的知识库问答系统</p>
        {error && <div className="login-error">{error}</div>}
        <form onSubmit={handleSubmit}>
          <label>用户名</label>
          <input
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="请输入用户名"
            autoFocus
            required
          />
          <label>密码</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="请输入密码"
            required
          />
          <button type="submit" disabled={loading}>
            {loading ? '登录中...' : '登录'}
          </button>
        </form>
        <p className="login-hint">
          使用本地账号密码登录（首次启动默认账号 admin/admin123、demo/demo123）。
        </p>
      </div>
    </div>
  );
}