import type { User } from './api';

const TOKEN_KEY = 'hrrag_token';
const USER_KEY = 'hrrag_user';

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser(): User | null {
  const raw = localStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function saveAuth(token: string, user: User) {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuth() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
  // 登出同时清除会话级知识库选择（键与 kbStore.ts 的 KB_SESSION_KEY 保持一致），
  // 重新登录后回落到系统默认知识库
  try { sessionStorage.removeItem('hrrag_kb_session'); } catch { /* ignore */ }
}
