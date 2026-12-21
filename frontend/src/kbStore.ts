// ── 会话级「当前知识库」全局存储 ─────────────────────────────────────────────
// 设计要点：
// 1. 知识库选择不是全局配置：服务端「活跃库」仅作为系统设置里的**默认知识库**；
// 2. 每个用户可在会话内自由切换当前知识库（问答输入栏 / 知识库页均可切换），
//    选择保存在 sessionStorage 中，刷新页面不丢失；退出登录（clearAuth）后清除，
//    重新登录回落到系统默认库；
// 3. 全站统一：Chat（HrRAG/融合模式）、知识库页召回测试等查询域都读取本 store，
//    保证「当前知识库」在应用内只有一个来源；
// 4. currentKbId === '' 表示「跟随默认库」：请求不携带 kb_id，由后端按默认活跃库处理。
import { useSyncExternalStore } from 'react';
import { listKbRegistry, type KbEntry } from './api';

/** sessionStorage 键：与 auth.ts clearAuth 中的清除逻辑保持一致 */
export const KB_SESSION_KEY = 'hrrag_kb_session';

let currentKbId = '';          // 会话选择的知识库 ID；'' = 跟随默认库
let defaultKbId = '';          // 系统默认（服务端活跃）知识库 ID
let kbList: KbEntry[] = [];    // 知识库列表快照
let loadedToken = '';          // 列表拉取时使用的 token（换人/重新登录自动重置）
let listPromise: Promise<void> | null = null;

const listeners = new Set<() => void>();

function emit() {
  listeners.forEach((fn) => fn());
}

function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

// 模块加载时恢复会话选择（刷新页面不丢失）
try {
  currentKbId = sessionStorage.getItem(KB_SESSION_KEY) || '';
} catch { /* 隐私模式等场景忽略 */ }

export function getCurrentKbId(): string { return currentKbId; }
export function getDefaultKbId(): string { return defaultKbId; }
export function getKbList(): KbEntry[] { return kbList; }
/** 实际生效的知识库 ID（会话选择优先，否则默认库；均为空时返回 '' 交后端兜底） */
export function getEffectiveKbId(): string { return currentKbId || defaultKbId; }

/** 用注册表数据刷新快照（知识库页加载列表后同步调用，保持全站列表新鲜）
 *
 * degraded: 后端 KV 不可用时返回的「种子降级快照」标记（仅含内置库，可能缺失
 *   用户创建库）。为 true 时直接忽略本次应用，保持既有快照与会话选择，避免把
 *   用户手动切换的库误重置回默认库。
 */
let shrinkGuardKbId = '';  // 上一轮因列表收缩而暂缓回落的会话库 ID（防瞬态重置）

export function applyKbRegistry(kbs: KbEntry[], active: string, degraded = false) {
  if (degraded && kbList.length > 0 && defaultKbId) {
    // 降级快照不代表真实列表：已有健康快照时跳过应用，等待下一次完整刷新；
    // 但快照为空（首拉失败/登录即降级）时必须应用种子列表，否则默认库永久为空
    // → wikiKbId='' → 构建 Wiki 按钮禁用、Wiki 轮询不启动
    return;
  }
  const prevList = kbList;
  const prevHadCurrent = currentKbId ? prevList.some((k) => k.id === currentKbId) : false;
  kbList = kbs || [];
  defaultKbId = active || '';

  if (currentKbId && !kbList.some((k) => k.id === currentKbId)) {
    // 会话库在新列表中缺失：区分「真删除」与「瞬态收缩」。
    // 若上一快照含有该库且本次列表规模收缩 → 判为瞬态（并发刷新/边缘降级），
    // 暂缓一轮回落并标记观察；连续两轮都缺失（或非收缩的真删除）才回落默认库。
    const shrinking = prevHadCurrent && kbList.length < prevList.length;
    if (shrinking && shrinkGuardKbId !== currentKbId) {
      shrinkGuardKbId = currentKbId;   // 本轮暂缓，标记观察
    } else {
      shrinkGuardKbId = '';
      currentKbId = '';
      try { sessionStorage.removeItem(KB_SESSION_KEY); } catch { /* ignore */ }
    }
  } else {
    shrinkGuardKbId = '';   // 会话库仍在列表中，清除观察标记
  }
  emit();
}

/** 初始化（幂等）：拉取知识库列表与默认库；token 变化（重新登录）时先重置会话选择。
 *  首次加载（loadedToken 为空）不重置：模块加载时已从 sessionStorage 恢复会话选择，
 *  保证「刷新页面不丢失」；仅同一页面会话内换 token（重新登录）才清空。 */
export function initKbStore(token: string): Promise<void> {
  if (token && loadedToken && token !== loadedToken) {
    resetKbStore();
  }
  if (token) loadedToken = token;
  if (!listPromise) {
    listPromise = listKbRegistry(token)
      .then((d) => {
        applyKbRegistry(d.kbs ?? [], d.active ?? '', d.degraded ?? false);
        // 降级快照不代表真实列表：清空 promise 允许下次重试拉取完整列表
        if (d.degraded) listPromise = null;
      })
      .catch(() => { listPromise = null; }); // 失败允许下次重试
  }
  return listPromise;
}

/** 强制重新拉取列表/默认库（保留会话选择），用于从管理页返回等需要刷新的场景 */
export function reloadKbStore(token: string): Promise<void> {
  listPromise = null;
  return initKbStore(token);
}

/** 切换当前会话知识库；'' = 回到「跟随默认库」 */
export function setCurrentKbId(kbId: string) {
  if (kbId === currentKbId) return;
  currentKbId = kbId;
  try {
    if (kbId) sessionStorage.setItem(KB_SESSION_KEY, kbId);
    else sessionStorage.removeItem(KB_SESSION_KEY);
  } catch { /* ignore */ }
  emit();
}

/** 登出时重置：清空会话选择与列表快照，下次登录重新初始化为默认库 */
export function resetKbStore() {
  currentKbId = '';
  defaultKbId = '';
  kbList = [];
  loadedToken = '';
  listPromise = null;
  try { sessionStorage.removeItem(KB_SESSION_KEY); } catch { /* ignore */ }
  emit();
}

// ── React Hooks（组件订阅 store，选择变化时全站同步重渲染）──────────────────

export function useCurrentKbId(): string {
  return useSyncExternalStore(subscribe, getCurrentKbId);
}

export function useDefaultKbId(): string {
  return useSyncExternalStore(subscribe, getDefaultKbId);
}

export function useKbList(): KbEntry[] {
  return useSyncExternalStore(subscribe, getKbList);
}
