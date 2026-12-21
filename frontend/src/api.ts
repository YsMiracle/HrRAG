import { clearAuth, getToken } from './auth';

export interface User {
  id: number;
  username: string;
  role: string;
  /** 模型接入配置独立权限（admin 恒为 true） */
  can_config_model?: boolean;
}

// ── 全局 401 拦截：token 失效 → 清除本地态 → 跳转登录页 ──
// 防误伤：单个请求偶发 401（如流式问答被「停止」后触发的会话刷新竞态、后端瞬时
// 忙）若直接清态跳转，会表现为「网页强制刷新甚至退回登录页」。因此 401 时先用
// /auth/me 复核 token 是否真的失效：复核仍 401 才登出；网络异常/复核通过则保持登录态。
let _verifying401 = false;
if (typeof window !== 'undefined') {
  const _origFetch = window.fetch.bind(window);
  const _handle401 = async (url: string) => {
    if (_verifying401) return;
    // 复核接口自身或登录相关接口的 401 不再递归复核
    if (url.includes('/auth/me') || url.includes('/auth/login')) return;
    const tk = getToken();
    if (!tk) return; // 本地已无 token，交由路由守卫处理，无需在此跳转
    _verifying401 = true;
    try {
      const verify = await _origFetch(`${API}/auth/me`, {
        headers: { Authorization: `Bearer ${tk}` },
      });
      if (verify.status !== 401) return; // token 仍有效 → 判定为瞬时 401，不登出
      clearAuth();
      window.location.href = '/login';
    } catch {
      // 网络异常：无法确认 token 失效，保守保持登录态，避免误登出
    } finally {
      _verifying401 = false;
    }
  };
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const res = await _origFetch(input, init);
    if (res.status === 401) {
      const url =
        typeof input === 'string'
          ? input
          : input instanceof URL
            ? input.toString()
            : (input as Request).url;
      void _handle401(url);
    }
    return res;
  };
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface Message {
  id: string;
  role: string;
  content: string;
  layer?: string | null;
  confidence?: number | null;
  hit?: boolean | null;
  feedback?: string | null;
  evidence?: Record<string, unknown> | null;
  agentic_steps?: string[];
  enhanced?: boolean;
  created_at: string;
}

export interface Trace {
  message: Message & { evidence?: Record<string, unknown> | null };
  trace: {
    id: string;
    query: string;
    context: string;
    source: string;
    model: string;
    latency_ms?: number | null;
    created_at: string;
  } | null;
}

const API = '/api';

export async function fetchMe(token: string): Promise<User> {
  const res = await fetch(`${API}/auth/me`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取用户信息失败');
  return res.json();
}

function authHeaders(token: string): HeadersInit {
  return {
    'Content-Type': 'application/json; charset=utf-8',
    Authorization: `Bearer ${token}`,
  };
}

export async function login(username: string, password: string) {
  const res = await fetch(`${API}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || '登录失败');
  }
  return res.json() as Promise<{ access_token: string; user: User }>;
}

export async function getMe(token: string): Promise<User> {
  const res = await fetch(`${API}/auth/me`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('未登录');
  return res.json();
}

export async function listConversations(token: string, search?: string): Promise<Conversation[]> {
  const params = search ? `?search=${encodeURIComponent(search)}` : '';
  const res = await fetch(`${API}/conversations${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取对话列表失败');
  return res.json();
}

export async function createConversation(token: string, title?: string): Promise<Conversation> {
  const res = await fetch(`${API}/conversations`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error('创建对话失败');
  return res.json();
}

export async function getConversation(token: string, id: string): Promise<Conversation & { messages: Message[] }> {
  const res = await fetch(`${API}/conversations/${id}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取对话失败');
  return res.json();
}

export async function saveTraceLog(token: string, conversationId: string, content: string, messageId?: string) {
  await fetch(`${API}/conversations/trace-log`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ conversation_id: conversationId, content, message_id: messageId || null }),
  });
}

export interface TraceLogItem { message_id: string | null; content: string }

export async function getTraceLog(token: string, conversationId: string): Promise<{ logs: TraceLogItem[] }> {
  const res = await fetch(`${API}/conversations/trace-log/${conversationId}`, { headers: authHeaders(token) });
  if (!res.ok) return { logs: [] };
  return res.json();
}

export async function deleteTraceLogByMessage(token: string, messageId: string) {
  await fetch(`${API}/conversations/trace-log/by-message/${messageId}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  });
}

export async function deleteConversation(token: string, id: string): Promise<void> {
  const res = await fetch(`${API}/conversations/${id}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('删除对话失败');
}

export async function deleteMessagePair(token: string, conversationId: string, messageId: string): Promise<void> {
  const res = await fetch(`${API}/conversations/${conversationId}/messages/${messageId}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('删除消息失败');
}

export async function postFeedback(token: string, messageId: string, feedback: 'like' | 'dislike'): Promise<{ ok: boolean; feedback: string | null; cache_action: string }> {
  const res = await fetch(`${API}/conversations/messages/${messageId}/feedback`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ feedback }),
  });
  if (!res.ok) throw new Error('反馈失败');
  return res.json();
}

export async function getMessageTrace(token: string, messageId: string): Promise<Trace> {
  const res = await fetch(`${API}/messages/${messageId}/trace`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取溯源失败');
  return res.json();
}

/** 溯源图片高亮红框（页面百分比坐标 0-100） */
export interface HighlightBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** 零 VLM 高亮：后端用源 PDF 文本行坐标与 chunk 文本匹配，返回红框百分比坐标 */
export async function getPageHighlight(
  token: string,
  standardCode: string,
  pageNum: number,
  chunkText: string,
  kbId?: string,
): Promise<HighlightBox[]> {
  const res = await fetch(`${API}/kb/page-image/highlight`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({
      standard_code: standardCode,
      page_num: pageNum,
      chunk_text: chunkText,
      ...(kbId ? { kb_id: kbId } : {}),
    }),
  });
  if (!res.ok) throw new Error('高亮区域计算失败');
  const data = await res.json();
  return Array.isArray(data?.boxes) ? (data.boxes as HighlightBox[]) : [];
}

/** 重新签名历史溯源图片 URL（签名过期后前端 <img onerror> 自动刷新） */
export async function reSignPageImage(token: string, url: string): Promise<{ url: string; key: string }> {
  const res = await fetch(`${API}/kb/page-image/re-sign`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ url }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '重新签名图片 URL 失败');
  }
  return res.json();
}

// ────────────────── 知识库注册管理（多知识库独立存储）──────────────────────

/** 知识库条目：id 与 embed 模型不可改，仅名字可改 */
export interface KbEntry {
  id: string;
  name: string;
  embed_display: string;
  suffix: string;
  builtin?: boolean;
  active?: boolean;
  /** 知识库类别：standard_files（标准文件·国标切块）| brand_manual（品牌手册·专属 VLM 切块） */
  category?: string;
  /** 检索路由：引用其他库的指定文档（零数据搬运，问答时补充召回源库候选） */
  search_refs?: { kb_id: string; codes: string[] }[];
  created_at?: string;
  updated_at?: string;
}

export interface KbEmbedModel {
  display: string;
  id: string;
}

/** 文件类别（动态注册表）：内置 standard_files/brand_manual 不可删，自定义可增删改 */
export interface DocCategory {
  id: string;
  label: string;
  builtin: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface KbRegistryData {
  kbs: KbEntry[];
  active: string;
  embed_models: KbEmbedModel[];
  /** 动态类别注册表（后端 doc_categories.list_categories，含内置/自定义与展示名） */
  categories?: DocCategory[];
  /** 降级快照标记：后端 KV 不可用时列表回退为仅含内置库的种子列表（可能缺失用户库）。
   *  前端据此跳过应用，避免把会话选库误重置回默认库。 */
  degraded?: boolean;
}

/** 获取知识库列表（含活跃库标记与可选 Embedding 模型） */
export async function listKbRegistry(token: string): Promise<KbRegistryData> {
  const res = await fetch(`${API}/kb/registry`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取知识库列表失败');
  return res.json();
}

/** 获取当前活跃知识库 ID（网页问答跟随活跃库；失败时返回空串交由后端默认） */
export async function getActiveKbId(token: string): Promise<string> {
  try {
    const res = await fetch(`${API}/kb/registry/active`, { headers: authHeaders(token) });
    if (!res.ok) return '';
    const data = await res.json();
    return (data?.active as string) || '';
  } catch {
    return '';
  }
}

/** 新建知识库：后端在 PolarDB 统一建向量表后落注册表 */
export async function createKbRegistry(
  token: string,
  name: string,
  kbId: string,
  embedDisplay: string,
  category: string = 'standard_files',
): Promise<KbEntry> {
  const res = await fetch(`${API}/kb/registry`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ name, kb_id: kbId, embed_display: embedDisplay, category }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '新建知识库失败');
  }
  const data = await res.json();
  return data.kb as KbEntry;
}

/** 知识库改名（仅名字，ID 与 Embedding 模型不可变更） */
export async function renameKbRegistry(token: string, kbId: string, name: string): Promise<KbEntry> {
  const res = await fetch(`${API}/kb/registry/${encodeURIComponent(kbId)}`, {
    method: 'PATCH',
    headers: authHeaders(token),
    body: JSON.stringify({ name }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '知识库改名失败');
  }
  const data = await res.json();
  return data.kb as KbEntry;
}

/** 检索路由条目（GET 联表透出源库名；源库已删除时 kb_name 为空串） */
export interface KbSearchRef {
  kb_id: string;
  kb_name: string;
  codes: string[];
}

/** 获取知识库检索路由列表 */
export async function getKbSearchRefs(token: string, kbId: string): Promise<KbSearchRef[]> {
  const res = await fetch(`${API}/kb/registry/${encodeURIComponent(kbId)}/search-refs`, {
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '获取检索路由失败');
  }
  const data = await res.json();
  return (data?.refs as KbSearchRef[]) || [];
}

/** 整体替换知识库检索路由（同源库多条后端合并去重；校验失败抛 400 文案） */
export async function setKbSearchRefs(
  token: string,
  kbId: string,
  refs: { kb_id: string; codes: string[] }[],
): Promise<void> {
  const res = await fetch(`${API}/kb/registry/${encodeURIComponent(kbId)}/search-refs`, {
    method: 'PUT',
    headers: authHeaders(token),
    body: JSON.stringify({ refs }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '保存检索路由失败');
  }
}

/** 切换全局活跃知识库（同步 Embedding 模型并失效后端缓存） */
export async function setActiveKb(token: string, kbId: string): Promise<void> {
  const res = await fetch(`${API}/kb/registry/active`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ kb_id: kbId }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '切换知识库失败');
  }
}

export async function streamQuery(
  query: string,
  conversationId: string | null,
  token: string,
  onEvent: (ev: Record<string, unknown>) => void,
  llmModel?: string,
  signal?: AbortSignal,
  includePageImages?: boolean,
  kbId?: string,
  enableWikiRouting?: boolean,
  images?: string[],
) {
  const res = await fetch(`${API}/query/stream`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({
      query,
      conversation_id: conversationId,
      ...(llmModel ? { llm_model: llmModel } : {}),
      ...(includePageImages ? { include_page_images: true } : {}),
      ...(kbId ? { kb_id: kbId } : {}),
      // 缺省（undefined）跟随系统设置；显式 true/false 强制启用/关闭
      ...(enableWikiRouting === undefined ? {} : { enable_wiki_routing: enableWikiRouting }),
      // 用户上传图片（多模态问答）：压缩后的 data URI 列表
      ...(images && images.length ? { images } : {}),
    }),
    signal,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `请求失败 (${res.status})`);
  }

  if (!res.body) {
    throw new Error('响应体为空');
  }

  const reader = res.body.getReader();
  const dec = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += dec.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      // 兼容 'data: {...}' 与 'data:{...}' 两种 SSE 格式
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trimStart();
      if (payload === '[DONE]') continue;
      try {
        onEvent(JSON.parse(payload));
      } catch (parseErr) {
        console.warn('SSE 消息解析失败:', line, parseErr);
      }
    }
  }
  buffer += dec.decode(undefined, { stream: false });
  if (buffer.startsWith('data:')) {
    const payload = buffer.slice(5).trimStart();
    if (payload !== '[DONE]') {
      try {
        onEvent(JSON.parse(payload));
      } catch (parseErr) {
        console.warn('SSE 尾消息解析失败:', buffer, parseErr);
      }
    }
  }
}

/**
 * 通知后端「停止回答」：置位对应流的取消标志，令同步生成器尽快中止 LLM 生成，
 * 避免僵尸线程继续跑完整个回答。fire-and-forget，内部吞掉异常（含 401），绝不触发登出。
 */
export async function cancelStreamQuery(token: string, messageId: string): Promise<void> {
  if (!messageId) return;
  try {
    await fetch(`${API}/query/stream/cancel`, {
      method: 'POST',
      headers: authHeaders(token),
      body: JSON.stringify({ message_id: messageId }),
    });
  } catch {
    /* 忽略：取消请求失败不影响前端已中止的流 */
  }
}

// ────────────────── 图谱问答（GraphRAG）───────────────────────────────────

/** 创建图谱对话（后端自动加 [GraphRAG] 前缀，与主问答共用 Conversation 表） */
export async function createGraphConversation(
  token: string,
  title: string | null = null,
): Promise<Conversation> {
  const res = await fetch(`${API}/graph/conversations`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ title }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `创建图谱对话失败 (${res.status})`);
  }
  return res.json();
}

/** 图谱问答流式：逐条回调 SSE 事件（graph_hit / token / done / error） */
export async function streamGraphQuery(
  query: string,
  conversationId: string | null,
  token: string,
  onEvent: (ev: Record<string, unknown>) => void,
  model?: string,
  signal?: AbortSignal,
  images?: string[],
) {
  const res = await fetch(`${API}/graph/query/stream`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({
      query,
      conversation_id: conversationId,
      ...(model ? { model } : {}),
      // 用户上传图片（多模态问答）：压缩后的 data URI 列表
      ...(images && images.length ? { images } : {}),
    }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `请求失败 (${res.status})`);
  }
  if (!res.body) {
    throw new Error('响应体为空');
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder('utf-8');
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += dec.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trimStart();
      if (payload === '[DONE]') continue;
      try {
        onEvent(JSON.parse(payload));
      } catch (parseErr) {
        console.warn('图谱 SSE 消息解析失败:', line, parseErr);
      }
    }
  }
  buffer += dec.decode(undefined, { stream: false });
  if (buffer.startsWith('data:')) {
    const payload = buffer.slice(5).trimStart();
    if (payload !== '[DONE]') {
      try {
        onEvent(JSON.parse(payload));
      } catch (parseErr) {
        console.warn('图谱 SSE 尾消息解析失败:', buffer, parseErr);
      }
    }
  }
}

// ────────────────── 融合问答（文档 + 图谱双通道）──────────────────────────

/** 融合问答流式：文档检索 [D*] + 图谱检索 [G*] 双通道，单次 LLM 生成。
 *  逐条回调 SSE 事件（doc_hit / graph_hit / generating / token / done / error）。 */
export async function streamFusionQuery(
  query: string,
  conversationId: string | null,
  token: string,
  onEvent: (ev: Record<string, unknown>) => void,
  llmModel?: string,
  signal?: AbortSignal,
  includePageImages?: boolean,
  kbId?: string,
  enableWikiRouting?: boolean,
  images?: string[],
) {
  const res = await fetch(`${API}/query/fusion/stream`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({
      query,
      conversation_id: conversationId,
      ...(llmModel ? { llm_model: llmModel } : {}),
      ...(includePageImages ? { include_page_images: true } : {}),
      ...(kbId ? { kb_id: kbId } : {}),
      // 缺省（undefined）跟随系统设置；显式 true/false 强制启用/关闭
      ...(enableWikiRouting === undefined ? {} : { enable_wiki_routing: enableWikiRouting }),
      // 用户上传图片（多模态问答）：压缩后的 data URI 列表
      ...(images && images.length ? { images } : {}),
    }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `请求失败 (${res.status})`);
  }
  if (!res.body) {
    throw new Error('响应体为空');
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder('utf-8');
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += dec.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trimStart();
      if (payload === '[DONE]') continue;
      try {
        onEvent(JSON.parse(payload));
      } catch (parseErr) {
        console.warn('融合 SSE 消息解析失败:', line, parseErr);
      }
    }
  }
  buffer += dec.decode(undefined, { stream: false });
  if (buffer.startsWith('data:')) {
    const payload = buffer.slice(5).trimStart();
    if (payload !== '[DONE]') {
      try {
        onEvent(JSON.parse(payload));
      } catch (parseErr) {
        console.warn('融合 SSE 尾消息解析失败:', buffer, parseErr);
      }
    }
  }
}

// ────────────────── 管理员 API ───────────────────────────────────────────

export interface AdminUser {
  id: number;
  username: string;
  role: string;
  created_at: string;
  conversation_count: number;
  /** system admin（admin 等受保护账号）：权限锁定、禁止注销 */
  is_system_admin?: boolean;
  /** 模型接入配置独立权限（admin 恒为 true） */
  can_config_model?: boolean;
}

export interface AdminLog {
  id: string;
  user_id: number;
  username: string;
  message_id: string;
  query: string;
  answer: string;
  context: string;
  source: string;
  model: string;
  latency_ms?: number | null;
  feedback?: string | null;   // 用户反馈：'like' | 'dislike' | null
  created_at: string;
}

/** LLM 日志扩展筛选（时间范围/来源/反馈），列表、计数、导出、评测导入共用口径 */
export interface LogExtraFilters {
  start?: string;     // 起始日期 YYYY-MM-DD（北京时间，含当日）
  end?: string;       // 结束日期 YYYY-MM-DD（含当日）
  source?: string;    // ''=全部 / real=排除评测 / eval=仅评测 / 其他=精确匹配
  feedback?: string;  // ''=全部 / like / dislike / none
}

function applyLogExtraFilters(params: URLSearchParams, extra?: LogExtraFilters): void {
  if (!extra) return;
  if (extra.start) params.set('start', extra.start);
  if (extra.end) params.set('end', extra.end);
  // source 显式传空串=全部（导出接口默认 real，需显式覆盖）
  if (extra.source !== undefined) params.set('source', extra.source);
  if (extra.feedback) params.set('feedback', extra.feedback);
}

export interface AdminStats {
  total_users: number;
  total_conversations: number;
  total_messages: number;
  total_traces: number;
  avg_latency_ms?: number | null;
}

export async function listUsers(token: string): Promise<AdminUser[]> {
  const res = await fetch(`${API}/admin/users`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取用户列表失败');
  return res.json();
}

export async function createUser(
  token: string,
  username: string,
  password: string,
  role: string,
): Promise<AdminUser> {
  const res = await fetch(`${API}/admin/users`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ username, password, role }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '创建用户失败');
  }
  return res.json();
}

export async function deleteUser(token: string, userId: number): Promise<void> {
  const res = await fetch(`${API}/admin/users/${userId}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '删除用户失败');
  }
}

export async function resetPassword(
  token: string,
  userId: number,
  password: string,
): Promise<void> {
  const res = await fetch(`${API}/admin/users/${userId}/password`, {
    method: 'PATCH',
    headers: authHeaders(token),
    body: JSON.stringify({ password }),
  });
  if (!res.ok) throw new Error('重置密码失败');
}

export async function updateUserRole(
  token: string,
  userId: number,
  role: 'admin' | 'user',
): Promise<AdminUser> {
  const res = await fetch(`${API}/admin/users/${userId}/role`, {
    method: 'PATCH',
    headers: authHeaders(token),
    body: JSON.stringify({ role }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '修改角色失败');
  }
  return res.json();
}

export async function listLogs(
  token: string,
  page: number = 1,
  pageSize: number = 20,
  userId?: number,
  search?: string,
  extra?: LogExtraFilters,
): Promise<AdminLog[]> {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
  if (userId != null) params.set('user_id', String(userId));
  if (search && search.trim()) params.set('search', search.trim());
  applyLogExtraFilters(params, extra);
  const res = await fetch(`${API}/admin/logs?${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取日志失败');
  return res.json();
}

export async function getLogCount(
  token: string,
  userId?: number,
  search?: string,
  extra?: LogExtraFilters,
): Promise<number> {
  const params = new URLSearchParams();
  if (userId != null) params.set('user_id', String(userId));
  if (search && search.trim()) params.set('search', search.trim());
  applyLogExtraFilters(params, extra);
  const qs = params.toString();
  const res = await fetch(`${API}/admin/logs/count${qs ? `?${qs}` : ''}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取日志数量失败');
  const data = await res.json();
  return data.total;
}

/** 按用户指定条件导出 LLM 日志（questions=仅问题 / qa=完整问答；md/csv/json），触发浏览器下载 */
export async function exportLogs(
  token: string,
  opts: LogExtraFilters & {
    userId?: number;
    search?: string;
    mode: 'questions' | 'qa';
    format: 'md' | 'csv' | 'json';
    limit?: number;
    includeContext?: boolean;
  },
): Promise<void> {
  const params = new URLSearchParams({ mode: opts.mode, format: opts.format });
  if (opts.userId != null) params.set('user_id', String(opts.userId));
  if (opts.search && opts.search.trim()) params.set('search', opts.search.trim());
  if (opts.limit != null) params.set('limit', String(opts.limit));
  if (opts.includeContext != null) params.set('include_context', opts.includeContext ? 'true' : 'false');
  applyLogExtraFilters(params, opts);
  const res = await fetch(`${API}/admin/logs/export?${params}`, { headers: authHeaders(token) });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '导出日志失败');
  }
  // 优先使用后端 Content-Disposition 中的文件名
  const disp = res.headers.get('Content-Disposition') || '';
  const m = disp.match(/filename="?([^";]+)"?/);
  const fname = m ? m[1] : `llm_logs_${opts.mode}.${opts.format}`;
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fname;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export async function getStats(token: string): Promise<AdminStats> {
  const res = await fetch(`${API}/admin/stats`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取统计失败');
  return res.json();
}

/** 全员可读统计概览（非管理员的管理页「统计概览」使用） */
export async function getOverview(token: string): Promise<AdminStats> {
  const res = await fetch(`${API}/permissions/overview`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取统计概览失败');
  return res.json();
}

/** 管理员直接授予/收回某用户的「模型接入配置」独立权限 */
export async function updateUserModelConfig(
  token: string,
  userId: number,
  enabled: boolean,
): Promise<AdminUser> {
  const res = await fetch(`${API}/admin/users/${userId}/model-config`, {
    method: 'PATCH',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '修改模型配置权限失败');
  }
  return res.json();
}

// ────────────────── 权限申请 / 审批 API ──────────────────────────────────

export type PermissionKind = 'model_config' | 'admin';

export interface PermissionRequest {
  id: string;
  user_id: number;
  username: string;
  kind: PermissionKind;
  kind_label: string;
  reason: string;
  status: 'pending' | 'approved' | 'rejected';
  created_at: string;
  reviewed_at?: string | null;
  reviewed_by?: string | null;
  review_note?: string | null;
}

export interface PermissionMe {
  role: string;
  can_config_model: boolean;
  requests: PermissionRequest[];
}

export async function getMyPermissions(token: string): Promise<PermissionMe> {
  const res = await fetch(`${API}/permissions/me`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取权限信息失败');
  return res.json();
}

export async function createPermissionRequest(
  token: string,
  kind: PermissionKind,
  reason: string,
): Promise<PermissionRequest> {
  const res = await fetch(`${API}/permissions/requests`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ kind, reason }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '提交权限申请失败');
  }
  return res.json();
}

export async function listPermissionRequests(
  token: string,
  statusFilter?: 'pending' | 'approved' | 'rejected',
): Promise<PermissionRequest[]> {
  const qs = statusFilter ? `?status_filter=${statusFilter}` : '';
  const res = await fetch(`${API}/permissions/requests${qs}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取权限申请列表失败');
  return res.json();
}

export async function reviewPermissionRequest(
  token: string,
  requestId: string,
  approve: boolean,
  note: string = '',
): Promise<PermissionRequest> {
  const res = await fetch(`${API}/permissions/requests/${requestId}/review`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ approve, note }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '审批失败');
  }
  return res.json();
}

// ────────────────── 外部模型接入（供应商 + 类别绑定）API ─────────────────

export interface ModelProvider {
  id: string;
  name: string;
  type: string;
  type_label: string;
  api_base: string;
  api_base_internal?: string;
  api_key_masked: string;
  has_key: boolean;
}

export interface ModelBindingView {
  category: string;
  label: string;
  param: string;
  provider: string;          // 'internal' 或供应商 id
  provider_name: string;
  model: string;             // 模型 code（接入点 ID，实际请求 API 的 model 参数）
  display: string;           // 外部绑定配置的展示名（原始值，可为空）
  model_display: string;     // 解析后的友好名（展示名 > MODEL_NAMES > code）
  internal_model: string;
  internal_model_display: string;
  is_external: boolean;
}

export interface ModelProvidersView {
  providers: ModelProvider[];
  bindings: ModelBindingView[];
  presets: { type: string; label: string; api_base: string }[];
  categories: { category: string; label: string; param: string }[];
  warning?: string;
}

export interface ProviderTestResult {
  ok: boolean;
  latency_ms: number;
  provider: string;
  model: string;
  detail: string;
}

export async function getModelProviders(token: string): Promise<ModelProvidersView> {
  const res = await fetch(`${API}/admin/settings/model-providers`, { headers: authHeaders(token) });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '获取模型接入配置失败');
  }
  return res.json();
}

export async function upsertModelProvider(
  token: string,
  provider: { id?: string | null; name: string; type: string; api_base?: string; api_base_internal?: string; api_key?: string | null },
): Promise<ModelProvidersView> {
  const res = await fetch(`${API}/admin/settings/model-providers/provider`, {
    method: 'PUT',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify(provider),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '保存供应商失败');
  }
  return res.json();
}

export async function deleteModelProvider(token: string, providerId: string): Promise<ModelProvidersView> {
  const res = await fetch(`${API}/admin/settings/model-providers/provider/${providerId}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '删除供应商失败');
  }
  return res.json();
}

export async function updateModelBinding(
  token: string,
  category: string,
  provider: string,
  model: string,
  display: string = '',
): Promise<ModelProvidersView> {
  const res = await fetch(`${API}/admin/settings/model-providers/bindings`, {
    method: 'PUT',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ category, provider, model, display }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '保存类别绑定失败');
  }
  return res.json();
}

export async function testModelProvider(
  token: string,
  category: string,
  provider: string,
  model: string,
): Promise<ProviderTestResult> {
  const res = await fetch(`${API}/admin/settings/model-providers/test`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ category, provider, model }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '连通性测试失败');
  }
  return res.json();
}

export async function getImageEvidenceSetting(token: string): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/image-evidence`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取图片证据设置失败');
  const data = await res.json();
  return data.enabled;
}

export async function setImageEvidenceSetting(token: string, enabled: boolean): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/image-evidence`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw new Error('设置图片证据失败');
  const data = await res.json();
  return data.enabled;
}

// Wiki 路由检索组成：Top K 总槽位（≤10）＋标准槽位＋品牌槽位（独立可配）；互补槽 = Top K − 标准 − 品牌
export interface WikiRouteComposition { top_k: number; std_slots: number; brand_slots: number }

export async function getWikiRouteComposition(token: string): Promise<WikiRouteComposition> {
  const res = await fetch(`${API}/admin/settings/wiki-route-composition`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取 Wiki 路由组成失败');
  return res.json();
}

export async function setWikiRouteComposition(token: string, top_k: number, std_slots: number, brand_slots: number): Promise<WikiRouteComposition> {
  const res = await fetch(`${API}/admin/settings/wiki-route-composition`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ top_k, std_slots, brand_slots }),
  });
  if (!res.ok) throw new Error('设置 Wiki 路由组成失败');
  return res.json();
}

// ─── 推荐问题（按知识库配置） ───────────────────────────────────────────

export interface PresetQuestions { kb_id: string; questions: string[] }

/** 用户端：获取指定库（空=默认活跃库）的推荐问题 */
export async function getPresetQuestions(token: string, kbId?: string): Promise<PresetQuestions> {
  const qs = kbId ? `?kb_id=${encodeURIComponent(kbId)}` : '';
  const res = await fetch(`${API}/preset-questions${qs}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取推荐问题失败');
  return res.json();
}

/** 管理端：读取指定库的推荐问题（未配置返回内置默认） */
export async function getAdminPresetQuestions(token: string, kbId?: string): Promise<PresetQuestions> {
  const qs = kbId ? `?kb_id=${encodeURIComponent(kbId)}` : '';
  const res = await fetch(`${API}/admin/settings/preset-questions${qs}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取推荐问题设置失败');
  return res.json();
}

/** 管理端：保存指定库的推荐问题（每行一条；空列表=不展示） */
export async function setAdminPresetQuestions(token: string, kbId: string, questions: string[]): Promise<PresetQuestions> {
  const res = await fetch(`${API}/admin/settings/preset-questions`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ kb_id: kbId, questions }),
  });
  if (!res.ok) throw new Error('保存推荐问题失败');
  return res.json();
}

// ── 提示词模板（全体用户可切换/新建；仅管理员可编辑/删除/恢复默认）──
export interface PromptTemplate {
  id: string;
  name: string;
  content: string;
  builtin: boolean;
  created_by: string;
  created_at: string;
  updated_at: string;
}

export interface PromptTemplatesResponse {
  templates: PromptTemplate[];
  active_id: string;
}

export async function getPromptTemplates(token: string): Promise<PromptTemplatesResponse> {
  const res = await fetch(`${API}/prompts`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('加载提示词模板失败');
  return res.json();
}

export async function createPromptTemplate(token: string, name: string, content: string): Promise<PromptTemplate> {
  const res = await fetch(`${API}/prompts`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, content }),
  });
  if (!res.ok) {
    const d = await res.json().catch(() => null);
    throw new Error(d?.detail || '新建提示词模板失败');
  }
  return res.json();
}

export async function activatePromptTemplate(token: string, id: string): Promise<{ active_id: string }> {
  const res = await fetch(`${API}/prompts/activate`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ id }),
  });
  if (!res.ok) {
    const d = await res.json().catch(() => null);
    throw new Error(d?.detail || '切换提示词模板失败');
  }
  return res.json();
}

export async function updatePromptTemplate(token: string, id: string, name: string, content: string): Promise<PromptTemplate> {
  const res = await fetch(`${API}/prompts/${id}`, {
    method: 'PUT',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, content }),
  });
  if (!res.ok) {
    const d = await res.json().catch(() => null);
    throw new Error(d?.detail || '保存提示词模板失败');
  }
  return res.json();
}

export async function deletePromptTemplate(token: string, id: string): Promise<PromptTemplatesResponse> {
  const res = await fetch(`${API}/prompts/${id}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const d = await res.json().catch(() => null);
    throw new Error(d?.detail || '删除提示词模板失败');
  }
  return res.json();
}

export async function resetPromptTemplate(token: string, id: string): Promise<PromptTemplate> {
  const res = await fetch(`${API}/prompts/${id}/reset`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const d = await res.json().catch(() => null);
    throw new Error(d?.detail || '恢复默认失败');
  }
  return res.json();
}

// 页面图片溯源数据源（两选项）：ots_snapshot=OTS 快照直链；oss_render=OSS 按需截图渲染
export async function getImageSourceSetting(token: string): Promise<string> {
  const res = await fetch(`${API}/admin/settings/image-source`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取页面图片数据源设置失败');
  const data = await res.json();
  return data.source;
}

export async function setImageSourceSetting(token: string, source: string): Promise<string> {
  const res = await fetch(`${API}/admin/settings/image-source`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ source }),
  });
  if (!res.ok) throw new Error('设置页面图片数据源失败');
  const data = await res.json();
  return data.source;
}

// 章节层级智能二次召回（测试功能）开关
export async function getHierarchySearchSetting(token: string): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/hierarchy-search`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取章节层级二次召回设置失败');
  const data = await res.json();
  return data.enabled;
}

export async function setHierarchySearchSetting(token: string, enabled: boolean): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/hierarchy-search`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw new Error('设置章节层级二次召回失败');
  const data = await res.json();
  return data.enabled;
}

// SimpleRAG 协作检索开关（默认开启；关闭后仅检索多级索引）
export async function getSimpleRagSetting(token: string): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/simple-rag`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取 SimpleRAG 设置失败');
  const data = await res.json();
  return data.enabled;
}

export async function setSimpleRagSetting(token: string, enabled: boolean): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/simple-rag`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw new Error('设置 SimpleRAG 失败');
  const data = await res.json();
  return data.enabled;
}

// 关键词检索（BM25）开关（默认开启；关闭后混合检索仅用向量召回）
export async function getKeywordSearchSetting(token: string): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/keyword-search`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取关键词检索设置失败');
  const data = await res.json();
  return data.enabled;
}

export async function setKeywordSearchSetting(token: string, enabled: boolean): Promise<boolean> {
  const res = await fetch(`${API}/admin/settings/keyword-search`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw new Error('设置关键词检索失败');
  const data = await res.json();
  return data.enabled;
}


// ── API 配置方案 ──

export interface ProfileOption {
  label?: string;
  value?: string;
  id?: string;
  display?: string;
}

export interface ApiProfileInfo {
  profile: string;
  environment: string;
  /** UAT/PRO 环境配置方案固定（uat/pro），禁止切换；仅本地可自由切换 */
  profile_locked?: boolean;
  /** API 地址按部署环境固定（UAT/PRO→内部容器、本地→外部域名），不可修改 */
  api_base_locked?: boolean;
  /** 当前环境固定的地址类别：internal（内部容器）/ external（外部域名） */
  api_base_kind?: string;
  api_base: string;
  api_key_masked: string;
  llm_model: string;
  llm_model_display: string;
  embed_model: string;
  embed_model_display: string;
  rerank_model: string;
  rerank_model_display: string;
  vlm_model: string;
  vlm_model_display: string;
  query_llm_model: string;
  query_llm_model_display: string;
  eval_model: string;
  eval_model_display: string;
  available_profiles: ApiProfileInfo[];
  options: {
    api_base: ProfileOption[];
    llm_model: ProfileOption[];
    embed_model: ProfileOption[];
    rerank_model: ProfileOption[];
    vlm_model: ProfileOption[];
    query_llm_model: ProfileOption[];
    eval_model: ProfileOption[];
  };
}

export async function getApiProfileSetting(token: string): Promise<ApiProfileInfo> {
  const res = await fetch(`${API}/admin/settings/api-profile`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取API配置方案失败');
  return res.json();
}

/** 用户端公开端点：获取当前配置方案的模型列表（无需 admin 权限） */
export async function getPublicProfileInfo(token: string): Promise<ApiProfileInfo> {
  const res = await fetch(`${API}/profile-info`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取API配置方案失败');
  return res.json();
}

export async function setApiProfileSetting(token: string, profile: string): Promise<ApiProfileInfo> {
  const res = await fetch(`${API}/admin/settings/api-profile`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ profile }),
  });
  if (!res.ok) throw new Error('设置API配置方案失败');
  return res.json();
}

export async function updateProfileParam(
  token: string,
  profile: string,
  param: string,
  value: string,
): Promise<ApiProfileInfo> {
  const res = await fetch(`${API}/admin/settings/api-profile/param`, {
    method: 'PUT',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ profile, param, value }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '更新参数失败');
  }
  return res.json();
}

// ────────────────── 评测参数（全局限速）API ───────────────────────────────

export interface EvalParamsInfo {
  profile: string;
  params: {
    workers: number;
    answer_concurrency: number;
    judge_concurrency: number;
    api_concurrency: number;
    case_timeout: number;
    graph_timeout: number;
  };
}

/** 获取当前方案的评测参数（含默认值合并），管理页「评测参数」栏展示 */
export async function getEvalParams(token: string): Promise<EvalParamsInfo> {
  const res = await fetch(`${API}/admin/settings/eval-params`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取评测参数失败');
  return res.json();
}

/** 更新指定方案（UAT/PRO 隔离）的评测参数并持久化 */
export async function updateEvalParams(
  token: string,
  profile: string,
  params: Record<string, number>,
): Promise<EvalParamsInfo> {
  const res = await fetch(`${API}/admin/settings/eval-params`, {
    method: 'PUT',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ profile, params }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '更新评测参数失败');
  }
  return res.json();
}

// ────────────────── 构建参数配置 API ─────────────────────────────────────

export interface BuildParamMeta {
  label: string;
  description: string;
  type: 'int' | 'float' | 'bool';
  // 知识库构建参数不设取值范围，min/max 可选（后端不再下发）
  min?: number;
  max?: number;
}

export interface BuildConfigInfo {
  values: Record<string, number | boolean>;
  defaults: Record<string, number | boolean>;
  profile: string;
  environment: string;
  param_meta: Record<string, BuildParamMeta>;
}

export interface WikiStatus {
  kb_id: string;
  total: number;
  published: number;
  missing: number;
  processing: number;
  failed: number;
  stale: number;
  missing_source: number;
  disabled_deleted: number;
  review_required: number;
  vector_ready: number;
  /** 集群全局构建并发槽位（1..8，缺省 2） */
  build_concurrency?: number;
}

export interface WikiBatch {
  id: string;
  kb_id: string;
  total: number;
  terminal: boolean;
  enqueued: number;
  reused: number;
  skipped: number;
  blocked: number;
  /** 终止时取消的目标数（含未入队剩余文件） */
  cancelled?: number;
  counts: Record<string, number>;
  results: { code: string; status: string; reason?: string; error?: string; completed_at?: number }[];
  /** 异步入队阶段：enqueuing 后台填充中 / ready 入队完成 / failed 入队失败 */
  phase?: 'enqueuing' | 'ready' | 'failed';
  /** 批次控制状态：暂停/终止（缺省 running） */
  control?: 'running' | 'paused' | 'terminated';
  error?: string;
  params?: { use_model: boolean; missing_only: boolean; force: boolean; model?: string | null };
  /** 提交时锁定的并发槽位（仅 build 响应携带；status 未返回前供浮窗立即显示） */
  build_concurrency?: number;
}

/** Wiki 构建参数（缺省保持旧行为：全库仅补缺失、使用模型、并发沿用当前配置） */
export interface WikiBuildParams {
  use_model?: boolean;
  missing_only?: boolean;
  force?: boolean;
  concurrency?: number;
  /** 本批构建模型（端点 id）；缺省跟随后端默认回答模型，仅影响本批不改全局配置 */
  model?: string;
  /** 定向构建：仅构建指定 code（与 all_documents 互斥，后端单批上限 200） */
  document_codes?: string[];
}

async function wikiRequest<T>(token: string, kbId: string, path: string,
                              options: RequestInit = {}, batchId?: string, code?: string): Promise<T> {
  const query = new URLSearchParams({ kb_id: kbId });
  if (batchId) query.set('batch_id', batchId);
  if (code) query.set('code', code);
  const response = await fetch(`${API}/kb/wiki/${path}?${query}`, {
    ...options, headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'Wiki 请求失败');
  }
  return response.json();
}

export function buildMissingWiki(token: string, kbId: string, params: WikiBuildParams = {}, signal?: AbortSignal) {
  // 勾选定向构建：传 document_codes 时不再携 all_documents（后端二者互斥）
  const selected = params.document_codes && params.document_codes.length > 0;
  return wikiRequest<WikiBatch>(token, kbId, 'build', {
    method: 'POST', signal,
    body: JSON.stringify({
      ...(selected ? { document_codes: params.document_codes } : { all_documents: true }),
      missing_only: params.missing_only ?? true,
      ...(params.use_model === undefined ? {} : { use_model: params.use_model }),
      ...(params.force ? { force: true } : {}),
      ...(params.concurrency ? { concurrency: params.concurrency } : {}),
      ...(params.model ? { model: params.model } : {}),
    }),
  });
}

export function getWikiStatus(token: string, kbId: string, signal?: AbortSignal) {
  return wikiRequest<WikiStatus>(token, kbId, 'status', { signal });
}

export function getWikiBatch(token: string, kbId: string, batchId: string, signal?: AbortSignal) {
  return wikiRequest<WikiBatch>(token, kbId, 'batch', { signal }, batchId);
}

/** 暂停/继续/终止 Wiki 构建批次（返回最新批次快照） */
export function controlWikiBatch(token: string, kbId: string, batchId: string,
                                 action: 'pause' | 'resume' | 'terminate', signal?: AbortSignal) {
  return wikiRequest<WikiBatch>(token, kbId, 'batch/control', {
    method: 'POST', signal, body: JSON.stringify({ action }),
  }, batchId);
}

/** Wiki 卡片证据指针（原文导航，不作为属性事实来源） */
export interface WikiEvidence {
  id: string;
  kind: 'clause' | 'table';
  ref: string;
  title: string;
  quote: string;
  page_num: number;
  page_label: string;
  source_hash: string;
}

export interface WikiAnnotation {
  kind: 'scope' | 'material' | 'use' | 'exclude' | 'attribute' | 'alias' | 'title';
  text: string;
  evidence_ids: string[];
}

/** 已发布 Wiki 卡片（不可变版本；所有登录用户可读，编辑/历史仍限管理员） */
export interface WikiCard {
  code: string;
  title: string;
  source_file: string;
  source_hash: string;
  policy_version: string;
  evidence: WikiEvidence[];
  automatic: WikiAnnotation[];
  overrides: WikiAnnotation[];
  review_required: boolean;
  quality_warnings: string[];
  model: string;
  /** 模型友好名（后端 MODEL_NAMES 映射，如 Qwen3.7-Flash）；未知端点回退原 id */
  model_display?: string;
  build_job_id: string;
  embed_model: string;
  vector?: number[];
  editor: string;
  revision: string;
}

/** 查询单文件已发布 Wiki 卡片；未构建时后端返回 404 wiki_card_not_found */
export function getWikiCard(token: string, kbId: string, code: string, signal?: AbortSignal) {
  return wikiRequest<WikiCard>(token, kbId, 'card', { signal }, undefined, code);
}

/** Wiki＋决策模型管理设置（按环境/profile/知识库隔离，默认关闭；仅管理员） */
export interface WikiSettings {
  enabled: boolean;
  revision: string;
  kb_id: string;
  decision_model: string;
  requires_explicit_opt_in: boolean;
  editor?: string;
}

export function getWikiSettings(token: string, kbId: string, signal?: AbortSignal) {
  return wikiRequest<WikiSettings>(token, kbId, 'settings', { signal });
}

/** 保存使用 expected_revision CAS；并发冲突后端返回 409 wiki_settings_conflict */
export function setWikiSettings(token: string, kbId: string, enabled: boolean, expectedRevision: string) {
  return wikiRequest<{ enabled: boolean; revision: string; editor?: string }>(token, kbId, 'settings', {
    method: 'PUT', body: JSON.stringify({ enabled, expected_revision: expectedRevision }),
  });
}

export async function getBuildConfig(token: string): Promise<BuildConfigInfo> {
  const res = await fetch(`${API}/admin/settings/build-config`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取构建参数失败');
  return res.json();
}

export async function updateBuildParam(
  token: string,
  key: string,
  value: number | string | boolean,
): Promise<BuildConfigInfo> {
  const res = await fetch(`${API}/admin/settings/build-config/param`, {
    method: 'PUT',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ key, value }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '更新构建参数失败');
  }
  return res.json();
}

export async function updateBuildParams(
  token: string,
  params: Record<string, number | string | boolean>,
): Promise<BuildConfigInfo> {
  const res = await fetch(`${API}/admin/settings/build-config/params`, {
    method: 'PUT',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ params }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '批量更新构建参数失败');
  }
  return res.json();
}

export async function resetBuildConfig(token: string): Promise<BuildConfigInfo> {
  const res = await fetch(`${API}/admin/settings/build-config/reset`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('重置构建参数失败');
  return res.json();
}

// ────────────────── 知识库 API ───────────────────────────────────────────

export interface StandardInfo {
  code: string;
  title: string;
  category: string;
  clause_count: number;
  table_count: number;
  page_count: number;
}

export interface KBInfo {
  standards: StandardInfo[];
  total_clauses: number;
  total_tables: number;
  total_routes: number;
  vector_count: number;
  simple_rag_count: number;
  vector_store_backend: string;
}

export async function getStandards(token: string): Promise<StandardInfo[]> {
  const res = await fetch(`${API}/standards`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取标准列表失败');
  return res.json();
}

export async function getKBInfo(token: string): Promise<KBInfo> {
  const res = await fetch(`${API}/info`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取知识库信息失败');
  return res.json();
}

// ────────────────── 知识库文档管理 API ─────────────────────────────────

export interface KBMeta {
  kb_id: string;
  name: string;
  total_files: number;
  total_chunks: number;
  total_clauses: number;
  total_tables: number;
  total_routes: number;
  slice_method: string;
  engine: string;
  owner: string;
  creator: string;
  created_at: string;
  updated_at: string;
}

export interface KBDocument {
  code: string;
  source_file: string;
  title: string;
  category: string;
  // 文件类型标签（standard_files→标准文件 / brand_manual→品牌手册）：
  // 注册时按所在库类别打标，跨库迁移保留原标签（与库类别解耦）
  doc_category: string;
  clause_count: number;
  table_count: number;
  figure_count: number;
  page_count: number;
  chunk_count: number;
  slice_method: string;
  enabled: boolean;
  parse_status: string; // completed | failed | pending | building
  file_type: string;
  file_size: number;
  file_size_str: string;
  created_at: string;
  updated_at: string;
  error_msg: string;
  oss_url: string; // 源文件 OSS 链接（为空表示仅本地存储）
  /** 已发布 Wiki 卡片：构建逐文件实时落库，构建期间轻刷列表即可见 */
  wiki_built: boolean;
  /** 来源库（迁移/复制件打标）：非空时列表展示「来源: X」 */
  source_kb_id?: string;
  source_kb_name?: string;
  /** 引用迁移虚拟条目：数据在源库（search_refs 白名单），只读，删除=移除引用 */
  is_ref?: boolean;
}

export interface KBChunk {
  chunk_id: string;
  chunk_type: string; // clause | table
  title: string;
  text: string;
  page_num: number;
  page_label: string;
}

export interface RouteItem {
  id: number;
  category: string;
  attr_aliases: string[];
  standard_code: string;
  table_id: string;
  target_column: string;
  priority: number;
}

const KB = '/api/kb';

export async function getKBMeta(token: string, kbId = ''): Promise<KBMeta> {
  const qs = kbId ? `?kb_id=${encodeURIComponent(kbId)}` : '';
  const res = await fetch(`${KB}/meta${qs}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取知识库元信息失败');
  return res.json();
}

export async function listKBDocuments(
  token: string,
  search = '',
  page = 1,
  pageSize = 20,
  sortKey = '',
  sortAsc = true,
  kbId = '',
  category = '',
  wikiStatus = '',
  origin = '',
): Promise<KBDocument[]> {
  const params = new URLSearchParams({ search, page: String(page), page_size: String(pageSize) });
  if (sortKey) {
    params.set('sort_key', sortKey);
    params.set('sort_asc', String(sortAsc));
  }
  if (kbId) params.set('kb_id', kbId);
  if (category) params.set('category', category);
  if (wikiStatus) params.set('wiki_status', wikiStatus);
  if (origin) params.set('origin', origin);
  const res = await fetch(`${KB}/documents?${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取文档列表失败');
  return res.json();
}

export async function countKBDocuments(token: string, search = '', kbId = '', category = '', wikiStatus = '', origin = ''): Promise<number> {
  const params = new URLSearchParams({ search });
  if (kbId) params.set('kb_id', kbId);
  if (category) params.set('category', category);
  if (wikiStatus) params.set('wiki_status', wikiStatus);
  if (origin) params.set('origin', origin);
  const res = await fetch(`${KB}/documents/count?${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取文档数量失败');
  const data = await res.json();
  return data.total;
}

/** 当前筛选（搜索/类别/Wiki 状态）下全量文档 code：跨页全量全选用，与 count 同口径 */
export async function listAllKBDocCodes(token: string, search = '', kbId = '', category = '', wikiStatus = '', origin = ''): Promise<{ codes: string[]; total: number }> {
  const params = new URLSearchParams({ search });
  if (kbId) params.set('kb_id', kbId);
  if (category) params.set('category', category);
  if (wikiStatus) params.set('wiki_status', wikiStatus);
  if (origin) params.set('origin', origin);
  const res = await fetch(`${KB}/documents/codes?${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取全量文档编号失败');
  return res.json();
}

export async function getDocChunks(token: string, code: string, branch?: string, kbId?: string): Promise<KBChunk[]> {
  const params = new URLSearchParams({ code });
  if (branch) params.set('branch', branch);
  if (kbId) params.set('kb_id', kbId);
  const res = await fetch(`${KB}/document/chunks?${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取分块列表失败');
  return res.json();
}

export async function toggleDocument(token: string, code: string, kbId = ''): Promise<{ enabled: boolean }> {
  const params = new URLSearchParams({ code });
  if (kbId) params.set('kb_id', kbId);
  const res = await fetch(`${KB}/document/toggle?${params}`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('切换失败');
  return res.json();
}

export async function batchToggleDocuments(
  token: string,
  codes: string[],
  enabled: boolean,
  kbId = '',
): Promise<{ enabled: boolean; updated: string[]; count: number }> {
  const res = await fetch(`${KB}/documents/batch-toggle`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ codes, enabled, kb_id: kbId }),
  });
  if (!res.ok) {
    let msg = `批量${enabled ? '启用' : '停用'}失败`;
    try { const d = await res.json(); if (d?.detail) msg = typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail); } catch { /* ignore */ }
    throw new Error(msg);
  }
  return res.json();
}

export async function rebuildDocument(
  token: string,
  code: string,
  force = true,
  kbId = '',
): Promise<{ code?: string; status: string; message: string }> {
  // force=true：正在解析时先中断当前解析再重新开始
  const params = new URLSearchParams({ code, force: force ? 'true' : 'false' });
  if (kbId) params.set('kb_id', kbId);
  const res = await fetch(`${KB}/document/rebuild?${params}`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('重建请求失败');
  return res.json();
}

export interface BatchRebuildResult {
  message: string;
  total: number;
  started: number;
  unparsed_included: number;
  skipped_building: string[];
  not_found: string[];
}

export interface BatchRebuildStatus {
  running: boolean;
  paused?: boolean;
  cancelled?: boolean;
  /** 执行进程心跳中断（服务重启/崩溃），任务已不在执行 */
  interrupted?: boolean;
  total: number;
  done: number;
  failed: number;
  skipped: number;
  current: string;
  logs: string[];
  started_at: string;
  finished_at: string;
}

export async function batchRebuildDocuments(
  token: string,
  codes: string[],
  includeUnparsed = true,
  kbId = '',
): Promise<BatchRebuildResult> {
  // 批量重新解析：勾选的文档 ∪ 所有未解析（待解析/解析失败）的文档，
  // 后台顺序逐个构建，解析状态通过轮询实时可见。
  // 后端固定"只解析分块数为 0 的文档"，已有分块（基本完成）的文档不会被重复解析。
  const res = await fetch(`${KB}/documents/batch-rebuild`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({
      codes,
      include_unparsed: includeUnparsed,
      kb_id: kbId || '',
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    const e = new Error((err as { detail?: string }).detail || '批量重新解析失败');
    // 透出 HTTP 状态码：409=已有任务进行中，调用方据此 attach 进度轮询而非单纯报错
    (e as Error & { httpStatus?: number }).httpStatus = res.status;
    throw e;
  }
  return res.json();
}

export async function getBatchRebuildStatus(token: string): Promise<BatchRebuildStatus> {
  const res = await fetch(`${KB}/documents/batch-rebuild/status`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取批量重新解析进度失败');
  return res.json();
}

export async function pauseBatchRebuild(token: string): Promise<{ message: string }> {
  // 暂停批量重新解析（文档边界生效：当前文档完成后不再开始下一个）
  const res = await fetch(`${KB}/documents/batch-rebuild/pause`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '暂停批量重新解析失败');
  }
  return res.json();
}

export async function resumeBatchRebuild(token: string): Promise<{ message: string }> {
  // 恢复已暂停的批量重新解析
  const res = await fetch(`${KB}/documents/batch-rebuild/resume`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '恢复批量重新解析失败');
  }
  return res.json();
}

export async function terminateBatchRebuild(token: string): Promise<{ message: string }> {
  // 终止批量重新解析：立即 kill 当前构建子进程，剩余文档回滚为失败状态
  const res = await fetch(`${KB}/documents/batch-rebuild/terminate`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '终止批量重新解析失败');
  }
  return res.json();
}

// ── 页面图片提取 ──

export interface ExtractPageImagesStatus {
  running: boolean;
  paused: boolean;
  cancelled: boolean;
  total: number;
  done: number;
  failed: number;
  skipped: number;
  current: string;
  logs: string[];
}

export async function extractPageImages(
  token: string,
  codes: string[] = [],
  dpi = 150,
): Promise<{ ok: boolean; message: string }> {
  const res = await fetch(`${KB}/extract-page-images`, {
    method: 'POST',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ codes, dpi }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '提取页面图片失败');
  }
  return res.json();
}

export async function getExtractPageImagesStatus(token: string): Promise<ExtractPageImagesStatus> {
  const res = await fetch(`${KB}/extract-page-images/status`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取页面图片提取进度失败');
  return res.json();
}

export async function pauseExtractPageImages(token: string): Promise<{ ok: boolean; message: string }> {
  const res = await fetch(`${KB}/extract-page-images/pause`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('暂停失败');
  return res.json();
}

export async function resumeExtractPageImages(token: string): Promise<{ ok: boolean; message: string }> {
  const res = await fetch(`${KB}/extract-page-images/resume`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('恢复失败');
  return res.json();
}

export async function cancelExtractPageImages(token: string): Promise<{ ok: boolean; message: string }> {
  const res = await fetch(`${KB}/extract-page-images/cancel`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('终止失败');
  return res.json();
}

export interface PageImageResult {
  url: string;
  page_num: number;
  page_label: string;
}

export async function getPageImageUrl(
  token: string,
  standardCode: string,
  pageNum: number,
): Promise<PageImageResult> {
  const res = await fetch(`${KB}/page-image/${encodeURIComponent(standardCode)}/${pageNum}`, {
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '获取页面图片失败');
  }
  return res.json();
}

export async function deleteDocument(
  token: string,
  code: string,
  kbId = '',
): Promise<{ message?: string; warnings?: string[] }> {
  const params = new URLSearchParams({ code });
  if (kbId) params.set('kb_id', kbId);
  const res = await fetch(`${KB}/document?${params}`, {
    method: 'DELETE', headers: authHeaders(token),
  });
  if (!res.ok) {
    // 透出后端真实失败原因（如 409「文档正在解析中」、500 清理失败详情）
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '删除失败');
  }
  return res.json().catch(() => ({}));
}

export async function batchDeleteDocuments(
  token: string,
  codes: string[],
  kbId = '',
): Promise<{
  message: string;
  deleted: number;
  failed: string[];
  failed_reasons?: Record<string, string>;
  warnings?: string[];
}> {
  const res = await fetch(`${KB}/documents/batch-delete`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ codes, kb_id: kbId || '' }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '批量删除失败');
  }
  return res.json();
}

export async function renameDocumentCode(
  token: string,
  code: string,
  newCode: string,
  kbId = '',
): Promise<{ ok: boolean; old_code: string; new_code: string }> {
  const params = new URLSearchParams({ code });
  if (kbId) params.set('kb_id', kbId);
  const res = await fetch(`${KB}/document/code?${params}`, {
    method: 'PATCH',
    headers: { ...authHeaders(token), 'Content-Type': 'application/json' },
    body: JSON.stringify({ new_code: newCode, kb_id: kbId || '' }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '修改编号失败');
  }
  return res.json();
}

export type MoveMode = 'move' | 'copy';
export type MoveConflictPolicy = 'fail' | 'skip' | 'overwrite';

export interface MoveDocumentResult {
  message: string;
  code: string;
  from_kb_id: string;
  to_kb_id: string;
  same_embed: boolean;
  same_category?: boolean;
  rebuild_triggered: boolean;
  warnings: string[];
  skipped?: boolean;      // 目标库已存在同编号且同类别的重复文档，按策略跳过
  mode?: MoveMode;        // move=整体迁移 / copy=复制（源库保留）
}

export interface BatchMoveStatus {
  running: boolean;
  total: number;
  done: number;
  failed: number;
  skipped?: number;        // 冲突跳过的文档数（不算失败）
  current: string;
  logs: string[];
  started_at: string;
  finished_at: string;
  paused?: boolean;        // 已暂停（当前文档迁移完在边界等待）
  cancelled?: boolean;     // 已收到终止请求（当前文档迁移完即停）
  interrupted?: boolean;   // 上次迁移被中断后恢复的标记
  from_kb_id: string;
  to_kb_id: string;
  mode?: MoveMode;
  on_conflict?: MoveConflictPolicy;
  moved: string[];                 // 已成功迁移的文档 code
  skipped_codes?: string[];        // 冲突跳过的文档 code
  rebuild_triggered: boolean;      // 是否有文档触发了目标库重建
  warnings: string[];
}

export async function movePrecheck(
  token: string,
  codes: string[],
  fromKbId: string,
  toKbId: string,
): Promise<{ conflicts: string[]; missing: string[]; from_kb_id: string; to_kb_id: string }> {
  // 迁移/复制前预检查：conflicts=目标库「编号一致且文件类别一致」的重复文件
  // （同编号不同类别不算重复），missing=不在源库注册表。
  const res = await fetch(`${KB}/documents/move-precheck`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ codes, from_kb_id: fromKbId, to_kb_id: toKbId }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '迁移预检查失败');
  }
  return res.json();
}

export async function setDocCategory(
  token: string,
  code: string,
  docCategory: string,
  kbId = '',
): Promise<{ ok: boolean; code: string; doc_category: string; changed: boolean }> {
  // 手动更改文件类别标签：仅改 registry/doc_meta 标签，不触发重新解析/重建。
  const res = await fetch(`${KB}/document/category?code=${encodeURIComponent(code)}`, {
    method: 'PATCH',
    headers: authHeaders(token),
    body: JSON.stringify({ doc_category: docCategory, kb_id: kbId }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '更改文件类别失败');
  }
  return res.json();
}

// ─── 文件类别注册表（动态类别：管理员可新建/编辑/删除）─────────────────────

/** 类别列表（全体登录用户）：内置在前，自定义追加在后 */
export async function listDocCategories(token: string): Promise<DocCategory[]> {
  const res = await fetch(`${KB}/doc-categories`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取文件类别列表失败');
  const data = await res.json();
  return (data?.categories ?? []) as DocCategory[];
}

/** 新建类别（管理员）：id 由后端自动生成 */
export async function createDocCategory(token: string, label: string): Promise<DocCategory> {
  const res = await fetch(`${KB}/doc-categories`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ label }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '新建类别失败');
  }
  const data = await res.json();
  return data.category as DocCategory;
}

/** 类别改名（管理员）：内置类别亦可改名，id 不可变 */
export async function updateDocCategory(token: string, id: string, label: string): Promise<DocCategory> {
  const res = await fetch(`${KB}/doc-categories/${encodeURIComponent(id)}`, {
    method: 'PUT',
    headers: authHeaders(token),
    body: JSON.stringify({ label }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '类别改名失败');
  }
  const data = await res.json();
  return data.category as DocCategory;
}

/** 删除类别（管理员）：仅自定义可删；引用处展示回退类别 id */
export async function deleteDocCategory(token: string, id: string): Promise<void> {
  const res = await fetch(`${KB}/doc-categories/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '删除类别失败');
  }
}

export async function batchMoveDocuments(
  token: string,
  codes: string[],
  fromKbId: string,
  toKbId: string,
  mode: MoveMode = 'move',
  onConflict: MoveConflictPolicy = 'fail',
): Promise<{ status: string; total: number; from_kb_id: string; to_kb_id: string }> {
  // 后台异步批量迁移/复制：立即返回 started，前端轮询 getBatchMoveStatus 查看进度并可暂停/终止。
  const res = await fetch(`${KB}/documents/batch-move`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ codes, from_kb_id: fromKbId, to_kb_id: toKbId, mode, on_conflict: onConflict }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '批量迁移失败');
  }
  return res.json();
}

export async function getBatchMoveStatus(token: string): Promise<BatchMoveStatus> {
  const res = await fetch(`${KB}/documents/batch-move/status`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取批量迁移进度失败');
  return res.json();
}

export async function pauseBatchMove(token: string): Promise<BatchMoveStatus> {
  const res = await fetch(`${KB}/documents/batch-move/pause`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '暂停失败');
  }
  return res.json();
}

export async function resumeBatchMove(token: string): Promise<BatchMoveStatus> {
  const res = await fetch(`${KB}/documents/batch-move/resume`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '继续失败');
  }
  return res.json();
}

export async function terminateBatchMove(token: string): Promise<BatchMoveStatus> {
  const res = await fetch(`${KB}/documents/batch-move/terminate`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '终止失败');
  }
  return res.json();
}

export async function moveDocument(
  token: string,
  code: string,
  fromKbId: string,
  toKbId: string,
  mode: MoveMode = 'move',
  onConflict: MoveConflictPolicy = 'fail',
): Promise<MoveDocumentResult> {
  // 跨知识库迁移/复制单个文档：registry/doc_meta/manifest/page_index 分片/向量表整体搬运。
  // mode=copy 时源库全部保留；on_conflict=skip/overwrite 处理目标库同 code 冲突。
  const res = await fetch(`${KB}/document/move`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ code, from_kb_id: fromKbId, to_kb_id: toKbId, mode, on_conflict: onConflict }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '迁移失败');
  }
  return res.json();
}

export interface RefMoveResult {
  added: number;
  added_codes: string[];
  skipped: number;
  skipped_codes: string[];
  skipped_reasons: Record<string, string>;
}

export async function refMoveDocuments(
  token: string,
  codes: string[],
  fromKbId: string,
  toKbId: string,
): Promise<RefMoveResult> {
  // 引用迁移（默认方式）：把文档登记进目标库检索路由白名单，零向量/分片搬运，
  // 毫秒级同步返回；问答时按源库 Embedding 模型联邦召回，源库数据全保留。
  const res = await fetch(`${KB}/documents/ref-move`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ codes, from_kb_id: fromKbId, to_kb_id: toKbId }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '引用迁移失败');
  }
  return res.json();
}

export async function refRemoveDocuments(
  token: string,
  codes: string[],
  kbId = '',
  srcKbId = '',
): Promise<{ removed: number; codes: string[] }> {
  // 移除引用：仅从本库检索路由白名单剔除，源库向量/分片/物理文件不受影响。
  const res = await fetch(`${KB}/documents/ref-remove`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ codes, kb_id: kbId, src_kb_id: srcKbId }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '移除引用失败');
  }
  return res.json();
}

export async function markDocumentsCompleted(
  token: string,
  codes: string[],
): Promise<{ message: string; marked: string[]; skipped: string[] }> {
  // 将"基本完成"（已有分块）的文档手动标记为"完成"，支持批量、多选
  // 后端仅对分块数 > 0 的文档生效，无分块者会被跳过（返回在 skipped 中）
  const res = await fetch(`${KB}/documents/mark-completed`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ codes }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '标记完成失败');
  }
  return res.json();
}

export async function uploadDocument(
  token: string,
  file: File,
  autoBuild = false,
  kbId = '',
  buildWiki = true,
): Promise<{
  message: string;
  count?: number;
  files?: Array<{
    name: string;
    standard_code: string;
    build_triggered?: boolean;
    build_status?: string;
  }>;
  skipped?: string[];
  path?: string;
  size?: number;
  standard_code?: string;
  already_exists?: boolean;
  build_triggered?: boolean;
  build_status?: string;
}> {
  const form = new FormData();
  form.append('file', file);
  form.append('auto_build', autoBuild ? 'true' : 'false');
  form.append('build_wiki', buildWiki ? 'true' : 'false');
  form.append('kb_id', kbId || '');
  const res = await fetch(`${KB}/upload`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '上传失败');
  }
  return res.json();
}

export async function uploadDocumentFromUrl(
  token: string,
  url: string,
  autoBuild = true,
  kbId = '',
  buildWiki = true,
): Promise<{
  message: string;
  path?: string;
  size?: number;
  standard_code?: string;
  oss_url?: string;
  already_exists?: boolean;
  build_triggered?: boolean;
  build_status?: string;
}> {
  const res = await fetch(`${KB}/upload-url`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ url, auto_build: autoBuild, build_wiki: buildWiki, kb_id: kbId || '' }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || 'URL 上传失败');
  }
  return res.json();
}

// ────────────────── OSS 批量导入 API ──────────────────────────────────

export interface OssFileItem {
  file_key: string;
  filename: string;
  size: number;
  signed_url: string;
  exists: boolean;
  existing_code: string;
  encrypted?: boolean;   // 文件头非 %PDF-（疑似 DLP 透明加密），导入时经解密服务（若已配置）自动解密
}

export interface OssImportStatus {
  running: boolean;
  total: number;
  done: number;
  skipped: number;
  failed: number;
  current: string;
  logs: string[];
  started_at: string;
  finished_at: string;
  interrupted?: boolean;  // 上次导入被中断后恢复的标记
  paused?: boolean;       // 构建已暂停（当前文件构建完在边界等待）
  cancelled?: boolean;    // 已收到终止请求（当前文件构建完即停）
  kb_id?: string;         // 发起导入时锁定的目标知识库（进度视图据此展示，不随会话级浏览库切换而变）
}

export async function listOssFiles(
  token: string,
  limit: number,
  prefix = '',
  kbId = '',
): Promise<{ fetched_at: string; limit: number; prefix: string; count: number; new_count: number; encrypted_count?: number; items: OssFileItem[] }> {
  const res = await fetch(`${KB}/oss/list`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ limit, prefix, kb_id: kbId || '' }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '拉取 OSS 文件列表失败');
  }
  return res.json();
}

// 上传 xlsx/csv，服务端提取指定列（默认 G 列）的 OSS 路径，按「一行一文件」并发精确拉取：
// 优先用该行 filekey 命中对象，失效时回退目录前缀遍历取最匹配的一个 PDF，
// 每行最多产出 1 条，使清单条目数与表格数据行数对齐。返回结构同 listOssFiles。
// 大清单推荐 CSV：服务端用标准库流式解析，比 openpyxl 解压+XML 快得多。
export async function listOssFilesFromXlsx(
  token: string,
  file: File,
  column = 'G',
  kbId = '',
): Promise<{
  fetched_at: string;
  count: number;
  new_count: number;
  encrypted_count?: number;
  prefix_count?: number;
  missing_count?: number;
  prefixes?: string[];
  items: OssFileItem[];
}> {
  const form = new FormData();
  form.append('file', file);
  form.append('column', column);
  form.append('kb_id', kbId || '');
  const res = await fetch(`${KB}/oss/list-from-xlsx`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '解析表格并拉取 OSS 文件列表失败');
  }
  return res.json();
}

// 导出当前拉取清单中的加密文件为 CSV（后端从 KV 清单筛出 encrypted 条目）。
// CSV 含 signed_url，用户下载后可自行逐个访问链接拿到密文，到未加密环境解密后重传。
export async function exportOssEncryptedManifest(token: string): Promise<void> {
  const res = await fetch(`${KB}/oss/encrypted-manifest`, {
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '导出加密文件清单失败');
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = '加密文件清单.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export async function importOssFiles(
  token: string,
  items: { file_key: string; filename: string; signed_url: string }[],
  existsMode: 'skip' | 'rebuild',
  sliceMethod: 'HrRAG' | 'SimpleRAG' = 'HrRAG',
  kbId = '',
): Promise<{ status: string; total: number; exists_mode: string; slice_method?: string; kb_id?: string }> {
  const res = await fetch(`${KB}/oss/import`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ items, exists_mode: existsMode, slice_method: sliceMethod, kb_id: kbId || '' }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || 'OSS 批量导入请求失败');
  }
  return res.json();
}

export async function getOssImportStatus(token: string): Promise<OssImportStatus> {
  const res = await fetch(`${KB}/oss/import/status`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取 OSS 导入进度失败');
  return res.json();
}

export async function pauseOssImport(token: string): Promise<OssImportStatus> {
  const res = await fetch(`${KB}/oss/import/pause`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '暂停失败');
  }
  return res.json();
}

export async function resumeOssImport(token: string): Promise<OssImportStatus> {
  const res = await fetch(`${KB}/oss/import/resume`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '继续失败');
  }
  return res.json();
}

export async function terminateOssImport(token: string): Promise<OssImportStatus> {
  const res = await fetch(`${KB}/oss/import/terminate`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '终止失败');
  }
  return res.json();
}

// ─── 上传文档构建进度（本地上传 / OSS 链接上传，对齐 OSS 批量导入进度展示）───
export interface UploadBuildStatus {
  running: boolean;
  total: number;
  done: number;
  failed: number;
  current: string;
  logs: string[];
  started_at: string;
  finished_at: string;
  source?: string;
  interrupted?: boolean;
}

export async function getUploadBuildStatus(token: string): Promise<UploadBuildStatus> {
  const res = await fetch(`${KB}/documents/upload-build/status`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取上传构建进度失败');
  return res.json();
}

/** 用户确认构建结果后重置上传构建进度（云端 KV 同步清空，跨实例/重新部署后不再复现完成页） */
export async function resetUploadBuildStatus(token: string): Promise<void> {
  await fetch(`${KB}/documents/upload-build/reset`, {
    method: 'POST',
    headers: authHeaders(token),
  });
}

export async function refreshOssUrls(token: string): Promise<{ refreshed: number; failed: number; skipped: number }> {
  const res = await fetch(`${KB}/oss/refresh-urls`, {
    method: 'POST', headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '刷新签名 URL 失败');
  }
  return res.json();
}

export function downloadDocument(token: string, code: string, ossUrl?: string, kbId = ''): void {
  // OSS 模式：直接打开 OSS 链接下载（签名 URL 自带附件下载响应头，无需 Bearer Token）
  if (ossUrl) {
    window.open(ossUrl, '_blank');
    return;
  }
  const params = new URLSearchParams({ code });
  if (kbId) params.set('kb_id', kbId);
  // 通过创建临时链接下载，不支持针对 Bearer Token，模拟表单请求
  fetch(`${KB}/document/download?${params}`, { headers: authHeaders(token) })
    .then((r) => r.blob())
    .then((blob) => {
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${code}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    })
    .catch(() => alert('下载失败，源文件可能不存在'));
}

export async function editChunk(
  token: string, code: string, chunkId: string, text: string, kbId?: string, branch?: string,
): Promise<void> {
  const params = new URLSearchParams({ code, chunk_id: chunkId });
  if (kbId) params.set('kb_id', kbId);
  if (branch) params.set('branch', branch);
  const res = await fetch(`${KB}/document/chunk?${params}`, {
    method: 'PUT',
    headers: authHeaders(token),
    body: JSON.stringify({ text }),
  });
  if (!res.ok) {
    // 透出后端具体原因（如表格分块不支持整段文本编辑的 400 提示）
    let msg = '保存分块失败';
    try { const j = await res.json(); if (j && j.detail) msg = String(j.detail); } catch { /* ignore */ }
    throw new Error(msg);
  }
}

export async function setSliceMethod(
  token: string, code: string, sliceMethod: string,
): Promise<void> {
  const params = new URLSearchParams({ code });
  const res = await fetch(`${KB}/document/set-slice?${params}`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ slice_method: sliceMethod }),
  });
  if (!res.ok) throw new Error('设置失败');
}

export async function listRoutes(
  token: string,
  page = 1,
  pageSize = 50,
): Promise<{ total: number; items: RouteItem[] }> {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize) });
  const res = await fetch(`${KB}/routes?${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取路由列表失败');
  return res.json();
}

// ────────────────── 全量重构 API ──────────────────────────────────────────

export async function fullRebuild(
  token: string,
  username: string,
  password: string,
): Promise<{ status: string; message: string }> {
  const res = await fetch(`${KB}/full-rebuild`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ username, password }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '全量重构请求失败');
  }
  return res.json();
}

export async function getFullRebuildStatus(token: string): Promise<{ running: boolean; status: string; paused: boolean }> {
  const res = await fetch(`${KB}/full-rebuild/status`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取全量重构状态失败');
  return res.json();
}

export async function getFullRebuildProgress(
  token: string,
): Promise<{ status: string; running: boolean; paused: boolean; logs: string[]; total_lines: number }> {
  const res = await fetch(`${KB}/full-rebuild/progress`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取全量重构进度失败');
  return res.json();
}

export async function pauseFullRebuild(token: string): Promise<{ message: string; paused: boolean }> {
  // 暂停全量重构（文档边界生效：当前文档完成后不再开始下一个）
  const res = await fetch(`${KB}/full-rebuild/pause`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '暂停全量重构失败');
  }
  return res.json();
}

export async function resumeFullRebuild(token: string): Promise<{ message: string; paused: boolean }> {
  // 恢复已暂停的全量重构
  const res = await fetch(`${KB}/full-rebuild/resume`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '恢复全量重构失败');
  }
  return res.json();
}

export async function terminateFullRebuild(token: string): Promise<{ message: string; cancelled: boolean }> {
  // 终止全量重构：写控制文件让子进程在文档边界退出，并立即 kill 子进程
  const res = await fetch(`${KB}/full-rebuild/terminate`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '终止全量重构失败');
  }
  return res.json();
}


// ────────────────── 召回问答 API ──────────────────────────────────────────

export interface RecallResult {
  rank: number;
  score: number;
  text: string;
  standard_code: string;
  clause_id: string;
  table_id: string;
  page_num: number;
  page_label: string;
  file_name: string;
  kb_source: string;
  overlap_score: number;
}

export async function recallSearch(
  token: string,
  query: string,
  method: string,
  topK: number = 10,
  kbId?: string,
): Promise<{ query: string; semantic_query: string; method: string; total: number; results: RecallResult[] }> {
  const res = await fetch(`${KB}/recall`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ query, method, top_k: topK, ...(kbId ? { kb_id: kbId } : {}) }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '召回查询失败');
  }
  return res.json();
}

// ────────────────── 评测 API ──────────────────────────────────────────────

export interface EvalTestCase {
  index: number;
  query: string;
  gold: string;
  case_type?: string;            // broad = 广泛题；real = 真实题（LLM日志导入）；有 gold 时按标准答案评，无 gold 时才做 grounding
  expected_sources?: string[];
  source_excerpt?: string;
  source_refs?: string[];
  key_points?: Array<{ point: string; evidence?: string }>;
  sub_queries?: string[];          // 广泛题：由哪些基础子问题融合而来（溯源）
  quality_checks?: Record<string, unknown>;
  preset_answer?: string;          // 真实回答（完整问答导入）：非空时跳过检索直接评判
}

export interface EvalResultRow {
  index: number;
  query: string;
  gold: string;
  rag_answer: string;
  verdict: string;
  reason?: string;
  // skipped = 无标准答案跳过评判（不计入准确率分母）
  label: 'correct' | 'omission' | 'error' | 'hallucination' | 'unknown' | 'skipped';
  retrieval_ms?: number;
  judge_ms?: number;
  latency_ms: number;
  case_type?: string;
  expected_sources?: string[];
  key_points?: Array<{ point: string; evidence?: string }>;
  sub_queries?: string[];    // 广泛题：由哪些基础子问题融合而来（溯源）
  // 广泛题来源召回详情
  source_recall?: number;   // 该题关键点命中率 hit/expected
  hit_count?: number;        // 命中的关键点数
  expected_count?: number;   // 关键点总数
  // 安全合规审查（IndustryBench 双轨制第二轨）
  safety_violation?: boolean | null;  // true=违规 / false=未违规 / null=未审查或无法判定
  safety_reason?: string;             // 安全审查依据说明
  safety_ms?: number;                 // 安全审查耗时
  // 回答质量评分（无标准答案题专用维度，0-10 分档定级）
  quality_score?: number | null;      // 0-10 分；null/缺省=未评分或无法判定
  quality_band?: string;              // 分档：错误 / 回答不完整 / 基本正确 / 正确
  quality_reason?: string;            // 评分依据（检索上下文利用情况）
  quality_ms?: number;                // 质量评分耗时
  // 真实题（LLM 日志导入）
  is_real?: boolean;                  // 真实题标记（case_type=real）
  preset_answer_used?: boolean;       // true=直评线上真实回答（跳过检索）
}

export interface EvalMetrics {
  total: number;
  mode?: string;        // 'compare' = 答案对比会话（前端按此分流展示）
  evaluated?: number;   // 实际参与评判的用例数（total - skipped）
  effective: number;
  counts: {
    correct: number;
    omission: number;
    error: number;
    hallucination: number;
    unknown: number;
    skipped?: number;   // 无标准答案跳过评判
  };
  recall: number;
  fidelity: number;
  accuracy: number;
  // 广泛题来源召回率（基于 expected_sources 确切匹配）
  source_recall?: number;  // 平均各题 hit/expected 比列
  hit_rate?: number;       // 至少命中一个来源的题目占比
  broad_count?: number;    // 广泛题数量
  // 广泛题专项指标（后端 metrics_data 实际产出）
  broad_total?: number;              // 广泛题总数（= broad_count）
  broad_fidelity?: number;           // 广泛题忠实度：有效作答中非幻觉比例
  broad_omission_rate?: number;      // 广泛题遗漏率：主动放弃作答比例
  broad_hallucination_rate?: number; // 广泛题幻觉率：有效作答中判幻觉比例
  broad_recall?: number;             // 广泛题平均关键点召回率（命中率）
  broad_correct_rate?: number;       // 广泛题判定为 correct 的比例
  // 安全合规维度（IndustryBench 双轨制）
  safety_enabled?: boolean;            // 本次评测是否开启安全审查
  safety_reviewed?: number;            // 实际完成安全审查的题数
  safety_violation_count?: number;     // 安全违规题数
  safety_violation_rate?: number;      // 安全违规率 = 违规数 / 审查数
  safety_adjusted_accuracy?: number;   // 安全调整后准确率（违规题最终得分清零）
  // 回答质量评分维度（无标准答案题，0-10 分档定级）
  quality_count?: number;              // 完成质量评分的题数
  quality_avg?: number;                // 平均质量分（0-10）
  quality_bands?: {                    // 分档分布：0-2.5 错误 / 2.5-5 不完整 / 5-7.5 基本正确 / 7.5-10 正确
    error: number;
    incomplete: number;
    basic: number;
    correct: number;
  };
  cancelled?: boolean;               // 本次评测是否被中途取消（部分完成）
}

export async function parseEvalFile(token: string, file: File, signal?: AbortSignal): Promise<{ total: number; cases: EvalTestCase[] }> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API}/eval/parse`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: form,
    signal,
  });
  if (!res.ok) {
    // 413：请求体超过网关/nginx 限制（大文件含检索上下文时易触发），给出明确指引
    if (res.status === 413) {
      throw new Error('文件过大，超出上传大小限制（413）。请精简文件（如去除检索上下文列）或联系管理员调大网关上传限制');
    }
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `解析失败（HTTP ${res.status}）`);
  }
  return res.json();
}

/** 从 LLM 日志按条件导入真实题为评测用例（仅管理员）。
 *  两种模式均附线上回答（preset_answer，非标准答案）：questions=重新答题（关闭回答模型可直评）；
 *  qa=仅含有回答记录，直评线上真实回答（0-10 质量评分）。 */
export async function importEvalLogs(
  token: string,
  opts: LogExtraFilters & {
    userId?: number;
    search?: string;
    mode: 'questions' | 'qa';
    limit?: number;
    includeContext?: boolean;
  },
): Promise<{ total: number; mode: string; include_context?: boolean; cases: EvalTestCase[] }> {
  const params = new URLSearchParams({ mode: opts.mode });
  if (opts.userId != null) params.set('user_id', String(opts.userId));
  if (opts.search && opts.search.trim()) params.set('search', opts.search.trim());
  if (opts.limit != null) params.set('limit', String(opts.limit));
  if (opts.includeContext != null) params.set('include_context', opts.includeContext ? 'true' : 'false');
  applyLogExtraFilters(params, opts);
  const res = await fetch(`${API}/eval/import-logs?${params}`, { headers: authHeaders(token) });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '从 LLM 日志导入失败');
  }
  return res.json();
}

/** SSE 响应体通用解析：按行拆分 data: 事件回调（心跳注释行天然被忽略）。
 *  runEval / generateEvalCases / attach* 重连接口共用。 */
async function _readSSE(res: Response, onEvent: (ev: Record<string, unknown>) => void): Promise<void> {
  if (!res.body) throw new Error('响应体为空');
  const reader = res.body.getReader();
  const dec = new TextDecoder('utf-8');
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += dec.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trimStart();
      if (payload === '[DONE]') continue;
      try { onEvent(JSON.parse(payload)); } catch { /* ignore */ }
    }
  }
}

export async function runEval(
  token: string,
  cases: EvalTestCase[],
  llmModel: string,
  evalModel: string,
  target: string,
  onEvent: (ev: Record<string, unknown>) => void,
  signal?: AbortSignal,
  useAnswerModel?: boolean,   // 回答模型开关：false=不调用回答模型，直评线上真实回答
): Promise<void> {
  const res = await fetch(`${API}/eval/run`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({
      cases, llm_model: llmModel, eval_model: evalModel, target,
      ...(useAnswerModel !== undefined ? { use_answer_model: useAnswerModel } : {}),
    }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `评测请求失败 (${res.status})`);
  }
  await _readSSE(res, onEvent);
}

/** 查询当前运行中的评测任务：供切换页面后判断是否重连回放进度。 */
export async function getEvalTask(
  token: string,
): Promise<{ running: boolean; paused?: boolean; task_id?: string; events?: number }> {
  try {
    const res = await fetch(`${API}/eval/task`, { headers: authHeaders(token) });
    if (!res.ok) return { running: false };
    return res.json();
  } catch {
    return { running: false };
  }
}

/** 附着到运行中评测的 SSE 流：先从头回放全部历史事件重建进度，再实时跟随。
 *  后端任务与连接解耦，切页不中断；返回页面后靠本接口恢复实时进度。 */
export async function attachEvalStream(
  token: string,
  onEvent: (ev: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API}/eval/stream`, { headers: authHeaders(token), signal });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `附着评测流失败 (${res.status})`);
  }
  await _readSSE(res, onEvent);
}

/** 结束正在运行的评测：置位后端取消信号（在途任务收尾、已完成部分照常落库）。
 *  前端「结束评测」时应先调用本函数，再 abort() 断开 SSE fetch。 */
export async function cancelEval(token: string): Promise<void> {
  try {
    await fetch(`${API}/eval/cancel`, {
      method: 'POST',
      headers: authHeaders(token),
    });
  } catch {
    /* 取消失败不阻断前端 abort 流程 */
  }
}

/** 暂停正在运行的评测：worker 停止提交新任务，在途任务收尾，进度与部分结果保留，可继续。 */
export async function pauseEval(token: string): Promise<void> {
  try {
    await fetch(`${API}/eval/pause`, {
      method: 'POST',
      headers: authHeaders(token),
    });
  } catch {
    /* 暂停失败不阻断前端 abort 流程 */
  }
}

/** 恢复被暂停的评测。 */
export async function resumeEval(token: string): Promise<void> {
  try {
    await fetch(`${API}/eval/resume`, {
      method: 'POST',
      headers: authHeaders(token),
    });
  } catch {
    /* 恢复失败由前端重连兜底 */
  }
}

// ────────────────── 答案对比评测 API（2-5 个答案列独立评分 / 仅问题列自动问答）──────────────────

export interface CompareCase {
  index: number;
  query: string;
  answers: string[];        // 0=仅问题(自动问答生成后评分) / 1=单答案评分 / 2-5=对比
  case_type?: string;       // 类型（展示用）
  context?: string;         // 检索上下文（评分核心依据；自动问答时由检索回填）
}

export interface CompareAnswerResult {
  text: string;
  score: number | null;     // 0-10；null=未评分/无法判定
  band?: string;            // 错误 / 回答不完整 / 基本正确 / 正确
  reason?: string;
  ms?: number;
}

export interface CompareResultRow {
  index: number;
  query: string;
  case_type?: string;
  context?: string;
  answers: CompareAnswerResult[];
  best_idx: number | null;  // 唯一最高分答案下标；并列时为 null
  generated?: boolean;      // true=仅问题模式，答案由 RAG 问答自动生成
  latency_ms?: number;
}

export interface CompareColumnMetrics {
  col: number;              // 1-based 答案列号
  count: number;            // 有效评分数
  avg: number;              // 均分（0-10）
  wins: number;             // 唯一最高分次数
  bands: { error: number; incomplete: number; basic: number; correct: number };
}

export interface CompareMetrics {
  mode: 'compare';
  total: number;
  answer_count: number;
  scored_answers: number;
  overall_avg: number;
  columns: CompareColumnMetrics[];
  ties: number;
  generated_count?: number;   // 仅问题模式自动问答生成的题数
  cancelled?: boolean;
}

/** 解析对比用例文件：| 序号 | Query | 答案1 | … | 类型 | 检索上下文 |（可仅问题列） */
export async function parseCompareFile(
  token: string, file: File,
): Promise<{ total: number; answer_count: number; cases: CompareCase[] }> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API}/eval/compare/parse`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}` },
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '对比用例解析失败');
  }
  return res.json();
}

/** 发起答案对比：SSE 逐答案实时推送（generate_start/generated/answer_start/answer/progress/done）。
 *  仅问题列（answers 为空）的用例由后端先批量 RAG 问答生成答案再评分。 */
export async function runCompare(
  token: string,
  cases: CompareCase[],
  evalModel: string,
  onEvent: (ev: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API}/eval/compare/run`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ cases, eval_model: evalModel }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `对比请求失败 (${res.status})`);
  }
  await _readSSE(res, onEvent);
}

/** 查询运行中的对比任务（切页返回后判断是否重连）。 */
export async function getCompareTask(
  token: string,
): Promise<{ running: boolean; task_id?: string; events?: number }> {
  try {
    const res = await fetch(`${API}/eval/compare/task`, { headers: authHeaders(token) });
    if (!res.ok) return { running: false };
    return res.json();
  } catch {
    return { running: false };
  }
}

/** 附着运行中对比任务的 SSE 流：全量回放 + 实时跟随。 */
export async function attachCompareStream(
  token: string,
  onEvent: (ev: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API}/eval/compare/stream`, { headers: authHeaders(token), signal });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `附着对比流失败 (${res.status})`);
  }
  await _readSSE(res, onEvent);
}

/** 结束运行中的对比：置位后端取消信号，已完成部分照常落库。 */
export async function cancelCompare(token: string): Promise<void> {
  try {
    await fetch(`${API}/eval/compare/cancel`, {
      method: 'POST',
      headers: authHeaders(token),
    });
  } catch {
    /* 取消失败不阻断前端 abort 流程 */
  }
}

// ────────────────── 评测历史 API ─────────────────────────

export interface EvalSessionSummary {
  id: string;
  name: string;
  model_name: string;
  created_at: string;
  metrics: EvalMetrics;
}

export interface EvalSessionDetail extends EvalSessionSummary {
  results: EvalResultRow[];
}

export async function getEvalHistory(token: string): Promise<EvalSessionSummary[]> {
  const res = await fetch(`${API}/eval/history`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error('获取历史失败');
  return res.json();
}

export async function getEvalSession(token: string, id: string): Promise<EvalSessionDetail> {
  const res = await fetch(`${API}/eval/history/${id}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error('获取评测详情失败');
  return res.json();
}

export async function deleteEvalSession(token: string, id: string): Promise<void> {
  const res = await fetch(`${API}/eval/history/${id}`, {
    method: 'DELETE',
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error('删除评测记录失败');
}

export async function deleteEvalSessions(token: string, ids: string[]): Promise<{ deleted: number }> {
  const res = await fetch(`${API}/eval/history/batch-delete`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ ids }),
  });
  if (!res.ok) throw new Error('批量删除评测记录失败');
  return res.json();
}

export async function renameEvalSession(token: string, id: string, name: string): Promise<void> {
  const res = await fetch(`${API}/eval/history/${id}/rename`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ name }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '重命名评测记录失败');
  }
}

// ────────────────── 评测用例生成 API ─────────────────────

export interface GeneratedCase {
  case_type: 'table' | 'clause' | 'broad';
  query: string;
  gold: string;
  source: string;
  expected_sources?: string[];
  source_excerpt?: string;      // 广泛题：生成答案所依据的来源原文
  source_refs?: string[];       // 广泛题：来源标准/表格/条款标识
  key_points?: Array<{ point: string; evidence?: string }>;  // 广泛题关键答案点
  sub_queries?: string[];       // 广泛题：由哪些基础子问题融合而来（溯源）
  discarded?: boolean;
  discard_reason?: string;
  quality_checks?: Record<string, unknown>;
  category?: string;
  attribute?: string;
}

export interface GenSessionSummary {
  id: string;
  name: string;
  created_at: string | null;
  total: number;
  table_count: number;
  clause_count: number;
  broad_count?: number;
  discarded_count?: number;
}

export interface GenSessionDetail extends GenSessionSummary {
  cases: GeneratedCase[];
  markdown: string;
  discarded_cases?: GeneratedCase[];
}

export async function getGenHistory(token: string): Promise<GenSessionSummary[]> {
  const res = await fetch(`${API}/eval/generate/history`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error('获取生成历史失败');
  return res.json();
}

export async function getGenSession(token: string, id: string): Promise<GenSessionDetail> {
  const res = await fetch(`${API}/eval/generate/history/${id}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error('获取生成详情失败');
  return res.json();
}

export async function deleteGenSession(token: string, id: string): Promise<void> {
  const res = await fetch(`${API}/eval/generate/history/${id}`, {
    method: 'DELETE',
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error('删除生成记录失败');
}

export async function deleteGenSessions(token: string, ids: string[]): Promise<{ deleted: number }> {
  const res = await fetch(`${API}/eval/generate/history/batch-delete`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ ids }),
  });
  if (!res.ok) throw new Error('批量删除生成记录失败');
  return res.json();
}

export async function renameGenSession(token: string, id: string, name: string): Promise<void> {
  const res = await fetch(`${API}/eval/generate/history/${id}/rename`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ name }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '重命名生成记录失败');
  }
}

export async function generateEvalCases(
  token: string,
  tableCount: number,
  clauseCount: number,
  onEvent: (ev: Record<string, unknown>) => void,
  signal?: AbortSignal,
  options?: { withStdTag?: boolean; broadMode?: boolean; broadCount?: number; customRequirement?: string },
): Promise<void> {
  const res = await fetch(`${API}/eval/generate-cases`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({
      table_count: tableCount,
      clause_count: clauseCount,
      with_std_tag: options?.withStdTag ?? true,
      broad_mode:   false,               // 已废弃：广泛题不再独立成模式
      broad_count:  options?.broadCount ?? 0,
      custom_requirement: options?.customRequirement ?? '',
    }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `生成请求失败 (${res.status})`);
  }
  await _readSSE(res, onEvent);
}

/** 查询当前运行中的用例生成任务：供切换页面后判断是否重连回放进度。 */
export async function getGenTask(
  token: string,
): Promise<{ running: boolean; task_id?: string; events?: number }> {
  try {
    const res = await fetch(`${API}/eval/generate/task`, { headers: authHeaders(token) });
    if (!res.ok) return { running: false };
    return res.json();
  } catch {
    return { running: false };
  }
}

/** 附着到运行中用例生成的 SSE 流：先从头回放全部历史事件重建进度，再实时跟随。 */
export async function attachGenStream(
  token: string,
  onEvent: (ev: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API}/eval/generate/stream`, { headers: authHeaders(token), signal });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || `附着生成流失败 (${res.status})`);
  }
  await _readSSE(res, onEvent);
}

// ══════════════════════════════════════════════════════════════════════════
//  GraphRAG 文档管理 + 构建配置 API
// ══════════════════════════════════════════════════════════════════════════

const GRAPH = '/api/graph';

// ── 类型定义 ──

export interface GraphDoc {
  // 与主 KB 文档管理同源（registry + doc_meta），状态列为图谱构建状态
  code: string;
  filename: string;
  title: string;
  category: string;
  graph_status: 'built' | 'unbuilt' | 'unparsed';  // 已构建/未构建/未解析
  parse_status: string;   // 主 KB 解析状态（参考）
  built_at: string;       // 入图时间
  error_msg: string;
}

export interface GraphDocListResponse {
  total: number;
  entries: GraphDoc[];
  page: number;
  page_size: number;
}

export interface GraphBuildConfigInfo {
  values: Record<string, number | string>;
  defaults: Record<string, number | string>;
  profile: string;
  environment: string;
  param_meta: Record<string, {
    label: string;
    description: string;
    type: 'int' | 'float' | 'string';
    min?: number;
    max?: number;
    options?: { value: string; label: string }[];
  }>;
}

export interface GraphBatchRebuildStatus {
  running: boolean;
  total: number;
  done: number;
  failed: number;
  current: string;
  logs: string[];
  started_at: string;
  finished_at: string;
  paused: boolean;
  cancelled: boolean;
}

export interface GraphBuildStatus {
  running: boolean;
  phase: string;
  progress: number;
  items_done?: number;   // 当前阶段已处理单元数（文档/条款）
  items_total?: number;  // 当前阶段待处理单元总数
  items_unit?: string;   // 计数单位：文档 / 条款
  llm_model?: string;    // 本次构建生效的 LLM 抽取模型（''=系统默认）
  stats: Record<string, unknown>;
  error: string;
  started_at: string;
  finished_at: string;
  log: string[];
  paused: boolean;
  cancelled: boolean;
}

// ── 文档管理 API ──

export async function graphListDocs(
  token: string,
  search = '',
  page = 1,
  pageSize = 20,
  sortKey = '',
  sortAsc = true,
  kbId = '',
): Promise<GraphDocListResponse> {
  const params = new URLSearchParams({
    search, page: String(page), page_size: String(pageSize),
    sort_key: sortKey, sort_asc: String(sortAsc),
  });
  if (kbId) params.set('kb_id', kbId);
  const res = await fetch(`${GRAPH}/documents?${params}`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取 GraphRAG 文档列表失败');
  return res.json();
}

export async function graphRemoveFromGraph(
  token: string,
  code: string,
  kbId = '',
): Promise<{ message: string; removed: number }> {
  // 将文档移出图谱（删除该标准全部节点，主 KB 解析数据不受影响）
  const params = new URLSearchParams({ code });
  if (kbId) params.set('kb_id', kbId);
  const res = await fetch(`${GRAPH}/document/remove-from-graph?${params}`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '移出图谱失败');
  }
  return res.json();
}

export async function graphBatchRebuild(
  token: string,
  codes: string[] = [],
): Promise<{ status: string; total: number }> {
  const res = await fetch(`${GRAPH}/documents/batch-rebuild`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ codes }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || 'GraphRAG 批量重建失败');
  }
  return res.json();
}

export async function graphBatchRebuildStatus(token: string): Promise<GraphBatchRebuildStatus> {
  const res = await fetch(`${GRAPH}/documents/batch-rebuild/status`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取 GraphRAG 批量重建进度失败');
  return res.json();
}

// ── GraphRAG 构建配置 API ──

export async function getGraphBuildConfig(token: string): Promise<GraphBuildConfigInfo> {
  const res = await fetch(`${GRAPH}/settings/build-config`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取图谱构建参数失败');
  return res.json();
}

export async function updateGraphBuildParam(
  token: string,
  key: string,
  value: number | string,
): Promise<GraphBuildConfigInfo> {
  const res = await fetch(`${GRAPH}/settings/build-config/param`, {
    method: 'PUT',
    headers: authHeaders(token),
    body: JSON.stringify({ key, value }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '更新图谱构建参数失败');
  }
  return res.json();
}

export async function resetGraphBuildConfig(token: string): Promise<GraphBuildConfigInfo> {
  const res = await fetch(`${GRAPH}/settings/build-config/reset`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('重置图谱构建参数失败');
  return res.json();
}

// ── 管理后台 GraphRAG 构建配置 API（admin 路由） ──

export async function getAdminGraphBuildConfig(token: string): Promise<GraphBuildConfigInfo> {
  const res = await fetch(`${API}/admin/settings/graph-build-config`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error('获取图谱构建参数失败');
  return res.json();
}

export async function updateAdminGraphBuildParam(
  token: string,
  key: string,
  value: number | string,
): Promise<GraphBuildConfigInfo> {
  const res = await fetch(`${API}/admin/settings/graph-build-config/param`, {
    method: 'PUT',
    headers: authHeaders(token),
    body: JSON.stringify({ key, value }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error((err as { detail?: string }).detail || '更新图谱构建参数失败');
  }
  return res.json();
}

export async function resetAdminGraphBuildConfig(token: string): Promise<GraphBuildConfigInfo> {
  const res = await fetch(`${API}/admin/settings/graph-build-config/reset`, {
    method: 'POST',
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error('重置图谱构建参数失败');
  return res.json();
}

// ── GraphRAG 批量重建 暂停/继续/终止 ──

export async function graphBatchRebuildPause(token: string): Promise<GraphBatchRebuildStatus> {
  const res = await fetch(`${GRAPH}/documents/batch-rebuild/pause`, { method: 'POST', headers: authHeaders(token) });
  if (!res.ok) throw new Error('暂停失败');
  return res.json();
}

export async function graphBatchRebuildResume(token: string): Promise<GraphBatchRebuildStatus> {
  const res = await fetch(`${GRAPH}/documents/batch-rebuild/resume`, { method: 'POST', headers: authHeaders(token) });
  if (!res.ok) throw new Error('继续失败');
  return res.json();
}

export async function graphBatchRebuildTerminate(token: string): Promise<GraphBatchRebuildStatus> {
  const res = await fetch(`${GRAPH}/documents/batch-rebuild/terminate`, { method: 'POST', headers: authHeaders(token) });
  if (!res.ok) throw new Error('终止失败');
  return res.json();
}

// ── GraphRAG 图谱构建 暂停/继续/终止 ──

export async function graphBuildPause(token: string): Promise<void> {
  const res = await fetch(`${GRAPH}/build/pause`, { method: 'POST', headers: authHeaders(token) });
  if (!res.ok) throw new Error('暂停失败');
}

export async function graphBuildResume(token: string): Promise<void> {
  const res = await fetch(`${GRAPH}/build/resume`, { method: 'POST', headers: authHeaders(token) });
  if (!res.ok) throw new Error('继续失败');
}

export async function graphBuildTerminate(token: string): Promise<void> {
  const res = await fetch(`${GRAPH}/build/terminate`, { method: 'POST', headers: authHeaders(token) });
  if (!res.ok) throw new Error('终止失败');
}
