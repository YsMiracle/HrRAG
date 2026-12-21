import { Component, useCallback, useEffect, useMemo, useRef, useState, type ErrorInfo, type ReactNode } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import ReactECharts from 'echarts-for-react';
import { getToken, getStoredUser, clearAuth } from '../auth';
import { useResizablePanel } from '../hooks/useResizablePanel';
import { useTheme } from '../hooks/useTheme';
import AppTopBar from '../components/AppTopBar';
import { IconChevronDown, IconChevronRight, IconBolt, IconEdit, IconCopy, IconCheck, IconRefresh, IconTrash, IconThumbUp, IconThumbDown, IconBook } from '../components/icons';
import {
  fetchMe, getPublicProfileInfo, postFeedback, type User, type ApiProfileInfo,
  graphListDocs, graphRemoveFromGraph,
  graphBuildPause, graphBuildResume, graphBuildTerminate, getGraphBuildConfig,
  type GraphDoc, type GraphBuildStatus, type KbEntry,
} from '../api';
import {
  initKbStore, setCurrentKbId, useCurrentKbId, useDefaultKbId, useKbList,
} from '../kbStore';

// ── 模型列表（与 Chat.tsx 同步；开源版默认阿里云百炼公开模型名） ──
const PRO_MODELS = [
  { id: 'qwen-max', name: 'Qwen-Max' },
  { id: 'qwen-plus', name: 'Qwen-Plus' },
  { id: 'qwen-turbo', name: 'Qwen-Turbo' },
  { id: 'qwen-flash', name: 'Qwen-Flash' },
  { id: 'qwen-long', name: 'Qwen-Long' },
  { id: 'deepseek-v3', name: 'DeepSeek-V3' },
  { id: 'deepseek-r1', name: 'DeepSeek-R1' },
];
const UAT_MODELS = [
  { id: 'qwen-max', name: 'Qwen-Max' },
  { id: 'qwen-plus', name: 'Qwen-Plus' },
  { id: 'qwen-turbo', name: 'Qwen-Turbo' },
  { id: 'qwen-flash', name: 'Qwen-Flash' },
  { id: 'qwen-long', name: 'Qwen-Long' },
  { id: 'deepseek-v3', name: 'DeepSeek-V3' },
  { id: 'deepseek-r1', name: 'DeepSeek-R1' },
];
const API_PROFILE_STORAGE_KEY = 'epistis_api_profile';

// ── 类型定义 ──
interface GraphConversation {
  id: string; title: string; created_at: string; updated_at: string;
}
interface GraphMessage {
  id: string; role: string; content: string; created_at: string;
  feedback?: string | null;
  confidence?: number | null;
  evidence?: { sources?: SourceItem[]; traversal?: TraversalItem[]; confidence?: number; timing?: Timing; tokens?: number } | null;
}
interface Timing {
  retrieve_ms?: number; first_token_ms?: number; total_ms?: number;
}
interface SourceItem {
  rank?: number;
  standard_code: string; clause_id?: string; table_id?: string;
  type: string; text_preview: string;
  score?: number; text?: string;
}
interface TraversalItem {
  path: string[]; target: string; hops: number;
}
interface GraphStatus {
  built: boolean; total_nodes?: number; total_edges?: number;
  total_communities?: number; built_at?: string; build_mode?: string;
  node_type_distribution?: Record<string, number>;
  edge_type_distribution?: Record<string, number>;
  top_degree_nodes?: { id: string; degree: number; type: string }[];
  connected_components?: number; message?: string;
}
const API = '/api';
function authHeaders(token: string) {
  return { 'Content-Type': 'application/json; charset=utf-8', Authorization: `Bearer ${token}` };
}

// ═══════════════════════════════════════════════════════════════════════
//  消息内容渲染（与主模块 Chat.tsx 完全一致）
// ═══════════════════════════════════════════════════════════════════════
// 规范化 Markdown 表格：移除表格各行之间多余的空行，使 GFM 能正确识别为一张完整表格
function normalizeMarkdownTables(content: string): string {
  if (!content) return '';
  const lines = content.split('\n');
  const result: string[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const nextLine = i + 1 < lines.length ? lines[i + 1] : '';
    const isHeaderRow = line.includes('|');
    const isSeparatorRow = nextLine.includes('|') && nextLine.includes('-') && /^[|\s\-:]+$/.test(nextLine);
    if (isHeaderRow && isSeparatorRow) {
      const tableLines: string[] = [line, nextLine];
      i += 2;
      while (i < lines.length) {
        const current = lines[i];
        if (current.trim() === '') { i++; continue; }
        if (current.includes('|')) { tableLines.push(current); i++; } else { break; }
      }
      // 表格前后强制保留空行：GFM 表格 body 延续到空行才结束，补回被吞掉的结尾空行防后续段落被吸进表格
      if (result.length && result[result.length - 1].trim() !== '') result.push('');
      result.push(tableLines.join('\n'));
      result.push('');
    } else {
      result.push(line);
      i++;
    }
  }
  return result.join('\n');
}

// 折叠过多连续空行
function collapseExcessiveNewlines(content: string): string {
  let result = content.replace(/\n{3,}/g, '\n\n');
  result = result.replace(/([ \x09]*[-*][ \x09]+[^\x0a]+\x0a)\x0a+(?=[ \x09]*[-*][ \x09]+)/g, '$1');
  return result;
}

// 将 LaTeX 行内公式 $...$ 转为 Unicode 可读文本
function convertLatexMath(content: string): string {
  if (!content) return content;
  return content.replace(/\x24([^\x24]+)\x24/g, (_, inner) => {
    let s = inner;
    s = s.replace(/_(\d)/g, (_m: string, n: string) => String.fromCharCode(0x2080 + parseInt(n)));
    const subMap: Record<string, number> = {
      a: 0x2090, e: 0x2091, o: 0x2092, x: 0x2093, h: 0x2095,
      k: 0x2096, l: 0x2097, m: 0x2098, n: 0x2099, p: 0x209A,
      s: 0x209B, t: 0x209C,
    };
    s = s.replace(/_([a-zA-Z])/g, (m: string, c: string) => {
      const code = subMap[c.toLowerCase()];
      return code ? String.fromCharCode(code) : m;
    });
    return s;
  });
}

// 预处理内容
function preprocessContent(content: string) {
  if (!content) return '';
  let result = content;
  result = normalizeMarkdownTables(result);
  result = collapseExcessiveNewlines(result);
  result = convertLatexMath(result);
  result = result.replace(/image_url:\s*(https?:\/\/[^\s}"']+)\}?/g, (_match, url) => {
    return `\n\n![文档图片](${url})\n\n`;
  });
  return result.trim();
}

// 图谱加载提示：容器内水平垂直居中 + 旋转环 + 省略号循环动画
function GraphLoadingHint() {
  const [dots, setDots] = useState('');
  useEffect(() => {
    const timer = setInterval(() => {
      setDots((d) => (d.length >= 3 ? '' : d + '·'));
    }, 400);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="graph-loading-hint">
      <span className="graph-loading-ring" />
      <div className="graph-loading-title">正在加载完整图谱数据{dots}</div>
      <div className="graph-loading-sub">节点与边数据量较大，首次加载可能需要数十秒，可先浏览上方图谱概况</div>
    </div>
  );
}

// ── 图谱概况：类型分布配色（与实体徽章同色系，暗色主题下同样可读） ──
const NODE_TYPE_COLORS: Record<string, string> = {
  standard: '#3b82f6', clause: '#22c55e', table: '#f59e0b',
  category: '#8b5cf6', attribute: '#06b6d4', refstandard: '#9ca3af',
};
const EDGE_PALETTE = ['#667eea', '#f59e0b', '#10b981', '#ef4444', '#06b6d4', '#8b5cf6', '#f472b6', '#84cc16'];
// 未知节点类型的兜底调色板：按序取色，保证分布条彼此可区分（不全部落同一灰蓝）
const NODE_FALLBACK_PALETTE = ['#667eea', '#f472b6', '#84cc16', '#f97316', '#14b8a6', '#a855f7', '#eab308', '#64748b'];

// 概况分布条：名称 + 比例条 + 计数（超出 limit 的类型聚合为「其他」）
function DistBars({ title, dist, colorOf, limit = 6 }: {
  title: string; dist: Record<string, number>;
  colorOf: (key: string, index: number) => string; limit?: number;
}) {
  const entries = Object.entries(dist).sort((a, b) => b[1] - a[1]);
  if (entries.length === 0) return null;
  const shown = entries.slice(0, limit);
  const restSum = entries.slice(limit).reduce((s, [, n]) => s + n, 0);
  const max = Math.max(1, ...entries.map(([, n]) => n));
  return (
    <div className="dist-col">
      <h4>{title}</h4>
      {shown.map(([k, n], i) => (
        <div key={k} className="dist-row" title={`${k}: ${n}`}>
          <span className="dist-name">{k}</span>
          <span className="dist-track">
            <span className="dist-fill" style={{ width: `${Math.max(3, (n / max) * 100)}%`, background: colorOf(k, i) }} />
          </span>
          <span className="dist-num">{n.toLocaleString()}</span>
        </div>
      ))}
      {restSum > 0 && (
        <div className="dist-row" title={`其他: ${restSum}`}>
          <span className="dist-name">其他</span>
          <span className="dist-track">
            <span className="dist-fill" style={{ width: `${Math.max(3, (restSum / max) * 100)}%`, background: '#9ca3af' }} />
          </span>
          <span className="dist-num">{restSum.toLocaleString()}</span>
        </div>
      )}
    </div>
  );
}

// 构建时间友好展示（ISO → 本地时间；解析失败原样返回）
function formatBuiltAt(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('zh-CN', { year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
}

// 思考过程可折叠组件
function ThinkingBlock({ content, isStreaming = false }: { content: string; isStreaming?: boolean }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="think-block">
      <button className="think-header" onClick={() => setExpanded((v) => !v)}>
        <span className="think-icon"><IconBolt size={14} /></span>
        <span>{isStreaming ? '思考中…' : '思考过程'}</span>
        {!isStreaming && <span className="think-chars">({content.length} 字)</span>}
        <span className={`think-toggle ${expanded ? 'expanded' : ''}`}>
          <IconChevronDown size={14} />
          <span>{expanded ? '收起' : '展开'}</span>
        </span>
      </button>
      {expanded && (
        <div className="think-content">
          <div className="markdown-body">
            {/* @ts-ignore */}
            <ReactMarkdown
              remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
              components={{
                p: ({ node, ...props }) => <p {...props} style={{ margin: '0 0 8px' }} />,
                pre: ({ node, ...props }) => <pre {...props} style={{ margin: '0 0 8px' }} />,
                table: MarkdownTable,
              }}
            >
              {content}
            </ReactMarkdown>
          </div>
        </div>
      )}
    </div>
  );
}

// Markdown 表格：外层横向滚动容器 + 保留原生 table 布局（避免 display:block 压窄列/竖排折断）
function MarkdownTable({ node, ...props }: any) {
  return (
    <div className="md-table-wrap">
      <table {...props} />
    </div>
  );
}

// 统一处理消息内容的渲染（与主模块一致）
function renderMessageContent(content: string) {
  if (!content) return null;

  const thinkStart = content.indexOf('<think>');
  if (thinkStart !== -1) {
    const thinkEnd = content.indexOf('</think>');
    if (thinkEnd !== -1) {
      const thinkContent = preprocessContent(content.slice(thinkStart + 7, thinkEnd).trim());
      const answerContent = content.slice(thinkEnd + 8).trim();
      return (
        <>
          <ThinkingBlock content={thinkContent} />
          {answerContent && (
            <div className="markdown-body">
              {/* @ts-ignore */}
              <ReactMarkdown
                remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
                components={{
                  p: ({ node, ...props }) => <p {...props} style={{ margin: '0 0 8px' }} />,
                  pre: ({ node, ...props }) => <pre {...props} style={{ margin: '0 0 8px' }} />,
                  table: MarkdownTable,
                }}
              >
                {preprocessContent(answerContent)}
              </ReactMarkdown>
            </div>
          )}
        </>
      );
    } else {
      const thinkContent = preprocessContent(content.slice(thinkStart + 7).trim());
      return <ThinkingBlock content={thinkContent} isStreaming />;
    }
  }

  // 尝试直接解析为 JSON
  try {
    const parsed = JSON.parse(content);
    return <pre className="msg-json">{JSON.stringify(parsed, null, 2)}</pre>;
  } catch { /* 忽略 */ }

  // 尝试从 ```json ... ``` 代码块中提取
  const codeBlockMatch = content.match(/```(?:json)?\s*([\s\S]*?)\s*```/);
  if (codeBlockMatch) {
    try {
      const parsed = JSON.parse(codeBlockMatch[1].trim());
      return <pre className="msg-json">{JSON.stringify(parsed, null, 2)}</pre>;
    } catch { /* 忽略 */ }
  }

  // 按 Markdown 渲染
  const processedContent = preprocessContent(content);
  return (
    <div className="markdown-body">
      {/* @ts-ignore ReactMarkdown 类型兼容问题 */}
      <ReactMarkdown
        remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
        components={{
          p: ({ node, ...props }) => <p {...props} style={{ margin: '0 0 8px' }} />,
          pre: ({ node, ...props }) => <pre {...props} style={{ margin: '0 0 8px' }} />,
          table: MarkdownTable,
        }}
      >
        {processedContent}
      </ReactMarkdown>
    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
//  OSS 批量导入弹窗（与主 KB OssImportModal 同风格）
// ════════════════════════════════════════════════════════════════════════
// OSS 批量导入弹窗已移除：文档列表与主 KB 文档管理同源，
// 导入/解析请在主模块“文档管理”页操作，本页仅负责入图构建与移出。


// ════════════════════════════════════════════════════════════════════════
//  知识库切换器（图谱页会话级选库：与问答共用 kbStore，全站单一来源）
// ════════════════════════════════════════════════════════════════════════
function GraphKbSwitch({ kbs, value, defaultId, onChange }: {
  kbs: KbEntry[]; value: string; defaultId: string; onChange: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  // 点击外部收起
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    return () => document.removeEventListener('mousedown', onDown);
  }, [open]);

  const current = kbs.find((k) => k.id === value);
  const label = current?.name || (value ? value : '默认知识库');

  return (
    <div className="graph-kb-switch" ref={wrapRef}>
      <button
        type="button"
        className={`graph-kb-btn ${open ? 'open' : ''}`}
        onClick={() => setOpen((v) => !v)}
        title={`当前知识库：${label}（点击切换浏览/构建目标库）`}
      >
        <IconBook size={14} />
        <span className="graph-kb-name">{label}</span>
        <IconChevronDown size={12} />
      </button>
      {open && (
        <div className="graph-kb-pop" role="menu" aria-label="切换知识库">
          <div className="graph-kb-pop-title">切换知识库（浏览与构建管理同步生效）</div>
          {kbs.length === 0 && <div className="graph-kb-empty">知识库列表加载中…</div>}
          {kbs.map((k) => (
            <button
              key={k.id}
              type="button"
              role="menuitem"
              className={`graph-kb-item ${k.id === value ? 'selected' : ''}`}
              onClick={() => { onChange(k.id); setOpen(false); }}
            >
              <span className="graph-kb-item-text">
                <span className="graph-kb-item-label">
                  {k.name}
                  {k.id === defaultId && <em className="graph-kb-default-tag">默认</em>}
                </span>
                <span className="graph-kb-item-hint">{k.embed_display}</span>
              </span>
              {k.id === value && <IconCheck size={13} />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}


// ════════════════════════════════════════════════════════════════════════
//  主组件
// ════════════════════════════════════════════════════════════════════════
function GraphRAGInner() {
  const token = getToken() || '';
  const navigate = useNavigate();
  const location = useLocation();
  const [user, setUser] = useState<User | null>(getStoredUser());
  const [theme, toggleTheme] = useTheme();

  // ── 知识库选择（会话级，与问答共用 kbStore 全站单一来源）──
  // 图谱浏览/构建管理均按生效库定向（kb_id），切换不改动服务端全局活跃库
  const kbList = useKbList();
  const currentKbId = useCurrentKbId();
  const defaultKbId = useDefaultKbId();
  const effectiveKbId = currentKbId || defaultKbId;
  const [kbReady, setKbReady] = useState(false);
  const kbReadyRef = useRef(false);
  // kb 代际守卫：切换库后递增，旧库在途慢响应回来时丢弃，避免覆盖新库状态
  const kbGenRef = useRef(0);
  const kbQS = effectiveKbId ? `kb_id=${encodeURIComponent(effectiveKbId)}` : '';

  // ── 标签页（从管理后台返回时恢复离开时的标签页） ──
  // ── 标签页（问答已合并至主对话窗口，本页仅保留图谱浏览与构建管理）──
  const [activeTab, setActiveTab] = useState<'graph' | 'build'>(() => {
    const t = (location.state as { tab?: string } | null)?.tab;
    return t === 'build' ? 'build' : 'graph';
  });

  // ── 模型选择 ──
  const [availableModels, setAvailableModels] = useState<{ id: string; name: string }[]>(() => {
    const p = localStorage.getItem(API_PROFILE_STORAGE_KEY) || 'uat';
    return p === 'uat' ? UAT_MODELS : PRO_MODELS;
  });
  const [selectedModel, setSelectedModel] = useState(() => {
    const p = localStorage.getItem(API_PROFILE_STORAGE_KEY) || 'uat';
    const models = p === 'uat' ? UAT_MODELS : PRO_MODELS;
    return models[0].id;
  });
  // 后端默认模型（管理员配置）：selectedModel 与之一致时请求不携带 model，
  // 由后端请求期实时取最新默认 → 管理员改动全局即时生效（本页无手动改选入口）
  const backendDefaultModelRef = useRef<string>(selectedModel);

  // ── 对话 ──
  const [conversations, setConversations] = useState<GraphConversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<GraphMessage[]>([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [streaming, setStreaming] = useState('');
  const [streamingSources, setStreamingSources] = useState<SourceItem[]>([]);
  const [streamingTraversal, setStreamingTraversal] = useState<TraversalItem[]>([]);
  const [streamingConfidence, setStreamingConfidence] = useState<number | null>(null);
  const [streamingTiming, setStreamingTiming] = useState<Timing | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  // 历史对话列表（左）：可折叠 + 可拖拽调宽，与主模块 Chat 行为一致
  const sidebarPanel = useResizablePanel({
    initialWidth: 220, min: 160, max: 440, direction: 'ltr',
    widthKey: 'graph_sidebar_width', collapsedKey: 'graph_sidebar_collapsed',
  });
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<Record<string, 'like' | 'dislike'>>({});
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editText, setEditText] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const buildPollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const prevBuildRunningRef = useRef(false);

  // ── 图谱状态 ──
  const [graphStatus, setGraphStatus] = useState<GraphStatus | null>(null);
  const [buildState, setBuildState] = useState<GraphBuildStatus | null>(null);

  // ── 构建模型（按次覆盖：仅影响本页触发的构建，不改动管理员全局默认） ──
  const [buildModelOptions, setBuildModelOptions] = useState<{ value: string; label: string }[]>([]);
  const [buildModel, setBuildModel] = useState('');
  const [buildModelDefault, setBuildModelDefault] = useState('');

  // ── 文档列表（与主 KB 文档管理同源，状态为图谱构建状态） ──
  const [docs, setDocs] = useState<GraphDoc[]>([]);
  const [docsTotal, setDocsTotal] = useState(0);
  const [docSearch, setDocSearch] = useState('');
  const [docActionMsg, setDocActionMsg] = useState('');
  const [selectedDocCodes, setSelectedDocCodes] = useState<Set<string>>(new Set());
  // 分页 + 排序（复用主 KB 文档管理模式）
  const [docPage, setDocPage] = useState(1);
  const [docPageSize, setDocPageSize] = useState(20);
  type DocSortKey = 'filename' | 'code' | 'category' | 'graph_status' | 'built_at';
  const [docSortKey, setDocSortKey] = useState<DocSortKey | null>(null);
  const [docSortAsc, setDocSortAsc] = useState(true);
  const docSortRef = useRef<{ key: DocSortKey | null; asc: boolean }>({ key: null, asc: true });
  const [docJumpPage, setDocJumpPage] = useState('');

  // ── 图谱浏览 ──
  const [graphData, setGraphData] = useState<{ nodes: unknown[]; edges: unknown[]; communities: unknown[]; stats: Record<string, unknown> } | null>(null);
  // 完整图谱加载态：概况（/graph/status 快速接口）先行展示，完整数据就绪后再渲染下方图谱
  const [graphDataLoading, setGraphDataLoading] = useState(false);
  const [graphDataError, setGraphDataError] = useState<string | null>(null);
  const graphLoadRef = useRef(false);
  // 图谱未就绪（后端 loading）轮询计数：3s × 60 ≈ 3min 上限，超限报错供手动重试
  const graphPollRef = useRef(0);
  const [entitySearch, setEntitySearch] = useState('');
  const [entityResults, setEntityResults] = useState<unknown[]>([]);
  const [selectedEntity, setSelectedEntity] = useState<Record<string, unknown> | null>(null);
  // 视图模式（参考 cosmos：社区聚合总览 + 节点聚焦 ego 网络 + 限流全局拓扑）
  const [viewMode, setViewMode] = useState<'community' | 'detail' | 'global' | 'focus'>('community');
  const [selCommunity, setSelCommunity] = useState<number | null>(null);
  const [focusNodeId, setFocusNodeId] = useState<string | null>(null);
  const [globalTopN, setGlobalTopN] = useState(200);
  const [nodeQuery, setNodeQuery] = useState('');

  // ── 初始化 ──
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    if (!token) { navigate('/login'); return; }
    fetchMe(token).then(setUser).catch(() => { clearAuth(); navigate('/login'); });
    loadApiProfile();
    loadConversations();
    // 构建模型选项与全局默认（与管理员后台同源，按 profile 动态注入）
    getGraphBuildConfig(token).then((c) => {
      const opts = c.param_meta?.graph_llm_model?.options ?? [];
      const cur = String(c.values?.graph_llm_model ?? '');
      setBuildModelOptions(opts);
      setBuildModel(cur);
      setBuildModelDefault(cur);
    }).catch(() => { /* 拉取失败保持空选项：构建仍按后端全局配置执行 */ });
    // 知识库列表就绪后再加载图谱概况/文档列表，避免先按错误库请求再重载
    initKbStore(token).finally(() => { kbReadyRef.current = true; setKbReady(true); });
  }, [token]); // eslint-disable-line

  // 知识库列表就绪：拉取概况与文档列表（完整图谱由浏览标签 effect 另行触发）
  useEffect(() => {
    if (!kbReady || !token) return;
    loadGraphStatus();
    loadDocs(docSearch, docPage);
  }, [kbReady]); // eslint-disable-line

  // ── 加载 API profile ──
  const loadApiProfile = useCallback(async () => {
    try {
      const info: ApiProfileInfo = await getPublicProfileInfo(token);
      localStorage.setItem(API_PROFILE_STORAGE_KEY, info.profile);
      const models = (info.options?.llm_model || [])
        .filter((o) => o.id).map((o) => ({ id: o.id!, name: o.display || o.id! }));
      const modelList = models.length > 0 ? models : (info.profile === 'uat' ? UAT_MODELS : PRO_MODELS);
      if (models.length > 0) { setAvailableModels(models); }
      else { setAvailableModels(info.profile === 'uat' ? UAT_MODELS : PRO_MODELS); }
      // 默认模型与主模块一致：优先后端配置的 llm_model，其次保留当前选中（若在列表内），否则首项
      const backendDefault = (info.llm_model && modelList.find((m) => m.id === info.llm_model))
        ? info.llm_model
        : modelList[0].id;
      const prevDefault = backendDefaultModelRef.current;
      backendDefaultModelRef.current = backendDefault;
      setSelectedModel((prev) => {
        // 无手动改选入口：之前跟随默认则继续跟随新默认，否则保留在列表内的选中项
        if (prev === prevDefault) return backendDefault;
        return modelList.find((m) => m.id === prev) ? prev : backendDefault;
      });
    } catch {
      const p = localStorage.getItem(API_PROFILE_STORAGE_KEY) || 'uat';
      const fb = p === 'uat' ? UAT_MODELS : PRO_MODELS;
      setAvailableModels(fb);
    }
  }, [token]);

  // ── 对话列表 ──
  const loadConversations = useCallback(async () => {
    try {
      const res = await fetch(`${API}/graph/conversations`, { headers: authHeaders(token) });
      if (res.ok) { setConversations(await res.json()); }
    } catch { /* ignore */ }
  }, [token]);

  const handleNewChat = async () => {
    try {
      const res = await fetch(`${API}/graph/conversations`, {
        method: 'POST', headers: authHeaders(token),
        body: JSON.stringify({ title: null }),
      });
      if (res.ok) {
        const conv = await res.json();
        setConversations((prev) => [conv, ...prev]);
        setActiveConvId(conv.id);
        setMessages([]);
      }
    } catch { /* ignore */ }
  };

  const selectConversation = async (id: string) => {
    setActiveConvId(id);
    try {
      const res = await fetch(`${API}/graph/conversations/${id}`, { headers: authHeaders(token) });
      if (res.ok) {
        const data = await res.json();
        setMessages(data.messages || []);
      }
    } catch { /* ignore */ }
  };

  const handleDeleteChat = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await fetch(`${API}/graph/conversations/${id}`, { method: 'DELETE', headers: authHeaders(token) });
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConvId === id) { setActiveConvId(null); setMessages([]); }
    } catch { /* ignore */ }
  };

  // ── 发送消息（流式） ──
  const sendMessage = async (rawQuestion: string) => {
    const question = rawQuestion.trim();
    if (!question || sending) return;

    let convId = activeConvId;
    if (!convId) {
      const res = await fetch(`${API}/graph/conversations`, {
        method: 'POST', headers: authHeaders(token),
        body: JSON.stringify({ title: question.slice(0, 30) }),
      });
      if (res.ok) {
        const conv = await res.json();
        convId = conv.id;
        setConversations((prev) => [conv, ...prev]);
        setActiveConvId(convId);
      }
    }
    if (!convId) return;

    // 添加用户消息到列表
    setMessages((prev) => [...prev, { id: `temp-${Date.now()}`, role: 'user', content: question, created_at: new Date().toISOString() }]);
    setSending(true);
    setStreaming('');
    setStreamingSources([]);
    setStreamingTraversal([]);
    setStreamingConfidence(null);
    setStreamingTiming(null);

    abortRef.current = new AbortController();
    try {
      const res = await fetch(`${API}/graph/query/stream`, {
        method: 'POST', headers: authHeaders(token),
        body: JSON.stringify({ query: question, conversation_id: convId, kb_id: effectiveKbId || null, model: undefined /* 无手动改选入口：始终跟随全局默认，避免竞态窗口固化旧模型 */ }),
        signal: abortRef.current.signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      const reader = res.body?.getReader();
      if (!reader) throw new Error('No reader');
      const decoder = new TextDecoder();
      let buffer = '';
      let answered = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          try {
            const evt = JSON.parse(line.slice(6));
            if (evt.type === 'graph_hit') {
              setStreamingSources(evt.sources || []);
              setStreamingTraversal(evt.traversal || []);
              setStreamingConfidence(typeof evt.confidence === 'number' ? evt.confidence : null);
              if (evt.timing) setStreamingTiming(evt.timing as Timing);
            } else if (evt.type === 'token') {
              setStreaming((prev) => prev + evt.content);
            } else if (evt.type === 'done') {
              // 完成 → 先追加助手消息（含流式 evidence），随后从后端重载以获取真实 ID
              answered = true;
              if (evt.timing) setStreamingTiming(evt.timing as Timing);
              setMessages((prev) => [...prev, {
                id: `msg-${Date.now()}`, role: 'assistant', content: evt.answer,
                created_at: new Date().toISOString(),
                confidence: typeof evt.confidence === 'number' ? evt.confidence : null,
                evidence: { sources: evt.sources, traversal: evt.traversal, confidence: evt.confidence, timing: evt.timing, tokens: evt.tokens },
              }]);
              setStreaming('');
            } else if (evt.type === 'error') {
              setStreaming(`错误: ${evt.message}`);
            }
          } catch { /* skip malformed */ }
        }
      }

      // 流结束后从后端重载对话：获取持久化消息的真实 ID 与 evidence，
      // 使删除/编辑/重新生成等操作能正确作用于后端
      if (answered && convId) {
        try {
          const r = await fetch(`${API}/graph/conversations/${convId}`, { headers: authHeaders(token) });
          if (r.ok) {
            const d = await r.json();
            if (Array.isArray(d.messages) && d.messages.length > 0) setMessages(d.messages);
          }
        } catch { /* 保留本地已追加消息 */ }
        loadConversations();
      }
    } catch (err: unknown) {
      if ((err as Error).name !== 'AbortError') {
        setMessages((prev) => [...prev, {
          id: `err-${Date.now()}`, role: 'assistant',
          content: `请求失败: ${(err as Error).message}`, created_at: new Date().toISOString(),
        }]);
      }
    } finally {
      setSending(false);
      abortRef.current = null;
    }
  };

  const handleSend = (e: React.FormEvent) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || sending) return;
    setInput('');
    sendMessage(q);
  };

  const handleStop = () => { abortRef.current?.abort(); setSending(false); };

  const handleCopy = (msgId: string, content: string) => {
    navigator.clipboard.writeText(content);
    setCopiedMsgId(msgId);
    setTimeout(() => setCopiedMsgId(null), 2000);
  };

  const handleRegenerate = async (m: GraphMessage) => {
    const idx = messages.findIndex((x) => x.id === m.id);
    if (idx < 1) return;
    const userMsg = messages[idx - 1];
    if (userMsg.role !== 'user') return;
    // 先删除后端旧问答对（按用户消息 ID 删除会同时移除随后的助手回复）
    if (activeConvId && !userMsg.id.startsWith('temp-')) {
      try {
        await fetch(`${API}/graph/conversations/${activeConvId}/messages/${userMsg.id}`, { method: 'DELETE', headers: authHeaders(token) });
      } catch (err) { console.error('删除消息失败:', err); }
    }
    setMessages((prev) => prev.slice(0, idx - 1));
    sendMessage(userMsg.content);
  };

  const handleDeleteMessage = async (msgId: string) => {
    const idx = messages.findIndex((m) => m.id === msgId);
    if (idx < 0) return;
    // 助手消息删除：定位配对的用户消息，按用户 ID 删除以移除整个问答对
    const userMsg = idx > 0 && messages[idx - 1].role === 'user' ? messages[idx - 1] : null;
    const targetId = userMsg ? userMsg.id : msgId;
    const toRemove = new Set<string>([msgId]);
    if (userMsg) toRemove.add(userMsg.id);
    if (activeConvId && !targetId.startsWith('temp-') && !targetId.startsWith('msg-') && !targetId.startsWith('err-')) {
      try {
        await fetch(`${API}/graph/conversations/${activeConvId}/messages/${targetId}`, { method: 'DELETE', headers: authHeaders(token) });
      } catch (err) { console.error('删除消息失败:', err); }
    }
    setMessages((prev) => prev.filter((m) => !toRemove.has(m.id)));
  };

  const handleDeleteUserMessage = async (msgId: string) => {
    const idx = messages.findIndex((m) => m.id === msgId);
    if (idx < 0) return;
    const assistantMsg = messages[idx + 1]?.role === 'assistant' ? messages[idx + 1] : null;
    const toRemove = new Set<string>([msgId]);
    if (assistantMsg) toRemove.add(assistantMsg.id);
    if (activeConvId && !msgId.startsWith('temp-')) {
      try {
        await fetch(`${API}/graph/conversations/${activeConvId}/messages/${msgId}`, { method: 'DELETE', headers: authHeaders(token) });
      } catch (err) { console.error('删除消息失败:', err); }
    }
    setMessages((prev) => prev.filter((m) => !toRemove.has(m.id)));
  };

  const handleEditMessage = (m: GraphMessage) => {
    if (m.role !== 'user') return;
    setEditingMsgId(m.id);
    setEditText(m.content);
  };

  const handleEditCancel = () => { setEditingMsgId(null); setEditText(''); };

  const handleEditSubmit = async (m: GraphMessage) => {
    const newText = editText.trim();
    if (!newText || sending) { setEditingMsgId(null); return; }
    setEditingMsgId(null);
    const idx = messages.findIndex((x) => x.id === m.id);
    if (idx < 0) return;
    const assistantMsg = messages[idx + 1]?.role === 'assistant' ? messages[idx + 1] : null;
    const toRemove = new Set<string>([m.id]);
    if (assistantMsg) toRemove.add(assistantMsg.id);
    // 删除后端旧问答对（按用户消息 ID）
    if (activeConvId && !m.id.startsWith('temp-')) {
      try {
        await fetch(`${API}/graph/conversations/${activeConvId}/messages/${m.id}`, { method: 'DELETE', headers: authHeaders(token) });
      } catch (err) { console.error('删除消息失败:', err); }
    }
    setMessages((prev) => prev.filter((x) => !toRemove.has(x.id)));
    sendMessage(newText);
  };

  const handleFeedback = async (msgId: string, type: 'like' | 'dislike') => {
    const prev = feedback;
    // 乐观更新：相同反馈再次点击 = 取消
    if (prev[msgId] === type) {
      const { [msgId]: _, ...rest } = prev;
      setFeedback(rest);
    } else {
      setFeedback({ ...prev, [msgId]: type });
    }
    // 仅对真实后端 ID 持久化（合成 ID 无法写入）
    if (msgId.startsWith('temp-') || msgId.startsWith('msg-') || msgId.startsWith('err-')) return;
    try {
      const res = await postFeedback(token, msgId, type);
      if (res.feedback) {
        setFeedback((s) => ({ ...s, [msgId]: res.feedback as 'like' | 'dislike' }));
      } else {
        setFeedback((s) => { const { [msgId]: _o, ...rest } = s; return rest; });
      }
    } catch (err) {
      console.error('反馈失败:', err);
      setFeedback(prev); // 回滚
    }
  };

  // ── 自动滚动 ──
  useEffect(() => { messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages, streaming]);

  // ── 从服务端消息同步 feedback 状态（加载对话时初始化，与主模块一致） ──
  useEffect(() => {
    const fb: Record<string, 'like' | 'dislike'> = {};
    for (const m of messages) {
      if (m.role === 'assistant' && m.feedback) fb[m.id] = m.feedback as 'like' | 'dislike';
    }
    setFeedback(fb);
  }, [messages]);

  // ── 图谱状态 ──
  const loadGraphStatus = useCallback(async () => {
    if (!kbReadyRef.current) return;
    const gen = kbGenRef.current;
    try {
      const res = await fetch(`${API}/graph/status${kbQS ? `?${kbQS}` : ''}`, { headers: authHeaders(token) });
      if (res.ok) {
        const data = await res.json();
        if (gen === kbGenRef.current) setGraphStatus(data);
      }
    } catch { /* ignore */ }
  }, [token, kbQS]);

  // ── 构建 ──
  const triggerBuild = async (mode: string, docCodes?: string[], force?: boolean) => {
    try {
      const body: Record<string, unknown> = { mode };
      if (docCodes && docCodes.length > 0) body.doc_codes = docCodes;
      if (force) body.force = true;
      if (effectiveKbId) body.kb_id = effectiveKbId;
      // 按次模型覆盖：选项就绪后才携带（''=系统默认），避免配置拉取失败时误覆盖全局配置
      if (buildModelOptions.length > 0) body.model = buildModel;
      const res = await fetch(`${API}/graph/build`, {
        method: 'POST', headers: authHeaders(token),
        body: JSON.stringify(body),
      });
      if (res.ok) {
        const data = await res.json().catch(() => null);
        if (data && data.ok === false) { setDocActionMsg(data.message || '构建触发失败'); return; }
        pollBuildStatus();
      } else {
        const detail = await res.json().catch(() => null);
        setDocActionMsg(`构建触发失败: ${detail?.detail || res.status}`);
      }
    } catch { /* ignore */ }
  };

  const stopBuildPoll = useCallback(() => {
    if (buildPollRef.current) { clearInterval(buildPollRef.current); buildPollRef.current = null; }
  }, []);

  const pollBuildStatus = useCallback(() => {
    stopBuildPoll();
    buildPollRef.current = setInterval(async () => {
      try {
        const res = await fetch(`${API}/graph/build/status`, { headers: authHeaders(token) });
        if (res.ok) {
          const state: GraphBuildStatus = await res.json();
          setBuildState(state);
          if (!state.running) {
            stopBuildPoll();
            loadGraphStatus();
            // 构建完成后图谱文件已更新：失效旧数据，回到图谱浏览时自动重载
            setGraphData(null);
            setGraphDataError(null);
          }
        }
      } catch { /* ignore */ }
    }, 1500);
  }, [token, stopBuildPoll, loadGraphStatus]);

  // 进入页面时恢复构建进度（切换页面后返回也能正确显示）
  useEffect(() => {
    if (!token) return;
    let alive = true;
    (async () => {
      try {
        const res = await fetch(`${API}/graph/build/status`, { headers: authHeaders(token) });
        if (res.ok) {
          const state: GraphBuildStatus = await res.json();
          if (!alive) return;
          setBuildState(state);
          if (state.running) pollBuildStatus();
        }
      } catch { /* ignore */ }
    })();
    return () => { alive = false; stopBuildPoll(); };
  }, [token, pollBuildStatus, stopBuildPoll]);

  // ── 图谱构建 暂停/继续/终止 ──
  const handleBuildPause = async () => {
    try { await graphBuildPause(token); setDocActionMsg('图谱构建已暂停'); }
    catch (e) { setDocActionMsg(`暂停失败: ${(e as Error).message}`); }
  };
  const handleBuildResume = async () => {
    try { await graphBuildResume(token); setDocActionMsg('图谱构建已继续'); }
    catch (e) { setDocActionMsg(`继续失败: ${(e as Error).message}`); }
  };
  const handleBuildTerminate = async () => {
    if (!confirm('确定终止图谱构建吗？')) return;
    try { await graphBuildTerminate(token); setDocActionMsg('正在终止图谱构建…'); }
    catch (e) { setDocActionMsg(`终止失败: ${(e as Error).message}`); }
  };

  // ── 图谱浏览数据加载 ──

  // ── 文档列表函数（与主 KB 文档管理同源；解析/上传请在文档管理页操作） ──
  const loadDocs = useCallback(async (
    search = '',
    page = 1,
    sk?: DocSortKey | null,
    sa?: boolean,
    size?: number,
  ) => {
    const sKey = sk !== undefined ? sk : docSortRef.current.key;
    const sAsc = sa !== undefined ? sa : docSortRef.current.asc;
    const pSize = size !== undefined ? size : docPageSize;
    if (!kbReadyRef.current) return;
    const gen = kbGenRef.current;
    try {
      const result = await graphListDocs(token, search, page, pSize, sKey ?? '', sAsc, effectiveKbId);
      if (gen !== kbGenRef.current) return;
      setDocs(result.entries);
      setDocsTotal(result.total);
    } catch { /* ignore */ }
  }, [token, docPageSize, effectiveKbId]);

  // 点击表头排序：同列切换升/降序，异列重置为升序，并回到第一页
  function handleDocSort(key: DocSortKey) {
    const newAsc = docSortKey === key ? !docSortAsc : true;
    setDocSortKey(key);
    setDocSortAsc(newAsc);
    docSortRef.current = { key, asc: newAsc };
    setDocPage(1);
    loadDocs(docSearch, 1, key, newAsc);
  }

  function handleDocPage(p: number) {
    if (p < 1 || p > Math.max(1, Math.ceil(docsTotal / docPageSize))) return;
    setDocPage(p);
    loadDocs(docSearch, p);
  }

  const docTotalPages = Math.ceil(docsTotal / docPageSize);
  /** 带省略号的页码序列：[1, '…', 4, 5, 6, '…', 122] */
  function docPageNumbers(): (number | string)[] {
    if (docTotalPages <= 9) return Array.from({ length: docTotalPages }, (_, i) => i + 1);
    const pages: (number | string)[] = [1];
    const start = Math.max(2, docPage - 2);
    const end = Math.min(docTotalPages - 1, docPage + 2);
    if (start > 2) pages.push('…');
    for (let i = start; i <= end; i++) pages.push(i);
    if (end < docTotalPages - 1) pages.push('…');
    if (docTotalPages > 1) pages.push(docTotalPages);
    return pages;
  }

  // 搜索防抖：docSearch 变化后 300ms 重新拉取并回到第一页
  useEffect(() => {
    const t = setTimeout(() => { setDocPage(1); loadDocs(docSearch, 1); }, 300);
    return () => clearTimeout(t);
  }, [docSearch]); // eslint-disable-line

  // 构建结束（running: true→false）后刷新文档列表，使状态由“未构建”更新为“已构建”
  useEffect(() => {
    const running = !!buildState?.running;
    if (prevBuildRunningRef.current && !running) { loadDocs(docSearch, docPage); }
    prevBuildRunningRef.current = running;
  }, [buildState]); // eslint-disable-line

  const toggleDocSelection = (code: string) => {
    setSelectedDocCodes((prev) => { const n = new Set(prev); n.has(code) ? n.delete(code) : n.add(code); return n; });
  };
  const toggleSelectAll = () => {
    if (selectedDocCodes.size === docs.length) setSelectedDocCodes(new Set());
    else setSelectedDocCodes(new Set(docs.map((d) => d.code)));
  };

  const handleBuildSelected = async (mode: string) => {
    if (selectedDocCodes.size === 0) return;
    setDocActionMsg(`正在对 ${selectedDocCodes.size} 个文档触发图谱构建（${mode === 'full' ? '完整' : '结构化'}）…`);
    triggerBuild(mode, Array.from(selectedDocCodes));
  };

  // 单文档入图构建（增量：仅重建该标准的图谱节点）
  const handleBuildDoc = (code: string) => {
    setDocActionMsg(`正在构建 ${code} 入图…`);
    triggerBuild('structured_only', [code]);
  };

  // 将文档移出图谱（主 KB 解析数据不受影响）
  const handleRemoveFromGraph = async (code: string) => {
    if (!confirm(`确认将 ${code} 移出图谱？仅删除图谱节点，主知识库解析数据不受影响。`)) return;
    try {
      const r = await graphRemoveFromGraph(token, code, effectiveKbId);
      setSelectedDocCodes((prev) => { const n = new Set(prev); n.delete(code); return n; });
      setDocActionMsg(r.message);
      loadDocs(docSearch, docPage);
      loadGraphStatus();
      // 图谱节点已变化：失效完整图谱缓存，回到图谱浏览时自动重载
      setGraphData(null);
      setGraphDataError(null);
    } catch (e) {
      setDocActionMsg(`移出图谱失败: ${(e as Error).message}`);
    }
  };

  // 完整图谱数据加载（慢路径）：与概况解耦，概况由 /graph/status 快速接口先行展示。
  // graphLoadRef 防止 StrictMode/竞态下的重复请求；失败记录错误供重试，避免无限自动重试。
  // 后端返回 { loading: true }（冷启动云端恢复/大图解析在途）时保持加载态 3s 轮询，
  // 不再因网关超时 503 直接报错；就绪后自动渲染并同步刷新概况。
  const loadGraphData = useCallback(async () => {
    if (graphLoadRef.current || !kbReadyRef.current) return;
    graphLoadRef.current = true;
    const gen = kbGenRef.current;
    setGraphDataLoading(true);
    setGraphDataError(null);
    let keepLoading = false;
    try {
      const dataRes = await fetch(`${API}/graph/data${kbQS ? `?${kbQS}` : ''}`, { headers: authHeaders(token) });
      if (!dataRes.ok) throw new Error(`HTTP ${dataRes.status}`);
      const d = await dataRes.json();
      if (gen !== kbGenRef.current) return; // 旧库慢响应：丢弃，finally 复位后由 effect 按新库重载
      if (d?.loading) {
        // 未就绪：保持 loading 态（防 effect 重入）定时轮询；超时上限后报错供手动重试
        graphPollRef.current += 1;
        if (graphPollRef.current <= 60) {
          keepLoading = true;
          window.setTimeout(() => {
            graphLoadRef.current = false;
            if (gen === kbGenRef.current) loadGraphData();
          }, 3000);
        } else {
          setGraphData(null);
          setGraphDataError('图谱加载超时（云端恢复/解析仍在进行），请稍后刷新重试');
        }
        return;
      }
      graphPollRef.current = 0;
      // 图谱未构建/构建中时后端可能返回 { error }，nodes/edges 缺失，需置空避免渲染崩溃
      if (Array.isArray(d?.nodes) && Array.isArray(d?.edges)) {
        setGraphData(d);
        loadGraphStatus(); // 冷启动恢复完成场景：概况同步刷新（此前可能显示未构建）
      } else {
        setGraphData(null);
        setGraphDataError(typeof d?.error === 'string' ? d.error : '图谱数据不可用');
      }
    } catch (e) {
      if (gen === kbGenRef.current) setGraphDataError(`图谱数据加载失败: ${(e as Error).message}`);
    } finally {
      if (!keepLoading) {
        graphLoadRef.current = false;
        setGraphDataLoading(false);
      }
    }
  }, [token, kbQS, loadGraphStatus]);

  // 进入图谱浏览即拉取概况（快速接口，毫秒级），不等完整图谱数据
  useEffect(() => {
    if (activeTab === 'graph' && kbReady) loadGraphStatus();
  }, [activeTab, kbReady, loadGraphStatus]);

  useEffect(() => {
    if (activeTab === 'graph' && kbReady && !graphData && !graphDataLoading && !graphDataError) loadGraphData();
  }, [activeTab, kbReady, graphData, graphDataLoading, graphDataError, loadGraphData]);

  // 切换知识库：失效概况/完整图谱/实体/视图状态并按新库重载（会话级，全站同步）
  const prevKbRef = useRef(effectiveKbId);
  useEffect(() => {
    if (prevKbRef.current === effectiveKbId) return;
    prevKbRef.current = effectiveKbId;
    kbGenRef.current += 1; // 作废所有旧库在途响应
    graphPollRef.current = 0;
    setGraphStatus(null);
    setGraphData(null);
    setGraphDataError(null);
    setSelectedEntity(null);
    setEntityResults([]);
    setViewMode('community');
    setSelCommunity(null);
    setFocusNodeId(null);
    setSelectedDocCodes(new Set());
    setDocPage(1);
    loadGraphStatus();
    loadDocs(docSearch, 1);
  }, [effectiveKbId]); // eslint-disable-line

  // 概况 + 完整图谱手动刷新（概况走快速接口，立即更新）
  const refreshGraph = useCallback(() => {
    loadGraphStatus();
    loadGraphData();
  }, [loadGraphStatus, loadGraphData]);

  // ── 实体搜索 ──
  const searchEntities = async () => {
    if (!entitySearch.trim()) return;
    try {
      const res = await fetch(`${API}/graph/search?q=${encodeURIComponent(entitySearch)}&limit=20${kbQS ? `&${kbQS}` : ''}`, { headers: authHeaders(token) });
      if (res.ok) { const d = await res.json(); setEntityResults(d.results || []); }
    } catch { /* ignore */ }
  };

  const loadEntityDetail = async (name: string) => {
    try {
      const res = await fetch(`${API}/graph/entity/${encodeURIComponent(name)}${kbQS ? `?${kbQS}` : ''}`, { headers: authHeaders(token) });
      if (res.ok) setSelectedEntity(await res.json());
    } catch { /* ignore */ }
  };

  // ── ECharts 图谱配置（memo：社区总览/社区详情/节点聚焦/全局 四种视图） ──
  const graphOption = useMemo(() => {
    if (!graphData || !Array.isArray(graphData.nodes) || !Array.isArray(graphData.edges)) return null;
    try {
      const nodes = graphData.nodes as VizNode[];
      const edges = graphData.edges as VizEdge[];
      if (viewMode === 'community') return buildCommunityOption(nodes, edges);
      if (viewMode === 'detail') {
        if (selCommunity == null) return buildCommunityOption(nodes, edges);
        return buildCommunityDetailOption(nodes, edges, selCommunity);
      }
      if (viewMode === 'focus') {
        const opt = focusNodeId ? buildFocusOption(nodes, edges, focusNodeId) : null;
        return opt ?? buildGlobalOption(nodes, edges, globalTopN);
      }
      return buildGlobalOption(nodes, edges, globalTopN);
    } catch (err) {
      console.error('构建图谱可视化配置失败:', err);
      return null;
    }
  }, [graphData, viewMode, selCommunity, focusNodeId, globalTopN]);

  // 社区 ID 列表（详情视图下拉切换用）
  const communityIds = useMemo(() => {
    if (!graphData || !Array.isArray(graphData.nodes)) return [] as number[];
    const set = new Set<number>();
    for (const n of graphData.nodes as VizNode[]) set.add(typeof n.community === 'number' ? n.community : -1);
    return Array.from(set).sort((a, b) => a - b);
  }, [graphData]);

  // 按名称搜索节点并聚焦（参考 cosmos sku-topology 交互）
  const focusNodeByQuery = () => {
    const q = nodeQuery.trim();
    if (!q || !graphData || !Array.isArray(graphData.nodes)) return;
    const nodes = graphData.nodes as VizNode[];
    const lower = q.toLowerCase();
    const hit = nodes.find((n) => n.id === q)
      || nodes.find((n) => (n.label || n.id).toLowerCase() === lower)
      || nodes.find((n) => (n.label || n.id).toLowerCase().includes(lower));
    if (hit) { setFocusNodeId(hit.id); setViewMode('focus'); loadEntityDetail(hit.id); }
  };

  const viewHint = viewMode === 'community' ? '按社区聚合：点击社区节点下钻内部子图'
    : viewMode === 'detail' ? '社区内子图：点击节点查看其 ego 网络'
    : viewMode === 'focus' ? '聚焦节点及其直接邻居的 ego 网络'
    : `全局按度 Top ${globalTopN} 节点（力导向布局）`;

  // ── 消息渲染使用模块级 renderMessageContent（与主模块一致） ──

  // ══════════════════════════════════════════════════════════════════════
  //  渲染
  // ══════════════════════════════════════════════════════════════════════
  return (
    <div className={`graph-rag-page ${theme}`}>
      <AppTopBar brand="Epistis" />
      <div className="graph-subnav">
        <div className="graph-subnav-tabs">
          <button className={`seg-btn ${activeTab === 'graph' ? 'active' : ''}`} onClick={() => setActiveTab('graph')}>图谱浏览</button>
          <button className={`seg-btn ${activeTab === 'build' ? 'active' : ''}`} onClick={() => setActiveTab('build')}>构建管理</button>
        </div>
        <div className="graph-subnav-right">
          <GraphKbSwitch kbs={kbList} value={effectiveKbId} defaultId={defaultKbId} onChange={setCurrentKbId} />
          <button className="seg-btn" onClick={() => navigate('/eval', { state: { target: 'graphrag' } })}>图谱评测</button>
        </div>
      </div>

      <div className="graph-rag-body">
        {/* 主区域 */}
        <main className="graph-rag-main">
          {/* ─── 标签页 2：图谱浏览 ─── */}
          {activeTab === 'graph' && (
            <div className="graph-browse-container">
              {graphStatus && !graphStatus.built ? (
                <div className="graph-not-built">
                  <p>知识图谱尚未构建</p>
                  <button onClick={() => setActiveTab('build')}>前往构建</button>
                </div>
              ) : (
                <>
                  {/* 图谱概况：/graph/status 快速接口毫秒级返回，先于完整图谱展示 */}
                  <div className="graph-overview">
                    <div className="graph-overview-head">
                      <span className="graph-overview-title">图谱概况</span>
                      {graphStatus?.built_at && (
                        <span className="graph-overview-meta">构建于 {formatBuiltAt(graphStatus.built_at)}</span>
                      )}
                      {graphStatus?.build_mode && (
                        <span className="graph-overview-meta">{graphStatus.build_mode === 'full' ? '完整构建' : '结构化构建'}</span>
                      )}
                      <span className={`graph-load-chip ${graphDataError ? 'error' : graphDataLoading || !graphData ? 'loading' : 'ready'}`}>
                        {graphDataError ? '完整图谱加载失败' : graphDataLoading || !graphData ? '完整图谱加载中…' : '完整图谱已就绪'}
                      </span>
                      <button className="graph-overview-refresh" onClick={refreshGraph} disabled={graphDataLoading}
                        title="刷新概况与完整图谱">
                        <IconRefresh size={13} /> 刷新
                      </button>
                    </div>
                    {graphStatus ? (
                      <>
                        <div className="graph-stat-cards">
                          <div className="stat-card"><div className="stat-num">{(graphStatus.total_nodes || 0).toLocaleString()}</div><div className="stat-label">节点</div></div>
                          <div className="stat-card"><div className="stat-num">{(graphStatus.total_edges || 0).toLocaleString()}</div><div className="stat-label">边</div></div>
                          <div className="stat-card"><div className="stat-num">{(graphStatus.total_communities || 0).toLocaleString()}</div><div className="stat-label">社区</div></div>
                          <div className="stat-card"><div className="stat-num">{(graphStatus.connected_components || 0).toLocaleString()}</div><div className="stat-label">连通分量</div></div>
                        </div>
                        <div className="graph-overview-dists">
                          <DistBars title="节点类型分布" dist={graphStatus.node_type_distribution || {}}
                            colorOf={(k, i) => NODE_TYPE_COLORS[k.toLowerCase()] || NODE_FALLBACK_PALETTE[i % NODE_FALLBACK_PALETTE.length]} />
                          <DistBars title="边类型分布" dist={graphStatus.edge_type_distribution || {}}
                            colorOf={(_, i) => EDGE_PALETTE[i % EDGE_PALETTE.length]} />
                          {(graphStatus.top_degree_nodes?.length ?? 0) > 0 && (
                            <div className="dist-col">
                              <h4>核心节点 Top 5</h4>
                              {graphStatus.top_degree_nodes!.slice(0, 5).map((n) => (
                                <button key={n.id} className="top-node-row" disabled={!graphData}
                                  title={graphData ? '点击聚焦该节点（ego 网络）' : '完整图谱加载完成后可聚焦'}
                                  onClick={() => { setFocusNodeId(n.id); setViewMode('focus'); loadEntityDetail(n.id); }}>
                                  <span className={`entity-type-badge type-${(n.type || '').toLowerCase()}`}>{n.type}</span>
                                  <span className="top-node-name">{n.id}</span>
                                  <span className="dist-num">{n.degree}</span>
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                      </>
                    ) : (
                      /* 概况请求在途：骨架占位，避免显示误导性的 0 */
                      <div className="graph-overview-skeleton">
                        <div className="skeleton-cards">{[0, 1, 2, 3].map((i) => <div key={i} className="skeleton-card" />)}</div>
                        <div className="skeleton-lines">{[0, 1, 2].map((i) => <div key={i} className="skeleton-line" />)}</div>
                      </div>
                    )}
                  </div>

                  <div className="graph-browse-body">
                    <div className="graph-canvas-col">
                      {/* 视图工具栏（参考 cosmos：社区聚合 / 节点聚焦 ego 网络 / 限流全局拓扑） */}
                      <div className="graph-view-toolbar">
                        <div className="graph-view-modes">
                          <button className={`view-mode-btn ${viewMode === 'community' || viewMode === 'detail' ? 'active' : ''}`}
                            onClick={() => { setViewMode('community'); setSelCommunity(null); }}>社区总览</button>
                          <button className={`view-mode-btn ${viewMode === 'global' ? 'active' : ''}`}
                            onClick={() => setViewMode('global')}>全局视图</button>
                          <button className={`view-mode-btn ${viewMode === 'focus' ? 'active' : ''}`}
                            disabled={!focusNodeId} onClick={() => setViewMode('focus')}>节点聚焦</button>
                        </div>
                        <div className="graph-view-ctx">
                          {viewMode === 'detail' && selCommunity != null && (
                            <>
                              <button className="graph-back-btn" onClick={() => { setViewMode('community'); setSelCommunity(null); }}>← 社区总览</button>
                              <select value={selCommunity} onChange={(e) => setSelCommunity(Number(e.target.value))} title="切换社区">
                                {communityIds.map((c) => <option key={c} value={c}>{c < 0 ? '未分组' : `社区 ${c}`}</option>)}
                              </select>
                            </>
                          )}
                          {viewMode === 'focus' && focusNodeId && (
                            <>
                              <button className="graph-back-btn" onClick={() => setViewMode(selCommunity != null ? 'detail' : 'community')}>← 返回</button>
                              <span className="graph-view-hint">聚焦：{focusNodeId}</span>
                            </>
                          )}
                          {viewMode === 'global' && (
                            <select value={globalTopN} onChange={(e) => setGlobalTopN(Number(e.target.value))} title="按度取 Top N 节点渲染">
                              {[100, 200, 300, 500].map((n) => <option key={n} value={n}>Top {n} 节点</option>)}
                            </select>
                          )}
                        </div>
                        <span className="graph-view-hint">{viewHint}</span>
                        <form className="graph-node-search" onSubmit={(e) => { e.preventDefault(); focusNodeByQuery(); }}>
                          <input value={nodeQuery} onChange={(e) => setNodeQuery(e.target.value)} placeholder="搜索节点并聚焦..." />
                          <button type="submit" disabled={!graphData} title={graphData ? undefined : '完整图谱加载完成后可用'}>聚焦</button>
                        </form>
                      </div>
                      {/* ECharts 图谱（roam 平移缩放 + 节点拖拽） */}
                      <div className="graph-canvas-wrap">
                        {graphOption ? (
                          <ReactECharts
                            option={graphOption}
                            notMerge
                            style={{ height: '100%', width: '100%', minHeight: 480 }}
                            onEvents={{
                              // eslint-disable-next-line @typescript-eslint/no-explicit-any
                              click: (params: any) => {
                                if (params.dataType !== 'node' || !params.data?.id) return;
                                const id = String(params.data.id);
                                if (viewMode === 'community') {
                                  // 社区总览：点击社区节点下钻到社区内部子图
                                  if (id.startsWith('comm-')) {
                                    setSelCommunity(Number(id.slice(5)));
                                    setViewMode('detail');
                                  }
                                  return;
                                }
                                // 详情/全局/聚焦：点击节点进入其 ego 网络
                                setFocusNodeId(id);
                                setViewMode('focus');
                                loadEntityDetail(id);
                              },
                            }}
                          />
                        ) : graphDataError ? (
                          <div className="graph-load-error">
                            <p>{graphDataError}</p>
                            <button onClick={loadGraphData}>重试加载</button>
                          </div>
                        ) : (
                          <GraphLoadingHint />
                        )}
                      </div>
                    </div>

                    {/* 右侧面板 */}
                    <div className="graph-browse-panel">
                      <h4>实体搜索</h4>
                      <div className="entity-search-bar">
                        <input value={entitySearch} onChange={(e) => setEntitySearch(e.target.value)}
                          placeholder="搜索实体..." onKeyDown={(e) => e.key === 'Enter' && searchEntities()} />
                        <button onClick={searchEntities}>搜索</button>
                      </div>
                      <div className="entity-results">
                        {(entityResults as Array<{ id: string; type: string; degree: number }>).map((r) => (
                          <div key={r.id} className="entity-item" onClick={() => loadEntityDetail(r.id)}>
                            <span className={`entity-type-badge type-${r.type?.toLowerCase()}`}>{r.type}</span>
                            <span className="entity-name">{r.id}</span>
                            <span className="entity-degree">度:{r.degree}</span>
                            <button className="entity-focus-btn" title="聚焦该节点（ego 网络）"
                              onClick={(e) => { e.stopPropagation(); setFocusNodeId(r.id); setViewMode('focus'); }}>⌖</button>
                          </div>
                        ))}
                      </div>
                      {selectedEntity && (
                        <div className="entity-detail">
                          <h4>{(selectedEntity as Record<string, unknown>).id as string}</h4>
                          <pre>{JSON.stringify(selectedEntity, null, 2)}</pre>
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* ─── 标签页 3：构建管理 ─── */}
          {activeTab === 'build' && (
            <div className="graph-build-container">
              <h3>GraphRAG 构建管理</h3>

              {/* ── 图谱状态卡片 ── */}
              <div className="build-status-card">
                <div className="build-status-header">
                  <span className={`build-status-badge ${graphStatus?.built ? 'built' : 'not-built'}`}>
                    {graphStatus?.built ? '已构建' : '未构建'}
                  </span>
                  {graphStatus?.built_at && <span className="build-time">构建于: {graphStatus.built_at}</span>}
                  {graphStatus?.build_mode && <span className="build-mode">模式: {graphStatus.build_mode}</span>}
                </div>
                {graphStatus?.built && (
                  <div className="build-stats-grid">
                    <div>节点: {graphStatus.total_nodes}</div>
                    <div>边: {graphStatus.total_edges}</div>
                    <div>社区: {graphStatus.total_communities}</div>
                    <div>连通分量: {graphStatus.connected_components}</div>
                  </div>
                )}
              </div>

              {/* ── 图谱构建（位于文档列表之上） ── */}
              <div className="graph-build-section">
                <h4>图谱构建</h4>
                <div className="section-desc">
                  结构化构建基于已注册的文档索引快速构图；完整构建额外调用 LLM 抽取实体关系。
                  已有图谱时默认自动增量维护：仅处理新增/变更/删除的文档，未变更文档不重复抽取
                </div>
                <div className="build-model-row">
                  <label className="build-model-label" htmlFor="graph-build-model-select">构建模型</label>
                  <select
                    id="graph-build-model-select"
                    className="build-model-select"
                    value={buildModel}
                    disabled={!!buildState?.running || buildModelOptions.length === 0}
                    onChange={(e) => setBuildModel(e.target.value)}
                    title="仅影响本页触发的完整构建（LLM 抽取），不改动管理员全局默认"
                  >
                    {buildModelOptions.length === 0 && <option value="">加载中…</option>}
                    {buildModelOptions.map((o) => (
                      <option key={o.value} value={o.value}>{o.label}</option>
                    ))}
                  </select>
                  {buildModel !== buildModelDefault && <span className="build-model-tag">页面指定</span>}
                  <span className="build-model-hint">
                    {buildState?.running
                      ? '构建期间模型已锁定'
                      : '仅影响本页触发的完整构建；结构化构建零 LLM 开销'}
                  </span>
                </div>
                <div className="build-actions">
                  <button className="build-btn primary" onClick={() => triggerBuild('structured_only')}
                    disabled={buildState?.running}>
                    结构化构建（快速，零 LLM 开销）
                  </button>
                  <button className="build-btn secondary" onClick={() => triggerBuild('full')}
                    disabled={buildState?.running}>
                    完整构建（PageIndex + LLM 抽取）
                  </button>
                  <button className="build-btn tertiary"
                    title="忽略现有图谱与抽取台账，从零重建整图（所有文档重新 LLM 抽取，耗时较长）"
                    onClick={() => {
                      if (window.confirm('强制全量重建将忽略现有图谱，所有文档重新 LLM 抽取，耗时较长。确定继续？')) {
                        triggerBuild('full', undefined, true);
                      }
                    }}
                    disabled={buildState?.running}>
                    强制全量重建
                  </button>
                </div>
                {buildState && (
                  <div style={{
                    marginTop: 12, padding: '10px 14px', borderRadius: 8,
                    background: buildState.cancelled ? '#fef2f2' : buildState.paused ? '#fffbeb' : '#f0fdf4',
                    border: `1px solid ${buildState.cancelled ? '#fecaca' : buildState.paused ? '#fde68a' : '#bbf7d0'}`,
                  }}>
                    <div style={{ height: 8, background: '#e5e7eb', borderRadius: 4, marginBottom: 8, overflow: 'hidden' }}>
                      <div style={{
                        height: '100%', borderRadius: 4,
                        width: `${buildState.progress}%`,
                        background: buildState.cancelled ? '#ef4444' : buildState.paused ? '#f59e0b' : '#6366f1',
                        transition: 'width 0.3s',
                      }} />
                    </div>
                    {(() => {
                      const isIncremental = buildState.log?.some((l: string) => l.includes('增量模式') || l.includes('自动维护'));
                      const isFullBuild = buildState.log?.some((l: string) => l.includes('全量构建'));
                      return (isIncremental || isFullBuild) ? (
                        <span style={{
                          marginLeft: 8, fontSize: 11, padding: '1px 6px', borderRadius: 4,
                          background: isIncremental ? '#dbeafe' : '#fef3c7',
                          color: isIncremental ? '#1d4ed8' : '#b45309',
                          fontWeight: 600,
                        }}>{isIncremental ? '增量维护' : '全量构建'}</span>
                      ) : null;
                    })()}
                    <span className="build-model-chip" title="本次构建生效的 LLM 抽取模型">
                      模型: {buildModelOptions.find((o) => o.value === (buildState.llm_model ?? ''))?.label
                        || buildState.llm_model || '系统默认'}
                    </span>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, fontWeight: 600, marginBottom: 4 }}>
                      <span>
                        阶段: {buildState.phase || '准备中'}
                        {buildState.paused && <span style={{ color: '#b45309', marginLeft: 6 }}>— 已暂停</span>}
                        {buildState.cancelled && <span style={{ color: '#dc2626', marginLeft: 6 }}>— {buildState.running ? '正在终止…' : '已终止'}</span>}
                      </span>
                      <span>
                        {(buildState.items_total ?? 0) > 0 && (
                          <span style={{ color: '#6366f1', marginRight: 8 }}>
                            {buildState.items_done ?? 0}/{buildState.items_total} {buildState.items_unit || ''}
                          </span>
                        )}
                        {buildState.progress}%
                      </span>
                    </div>
                    {buildState.error && <div style={{ color: '#dc2626', fontSize: 12, marginBottom: 4 }}>{buildState.error}</div>}
                    <div style={{ maxHeight: 120, overflowY: 'auto', fontSize: 11.5, color: '#6b7280' }}>
                      {buildState.log?.slice(-20).map((l, i) => <div key={i} style={{ fontFamily: 'monospace', padding: '1px 0' }}>{l}</div>)}
                    </div>
                    {buildState.running && (
                      <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
                        {buildState.paused ? (
                          <button className="kbm-action-btn primary" onClick={handleBuildResume} disabled={buildState.cancelled} style={{ fontSize: 12, padding: '3px 10px' }}>继续</button>
                        ) : (
                          <button className="kbm-action-btn ghost" onClick={handleBuildPause} disabled={buildState.cancelled} style={{ fontSize: 12, padding: '3px 10px' }}>暂停</button>
                        )}
                        <button className="kbm-action-btn danger" onClick={handleBuildTerminate} disabled={buildState.cancelled}
                          style={{ fontSize: 12, padding: '3px 10px', background: '#fee2e2', color: '#b91c1c', border: '1px solid #fecaca' }}>
                          {buildState.cancelled ? '正在终止…' : '终止'}
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* ── 文档列表说明（与主 KB 文档管理同源） ── */}
              <div className="graph-doc-actions">
                <span style={{ fontSize: 12.5, color: 'var(--text-muted, #6b7280)' }}>
                  文档列表与主模块“文档管理”同步；如需上传/解析文档，请前往文档管理页，本页仅负责入图构建与移出。
                </span>
              </div>

              {docActionMsg && (
                <div className={`graph-doc-msg ${docActionMsg.includes('失败') ? 'err' : 'ok'}`}>
                  {docActionMsg}
                </div>
              )}

              {/* ── 已选文档操作栏 ── */}
              {selectedDocCodes.size > 0 && (
                <div className="graph-selected-bar">
                  <span className="selected-count">已选 {selectedDocCodes.size} 个文档</span>
                  <button className="graph-doc-action-btn primary" onClick={() => handleBuildSelected('structured_only')}
                    disabled={buildState?.running}>结构化构建所选</button>
                  <button className="graph-doc-action-btn primary" onClick={() => handleBuildSelected('full')}
                    disabled={buildState?.running}>完整构建所选</button>
                  <button className="graph-doc-action-btn" onClick={() => setSelectedDocCodes(new Set())}>取消选择</button>
                </div>
              )}

              {/* ── 文档列表 ── */}
              <div className="graph-doc-list">
                <div className="graph-doc-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
                  <span>文档列表 ({docsTotal})</span>
                  <input
                    value={docSearch}
                    onChange={(e) => setDocSearch(e.target.value)}
                    placeholder="搜索标准号 / 文件名 / 标题"
                    style={{ flex: 1, maxWidth: 300, fontSize: 12, padding: '4px 8px', border: '1px solid var(--border-color, #e5e7eb)', borderRadius: 6 }}
                  />
                  {docs.length > 0 && (
                    <label style={{ fontSize: 12, cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4, fontWeight: 400 }}>
                      <input type="checkbox" checked={selectedDocCodes.size === docs.length && docs.length > 0}
                        onChange={toggleSelectAll} style={{ accentColor: 'var(--primary, #667eea)' }} />
                      全选
                    </label>
                  )}
                </div>
                {docs.length === 0 ? (
                  <div className="graph-doc-empty">{docSearch ? `未找到匹配“${docSearch}”的文档` : '暂无文档，请先在主模块“文档管理”页上传并解析文档'}</div>
                ) : (
                  <table className="graph-doc-table">
                    <thead>
                      <tr>
                        <th className="graph-check-col">
                          <input type="checkbox" checked={selectedDocCodes.size === docs.length && docs.length > 0}
                            onChange={toggleSelectAll} style={{ accentColor: 'var(--primary, #667eea)' }} />
                        </th>
                        <th className="kb-sort-th" onClick={() => handleDocSort('filename')}>文件名{docSortKey === 'filename' ? (docSortAsc ? ' ↑' : ' ↓') : ''}</th>
                        <th className="kb-sort-th" onClick={() => handleDocSort('code')}>标准号{docSortKey === 'code' ? (docSortAsc ? ' ↑' : ' ↓') : ''}</th>
                        <th className="kb-sort-th" onClick={() => handleDocSort('graph_status')}>状态{docSortKey === 'graph_status' ? (docSortAsc ? ' ↑' : ' ↓') : ''}</th>
                        <th className="kb-sort-th" onClick={() => handleDocSort('built_at')}>构建时间{docSortKey === 'built_at' ? (docSortAsc ? ' ↑' : ' ↓') : ''}</th>
                        <th>操作</th>
                      </tr>
                    </thead>
                    <tbody>
                      {docs.map((doc) => (
                        <tr key={doc.code}>
                          <td className="graph-check-col">
                            <input type="checkbox" checked={selectedDocCodes.has(doc.code)}
                              onChange={() => toggleDocSelection(doc.code)} />
                          </td>
                          <td title={doc.filename}>{doc.filename}</td>
                          <td>{doc.code}</td>
                          <td>
                            <span className={`graph-doc-status ${doc.graph_status}`}>
                              {doc.graph_status === 'built' ? '已构建' :
                               doc.graph_status === 'unbuilt' ? '未构建' : '未解析'}
                            </span>
                          </td>
                          <td>{doc.built_at || '-'}</td>
                          <td>
                            <div className="graph-doc-action-row">
                              <button className="graph-doc-action-btn" onClick={() => handleBuildDoc(doc.code)}
                                disabled={doc.graph_status === 'unparsed' || buildState?.running}>
                                {doc.graph_status === 'built' ? '重新构建' : '入图构建'}
                              </button>
                              {doc.graph_status === 'built' && (
                                <button className="graph-doc-action-btn danger" onClick={() => handleRemoveFromGraph(doc.code)}
                                  disabled={buildState?.running}>移出图谱</button>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                {docsTotal > 0 && (
                  <div className="kbm-pagination">
                    <span className="kbm-page-info">共 {docsTotal} 条</span>
                    <button className="kbm-page-btn" disabled={docPage <= 1} onClick={() => handleDocPage(1)} title="首页">«</button>
                    <button className="kbm-page-btn" disabled={docPage <= 1} onClick={() => handleDocPage(docPage - 1)}>‹</button>
                    {docPageNumbers().map((p, i) =>
                      typeof p === 'string' ? (
                        <span key={`e${i}`} className="kbm-page-ellipsis">…</span>
                      ) : (
                        <button key={p} className={`kbm-page-btn ${p === docPage ? 'active' : ''}`} onClick={() => handleDocPage(p)}>{p}</button>
                      )
                    )}
                    <button className="kbm-page-btn" disabled={docPage >= docTotalPages} onClick={() => handleDocPage(docPage + 1)}>›</button>
                    <button className="kbm-page-btn" disabled={docPage >= docTotalPages} onClick={() => handleDocPage(docTotalPages)} title="末页">»</button>
                    {docTotalPages > 1 && (
                      <span className="kbm-page-jump">
                        跳至
                        <input type="text" className="kbm-page-jump-input" value={docJumpPage}
                          onChange={(e) => setDocJumpPage(e.target.value.replace(/\D/g, ''))}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              const p = parseInt(docJumpPage, 10);
                              if (p >= 1 && p <= docTotalPages) { handleDocPage(p); setDocJumpPage(''); }
                            }
                          }} />
                        页
                      </span>
                    )}
                    <span className="kbm-page-size">
                      每页
                      <select className="kbm-page-size-select" value={docPageSize}
                        onChange={(e) => {
                          const newSize = parseInt(e.target.value, 10);
                          setDocPageSize(newSize);
                          setDocPage(1);
                          loadDocs(docSearch, 1, undefined, undefined, newSize);
                        }}>
                        <option value={20}>20</option>
                        <option value={50}>50</option>
                        <option value={100}>100</option>
                      </select>
                      条
                    </span>
                  </div>
                )}
              </div>

            </div>
          )}
        </main>
      </div>

    </div>
  );
}

// ════════════════════════════════════════════════════════════════════════
//  ECharts 图谱可视化（参考 cosmos：社区聚合总览 + 节点聚焦 ego 网络 + 限流全局拓扑；roam 平移缩放 + draggable 节点拖拽）
// ════════════════════════════════════════════════════════════════════════
const NODE_COLORS: Record<string, string> = {
  Standard: '#3b82f6', Clause: '#22c55e', Table: '#f59e0b',
  Category: '#8b5cf6', Attribute: '#06b6d4', RefStandard: '#9ca3af',
  // LLM 抽取实体类型
  产品: '#ec4899', 测试方法: '#14b8a6', 性能指标: '#f43f5e',
  组织: '#a16207', 适用标准: '#eab308', 测试项目: '#84cc16',
  Unknown: '#6b7280',
};
const DEFAULT_NODE_COLOR = '#6b7280';
// 社区总览调色板
const COMMUNITY_PALETTE = [
  '#3b82f6', '#ec4899', '#22c55e', '#f59e0b', '#8b5cf6', '#06b6d4',
  '#f43f5e', '#84cc16', '#a16207', '#14b8a6', '#6366f1', '#d946ef',
];

interface VizNode { id: string; type: string; label?: string; degree?: number; description?: string; community?: number }
interface VizEdge { source: string; target: string; weight?: number; relations?: string[] }

function escapeHtml(str: string): string {
  return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function commLabel(cid: number): string {
  return cid < 0 ? '未分组' : `社区 ${cid}`;
}

/** 统一 tooltip（兼容社区聚合节点 / 普通节点 / 边） */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function graphTooltipFormatter(params: any): string {
  if (params.dataType === 'node') {
    const d = params.data || {};
    const extra: string[] = [];
    if (typeof d.members === 'number') extra.push(`成员: ${d.members}`);
    if (typeof d.degree === 'number') extra.push(`度: ${d.degree}`);
    if (d.types) extra.push(String(d.types));
    if (extra.length === 0 && d.value) extra.push(`类型: ${String(d.value)}`);
    return `<div style="padding:4px 8px"><strong>${escapeHtml(String(d.name ?? ''))}</strong><br/><span style="color:#9ca3af">${escapeHtml(extra.join(' · '))}</span></div>`;
  }
  if (params.dataType === 'edge') {
    const d = params.data || {};
    const rel = typeof d.count === 'number' ? `${d.count} 条边` : String(d.label ?? '');
    return `<div style="padding:4px 8px"><strong>${escapeHtml(rel)}</strong><br/><span style="color:#9ca3af">${escapeHtml(String(d.source ?? ''))} → ${escapeHtml(String(d.target ?? ''))}</span></div>`;
  }
  return '';
}

interface ForceOptionParams {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  nodes: Record<string, any>[];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  links: Record<string, any>[];
  categories: { name: string; itemStyle: { color: string } }[];
  showLabels: boolean;
  labelSize?: number;
  repulsion: number;
  edgeLength: number | [number, number];
  showLegend?: boolean;
  gravity?: number;
}

/** ECharts graph 力导向布局基础配置（roam + draggable，不再使用 circular 环形布局） */
function buildForceOption(p: ForceOptionParams) {
  return {
    animationDuration: 300,
    animationThreshold: 2000,
    legend: p.showLegend === false ? [] : [{
      type: 'scroll' as const,
      bottom: 8,
      left: 'center',
      data: p.categories.map((c) => c.name),
      textStyle: { color: '#9ca3af', fontSize: 11 },
    }],
    tooltip: {
      trigger: 'item' as const,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      formatter: graphTooltipFormatter as any,
    },
    series: [{
      type: 'graph' as const,
      layout: 'force' as const,
      roam: true,
      draggable: true,
      categories: p.categories,
      data: p.nodes,
      links: p.links,
      label: {
        show: p.showLabels,
        position: 'right' as const,
        fontSize: p.labelSize ?? 10,
        color: '#888',
        formatter: '{b}',
      },
      emphasis: {
        focus: 'adjacency' as const,
        label: { show: true },
        lineStyle: { width: 3 },
      },
      edgeLabel: { show: false },
      lineStyle: { color: 'source' as const, curveness: 0.15, width: 1, opacity: 0.45 },
      force: {
        repulsion: p.repulsion,
        gravity: p.gravity ?? 0.12,
        edgeLength: p.edgeLength,
        friction: 0.6,
        layoutAnimation: 'interactively' as const,
      },
    }],
  };
}

/** 按节点类型的 categories（详情/聚焦/全局视图共用） */
function typeCategories(nodes: VizNode[]) {
  const typeSet = Array.from(new Set(nodes.map((n) => n.type)));
  const categories = typeSet.map((t) => ({ name: t, itemStyle: { color: NODE_COLORS[t] ?? DEFAULT_NODE_COLOR } }));
  const catIndex = new Map(categories.map((c, i) => [c.name, i]));
  return { categories, catIndex };
}

/** 社区总览：节点按社区聚合、边按社区间连接数聚合（大图一眼可读） */
function buildCommunityOption(nodes: VizNode[], edges: VizEdge[]) {
  const safeNodes = Array.isArray(nodes) ? nodes : [];
  const safeEdges = Array.isArray(edges) ? edges : [];
  const groups = new Map<number, VizNode[]>();
  const nodeComm = new Map<string, number>();
  for (const n of safeNodes) {
    const c = typeof n.community === 'number' ? n.community : -1;
    nodeComm.set(n.id, c);
    const arr = groups.get(c);
    if (arr) arr.push(n); else groups.set(c, [n]);
  }
  const commIds = Array.from(groups.keys()).sort((a, b) => a - b);
  const categories = commIds.map((c, i) => ({
    name: commLabel(c),
    itemStyle: { color: COMMUNITY_PALETTE[i % COMMUNITY_PALETTE.length] },
  }));

  // 社区间边聚合
  const pairCount = new Map<string, number>();
  for (const e of safeEdges) {
    const cs = nodeComm.get(e.source);
    const ct = nodeComm.get(e.target);
    if (cs == null || ct == null || cs === ct) continue;
    const key = cs < ct ? `${cs}|${ct}` : `${ct}|${cs}`;
    pairCount.set(key, (pairCount.get(key) || 0) + 1);
  }
  const maxCount = Math.max(1, ...Array.from(pairCount.values()));

  const echartsNodes = commIds.map((c, i) => {
    const members = groups.get(c) || [];
    const typeCount = new Map<string, number>();
    for (const m of members) typeCount.set(m.type, (typeCount.get(m.type) || 0) + 1);
    const topTypes = Array.from(typeCount.entries()).sort((a, b) => b[1] - a[1]).slice(0, 3)
      .map(([t, cnt]) => `${t}×${cnt}`).join(' ');
    return {
      id: `comm-${c}`,
      name: `${commLabel(c)} (${members.length})`,
      value: members.length,
      members: members.length,
      types: topTypes,
      category: i,
      symbolSize: Math.min(24 + Math.sqrt(members.length) * 4, 80),
      itemStyle: { color: COMMUNITY_PALETTE[i % COMMUNITY_PALETTE.length] },
    };
  });

  const echartsLinks = Array.from(pairCount.entries()).map(([key, count]) => {
    const [a, b] = key.split('|');
    return {
      source: `comm-${a}`,
      target: `comm-${b}`,
      count,
      lineStyle: { width: Math.min(1 + (count / maxCount) * 7, 8), opacity: 0.5, curveness: 0.1 },
    };
  });

  return buildForceOption({
    nodes: echartsNodes, links: echartsLinks, categories,
    showLabels: true, labelSize: 11,
    repulsion: 600, edgeLength: [80, 160], gravity: 0.08, showLegend: false,
  });
}

/** 社区详情：社区内部子图（力导向，上限 300 节点） */
function buildCommunityDetailOption(nodes: VizNode[], edges: VizEdge[], comm: number) {
  const members = (Array.isArray(nodes) ? nodes : []).filter((n) => (typeof n.community === 'number' ? n.community : -1) === comm);
  const sorted = [...members].sort((a, b) => (b.degree ?? 0) - (a.degree ?? 0));
  const kept = sorted.slice(0, 300);
  const keptIds = new Set(kept.map((n) => n.id));
  const links = (Array.isArray(edges) ? edges : []).filter((e) => keptIds.has(e.source) && keptIds.has(e.target));
  const { categories, catIndex } = typeCategories(kept);
  const echartsNodes = kept.map((n) => ({
    id: n.id,
    name: n.label || n.id,
    value: n.type,
    degree: n.degree ?? 1,
    category: catIndex.get(n.type) ?? 0,
    symbolSize: Math.min(8 + Math.sqrt(n.degree ?? 1) * 2.5, 36),
    itemStyle: { color: NODE_COLORS[n.type] ?? DEFAULT_NODE_COLOR },
  }));
  const echartsLinks = links.map((l) => ({
    source: l.source,
    target: l.target,
    label: (l.relations && l.relations[0]) || '',
  }));
  return buildForceOption({
    nodes: echartsNodes, links: echartsLinks, categories,
    showLabels: kept.length <= 120, labelSize: 10,
    repulsion: 160, edgeLength: [40, 100],
  });
}

/** 节点聚焦：聚焦节点 + 直接邻居的 ego 网络（参考 cosmos sku-topology） */
function buildFocusOption(nodes: VizNode[], edges: VizEdge[], focusId: string) {
  const safeNodes = Array.isArray(nodes) ? nodes : [];
  const safeEdges = Array.isArray(edges) ? edges : [];
  const nodeById = new Map(safeNodes.map((n) => [n.id, n]));
  const center = nodeById.get(focusId);
  if (!center) return null;
  const incident = safeEdges.filter((e) => e.source === focusId || e.target === focusId);
  const neighborIds = new Set<string>([focusId]);
  for (const e of incident) { neighborIds.add(e.source); neighborIds.add(e.target); }
  let neigh = Array.from(neighborIds).map((id) => nodeById.get(id)).filter((n): n is VizNode => Boolean(n));
  let links = incident;
  if (neigh.length > 101) {
    // 超级节点防爆炸：保留中心 + 按度 Top 100 邻居
    neigh = [center, ...neigh.filter((n) => n.id !== focusId).sort((a, b) => (b.degree ?? 0) - (a.degree ?? 0)).slice(0, 100)];
    const ids = new Set(neigh.map((n) => n.id));
    links = incident.filter((e) => ids.has(e.source) && ids.has(e.target));
  }
  const { categories, catIndex } = typeCategories(neigh);
  const echartsNodes = neigh.map((n) => ({
    id: n.id,
    name: n.label || n.id,
    value: n.type,
    degree: n.degree ?? 1,
    category: catIndex.get(n.type) ?? 0,
    symbolSize: n.id === focusId ? 46 : Math.min(8 + Math.sqrt(n.degree ?? 1) * 2.5, 30),
    itemStyle: n.id === focusId
      ? { color: NODE_COLORS[n.type] ?? DEFAULT_NODE_COLOR, borderColor: '#111827', borderWidth: 2 }
      : { color: NODE_COLORS[n.type] ?? DEFAULT_NODE_COLOR },
  }));
  const echartsLinks = links.map((l) => ({
    source: l.source,
    target: l.target,
    label: (l.relations && l.relations[0]) || '',
  }));
  return buildForceOption({
    nodes: echartsNodes, links: echartsLinks, categories,
    showLabels: true, labelSize: 10,
    repulsion: 220, edgeLength: [60, 120],
  });
}

/** 全局视图：按度 Top N 节点 + 诱导子图（力导向，替代旧 circular 环形布局） */
function buildGlobalOption(nodes: VizNode[], edges: VizEdge[], topN: number) {
  const safeNodes = Array.isArray(nodes) ? nodes : [];
  const safeEdges = Array.isArray(edges) ? edges : [];
  const sorted = [...safeNodes].sort((a, b) => (b.degree ?? 0) - (a.degree ?? 0));
  const kept = sorted.slice(0, topN);
  const keptIds = new Set(kept.map((n) => n.id));
  const links = safeEdges.filter((e) => keptIds.has(e.source) && keptIds.has(e.target));
  const { categories, catIndex } = typeCategories(kept);
  const echartsNodes = kept.map((n) => ({
    id: n.id,
    name: n.label || n.id,
    value: n.type,
    degree: n.degree ?? 1,
    category: catIndex.get(n.type) ?? 0,
    symbolSize: Math.min(8 + Math.sqrt(n.degree ?? 1) * 2.5, 36),
    itemStyle: { color: NODE_COLORS[n.type] ?? DEFAULT_NODE_COLOR },
  }));
  const echartsLinks = links.map((l) => ({
    source: l.source,
    target: l.target,
    label: (l.relations && l.relations[0]) || '',
  }));
  return buildForceOption({
    nodes: echartsNodes, links: echartsLinks, categories,
    showLabels: kept.length <= 150, labelSize: 10,
    repulsion: 200, edgeLength: [50, 120],
  });
}

// ═══════════════════════════════════════════════════════════════════════
//  错误边界：防止渲染异常导致整页白屏
// ═══════════════════════════════════════════════════════════════════════
interface ErrorBoundaryState { hasError: boolean; message?: string }
class GraphErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error.message };
  }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('GraphRAG 渲染错误:', error, info);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: 48, textAlign: 'center', fontFamily: 'sans-serif' }}>
          <p style={{ color: '#dc2626', fontWeight: 600, fontSize: 16 }}>页面渲染出错</p>
          <p style={{ color: '#6b7280', fontSize: 13, margin: '8px 0 16px' }}>{this.state.message}</p>
          <button
            onClick={() => this.setState({ hasError: false })}
            style={{ padding: '8px 20px', background: '#667eea', color: '#fff', border: 'none', borderRadius: 8, cursor: 'pointer' }}
          >
            重试
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function GraphRAG() {
  return (
    <GraphErrorBoundary>
      <GraphRAGInner />
    </GraphErrorBoundary>
  );
}
