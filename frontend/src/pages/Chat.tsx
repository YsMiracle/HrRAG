import { Component, Fragment, type ReactNode, useCallback, useEffect, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { useResizablePanel } from '../hooks/useResizablePanel';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  type Conversation,
  type HighlightBox,
  type Message,
  type Trace,
  type User,
  deleteConversation,
  deleteMessagePair,
  getImageEvidenceSetting,
  getPageHighlight,
  getPresetQuestions,
  getPublicProfileInfo,
  getConversation,
  getMe,
  getMessageTrace,
  listConversations,
  postFeedback,
  reSignPageImage,
  streamQuery,
  cancelStreamQuery,
  createGraphConversation,
  streamGraphQuery,
  streamFusionQuery,
  saveTraceLog,
  getTraceLog,
  deleteTraceLogByMessage,
} from '../api';
import { clearAuth, getStoredUser, getToken } from '../auth';
import { useTheme } from '../hooks/useTheme';
import AppTopBar from '../components/AppTopBar';
import PillMenu from '../components/PillMenu';
import { initKbStore, reloadKbStore, setCurrentKbId, getEffectiveKbId, useCurrentKbId, useDefaultKbId, useKbList } from '../kbStore';
import { IconChevronDown, IconChevronRight, IconBolt, IconBook, IconRadio, IconRobot, IconEdit, IconCopy, IconCheck, IconRefresh, IconTrash, IconThumbUp, IconThumbDown, IconClose, IconMic } from '../components/icons';

// 内置兜底推荐问题（接口异常/未加载完成时展示；生效列表以系统设置按知识库配置为准）
const PRESET_QUESTIONS_FALLBACK = [
  '【GB/T 10002.1-2023】的冲锤质量和冲击高度中，公称外径 dₙ/mm为 50 时，H 级是多少？',
  '【GB/T 10002.1-2023】PVC-U管材外观、端面有哪些强制性质量要求？',
  '【GB/T 10002.1-2023】饮用水管材氯乙烯单体限量及配套卫生标准？',
  '对于耐油密封圈，若采用 IRM 903 标准油作为试验液体，在 100 ℃、70 h 的条件下，其体积变化应满足怎样的限值要求？',
  '对于同一密封圈，或沿挤出型材最大长度方向切割而成的密封圈，其硬度均匀性方面有什么具体限制？最大硬度和最小硬度之间的差值不应超过多少 IRHD？',
  '给水用硬聚氯乙烯（PVC-U）管材中，平均外径和不圆度下，平均外径的枚举值有哪些？',
];

// ── Wiki 路由结果 → 可读溯源步骤（区分已应用/显式范围/澄清/降级，避免“有回答就以为生效”）──
function formatWikiRouting(routing: Record<string, unknown> | undefined | null): string {
  if (!routing || typeof routing !== 'object') return '';
  const status = String(routing.status ?? '');
  const strategy = String(routing.strategy ?? '');
  const reason = String(routing.fallback_reason ?? '');
  const selected = Array.isArray(routing.selected_documents)
    ? (routing.selected_documents as Array<Record<string, unknown>>)
        .map((d) => String(d.code ?? '')).filter(Boolean)
    : [];
  const model = routing.decision_model ? `（决策模型 ${String(routing.decision_model_display || routing.decision_model)}）` : '';
  if (routing.applied === true && (strategy === 'wiki_decision' || strategy === 'wiki_scoring')) {
    // 纯评分 Top5（wiki_scoring）：高分文件编码+标题拼接 query 引导原链路检索，不限定文件范围
    const label = strategy === 'wiki_scoring' ? '评分 Top5 引导检索' : '决策选档';
    return `🧭 Wiki 路由已应用${model}：${label} ${selected.join('、') || '无文件'}`;
  }
  if (status === 'explicit') {
    return `🧭 显式文件范围生效：限定 ${selected.join('、') || '指定文件'} 内检索（未调用决策模型）`;
  }
  if (status === 'ambiguous') {
    const clarification = String(routing.clarification ?? '');
    return `🧭 Wiki 路由需要澄清${clarification ? `：${clarification}` : ''}`;
  }
  if (status === 'disabled') {
    return '🧭 Wiki 路由未启用，继续旧检索链路';
  }
  return `⚠️ Wiki 路由未应用${reason ? `（${reason}）` : ''}，已降级为同知识库旧检索`;
}

class ErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean }> {
  state = { hasError: false };
  static getDerivedStateFromError() { return { hasError: true }; }
  componentDidCatch(err: unknown) { console.error('Chat render error:', err); }
  render() {
    if (this.state.hasError) {
      return <div style={{ padding: 20, color: '#999', textAlign: 'center' }}>页面渲染出错，请刷新重试</div>;
    }
    return this.props.children;
  }
}

// 过滤 evidence 中的大型字段，防止 JSON.stringify 卡死浏览器
function sanitizeEvidence(ev: Record<string, unknown> | null): Record<string, unknown> | null {
  if (!ev || typeof ev !== 'object') return ev;
  const cleaned: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(ev)) {
    if (k === 'page_image_refs') {
      // 旧版 base64 大字段，替换为计数
      cleaned[k] = Array.isArray(v) ? `[${(v as unknown[]).length} refs]` : v;
    } else if (k === 'source' && v && typeof v === 'object') {
      cleaned[k] = sanitizeEvidence(v as Record<string, unknown>);
    } else {
      cleaned[k] = v;
    }
  }
  return cleaned;
}

// djb2 字符串哈希：为高亮 key 生成 chunk 身份指纹。
// 高亮结果依赖具体 chunk_text（后端按其匹配行坐标），故 key 必须区分不同 chunk，
// 否则同页不同问题会复用旧标注。相同 chunk 得到相同哈希，复用缓存无害。
function hashChunkText(s?: string): string {
  if (!s) return '0';
  let h = 5381;
  for (let i = 0; i < s.length; i++) {
    h = ((h << 5) + h + s.charCodeAt(i)) >>> 0;
  }
  return h.toString(36);
}

// 规范化 Markdown 表格：移除表格各行之间多余的空行，使 GFM 能正确识别为一张完整表格
function normalizeMarkdownTables(content: string): string {
  if (!content) return '';
  const lines = content.split('\n');
  const result: string[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const nextLine = i + 1 < lines.length ? lines[i + 1] : '';

    // 表头行：含 |
    // 分隔线行：仅含 | - : 和空白，且必须同时出现 | 与 -
    const isHeaderRow = line.includes('|');
    const isSeparatorRow =
      nextLine.includes('|') &&
      nextLine.includes('-') &&
      /^[|\s\-:]+$/.test(nextLine);

    if (isHeaderRow && isSeparatorRow) {
      // 收集表头 + 分隔线
      const tableLines: string[] = [line, nextLine];
      i += 2;

      // 继续收集数据行，跳过空行（这是问题根源）
      while (i < lines.length) {
        const current = lines[i];
        if (current.trim() === '') {
          i++;
          continue;
        }
        if (current.includes('|')) {
          tableLines.push(current);
          i++;
        } else {
          break;
        }
      }

      // 表格前后强制保留空行：GFM 表格 body 延续到空行才结束，
      // 收集数据行时吞掉的结尾空行必须补回，否则后续段落（如 **结论**）会被吸进表格渲染成表格行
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

// 折叠过多连续空行：3 个及以上换行 -> 2 个换行，并清理列表间多余空行
function collapseExcessiveNewlines(content: string): string {
  let result = content.replace(/\n{3,}/g, '\n\n');
  // 清理列表项之间的多余空行，使列表更紧凑（tight list）
  // 使用 [\x09] 代替 \s 避免匹配换行符；用 lookahead 避免消耗下一个列表项开头
  result = result.replace(/([ \x09]*[-*][ \x09]+[^\x0a]+\x0a)\x0a+(?=[ \x09]*[-*][ \x09]+)/g, '$1');
  return result;
}

// 将 LaTeX 行内公式 $...$ 转为 Unicode 可读文本（如 $d_1$ → d₁）
function convertLatexMath(content: string): string {
  if (!content) return content;
  return content.replace(/\x24([^\x24]+)\x24/g, (_, inner) => {
    let s = inner;
    // 数字下标: _0→₀ _1→₁ ... _9→₉
    s = s.replace(/_(\d)/g, (_m: string, n: string) => String.fromCharCode(0x2080 + parseInt(n)));
    // 常见字母下标
    const subMap: Record<string, number> = {
      a: 0x2090, e: 0x2091, o: 0x2092, x: 0x2093, h: 0x2095,
      k: 0x2096, l: 0x2097, m: 0x2098, n: 0x2099, p: 0x209A,
      s: 0x209B, t: 0x209C
    };
    s = s.replace(/_([a-zA-Z])/g, (m: string, c: string) => {
      const code = subMap[c.toLowerCase()];
      return code ? String.fromCharCode(code) : m;
    });
    return s;
  });
}

// 预处理内容：规范化表格、折叠空行、LaTeX→Unicode、将非标准的 image_url 提取并转换为标准 Markdown 图片语法
function preprocessContent(content: string) {
  if (!content) return '';
  let result = content;
  // 1. 先修复表格（去掉行间多余空行）
  result = normalizeMarkdownTables(result);
  // 2. 折叠其余位置的连续空行
  result = collapseExcessiveNewlines(result);
  // 3. 将 LaTeX 行内公式 $...$ 转为 Unicode 可读文本
  result = convertLatexMath(result);
  // 4. 匹配 image_url: xxx 并替换为 Markdown 图片，处理可能尾随的 } 或 "
  result = result.replace(/image_url:\s*(https?:\/\/[^\s}"']+)\}?/g, (_match, url) => {
    return `\n\n![文档图片](${url})\n\n`;
  });
  // 5. 去除首尾多余空白
  return result.trim();
}

// ── 内联来源引用（OpenEvidence 风格）───────────────────────────────
// 模型按提示词在正文引用句末输出〔来源N〕；渲染前转为锚点链接，
// 再由 ReactMarkdown 的 components.a 钩子渲染为内联胶囊。
// 匹配 〔来源12〕/〔来源14,15〕/〔来源14, 来源15〕/〔来源14、来源15〕/〔来源14和15〕
const CITE_RE = /〔来源\s*(\d+(?:\s*[,，、及和]\s*(?:来源\s*)?\d+)*)〕/g;

function preprocessCites(content: string): string {
  if (!content) return '';
  return content.replace(CITE_RE, (_m, numsRaw: string) => {
    const nums = (numsRaw.match(/\d+/g) || []).join(',');
    return `[〔来源${nums}〕](#cite-${nums})`;
  });
}

// ── 标准编号 → 完整标准名 替换（与后端 std_name_service 一致）────────
// 输入如 GB/T 10002.1-2023、GB_T_10002.1—2023、GBT 25462-2010；
// map 键为归一化编号（大写、去空格/下划线/斜杠、长横线→短横线）。
function normalizeStdCode(raw: string): string {
  return raw
    .toUpperCase()
    .replace(/[_\s/]/g, '')
    .replace(/[—–]/g, '-');
}

function applyStdNameMap(answer: string, map: Record<string, string>): string {
  if (!answer || !map || Object.keys(map).length === 0) return answer;
  return answer.replace(
    /(GB|JB|HG|SH|YY|QB|DB|ISO|EN|ASTM|DIN|JIS|ANSI|Q)(?:\s*[/_]\s*T\s*[/_]?\s*|T\s*[/_]\s*|\s*)(\d+(?:\.\d+)*)\s*([—\-–])\s*(\d{4})/gi,
    (full, _p, num, _dash, year) => {
      const key = normalizeStdCode(full);
      const name = map[key];
      if (!name) return full;
      // 原编号已带《…》则不再重复追加
      return full.endsWith('》') ? full : name;
    },
  );
}

// Markdown 表格：外层横向滚动容器 + 保留原生 table 布局。
// 旧实现对 <table> 直接设 display:block 会摧毁表格布局算法，导致列被压窄、
// 单元格内容竖排折断；改为 wrapper 承载 overflow-x，表格本身维持 display:table。
function MarkdownTable({ node, ...props }: any) {
  return (
    <div className="md-table-wrap">
      <table {...props} />
    </div>
  );
}

// ReactMarkdown components 公共覆盖：把 #cite- 锚点渲染为引用胶囊
// highlightedNums：当前高亮的来源编号集合（一句话多来源时整组全亮）
function markdownComponents(highlightedNums: number[]) {
  return {
    p: ({ node, ...props }: any) => <p {...props} style={{ margin: '0 0 8px' }} />,
    pre: ({ node, ...props }: any) => <pre {...props} style={{ margin: '0 0 8px' }} />,
    table: MarkdownTable,
    a: ({ href, children, ...props }: any) => {
      if (href && href.startsWith('#cite-')) {
        const nums = href.slice(6).split(',').filter(Boolean).map(Number);
        const isHighlight = highlightedNums.some((n) => nums.includes(n));
        return (
          <span
            className={`inline-cite${isHighlight ? ' hl' : ''}`}
            data-cites={nums.join(',')}
            onClick={(e) => {
              e.stopPropagation();
              window.dispatchEvent(new CustomEvent('cite-click', { detail: nums }));
              // 仅在当前气泡内定位 References（多对话/多消息不串扰到第一条）
              const bubble = (e.currentTarget as HTMLElement).closest('.bubble');
              if (bubble && nums.length > 0) {
                const el = bubble.querySelector(`.cite-ref-item[data-num="${nums[0]}"]`);
                el?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
              }
            }}
          >
            {children}
          </span>
        );
      }
      return <a href={href} {...props}>{children}</a>;
    },
  };
}

// ── 气泡底部 References（OpenEvidence 风格）────────────────────────
interface SourceRefItem {
  num?: number;
  standard_code?: string;
  clause_id?: string;
  table_id?: string;
  type?: string;
  page_label?: string;
  kb_id?: string;
  kb_name?: string;
}

interface PageImageItem {
  url?: string;
  page_label?: string;
  standard_code?: string;
  clause_id?: string;
  page_num?: number;
  chunk_text?: string;
}

function collectPageImages(evidence?: Record<string, unknown> | null): PageImageItem[] {
  if (!evidence) return [];
  const cwi = evidence.candidates_with_images as Array<Record<string, unknown>> | undefined;
  if (!Array.isArray(cwi)) return [];
  const imgs: PageImageItem[] = [];
  const seen = new Set<string>();
  for (const cand of cwi) {
    const pages = cand.page_images as Array<{ url?: string; page_num?: number; page_label?: string }> | undefined;
    if (!Array.isArray(pages)) continue;
    for (const p of pages) {
      if (!p || !p.url) continue;
      // 同标准+同页去重（多 chunk 命中同一页时只展示一次，chunk_text/page_num 保留供高亮）
      const dedupKey = `${cand.standard_code || ''}|${p.page_label || ''}|${p.url}`;
      if (seen.has(dedupKey)) continue;
      seen.add(dedupKey);
      imgs.push({
        url: p.url,
        page_label: p.page_label,
        standard_code: cand.standard_code as string | undefined,
        clause_id: cand.clause_id as string | undefined,
        page_num: (cand.page_num as number | undefined) ?? (p.page_num as number | undefined),
        chunk_text: cand.chunk_text as string | undefined,
      });
    }
  }
  return imgs;
}

function BubbleFoot({
  evidence,
  highlightedNums,
  highlightMap,
  onToggleHighlight,
  resignedImageUrls,
  onImgError,
  onImgClick,
}: {
  evidence?: Record<string, unknown> | null;
  highlightedNums?: number[];
  highlightMap?: Record<string, { on: boolean; boxes: HighlightBox[] | null; loading: boolean }>;
  onToggleHighlight?: (key: string, item: { standard_code?: string; page_num?: number; chunk_text?: string }) => void;
  resignedImageUrls?: Record<string, string>;
  onImgError?: (url: string) => void;
  onImgClick?: (url: string, alt: string, boxes?: HighlightBox[]) => void;
}) {
  const sources = (evidence?.sources as SourceRefItem[] | undefined) || [];
  const pageImages = collectPageImages(evidence);
  if (sources.length === 0 && pageImages.length === 0) return null;

  // 引用编号高亮 → 对应标准/页码集合，联动高亮气泡底部图片
  const hlRefKeys = new Set<string>();
  for (const s of sources) {
    if (highlightedNums?.includes(s.num ?? -1)) {
      hlRefKeys.add(`${s.standard_code || ''}|${s.page_label || ''}`);
    }
  }

  return (
    <div className="bubble-foot">
      {sources.length > 0 && (
        <div className="cite-refs">
          <div className="cite-refs-title">References</div>
          <ol className="cite-refs-list">
            {sources.map((s) => {
              const loc = s.clause_id ? `条款 ${s.clause_id}` : s.table_id ? `表 ${s.table_id}` : '';
              const page = s.page_label ? ` · 第 ${s.page_label} 页` : '';
              return (
                <li
                  key={`${s.num}-${s.standard_code}-${s.clause_id || s.table_id}`}
                  className={`cite-ref-item${highlightedNums?.includes(s.num ?? -1) ? ' hl' : ''}`}
                  data-num={s.num}
                >
                  <span className="cite-ref-num">{s.num}</span>
                  <span className="cite-ref-text">
                    {s.standard_code || '未知来源'}
                    {loc ? ` ${loc}` : ''}
                    {page}
                    {s.kb_name ? <span className="cite-ref-kb" title={`来源知识库：${s.kb_name}${s.kb_id ? ` (${s.kb_id})` : ''}`}> · {s.kb_name}</span> : ''}
                  </span>
                </li>
              );
            })}
          </ol>
        </div>
      )}
      {pageImages.length > 0 && (
        <div className="bubble-imgs">
          {pageImages.map((img, i) => {
            const resolvedUrl = (img.url && resignedImageUrls?.[img.url]) || img.url || '';
            const hlKey = `${img.standard_code || ''}|${img.page_label || ''}|${hashChunkText(img.chunk_text || '')}`;
            const hl = highlightMap?.[hlKey];
            const canHighlight = !!img.url && !!img.chunk_text && !!img.page_num;
            const boxes = hl?.on ? (hl.boxes ?? []) : [];
            const linked = hlRefKeys.has(`${img.standard_code || ''}|${img.page_label || ''}`);
            const altText = `${img.standard_code || ''} p.${img.page_label || '?'}`;
            return (
              <div key={`${img.url || ''}-${i}`} className={`bubble-img-wrap${linked ? ' linked' : ''}`}>
                <div className="bubble-img-box">
                  {img.url ? (
                    <img
                      src={resolvedUrl}
                      alt={altText}
                      className="bubble-img"
                      loading="lazy"
                      onError={() => img.url && onImgError?.(img.url)}
                      onClick={() => onImgClick?.(resolvedUrl, altText, hl?.on ? (hl.boxes ?? []) : undefined)}
                    />
                  ) : (
                    <div className="bubble-img-empty">图片待上传</div>
                  )}
                  {boxes.map((b, bi) => (
                    <div
                      key={bi}
                      className="bubble-img-hlbox"
                      style={{
                        left: `${b.x0}%`, top: `${b.y0}%`,
                        width: `${Math.max(0, b.x1 - b.x0)}%`,
                        height: `${Math.max(0, b.y1 - b.y0)}%`,
                      }}
                    />
                  ))}
                  {hl?.loading && <div className="bubble-img-loading">计算高亮…</div>}
                </div>
                {canHighlight && (
                  <button
                    className={`bubble-img-hlbtn${hl?.on ? ' on' : ''}`}
                    title={hl?.on ? '取消高亮' : '高亮检索上下文在本页的位置'}
                    onClick={() => onToggleHighlight?.(hlKey, {
                      standard_code: img.standard_code, page_num: img.page_num, chunk_text: img.chunk_text,
                    })}
                  >
                    <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
                      <circle cx="8" cy="8" r="3.5" />
                      <path d="M8 1.5V4M8 12v2.5M1.5 8H4M12 8h2.5" />
                    </svg>
                  </button>
                )}
                <div className="bubble-img-caption">{altText}</div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// 思考过程可折叠组件（MiniMax、DeepSeek-R1 等模型内置思考）
function ThinkingBlock({ content, isStreaming = false }: { content: string; isStreaming?: boolean }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="think-block">
      <button className="think-header" onClick={() => setExpanded(v => !v)}>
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

// 统一处理消息内容的渲染
function renderMessageContent(content: string, highlightedNums: number[] = []) {
  if (!content) return null;

  // 隐藏"来源编号：X,Y"行（交叉引用功能需要，但不展示给用户）
  const displayContent = content
    .split('\n')
    .filter(line => !/^\s*[-•]?\s*来源编号[：:]/.test(line))
    .join('\n');

  const comps = markdownComponents(highlightedNums);

  // 处理 </think> 思考块
  const thinkStart = displayContent.indexOf('<think>');
  if (thinkStart !== -1) {
    const thinkEnd = displayContent.indexOf('</think>');
    if (thinkEnd !== -1) {
      // 思考块已完整，默认折叠
      const thinkContent = preprocessContent(displayContent.slice(thinkStart + 7, thinkEnd).trim());
      const answerContent = displayContent.slice(thinkEnd + 8).trim();
      return (
        <>
          <ThinkingBlock content={thinkContent} />
          {answerContent && (
            <div className="markdown-body">
              {/* @ts-ignore */}
              <ReactMarkdown
                remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
                components={comps}
              >
                {preprocessCites(preprocessContent(answerContent))}
              </ReactMarkdown>
            </div>
          )}
        </>
      );
    } else {
      // 还在流式输出思考中
      const thinkContent = preprocessContent(content.slice(thinkStart + 7).trim());
      return <ThinkingBlock content={thinkContent} isStreaming />;
    }
  }

  // 1. 尝试直接解析为 JSON
  try {
    const parsed = JSON.parse(displayContent);
    return (
      <pre className="msg-json">
        {JSON.stringify(parsed, null, 2)}
      </pre>
    );
  } catch (e) {
    // 忽略错误，继续尝试其他方式
  }

  // 2. 尝试从 ```json ... ``` 代码块中提取并解析
  const codeBlockMatch = displayContent.match(/```(?:json)?\s*([\s\S]*?)\s*```/);
  if (codeBlockMatch) {
    try {
      const parsed = JSON.parse(codeBlockMatch[1].trim());
      return (
        <pre className="msg-json">
          {JSON.stringify(parsed, null, 2)}
        </pre>
      );
    } catch (e) {
      // 忽略错误
    }
  }
  

  // 3. 都不是 JSON，按 Markdown 渲染
  const processedContent = preprocessCites(preprocessContent(displayContent));
  return (
    <div className="markdown-body">
      {/* @ts-ignore ReactMarkdown 类型兼容问题 */}
      <ReactMarkdown
        remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
        components={comps}
      >
        {processedContent}
      </ReactMarkdown>
    </div>
  );
}

// 可选 LLM 模型列表 — 按配置方案分组
// 硬编码 fallback 列表，当后端 API 不可用时使用
// 优先使用后端 /admin/settings/api-profile 返回的 options
// 开源版默认阿里云百炼公开模型名，与后端 config.MODEL_OPTIONS 一致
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

// ── 图谱溯源（GraphRAG）展示：与图谱模块窗口口径一致 ──
interface GraphSource {
  rank?: number; standard_code?: string; clause_id?: string; table_id?: string;
  type?: string; score?: number; text_preview?: string; text?: string;
}
interface GraphTraversal { path: string[]; target?: string; hops: number; }
interface GraphTiming { routing_ms?: number; retrieve_ms?: number; first_token_ms?: number; total_ms?: number; }
const GRAPH_SOURCE_TYPE_LABEL: Record<string, string> = {
  clause: '条款', table: '表格', standard: '标准',
  Clause: '条款', Table: '表格', Standard: '标准',
  Category: '品类', Attribute: '属性', RefStandard: '引用标准',
};
function sourceTypeLabel(t?: string): string {
  if (!t) return '来源';
  return GRAPH_SOURCE_TYPE_LABEL[t] || t;
}

// 响应时间摘要（用于图谱溯源折叠标题芯片）
function formatGraphTiming(t?: GraphTiming | null): string {
  if (!t) return '';
  const segs: string[] = [];
  if (t.routing_ms != null) segs.push(`路由 ${t.routing_ms}ms`);
  if (t.retrieve_ms != null) segs.push(`检索 ${t.retrieve_ms}ms`);
  if (t.first_token_ms != null) segs.push(`首字 ${t.first_token_ms}ms`);
  if (t.total_ms != null) segs.push(`总计 ${t.total_ms}ms`);
  return segs.join(' · ');
}

// ── 图谱溯源内联面板（自 GraphRAG 模块迁移，保留折叠式溯源效果）──
function GraphTraversalPanel({ sources, traversal, confidence, timing, tokens }: {
  sources?: GraphSource[]; traversal?: GraphTraversal[]; confidence?: number | null; timing?: GraphTiming | null; tokens?: number | null;
}) {
  const [open, setOpen] = useState(false);
  if (!sources?.length && !traversal?.length) return null;
  const conf = confidence ?? null;
  const timingText = formatGraphTiming(timing);

  return (
    <div className="graph-traversal-panel">
      <button className={`traversal-toggle ${open ? 'open' : ''}`} onClick={() => setOpen(!open)}>
        <span className="traversal-chevron">{open ? <IconChevronDown size={14} /> : <IconChevronRight size={14} />}</span>
        <span>图谱溯源 ({sources?.length || 0} 条来源, {traversal?.length || 0} 条路径)</span>
        {conf != null && <span className="traversal-conf-chip">置信度 {(conf * 100).toFixed(0)}%</span>}
        {timingText && <span className="traversal-timing-chip">{timingText}</span>}
      </button>
      {open && (
        <div className="traversal-content">
          {timing && (timing.routing_ms != null || timing.retrieve_ms != null || timing.first_token_ms != null || timing.total_ms != null) && (
            <div className="trace-field">
              <label>响应时间</label>
              <div className="timing-segments">
                {timing.routing_ms != null && <span className="timing-seg">路由 {timing.routing_ms} ms</span>}
                {timing.retrieve_ms != null && <span className="timing-seg">检索 {timing.retrieve_ms} ms</span>}
                {timing.first_token_ms != null && <span className="timing-seg">首字 {timing.first_token_ms} ms</span>}
                {timing.total_ms != null && <span className="timing-seg">总计 {timing.total_ms} ms</span>}
              </div>
            </div>
          )}
          {tokens != null && (
            <div className="trace-field">
              <label>Tokens</label>
              <div className="timing-segments">
                <span className="timing-seg">本轮共 {tokens} tokens</span>
              </div>
            </div>
          )}
          {conf != null && (
            <div className="trace-field">
              <label>置信度</label>
              <div className="confidence-bar-wrap">
                <div className="confidence-bar">
                  <div className="confidence-fill" style={{ width: `${conf * 100}%` }} />
                </div>
                <span className="confidence-value">{(conf * 100).toFixed(0)}%</span>
              </div>
            </div>
          )}
          {sources && sources.length > 0 && (
            <div className="traversal-section">
              <div className="traversal-section-label">检索来源</div>
              <div className="source-cards">
                {sources.slice(0, 10).map((s, i) => {
                  const rank = s.rank ?? i + 1;
                  const info = [
                    s.standard_code,
                    s.clause_id ? `条款 ${s.clause_id}` : '',
                    s.table_id ? `表 ${s.table_id}` : '',
                  ].filter(Boolean).join(' · ');
                  const preview = s.text || s.text_preview || '';
                  return (
                    <div key={i} className="source-card">
                      <div className="source-card-header">
                        <span className="source-card-num">{rank}</span>
                        <span className="source-card-src">{sourceTypeLabel(s.type)}</span>
                      </div>
                      {info && <div className="source-card-info">{info}</div>}
                      <div className="source-card-meta">
                        <span className="source-card-score">score: {(s.score ?? 0).toFixed(3)}</span>
                      </div>
                      {preview && <div className="source-card-preview">{preview.slice(0, 300)}{preview.length > 300 ? '…' : ''}</div>}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          {traversal && traversal.length > 0 && (
            <div className="traversal-section">
              <div className="traversal-section-label">遍历路径</div>
              <div className="traversal-paths">
                {traversal.slice(0, 5).map((t, i) => (
                  <div key={i} className="traversal-path-item">
                    {t.path.slice(0, 5).map((p, j) => (
                      <span key={j}>
                        {j > 0 && <span className="path-arrow"> → </span>}
                        <span className="path-node">{p.length > 25 ? p.slice(0, 25) + '...' : p}</span>
                      </span>
                    ))}
                    <span className="path-hops">({t.hops} 跳)</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ── 融合溯源（方案 B：双通道分区并列）──
interface FusionDocSource {
  num?: number; standard_code?: string; clause_id?: string; table_id?: string;
  type?: string; page_label?: string; score?: number; text_preview?: string; text?: string;
}
interface FusionConfidence { doc?: number; graph?: number; fused?: number; }
interface FusionTiming {
  doc_ms?: number; graph_ms?: number; routing_ms?: number; retrieve_ms?: number;
  first_token_ms?: number; total_ms?: number;
}

// 双通道分区内容：文档检索来源 [D*] + 图谱检索来源 [G*] + 遍历路径
function FusionChannelBlocks({ docSources, graphSources, traversal, conf, tm, tokens }: {
  docSources: FusionDocSource[]; graphSources: GraphSource[];
  traversal: GraphTraversal[]; conf: FusionConfidence; tm: FusionTiming; tokens?: number | null;
}) {
  const hasTotal = tm.routing_ms != null || tm.retrieve_ms != null || tm.first_token_ms != null || tm.total_ms != null;
  return (
    <>
      {(hasTotal || tokens != null) && (
        <div className="trace-field">
          <label>响应时间</label>
          <div className="timing-segments">
            {tm.routing_ms != null && <span className="timing-seg">路由 {tm.routing_ms} ms</span>}
            {tm.retrieve_ms != null && <span className="timing-seg">检索 {tm.retrieve_ms} ms</span>}
            {tm.first_token_ms != null && <span className="timing-seg">首字 {tm.first_token_ms} ms</span>}
            {tm.total_ms != null && <span className="timing-seg">总计 {tm.total_ms} ms</span>}
            {tokens != null && <span className="timing-seg">本轮共 {tokens} tokens</span>}
          </div>
        </div>
      )}
      <div className="fusion-channel">
        <div className="fusion-channel-head">
          <span className="fusion-channel-tag doc">文档检索</span>
          <span className="fusion-channel-count">{docSources.length} 条来源</span>
          {conf.doc != null && <span className="fusion-conf-chip">置信度 {(conf.doc * 100).toFixed(0)}%</span>}
          {tm.doc_ms != null && <span className="fusion-timing-chip">{tm.doc_ms}ms</span>}
        </div>
        {docSources.length > 0 ? (
          <div className="source-cards">
            {docSources.slice(0, 10).map((s, i) => {
              const info = [
                s.standard_code,
                s.clause_id ? `条款 ${s.clause_id}` : '',
                s.table_id ? `表 ${s.table_id}` : '',
                s.page_label ? `第 ${s.page_label} 页` : '',
              ].filter(Boolean).join(' · ');
              const preview = s.text || s.text_preview || '';
              return (
                <div key={i} className="source-card">
                  <div className="source-card-header">
                    <span className="source-card-num">D{s.num ?? i + 1}</span>
                    <span className="source-card-src">{sourceTypeLabel(s.type)}</span>
                  </div>
                  {info && <div className="source-card-info">{info}</div>}
                  <div className="source-card-meta">
                    <span className="source-card-score">score: {(s.score ?? 0).toFixed(3)}</span>
                  </div>
                  {preview && <div className="source-card-preview">{preview.slice(0, 300)}{preview.length > 300 ? '…' : ''}</div>}
                </div>
              );
            })}
          </div>
        ) : <div className="fusion-empty">无文档检索命中</div>}
      </div>
      <div className="fusion-channel">
        <div className="fusion-channel-head">
          <span className="fusion-channel-tag graph">图谱检索</span>
          <span className="fusion-channel-count">{graphSources.length} 条来源 · {traversal.length} 条路径</span>
          {conf.graph != null && <span className="fusion-conf-chip">置信度 {(conf.graph * 100).toFixed(0)}%</span>}
          {tm.graph_ms != null && <span className="fusion-timing-chip">{tm.graph_ms}ms</span>}
        </div>
        {graphSources.length > 0 ? (
          <div className="source-cards">
            {graphSources.slice(0, 10).map((s, i) => {
              const rank = s.rank ?? i + 1;
              const info = [
                s.standard_code,
                s.clause_id ? `条款 ${s.clause_id}` : '',
                s.table_id ? `表 ${s.table_id}` : '',
              ].filter(Boolean).join(' · ');
              const preview = s.text || s.text_preview || '';
              return (
                <div key={i} className="source-card">
                  <div className="source-card-header">
                    <span className="source-card-num">G{rank}</span>
                    <span className="source-card-src">{sourceTypeLabel(s.type)}</span>
                  </div>
                  {info && <div className="source-card-info">{info}</div>}
                  <div className="source-card-meta">
                    <span className="source-card-score">score: {(s.score ?? 0).toFixed(3)}</span>
                  </div>
                  {preview && <div className="source-card-preview">{preview.slice(0, 300)}{preview.length > 300 ? '…' : ''}</div>}
                </div>
              );
            })}
          </div>
        ) : <div className="fusion-empty">无图谱检索命中</div>}
        {traversal.length > 0 && (
          <div className="traversal-section">
            <div className="traversal-section-label">遍历路径</div>
            <div className="traversal-paths">
              {traversal.slice(0, 5).map((t, i) => (
                <div key={i} className="traversal-path-item">
                  {t.path.slice(0, 5).map((p, j) => (
                    <span key={j}>
                      {j > 0 && <span className="path-arrow"> → </span>}
                      <span className="path-node">{p.length > 25 ? p.slice(0, 25) + '...' : p}</span>
                    </span>
                  ))}
                  <span className="path-hops">({t.hops} 跳)</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </>
  );
}

// 融合溯源面板：collapsible=true 用于气泡内联（折叠），false 用于右侧溯源面板（平铺）
function FusionEvidencePanel({ evidence, confidence, timing, collapsible = true }: {
  evidence?: Record<string, unknown> | null; confidence?: number | null;
  timing?: FusionTiming | null; collapsible?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const ev = (evidence || {}) as Record<string, unknown>;
  const docSources = (ev.doc_sources as FusionDocSource[] | undefined) || [];
  const graphSources = (ev.graph_sources as GraphSource[] | undefined) || [];
  const traversal = (ev.traversal as GraphTraversal[] | undefined) || [];
  const conf = (ev.confidence as FusionConfidence | undefined) || {};
  const tm = (timing || (ev.timing as FusionTiming | undefined)) || {};
  const tokens = typeof ev.tokens === 'number' ? (ev.tokens as number) : null;
  if (!docSources.length && !graphSources.length && !traversal.length) return null;
  const fused = confidence ?? conf.fused ?? null;

  if (!collapsible) {
    return (
      <div className="fusion-panel flat">
        <FusionChannelBlocks docSources={docSources} graphSources={graphSources} traversal={traversal} conf={conf} tm={tm} tokens={tokens} />
      </div>
    );
  }
  return (
    <div className="graph-traversal-panel fusion-panel">
      <button className={`traversal-toggle ${open ? 'open' : ''}`} onClick={() => setOpen(!open)}>
        <span className="traversal-chevron">{open ? <IconChevronDown size={14} /> : <IconChevronRight size={14} />}</span>
        <span>Mix Model 溯源 (文档 {docSources.length} · 图谱 {graphSources.length} · 路径 {traversal.length})</span>
        {fused != null && <span className="traversal-conf-chip">置信度 {(fused * 100).toFixed(0)}%</span>}
      </button>
      {open && (
        <div className="traversal-content">
          <FusionChannelBlocks docSources={docSources} graphSources={graphSources} traversal={traversal} conf={conf} tm={tm} tokens={tokens} />
        </div>
      )}
    </div>
  );
}

// 解析检索上下文中的来源信息
interface SourceEntry {
  num: number;
  source: string;
  info: string;
  fileName: string;
  score: number;
  text: string;
  standardCode: string;
  pageNum: number | null;
}

function parseContextSources(context: string): SourceEntry[] {
  if (!context) return [];
  const sources: SourceEntry[] = [];

  // 按分隔符拆分为独立条目，避免正则跨条目匹配
  // 分隔符: \n\n---\n\n
  const entries = context.split(/\x0a\x0a---\x0a\x0a/);

  for (const entry of entries) {
    // 每个条目的第一行是 header，其余是正文
    const newlineIdx = entry.indexOf('\n');
    const headerLine = newlineIdx === -1 ? entry : entry.slice(0, newlineIdx);
    const text = newlineIdx === -1 ? '' : entry.slice(newlineIdx + 1).trim();

    // 解析 header: [来源N(source_type)] info（page）  ⟨filename⟩  score=X.XXX
    const headerMatch = headerLine.match(/\[来源(\d+)\(([^)]+)\)\]/);
    if (headerMatch) {
      const num = parseInt(headerMatch[1]);
      const source = headerMatch[2];
      // 提取 score（在 header 行中搜索）
      const scoreMatch = headerLine.match(/score=([\d.]+)/);
      const score = scoreMatch ? parseFloat(scoreMatch[1]) : 0;
      // 提取 filename（可选）
      const fnameMatch = headerLine.match(/⟨([^⟩]*)⟩/);
      const fileName = fnameMatch ? fnameMatch[1] : '';
      // 提取 info：header 中 ] 之后、⟨ 或 score 之前的部分
      let infoStr = headerLine.slice(headerMatch[0].length).trim();
      infoStr = infoStr.replace(/\s*⟨[^⟩]*⟩/, '').replace(/\s*score=[\d.]+/, '').trim();
      // 提取 standard_code（标准号，如 GB/T 10002.1-2023）
      const stdMatch = infoStr.match(/(GB\/T[\s]?\d+(?:\.\d+)*(?:-\d{4})?)/i)
        || infoStr.match(/([A-Z]{2,}[\s\/\-]?\d+(?:\.\d+)*(?:[:\uff0d\-]\d{4})?)/i);
      const standardCode = stdMatch ? stdMatch[1].trim() : '';
      // 提取 page_num（印刷页码或 p.N）
      const pageMatch = headerLine.match(/[（(]印刷页([^）)]+)[）)]/)
        || headerLine.match(/[（(]p\.(\d+)[）)]/);
      const pageNum = pageMatch ? parseInt(pageMatch[1]) || null : null;
      sources.push({ num, source, info: infoStr, fileName, score, text, standardCode, pageNum });
      continue;
    }

    // 旧格式: [片段N] std_code chunk#idx（score=X.XXX）
    const fragMatch = headerLine.match(/\[片段(\d+)\]\s+([\s\S]*?)\s*（score=([\d.]+)）/);
    if (fragMatch) {
      const num = parseInt(fragMatch[1]);
      const fragInfo = fragMatch[2].trim();
      const score = parseFloat(fragMatch[3]);
      // 提取 standard_code 和 page_num
      const fragStdMatch = fragInfo.match(/(GB\/T[\s]?\d+(?:\.\d+)*(?:-\d{4})?)/i)
        || fragInfo.match(/([A-Z]{2,}[\s\/\-]?\d+(?:\.\d+)*(?:[:\uff0d\-]\d{4})?)/i);
      const fragStdCode = fragStdMatch ? fragStdMatch[1].trim() : '';
      const fragPageMatch = headerLine.match(/[（(]印刷页([^）)]+)[）)]/)
        || headerLine.match(/[（(]p\.(\d+)[）)]/);
      const fragPageNum = fragPageMatch ? parseInt(fragPageMatch[1]) || null : null;
      sources.push({ num, source: 'SimpleRAG', info: fragInfo, fileName: '', score, text, standardCode: fragStdCode, pageNum: fragPageNum });
    }
  }

  return sources;
}

// 从 LLM 回复中解析来源编号
function parseSourceNumbers(answer: string): number[] {
  if (!answer) return [];
  const m = answer.match(/(?:来源编号|来源|source)\s*[：:\uff1a]\s*([\d\s,\uff0c]+)/i);
  if (!m) return [];
  const nums: number[] = [];
  for (const part of m[1].split(/[，,\s]+/)) {
    const p = part.trim();
    if (/^\d+$/.test(p)) nums.push(parseInt(p));
  }
  return [...new Set(nums)].sort((a, b) => a - b);
}

export default function Chat() {
  const navigate = useNavigate();
  const location = useLocation();
  const token = getToken()!;

  const [user, setUser] = useState<User | null>(getStoredUser());
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingEvidence, setStreamingEvidence] = useState<Record<string, unknown> | null>(null);
  const [traceHistory, setTraceHistory] = useState<string[]>([]);
  const [traceLive, setTraceLive] = useState('');
  const [pendingQueue, setPendingQueue] = useState<{ q: string; images?: string[] }[]>([]);
  const [pendingOpen, setPendingOpen] = useState(false);
  const pendingQueueRef = useRef<{ q: string; images?: string[] }[]>([]);
  const setQueue = (updater: (prev: { q: string; images?: string[] }[]) => { q: string; images?: string[] }[]) => {
    pendingQueueRef.current = updater(pendingQueueRef.current);
    setPendingQueue(pendingQueueRef.current);
  };
  // ── 多模态图片附件（已压缩的 data URI，随问题一起发送给视觉模型）──
  const [attachments, setAttachments] = useState<string[]>([]);
  const attachInputRef = useRef<HTMLInputElement | null>(null);
  // ── 语音输入（Web Speech API 实时转写，纯前端：音频不出本机、后端不参与）──
  const [listening, setListening] = useState(false);          // 是否正在听写（按钮录音态）
  const [voiceHint, setVoiceHint] = useState('');             // 降级/错误显式提示（自动消失）
  const speechRef = useRef<any>(null);                        // 当前 SpeechRecognition 实例
  const speechBaseRef = useRef<string>('');                   // 开始识别前文本框已有内容（结果追加其后）
  const voiceHintTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const composerInputRef = useRef<HTMLTextAreaElement | null>(null); // 语音回填时同步文本框高度
  // 当前流式属于哪个对话（用于窗口隔离）
  const streamConvIdRef = useRef<string | null>(null);
  // 流式期间的本地累积值（避免闭包陷阱）
  const liveTraceRef = useRef('');
  const liveAnswerRef = useRef('');
  const liveEvidenceRef = useRef<Record<string, unknown> | null>(null);
  // 消息溯源本地缓存：messageId -> Trace（点击回答时立即显示，不等后端落库）
  const traceCacheRef = useRef<Map<string, Trace>>(new Map());
  // 本次回答是否已上屏（done 事件），用于区分"回答主体已上屏"与"evidence 后处理完成"
  const committedIdRef = useRef<string | null>(null);
  const [sending, setSending] = useState(false);
  const [selectedTrace, setSelectedTrace] = useState<Trace | null>(null);
  const [selectedMsgId, setSelectedMsgId] = useState<string | null>(null);
  const [showContext, setShowContext] = useState(false);
  // 历史对话列表（左）与溯源信息（右）面板：可折叠 + 可拖拽调宽，状态持久化
  const sidebarPanel = useResizablePanel({
    initialWidth: 240, min: 160, max: 480, direction: 'ltr',
    widthKey: 'chat_sidebar_width', collapsedKey: 'chat_sidebar_collapsed',
  });
  const tracePanel = useResizablePanel({
    initialWidth: 340, min: 240, max: 640, direction: 'rtl',
    widthKey: 'chat_trace_width', collapsedKey: 'chat_trace_collapsed',
  });
  const [activeProfile, setActiveProfile] = useState<string>(() => {
    return localStorage.getItem(API_PROFILE_STORAGE_KEY) || 'uat';
  });
  // 会话级当前知识库（全站统一；'' = 跟随系统默认库；退出重新登录后回落默认）
  const activeKbId = useCurrentKbId();
  const kbList = useKbList();
  const defaultKbId = useDefaultKbId();
  const defaultKbName = kbList.find((k) => k.id === defaultKbId)?.name ?? '';
  const currentKbName = activeKbId
    ? (kbList.find((k) => k.id === activeKbId)?.name ?? activeKbId)
    : (defaultKbName ? `默认库·${defaultKbName}` : '默认知识库');
  const [availableModels, setAvailableModels] = useState(() => {
    const saved = localStorage.getItem(API_PROFILE_STORAGE_KEY);
    const profile = saved || 'uat';
    return profile === 'uat' ? UAT_MODELS : PRO_MODELS;
  });
  const [selectedModel, setSelectedModel] = useState(() => {
    const saved = localStorage.getItem(API_PROFILE_STORAGE_KEY);
    const profile = saved || 'uat';
    const models = profile === 'uat' ? UAT_MODELS : PRO_MODELS;
    return models[0].id;
  });
  // 后端默认模型（管理员在后台配置的 llm_model）：请求时若 selectedModel 与之一致
  // 则不携带 llm_model，由后端在请求期实时取最新默认 → 管理员改动对所有账号全局即时生效
  const backendDefaultModelRef = useRef<string>(selectedModel);
  // 用户是否主动改选过模型（未改选时始终跟随后端默认）
  const modelTouchedRef = useRef(false);
  // ── 问答模式：HrRAG（主问答）/ GraphRAG（图谱问答），持久化 ──
  const [mode, setMode] = useState<'hrrag' | 'graphrag' | 'fusion'>(() => {
    const saved = localStorage.getItem('epistis_chat_mode');
    return saved === 'graphrag' || saved === 'fusion' ? saved : 'hrrag';
  });
  // ── Wiki 文件路由：三态──null 跟随系统设置（默认，管理开关开启即全员启用）；true/false 显式开/关──
  const [wikiRouting, setWikiRouting] = useState<boolean | null>(() => {
    const saved = localStorage.getItem('epistis_wiki_routing');
    return saved === '1' ? true : saved === '0' ? false : null;
  });
  // ── 图谱 / 融合流式溯源状态 ──
  const [streamingDocSources, setStreamingDocSources] = useState<FusionDocSource[]>([]);
  const [streamingGraphSources, setStreamingGraphSources] = useState<GraphSource[]>([]);
  const [streamingGraphTraversal, setStreamingGraphTraversal] = useState<GraphTraversal[]>([]);
  const [streamingGraphConfidence, setStreamingGraphConfidence] = useState<number | null>(null);
  const [streamingGraphTiming, setStreamingGraphTiming] = useState<GraphTiming | null>(null);
  const [latestEvidence, setLatestEvidence] = useState<Record<string, unknown> | null>(null);
  // 内联引用胶囊点击 → 高亮气泡底部 References 对应来源（一句话多来源时整组全亮）
  const [highlightedCites, setHighlightedCites] = useState<number[]>([]);
  // 流式 done 事件携带的标准名映射（标准编号 → 编号《完整标准名》），流式结束后应用
  const stdNameMapRef = useRef<Record<string, string> | null>(null);
  // 本次回答的 assistant 消息 id（metadata/evidence_update 事件下发），用于竞态兜底合并
  const assistantMsgIdRef = useRef<string | null>(null);
  // 按 assistant 消息 id 缓存 evidence：evidence_update 与 done/新提问竞态时仍能按 id 精确补挂/取回
  const evidenceByMsgIdRef = useRef<Map<string, Record<string, unknown>>>(new Map());
  // 章节层级智能二次召回（测试功能）轻提示：本次回答补充召回的证据条数
  const [agenticSteps, setAgenticSteps] = useState<string[]>([]);
  const agenticStepsRef = useRef<string[]>([]);
  const [presetOpen, setPresetOpen] = useState(false);
  // 推荐问题：按生效知识库从系统设置拉取；失败静默保留内置兜底
  const [presetQuestions, setPresetQuestions] = useState<string[]>(PRESET_QUESTIONS_FALLBACK);
  useEffect(() => {
    let cancelled = false;
    getPresetQuestions(token, activeKbId || defaultKbId || undefined)
      .then((d) => { if (!cancelled && Array.isArray(d?.questions)) setPresetQuestions(d.questions); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [token, activeKbId, defaultKbId]);

  const [theme, toggleTheme] = useTheme();
  const [latestConfidence, setLatestConfidence] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<Record<string, 'like' | 'dislike'>>({});
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editText, setEditText] = useState('');
  const abortRef = useRef<AbortController | null>(null);
  // 图片溯源全局开关（从后端 Admin 设置获取）
  const [imageEvidenceEnabled, setImageEvidenceEnabled] = useState(false);
  // 图片放大预览（boxes 为 💡 高亮红框的页面百分比坐标）
  const [lightboxImage, setLightboxImage] = useState<{ url: string; alt: string; boxes?: HighlightBox[] } | null>(null);
  // 历史签名 URL 过期重签映射：originalUrl → 新签名 URL（<img onError> 自动刷新）
  const [resignedImageUrls, setResignedImageUrls] = useState<Record<string, string>>({});  const resigningRef = useRef<Set<string>>(new Set());
  // 历史签名 URL 过期时自动重签（<img onError> 触发，一次一张，防并发风暴）
  const handleTraceImageError = useCallback(async (originalUrl: string) => {
    if (!token || resigningRef.current.has(originalUrl)) return;
    resigningRef.current.add(originalUrl);
    try {
      const { url } = await reSignPageImage(token, originalUrl);
      if (url && url !== originalUrl) {
        setResignedImageUrls((prev) => (prev[originalUrl] === url ? prev : { ...prev, [originalUrl]: url }));
      }
    } catch { /* 忽略：重签失败保持占位 */ }
    finally { resigningRef.current.delete(originalUrl); }
  }, [token]);
  // 溯源图片高亮状态：key = `${standard_code}|${page_label}` → { on, boxes, loading }
  const [highlightMap, setHighlightMap] = useState<Record<string, { on: boolean; boxes: HighlightBox[] | null; loading: boolean }>>({});

  // 💡 切换高亮：首次开启时按需请求后端（零 VLM：PDF 行坐标 ↔ chunk 文本匹配）
  const togglePageHighlight = useCallback(async (
    key: string,
    item: { standard_code?: string; page_num?: number; chunk_text?: string },
  ) => {
    const cur = highlightMap[key];
    if (cur?.on) {
      setHighlightMap((m) => ({ ...m, [key]: { ...(m[key] ?? { boxes: null, loading: false }), on: false } }));
      return;
    }
    if (cur?.boxes) {
      setHighlightMap((m) => ({ ...m, [key]: { ...(m[key] ?? { boxes: null, loading: false }), on: true } }));
      return;
    }
    if (!item.page_num || !item.chunk_text) return;
    setHighlightMap((m) => ({ ...m, [key]: { on: true, boxes: null, loading: true } }));
    try {
      // 携带当前会话知识库（与问答同口径），保证非默认库文档也能高亮
      const boxes = await getPageHighlight(token, item.standard_code || '', item.page_num, item.chunk_text, activeKbId);
      setHighlightMap((m) => ({ ...m, [key]: { on: true, boxes, loading: false } }));
    } catch {
      setHighlightMap((m) => ({ ...m, [key]: { on: false, boxes: null, loading: false } }));
    }
  }, [highlightMap, token, activeKbId]);

  const loadConversations = useCallback(async (search?: string) => {
    const list = await listConversations(token, search);
    setConversations(list);
  }, [token]);

  const loadApiProfile = useCallback(async () => {
    try {
      const info = await getPublicProfileInfo(token);
      setActiveProfile(info.profile);
      localStorage.setItem(API_PROFILE_STORAGE_KEY, info.profile);
      // 使用 API 配置方案返回的模型列表（与后台一致）
      const models: { id: string; name: string }[] = (info.options?.llm_model || [])
        .filter((opt) => opt.id)
        .map((opt) => ({ id: opt.id!, name: opt.display || opt.id! }));
      if (models.length > 0) {
        setAvailableModels(models);
      } else {
        const fallback = info.profile === 'uat' ? UAT_MODELS : PRO_MODELS;
        setAvailableModels(fallback);
      }
      // 优先使用后端配置的 llm_model 作为默认选中模型
      const modelList = models.length > 0 ? models : (info.profile === 'uat' ? UAT_MODELS : PRO_MODELS);
      // 记录后端默认模型；用户未主动改选时，选中项始终跟随后端默认
      const backendDefault = (info.llm_model && modelList.find((m) => m.id === info.llm_model))
        ? info.llm_model
        : modelList[0].id;
      const prevDefault = backendDefaultModelRef.current;
      backendDefaultModelRef.current = backendDefault;
      setSelectedModel((prev) => {
        // 未主动改选、或之前跟随旧默认 → 跟随新默认；否则保留用户选择在列表内的模型
        if (!modelTouchedRef.current || prev === prevDefault) return backendDefault;
        return modelList.find((m) => m.id === prev) ? prev : backendDefault;
      });
    } catch {
      // 如果后端请求失败，尝试从 localStorage 恢复
      const saved = localStorage.getItem(API_PROFILE_STORAGE_KEY);
      if (saved) {
        setActiveProfile(saved);
        const models = saved === 'uat' ? UAT_MODELS : PRO_MODELS;
        setAvailableModels(models);
        backendDefaultModelRef.current = models[0].id;
        setSelectedModel(models[0].id);
      }
    }
  }, [token]);

  // 初始化加载：用户信息、对话列表、API 配置方案
  useEffect(() => {
    getMe(token).then(setUser).catch(() => {
      clearAuth();
      navigate('/login');
    });
    loadConversations().catch(() => {});
    loadApiProfile();
    // 获取图片溯源开关状态
    getImageEvidenceSetting(token).then(setImageEvidenceEnabled).catch(() => {});
    // 初始化会话级知识库 store（列表 + 默认库；恢复本次会话选择）
    initKbStore(token).catch(() => {});
  }, [token, navigate, loadConversations, loadApiProfile]);

  // 搜索防抖：搜索问答内容（问题和回答）
  useEffect(() => {
    const timer = setTimeout(() => {
      loadConversations(searchQuery || undefined);
    }, 300);
    return () => clearTimeout(timer);
  }, [searchQuery, loadConversations]);

  // 从服务端消息同步 feedback 状态（加载对话时初始化）
  useEffect(() => {
    const fb: Record<string, 'like' | 'dislike'> = {};
    for (const m of messages) {
      if (m.role === 'assistant' && m.feedback) {
        fb[m.id] = m.feedback as 'like' | 'dislike';
      }
    }
    setFeedback(fb);
  }, [messages]);

  // 路由变化时重新加载 API 配置方案（从管理后台切换回来时生效）
  useEffect(() => {
    if (location.pathname === '/chat') {
      loadApiProfile();
      // 刷新知识库列表与默认库（管理页修改默认库/知识库后回到问答页时生效；保留会话选择）
      reloadKbStore(token).catch(() => {});
    }
  }, [location.pathname, loadApiProfile, token]);

  // 跨标签页同步：监听 storage 事件（管理后台在其他标签页修改配置时触发）
  useEffect(() => {
    const handleStorage = (e: StorageEvent) => {
      if (e.key === API_PROFILE_STORAGE_KEY && e.newValue) {
        // 直接调用 loadApiProfile 从后端获取最新配置（含 llm_model）
        loadApiProfile();
      }
    };
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, [loadApiProfile]);

  // 同标签页同步：监听自定义事件（管理后台在当前标签页修改配置时触发）
  useEffect(() => {
    const handleProfileChanged = () => {
      // 直接调用 loadApiProfile 从后端获取最新配置（含 llm_model）
      loadApiProfile();
    };
    window.addEventListener('apiProfileChanged', handleProfileChanged);
    return () => window.removeEventListener('apiProfileChanged', handleProfileChanged);
  }, [loadApiProfile]);

  // 监听图片溯源开关变更（管理后台切换时触发）
  useEffect(() => {
    const handleImgEvidenceChanged = (e: Event) => {
      const detail = (e as CustomEvent).detail;
      if (typeof detail?.enabled === 'boolean') {
        setImageEvidenceEnabled(detail.enabled);
      }
    };
    window.addEventListener('imageEvidenceChanged', handleImgEvidenceChanged);
    return () => window.removeEventListener('imageEvidenceChanged', handleImgEvidenceChanged);
  }, []);

  // 内联引用胶囊点击 → 高亮当前气泡底部 References 对应来源（多来源整组全亮；
  // 滚动定位已在胶囊 onClick 内限定到当前气泡，此处只负责更新高亮集合）
  useEffect(() => {
    const handleCiteClick = (e: Event) => {
      const nums = (e as CustomEvent).detail as number[] | undefined;
      if (!nums || nums.length === 0) return;
      setHighlightedCites(nums);
    };
    window.addEventListener('cite-click', handleCiteClick);
    return () => window.removeEventListener('cite-click', handleCiteClick);
  }, []);

  // ESC 关闭图片预览浮层
  useEffect(() => {
    if (!lightboxImage) return;
    const handleEsc = (e: KeyboardEvent) => { if (e.key === 'Escape') setLightboxImage(null); };
    window.addEventListener('keydown', handleEsc);
    return () => window.removeEventListener('keydown', handleEsc);
  }, [lightboxImage]);

  // 中止正在进行的流式并清理流式态（窗口隔离）
  function resetStreamingState(markConvId: string | null = null) {
    try { abortRef.current?.abort(); } catch { /* ignore */ }
    abortRef.current = null;
    streamConvIdRef.current = markConvId;
    liveAnswerRef.current = '';
    liveTraceRef.current = '';
    liveEvidenceRef.current = null;
    setStreaming('');
    setIsStreaming(false);
    setStreamingEvidence(null);
    setTraceLive('');
    setSending(false);
    // 切走时清空待发送队列，避免串到其他窗口
    pendingQueueRef.current = [];
    setPendingQueue([]);
  }

  async function selectConversation(id: string) {
    // 切走时若正在流式，中止并隔离（旧 SSE 事件通过 streamConvIdRef 被忽略）
    if (isStreaming) resetStreamingState(id);
    setActiveId(id);
    // 按标题前缀自动同步问答模式（[GraphRAG] → 图谱模式）
    const conv = conversations.find((c) => c.id === id);
    if (conv) {
      const nextMode: 'hrrag' | 'graphrag' | 'fusion' = conv.title.startsWith('[GraphRAG] ')
        ? 'graphrag'
        : conv.title.startsWith('[Fusion] ') ? 'fusion' : 'hrrag';
      setMode(nextMode);
      localStorage.setItem('epistis_chat_mode', nextMode);
    }
    setSelectedTrace(null);
    setSelectedMsgId(null);
    setShowContext(false);
    const detail = await getConversation(token, id);
    setMessages(detail.messages);
    // 从后端加载该对话的检索过程，按 assistant 消息顺序配对（用 message_id 匹配）
    const traceRes = await getTraceLog(token, id);
    const traceMap = new Map<string, string>();
    for (const item of traceRes.logs) {
      if (item.message_id) traceMap.set(item.message_id, item.content);
    }
    const ordered = detail.messages
      .filter(m => m.role === 'assistant')
      .map(m => traceMap.get(m.id) || '')
      .filter(Boolean);
    setTraceHistory(ordered);
  }

  async function handleNewChat() {
    if (isStreaming) resetStreamingState(null);
    setActiveId(null);
    setMessages([]);
    setTraceHistory([]);
    setSelectedTrace(null);
    setSelectedMsgId(null);
    setShowContext(false);
    setEditingMsgId(null);
  }

  // ── 切换问答模式：重置为新对话（两种模式各自独立会话）──
  function handleModeChange(next: 'hrrag' | 'graphrag' | 'fusion') {
    if (next === mode) return;
    if (isStreaming) resetStreamingState(null);
    setMode(next);
    localStorage.setItem('epistis_chat_mode', next);
    setActiveId(null);
    setMessages([]);
    setTraceHistory([]);
    setSelectedTrace(null);
    setSelectedMsgId(null);
    setShowContext(false);
    setEditingMsgId(null);
    setStreamingDocSources([]);
    setStreamingGraphSources([]);
    setStreamingGraphTraversal([]);
    setStreamingGraphConfidence(null);
    setStreamingGraphTiming(null);
  }

  async function handleDelete(id: string, e: React.MouseEvent) {
    e.stopPropagation();
    try {
      await deleteConversation(token, id);
      if (activeId === id) {
        setActiveId(null);
        setMessages([]);
        setSelectedTrace(null);
        setShowContext(false);
      }
      await loadConversations();
    } catch (err) {
      console.error('删除对话失败:', err);
    }
  }

  async function handleSelectMessage(msg: Message) {
    if (msg.role !== 'assistant') return;
    setSelectedMsgId(msg.id);
    setShowContext(false);
    // 先用本地缓存立即显示（含 evidence/图片），避免后端异步落库未完成时的空白等待
    const cached = traceCacheRef.current.get(msg.id);
    if (cached) setSelectedTrace(cached);
    try {
      const trace = await getMessageTrace(token, msg.id);
      setSelectedTrace(trace);
      traceCacheRef.current.set(msg.id, trace);
    } catch {
      if (!cached) setSelectedTrace(null);
    }
  }

  // ── GraphRAG 模式发送（流式图谱问答，与图谱模块口径一致）──
  async function doSendGraph(q: string, images?: string[]) {
    if (!q || sending) return;

    setInput('');
    setSending(true);
    setStreaming('');
    setSelectedTrace(null);
    setSelectedMsgId(null);
    setShowContext(false);
    setStreamingGraphSources([]);
    setStreamingGraphTraversal([]);
    setStreamingGraphConfidence(null);
    setStreamingGraphTiming(null);
    // 检索过程（图谱模式）：捕获 searching/graph_hit 步骤，流式展示并在完成后持久化
    liveTraceRef.current = '';
    setTraceLive('');
    setTraceHistory((prev) => [...prev, '']);
    let traceBuf = '';
    const pushStep = (s: string) => {
      if (!s) return;
      traceBuf = traceBuf ? traceBuf + '\n' + s : s;
      liveTraceRef.current = traceBuf;
      setTraceLive(traceBuf);
      setTraceHistory((prev) => { const n = [...prev]; n[n.length - 1] = traceBuf; return n; });
    };

    const controller = new AbortController();
    abortRef.current = controller;

    const userMsg: Message = {
      id: `temp-user-${Date.now()}`,
      role: 'user',
      content: q,
      evidence: images && images.length ? { user_images: images } : undefined,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);

    let convId = activeId;
    // 无对话时先创建图谱对话（后端自动加 [GraphRAG] 前缀）
    if (!convId) {
      try {
        const conv = await createGraphConversation(token, q.slice(0, 30));
        convId = conv.id;
        setActiveId(convId);
      } catch (e) {
        setMessages((prev) => [...prev, {
          id: 'temp-err', role: 'assistant', layer: 'graph_rag',
          content: `警告：${(e as Error).message}`,
          created_at: new Date().toISOString(),
        }]);
        setSending(false);
        abortRef.current = null;
        return;
      }
    }
    streamConvIdRef.current = convId;
    setIsStreaming(true);

    try {
      await streamGraphQuery(q, convId, token, (ev) => {
        if (streamConvIdRef.current !== convId) return;
        if (ev.type === 'searching') {
          if (ev.message) pushStep(ev.message as string);
        } else if (ev.type === 'graph_hit') {
          const srcs = (ev.sources as GraphSource[]) || [];
          const trs = (ev.traversal as GraphTraversal[]) || [];
          setStreamingGraphSources(srcs);
          setStreamingGraphTraversal(trs);
          setStreamingGraphConfidence(typeof ev.confidence === 'number' ? ev.confidence : null);
          if (ev.timing) setStreamingGraphTiming(ev.timing as GraphTiming);
          pushStep(`✅ 图谱检索完成，命中 ${srcs.length} 条来源 · ${trs.length} 条路径`);
        } else if (ev.type === 'generating') {
          pushStep('🤖 模型开始生成回答…');
        } else if (ev.type === 'token') {
          setStreaming((prev) => prev + (ev.content as string));
        } else if (ev.type === 'done') {
          if (ev.timing) setStreamingGraphTiming(ev.timing as GraphTiming);
          const conf = typeof ev.confidence === 'number' ? ev.confidence : null;
          const evData = { sources: ev.sources, traversal: ev.traversal, confidence: ev.confidence, timing: ev.timing, tokens: ev.tokens };
          setMessages((prev) => [...prev, {
            id: `graph-msg-${Date.now()}`, role: 'assistant',
            content: (ev.answer as string) || '', layer: 'graph_rag',
            confidence: conf, evidence: evData as Record<string, unknown>, enhanced: true,
            created_at: new Date().toISOString(),
          }]);
          setStreaming('');
        } else if (ev.type === 'error') {
          setStreaming(`警告：${ev.message}`);
        }
      }, modelTouchedRef.current ? selectedModel : undefined, controller.signal, images);

      if (streamConvIdRef.current !== convId) return;
      // 流结束后从后端重载对话：获取持久化消息的真实 ID 与 evidence
      if (convId) {
        const finalTrace = traceBuf;
        try {
          const detail = await getConversation(token, convId);
          if (streamConvIdRef.current === convId) {
            setMessages(detail.messages);
            // 持久化检索过程：关联最后一条助手消息 id（重载后与 traceHistory 顺序对齐）
            const lastAssistant = [...detail.messages].reverse().find((mm) => mm.role === 'assistant');
            if (finalTrace && lastAssistant) {
              setTraceHistory((prev) => { const n = [...prev]; n[n.length - 1] = finalTrace; return n; });
              saveTraceLog(token, convId, finalTrace, lastAssistant.id).catch(() => {});
            }
          }
        } catch { /* 保留本地已追加消息 */ }
        await loadConversations();
      }
    } catch (err) {
      if (streamConvIdRef.current !== convId) {
        // 切走中止：静默忽略
      } else if (err instanceof Error && err.name === 'AbortError') {
        // 用户主动停止：保留已生成内容，交由 finally 收尾
      } else {
        setMessages((prev) => [...prev, {
          id: 'temp-err', role: 'assistant', layer: 'graph_rag',
          content: `警告：${err instanceof Error ? err.message : '请求失败'}`,
          created_at: new Date().toISOString(),
        }]);
      }
    } finally {
      if (streamConvIdRef.current === convId) {
        setStreaming('');
        setIsStreaming(false);
      }
      abortRef.current = null;
      setSending(false);
    }
  }

  // ── Fusion 模式发送（文档 + 图谱双通道融合，单次生成，方案 B 分区溯源）──
  async function doSendFusion(q: string, images?: string[]) {
    if (!q || sending) return;

    setInput('');
    setSending(true);
    setStreaming('');
    setSelectedTrace(null);
    setSelectedMsgId(null);
    setShowContext(false);
    setLatestConfidence(null);
    setStreamingDocSources([]);
    setStreamingGraphSources([]);
    setStreamingGraphTraversal([]);
    setStreamingGraphConfidence(null);
    setStreamingGraphTiming(null);
    // 检索过程（Mix Model 融合模式）：合成双通道步骤，流式展示并在完成后持久化
    liveTraceRef.current = '';
    setTraceLive('');
    setTraceHistory((prev) => [...prev, '']);
    let traceBuf = '';
    const pushStep = (s: string) => {
      if (!s) return;
      traceBuf = traceBuf ? traceBuf + '\n' + s : s;
      liveTraceRef.current = traceBuf;
      setTraceLive(traceBuf);
      setTraceHistory((prev) => { const n = [...prev]; n[n.length - 1] = traceBuf; return n; });
    };

    const controller = new AbortController();
    abortRef.current = controller;

    const userMsg: Message = {
      id: `temp-user-${Date.now()}`,
      role: 'user',
      content: q,
      evidence: images && images.length ? { user_images: images } : undefined,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);

    let convId = activeId;
    streamConvIdRef.current = convId;
    setIsStreaming(true);
    let liveAnswer = '';
    let committedMsgId: string | null = null;

    try {
      await streamFusionQuery(q, convId, token, (ev) => {
        if (streamConvIdRef.current !== convId) return;
        if (ev.type === 'routing') {
          const line = formatWikiRouting(ev.routing as Record<string, unknown>);
          if (line) pushStep(line);
        } else if (ev.type === 'searching') {
          pushStep('🔍 双通道并行检索：文档（HrRAG）+ 图谱（GraphRAG）…');
        } else if (ev.type === 'agentic_step') {
          // 多模态前置改写等过程提示（如「已结合图片内容生成检索问题」）
          if (ev.message) pushStep(ev.message as string);
        } else if (ev.type === 'doc_hit') {
          const docs = (ev.doc_sources as FusionDocSource[]) || [];
          setStreamingDocSources(docs);
          const dms = (ev.timing as FusionTiming | undefined)?.doc_ms;
          pushStep(`✅ 文档检索完成，命中 ${docs.length} 条来源${dms != null ? `（${dms}ms）` : ''}`);
        } else if (ev.type === 'graph_hit') {
          if (ev.skipped === true) {
            // Wiki 歧义路由（文件范围待澄清）时图谱通道跳过：如实展示，不能误报“检索完成”
            setStreamingGraphSources([]);
            setStreamingGraphTraversal([]);
            setStreamingGraphConfidence(null);
            pushStep('⏭️ 图谱通道已跳过：文件范围待澄清，补充范围后将恢复图谱检索');
          } else {
            const srcs = (ev.sources as GraphSource[]) || [];
            const trs = (ev.traversal as GraphTraversal[]) || [];
            setStreamingGraphSources(srcs);
            setStreamingGraphTraversal(trs);
            setStreamingGraphConfidence(typeof ev.confidence === 'number' ? ev.confidence : null);
            if (ev.timing) setStreamingGraphTiming(ev.timing as GraphTiming);
            const gms = (ev.timing as FusionTiming | undefined)?.retrieve_ms;
            pushStep(`✅ 图谱检索完成，命中 ${srcs.length} 条来源 · ${trs.length} 条路径${gms != null ? `（${gms}ms）` : ''}`);
          }
        } else if (ev.type === 'generating') {
          pushStep('🤖 模型开始生成回答…');
        } else if (ev.type === 'token') {
          liveAnswer += (ev.content as string);
          setStreaming(liveAnswer);
        } else if (ev.type === 'done') {
          if (ev.conversation_id) {
            convId = ev.conversation_id as string;
            streamConvIdRef.current = convId;
            setActiveId(convId);
          }
          const conf = typeof ev.confidence === 'number' ? ev.confidence : null;
          if (conf != null) setLatestConfidence(conf);
          const evData = (ev.evidence as Record<string, unknown>) || {};
          let content = (ev.answer as string) || liveAnswer || '';
          if (ev.std_name_map && typeof ev.std_name_map === 'object') {
            content = applyStdNameMap(content, ev.std_name_map as Record<string, string>);
          }
          const realMsgId = (ev.message_id as string) || `fusion-msg-${Date.now()}`;
          committedMsgId = realMsgId;
          const committedMsg: Message = {
            id: realMsgId, role: 'assistant', content: content || '（无内容）',
            layer: 'hybrid', confidence: conf,
            evidence: evData, enhanced: true,
            created_at: new Date().toISOString(),
          };
          traceCacheRef.current.set(realMsgId, {
            message: committedMsg as unknown as Trace['message'],
            trace: null,
          });
          setMessages((prev) => [...prev, committedMsg]);
          setStreaming('');
          // 持久化检索过程（关联助手消息 id，重载后仍可见）
          if (traceBuf && ev.message_id && convId) {
            const ft = traceBuf;
            setTraceHistory((prev) => { const n = [...prev]; n[n.length - 1] = ft; return n; });
            saveTraceLog(token, convId, ft, realMsgId).catch(() => {});
          }
        } else if (ev.type === 'error') {
          setStreaming(`警告：${ev.message}`);
        }
      }, modelTouchedRef.current ? selectedModel : undefined, controller.signal, imageEvidenceEnabled, getEffectiveKbId(), wikiRouting ?? undefined, images);

      if (streamConvIdRef.current !== convId) return;
      // 后端在 done 之后后台落库，稍延后重载；仅当该助手消息已持久化时才覆盖，
      // 避免落库未完成时把已上屏的答案替换掉（融合消息已携完整 evidence）
      if (convId) {
        const cid = convId;
        const mid = committedMsgId;
        setTimeout(() => {
          getConversation(token, cid).then((detail) => {
            if (streamConvIdRef.current !== cid) return;
            const persisted = mid
              ? detail.messages.some((m) => m.id === mid)
              : detail.messages.some((m) => m.role === 'assistant');
            if (persisted) setMessages(detail.messages);
          }).catch(() => { /* 保留本地已追加消息 */ })
            .finally(() => { loadConversations(); });
        }, 600);
      }
    } catch (err) {
      if (streamConvIdRef.current !== convId) {
        // 切走中止：静默忽略
      } else if (err instanceof Error && err.name === 'AbortError') {
        // 用户主动停止：保留已生成内容，交由 finally 收尾
      } else {
        setMessages((prev) => [...prev, {
          id: 'temp-err', role: 'assistant', layer: 'hybrid',
          content: `警告：${err instanceof Error ? err.message : '请求失败'}`,
          created_at: new Date().toISOString(),
        }]);
      }
    } finally {
      if (streamConvIdRef.current === convId) {
        setStreaming('');
        setIsStreaming(false);
      }
      abortRef.current = null;
      setSending(false);
    }
  }

  async function doSend(q: string, images?: string[]) {
    // 模式分流：图谱问答 / 融合问答 各走独立链路
    if (mode === 'graphrag') { return doSendGraph(q, images); }
    if (mode === 'fusion') { return doSendFusion(q, images); }
    if (!q || sending) return;

    setInput('');
    setSending(true);
    setStreaming('');
    setSelectedTrace(null);
    setSelectedMsgId(null);
    setShowContext(false);
    setLatestEvidence(null);
    setLatestConfidence(null);
    setAgenticSteps([]);
    agenticStepsRef.current = [];
    setEditingMsgId(null);

    const controller = new AbortController();
    abortRef.current = controller;

    const userMsg: Message = {
      id: `temp-user-${Date.now()}`,
      role: 'user',
      content: q,
      evidence: images && images.length ? { user_images: images } : undefined,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);

    const tempMsgId = `stream-${Date.now()}`;
    let convId = activeId;

    // 初始化流式状态：提问后立刻进入流式态（检索阶段就能显示检索面板）
    liveAnswerRef.current = '';
    liveTraceRef.current = '';
    liveEvidenceRef.current = null;
    committedIdRef.current = null;
    streamConvIdRef.current = convId;
    setStreaming('');
    setIsStreaming(true);
    setStreamingEvidence(null);
    setTraceLive('');
    setTraceHistory(prev => [...prev, '']);

    try {
      await streamQuery(q, convId, token, (ev) => {
        // 窗口隔离：如果用户已切到别的对话，忽略本次流式事件
        if (streamConvIdRef.current !== convId) return;

        if (ev.type === 'searching') {
          // 检索开始，检索面板已通过 isStreaming 渲染
        } else if (ev.type === 'routing') {
          const line = formatWikiRouting(ev.routing as Record<string, unknown>);
          if (line) {
            liveTraceRef.current = liveTraceRef.current ? liveTraceRef.current + '\n' + line : line;
            setTraceLive(liveTraceRef.current);
            setTraceHistory(prev => { const next = [...prev]; next[next.length - 1] = liveTraceRef.current; return next; });
          }
        } else if (ev.type === 'token') {
          liveAnswerRef.current += ev.content as string;
          setStreaming(liveAnswerRef.current);
        } else if (ev.type === 'metadata') {
          if (!convId && ev.conversation_id) {
            convId = ev.conversation_id as string;
            streamConvIdRef.current = convId;
          }
          // 提前记录本流 assistant 消息 id：供 evidence_update 归属判定（防双流互相污染）
          if (ev.message_id) assistantMsgIdRef.current = ev.message_id as string;
        } else if (ev.type === 'evidence_update') {
          const mid = (ev.message_id as string) || assistantMsgIdRef.current || committedIdRef.current || '';
          const evData = ev.evidence as Record<string, unknown>;
          // 按 message_id 缓存：即使 done 未到或已发起新提问，也能按 id 补挂/取回
          if (mid) evidenceByMsgIdRef.current.set(mid, evData);
          // 归属判定：仅当前流自己的 evidence 才写入本流 liveEvidenceRef，
          // 防止上一题迟到的 evidence_update 污染新提问的 done 上屏
          if (mid && mid === assistantMsgIdRef.current) liveEvidenceRef.current = evData;
          if (ev.confidence != null) setLatestConfidence(ev.confidence as number);
          // 按 message_id 精确补挂气泡（未上屏则为 no-op，done 上屏时从上方缓存取回）
          if (mid) {
            setMessages((prev) => prev.some((m) => m.id === mid)
              ? prev.map((m) => m.id === mid
                ? { ...m, evidence: evData, enhanced: true, confidence: (ev.confidence as number) ?? m.confidence }
                : m)
              : prev);
            traceCacheRef.current.set(mid, {
              message: { id: mid, role: 'assistant', content: liveAnswerRef.current, evidence: evData } as unknown as Trace['message'],
              trace: null,
            });
          }
          if (mid && mid === committedIdRef.current) {
            // 回答主体已上屏：停止加载动画
            setStreamingEvidence(null);
          } else if (!committedIdRef.current && mid === assistantMsgIdRef.current) {
            // done 之前兜底
            setStreamingEvidence(evData);
          }
        } else if (ev.type === 'agentic_step') {
          const msg = (ev.message as string) || '';
          if (msg) {
            liveTraceRef.current = liveTraceRef.current ? liveTraceRef.current + '\n' + msg : msg;
            setTraceLive(liveTraceRef.current);
            setTraceHistory(prev => {
              const next = [...prev];
              next[next.length - 1] = liveTraceRef.current;
              return next;
            });
          }
        } else if (ev.type === 'agentic_recall') {
          const n = typeof ev.added === 'number' ? ev.added : 0;
          const subQuery = (ev.query as string) || '';
          const std = (ev.standard_code as string) || '';
          const cid = (ev.clause_id as string) || '';
          const steps = [
            `🔍 初次检索后判断证据不足`,
            `📝 生成补充检索："${subQuery}"${std ? `（限定 ${std}${cid ? ` / ${cid}` : ''}）` : ''}`,
            `✅ 二次检索完成，补充 ${n} 条证据`,
          ];
          liveTraceRef.current = liveTraceRef.current ? liveTraceRef.current + '\n' + steps.join('\n') : steps.join('\n');
          setTraceLive(liveTraceRef.current);
          setTraceHistory(prev => {
            const next = [...prev];
            next[next.length - 1] = liveTraceRef.current;
            return next;
          });
        } else if (ev.type === 'done') {
          convId = ev.conversation_id as string;
          streamConvIdRef.current = convId;
          setActiveId(convId);
          if (ev.confidence != null) setLatestConfidence(ev.confidence as number);
          if (ev.std_name_map && typeof ev.std_name_map === 'object') {
            stdNameMapRef.current = ev.std_name_map as Record<string, string>;
          }
          // 应用标准名替换
          if (stdNameMapRef.current && liveAnswerRef.current) {
            liveAnswerRef.current = applyStdNameMap(liveAnswerRef.current, stdNameMapRef.current);
            stdNameMapRef.current = null;
          }
          // 回答主体立即上屏（evidence 后处理稍后异步补充，期间显示紫色加载动画）
          const realMsgId = (ev.message_id as string) || assistantMsgIdRef.current || tempMsgId;
          assistantMsgIdRef.current = realMsgId;
          committedIdRef.current = realMsgId;
          const committedEvidence = liveEvidenceRef.current
            || evidenceByMsgIdRef.current.get(realMsgId) || null;
          // done 事件携带 timing/tokens：合并入 evidence，保证气泡即时展示（不等 evidence_update）
          const mergedEvidence: Record<string, unknown> | null = (ev.timing || ev.tokens != null || ev.routing)
            ? {
                ...(committedEvidence || {}),
                ...(ev.timing ? { timing: ev.timing } : {}),
                ...(ev.tokens != null ? { tokens: ev.tokens } : {}),
                ...(ev.routing ? { routing: ev.routing } : {}),
              }
            : committedEvidence;
          const hasEvidence = !!mergedEvidence;
          const committedMsg = {
            id: realMsgId,
            role: 'assistant',
            content: liveAnswerRef.current || '（无内容）',
            evidence: mergedEvidence,
            enhanced: hasEvidence,
            confidence: (ev.confidence as number) ?? latestConfidence,
            layer: 'L3',
            created_at: new Date().toISOString(),
          };
          if (hasEvidence) {
            traceCacheRef.current.set(realMsgId, {
              message: committedMsg as unknown as Trace['message'],
              trace: null,
            });
          }
          setMessages((prev) => [...prev, committedMsg]);
          setStreaming('');
          setIsStreaming(false);
          setStreamingEvidence(null);
          setTraceLive('');
          // 恢复输入框：得到回答主体后即可继续提问
          setSending(false);
          // 持久保存检索过程（关联助手消息 id）
          const finalTrace = liveTraceRef.current;
          if (finalTrace) {
            setTraceHistory((prev) => {
              const next = [...prev];
              next[next.length - 1] = finalTrace;
              return next;
            });
            saveTraceLog(token, convId, finalTrace, realMsgId).catch(() => {});
          }
        } else if (ev.type === 'error') {
          liveAnswerRef.current = `警告：${ev.message}`;
          setStreaming(liveAnswerRef.current);
        }
      }, modelTouchedRef.current ? selectedModel : undefined, controller.signal, imageEvidenceEnabled, getEffectiveKbId(), wikiRouting ?? undefined, images);

      // 若中途切换了对话，本次结果不再更新当前视图
      if (streamConvIdRef.current !== convId) return;

      const realMsgId = assistantMsgIdRef.current || tempMsgId;

      // 兜底：若没有收到 done（异常流），在此上屏一次
      if (!committedIdRef.current) {
        if (stdNameMapRef.current && liveAnswerRef.current) {
          liveAnswerRef.current = applyStdNameMap(liveAnswerRef.current, stdNameMapRef.current);
          stdNameMapRef.current = null;
        }
        const finalEvidence = liveEvidenceRef.current
          || evidenceByMsgIdRef.current.get(realMsgId) || null;
        setMessages((prev) => [...prev, {
          id: realMsgId,
          role: 'assistant',
          content: liveAnswerRef.current || '（无内容）',
          evidence: finalEvidence,
          enhanced: !!finalEvidence,
          confidence: latestConfidence,
          layer: 'L3',
          created_at: new Date().toISOString(),
        }]);
        setStreaming('');
        setIsStreaming(false);
        setStreamingEvidence(null);
        setTraceLive('');
      }

      // evidence 后处理仍未到达（关闭了图片或后端异常）：延迟兜底拉取，给后端落库留时间
      if (!liveEvidenceRef.current && !evidenceByMsgIdRef.current.get(realMsgId) && convId) {
        const cid = convId;
        setTimeout(() => {
          getConversation(token, cid).then((detail) => {
            const found = detail.messages.find((m) => m.id === realMsgId && m.role === 'assistant');
            const ev = (found?.evidence as any) || null;
            setMessages((prev) => prev.map((m) =>
              m.id === realMsgId ? { ...m, evidence: ev ?? m.evidence, enhanced: true } : m
            ));
          }).catch(() => {
            setMessages((prev) => prev.map((m) => (m.id === realMsgId ? { ...m, enhanced: true } : m)));
          }).finally(() => { loadConversations(); });
        }, 600);
      } else {
        await loadConversations();
      }
      return;
    } catch (err) {
      // 切换对话导致的中止：不更新当前视图，由新对话自行加载
      if (streamConvIdRef.current !== convId) {
        // 静默忽略
      } else if (err instanceof Error && err.name === 'AbortError') {
        // 用户主动停止：保留本地已生成内容，绝不因刷新会话而丢失或触发登出跳转
        const stoppedConvId = convId;
        const stoppedMsgId = assistantMsgIdRef.current;
        if (liveAnswerRef.current) {
          setMessages((prev) => [
            ...prev,
            {
              id: `temp-aborted-${Date.now()}`,
              role: 'assistant',
              content: liveAnswerRef.current + '\n\n_（已停止生成）_',
              created_at: new Date().toISOString(),
            },
          ]);
        }
        // 延迟后台刷新：给后端「停止落库」留时间；失败/未落库时保留本地内容，
        // 且仅当仍停留在同一对话、服务端确已保存该条停止回答时才替换，
        // 避免覆盖用户新操作或刷新后内容消失（旧逻辑 bare await 会抛错并触发登出）
        if (stoppedConvId) {
          setTimeout(() => {
            if (streamConvIdRef.current !== stoppedConvId) return;
            getConversation(token, stoppedConvId)
              .then((detail) => {
                if (streamConvIdRef.current !== stoppedConvId) return;
                const saved = detail.messages.some(
                  (m) => m.role === 'assistant' && m.id === stoppedMsgId,
                );
                if (saved) setMessages(detail.messages);
                setActiveId(stoppedConvId);
              })
              .catch(() => { /* 保留本地内容，忽略刷新失败（绝不登出跳转） */ })
              .finally(() => { loadConversations(); });
          }, 700);
        }
      } else {
        setMessages((prev) => [
          ...prev,
          {
            id: 'temp-err',
            role: 'assistant',
            content: `警告：${err instanceof Error ? err.message : '请求失败'}`,
            created_at: new Date().toISOString(),
          },
        ]);
      }
    } finally {
      if (streamConvIdRef.current === convId) {
        setStreaming('');
        setIsStreaming(false);
        setStreamingEvidence(null);
        setTraceLive('');
      }
      abortRef.current = null;
      // 自动发送待发送队列的下一条（仅当仍停留在本对话、非切走中止）
      const stayed = streamConvIdRef.current === convId;
      const next = stayed ? pendingQueueRef.current.shift() : undefined;
      if (stayed) setPendingQueue([...pendingQueueRef.current]);
      setSending(false);
      if (next) {
        // 稍延迟让上一条状态收尾，再发起下一条（携带排队时的图片附件）
        setTimeout(() => { doSend(next.q, next.images); }, 50);
      }
    }
  }

  function handleStop() {
    // 先通知后端中止生成（避免僵尸线程继续跑完整个回答），再中止前端 SSE 读取
    const mid = assistantMsgIdRef.current;
    if (token && mid) {
      void cancelStreamQuery(token, mid);
    }
    abortRef.current?.abort();
  }

  // ── 多模态图片附件：压缩（最长边 1600px、JPEG 0.85）→ data URI ──
  const MAX_ATTACH_IMAGES = 4;
  const IMAGE_ONLY_QUESTION = '请理解并分析我上传的图片内容。';

  function compressImageFile(file: File): Promise<string> {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        try {
          const MAX_SIDE = 1600;
          const scale = Math.min(1, MAX_SIDE / Math.max(img.width, img.height));
          const w = Math.max(1, Math.round(img.width * scale));
          const h = Math.max(1, Math.round(img.height * scale));
          const canvas = document.createElement('canvas');
          canvas.width = w;
          canvas.height = h;
          const ctx = canvas.getContext('2d');
          if (!ctx) throw new Error('canvas 不可用');
          ctx.fillStyle = '#fff'; // 透明 PNG 转 JPEG 时垫白底
          ctx.fillRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);
          resolve(canvas.toDataURL('image/jpeg', 0.85));
        } catch (err) {
          reject(err);
        } finally {
          URL.revokeObjectURL(url);
        }
      };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('图片读取失败')); };
      img.src = url;
    });
  }

  async function handleAttachFiles(files: FileList | File[]) {
    const list = Array.from(files).filter((f) => f.type.startsWith('image/'));
    if (!list.length) return;
    const picked = list.slice(0, Math.max(0, MAX_ATTACH_IMAGES - attachments.length));
    if (!picked.length) return;
    try {
      const uris = await Promise.all(picked.map(compressImageFile));
      setAttachments((prev) => [...prev, ...uris].slice(0, MAX_ATTACH_IMAGES));
    } catch (err) {
      console.error('图片处理失败:', err);
    }
  }

  // ── 语音输入：Web Speech API 实时转写（纯前端，音频不出本机、后端不参与）──
  // 生命周期：全局 speechRef 持有当前实例；stopSpeech() 清回调后 abort 并置空，
  // 被“再次点击停止”“发送/排队”“组件卸载”“错误降级”四处复用。
  function showVoiceHint(msg: string) {
    setVoiceHint(msg);
    if (voiceHintTimerRef.current) clearTimeout(voiceHintTimerRef.current);
    voiceHintTimerRef.current = setTimeout(() => setVoiceHint(''), 4000);
  }

  function stopSpeech() {
    const s = speechRef.current;
    if (!s) return;
    try {
      s.onresult = null;
      s.onerror = null;
      s.onend = null;
      s.abort();
    } catch { /* 实例已结束的 abort 报错可忽略 */ }
    speechRef.current = null;
    setListening(false);
  }

  // 点击麦克风：未录音则启动识别、录音中则停止；识别结果实时回填到可编辑文本框
  function toggleVoiceInput() {
    if (speechRef.current) { stopSpeech(); return; }

    const Recognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    // 降级 1：浏览器未提供语音转写 → 显式提示，键盘/推荐问题兜底
    if (!Recognition) {
      showVoiceHint('当前浏览器未提供语音转写，可使用键盘输入或点「推荐问题」。');
      return;
    }
    try {
      stopSpeech(); // 防重入：先 abort 上一次，避免多实例叠加
      const speech = new Recognition();
      speech.lang = 'zh-CN';            // 中文识别（如需多语言，按用户语言动态设置此值）
      speech.continuous = true;         // 持续识别，支持多句边说边出字
      speech.interimResults = true;     // 实时中间结果
      speechBaseRef.current = input.trim(); // 保留开始前的文本，识别结果追加其后
      // 实时回填：把本轮所有 results 的 transcript 拼接进文本框（含中间结果）
      speech.onresult = (e: any) => {
        const parts: string[] = [];
        for (let i = 0; i < e.results.length; i++) parts.push(e.results[i][0].transcript);
        const spoken = parts.join('');
        const base = speechBaseRef.current;
        const next = (base ? base + ' ' : '') + spoken;
        setInput(next.trim());
        // 文本框高度自适应（程序化 setInput 不触发 onChange，这里手动同步）
        requestAnimationFrame(() => {
          const el = composerInputRef.current;
          if (el) { el.style.height = 'auto'; el.style.height = Math.min(el.scrollHeight, 160) + 'px'; }
        });
      };
      // 降级 3：识别过程出错 → 分类提示后停止，保留已转写文本
      speech.onerror = (ev: any) => {
        const code = ev?.error;
        const reason = code === 'not-allowed' || code === 'service-not-allowed'
          ? '麦克风权限被拒绝，请在浏览器允许麦克风后重试，或改用键盘输入。'
          : code === 'no-speech'
            ? '没有检测到语音，可再试一次或改用键盘输入。'
            : '语音识别暂不可用，可改用键盘输入或点「推荐问题」。';
        stopSpeech();
        showVoiceHint(reason);
      };
      speech.onend = () => { speechRef.current = null; setListening(false); };
      speechRef.current = speech;
      setListening(true);
      speech.start();
    } catch {
      // 降级 2：start() 抛异常（多为麦克风权限被拒 / 设备占用）
      stopSpeech();
      showVoiceHint('麦克风暂不可用，请检查设备权限，或改用键盘输入 / 推荐问题。');
    }
  }

  // 组件卸载：清理识别实例与提示定时器，避免回调泄漏
  useEffect(() => () => {
    if (voiceHintTimerRef.current) clearTimeout(voiceHintTimerRef.current);
    stopSpeech();
  }, []);

  // 输入框粘贴截图/图片 → 直接作为附件
  function handleComposerPaste(e: React.ClipboardEvent<HTMLTextAreaElement>) {
    const files = Array.from(e.clipboardData?.files || []).filter((f) => f.type.startsWith('image/'));
    if (files.length) {
      e.preventDefault();
      void handleAttachFiles(files);
    }
  }

  // 响应中把当前输入加入待发送队列（点击绿色排队按钮）
  function enqueueCurrent() {
    const q = input.trim();
    const imgs = attachments;
    if (!q && !imgs.length) return;
    setQueue(prev => [...prev, { q: q || IMAGE_ONLY_QUESTION, images: imgs.length ? imgs : undefined }]);
    setPendingOpen(true);
    setInput('');
    setAttachments([]);
  }

  async function handleSend(e: React.FormEvent) {
    e.preventDefault();
    stopSpeech(); // 发送前结束语音识别，避免回填与提交竞争
    const q = input.trim();
    const imgs = attachments;
    if (!q && !imgs.length) return;
    const text = q || IMAGE_ONLY_QUESTION;
    // 响应中：加入待发送队列，上一条结束后自动发送
    if (sending) {
      setQueue(prev => [...prev, { q: text, images: imgs.length ? imgs : undefined }]);
      setPendingOpen(true);
      setInput('');
      setAttachments([]);
      return;
    }
    setAttachments([]);
    await doSend(text, imgs.length ? imgs : undefined);
  }

  // 空对话预设推荐问题：列表来自系统设置（presetQuestions，按知识库配置），点击直接发起问答

  async function handlePresetSend(q: string) {
    if (sending) return;
    setInput(q);
    await doSend(q);
  }

  function handleCopy(msgId: string, content: string) {
    navigator.clipboard.writeText(content);
    setCopiedMsgId(msgId);
    setTimeout(() => setCopiedMsgId(null), 2000);
  }

  async function handleRegenerate(msg: Message) {
    const idx = messages.findIndex(m => m.id === msg.id);
    if (idx < 1) return;
    const userMsg = messages[idx - 1];
    if (userMsg.role !== 'user') return;
    // 移除用户消息和助手消息，然后重新发送（复用原问题的图片附件）
    setMessages(prev => prev.slice(0, idx - 1));
    const origImages = userMsg.evidence?.user_images;
    await doSend(userMsg.content, Array.isArray(origImages) ? (origImages as string[]) : undefined);
  }

  async function handleDeleteMessage(msgId: string) {
    const idx = messages.findIndex(m => m.id === msgId);
    if (idx < 0) return;
    const toRemove = [msgId];
    if (idx > 0 && messages[idx - 1].role === 'user') {
      toRemove.push(messages[idx - 1].id);
    }
    // 这条 assistant 消息对应的 trace 序号
    const traceIdxToRemove = messages.slice(0, idx).filter(m => m.role === 'assistant').length;
    if (!activeId) return;
    try {
      await deleteMessagePair(token, activeId, msgId);
      setMessages(prev => prev.filter(m => !toRemove.includes(m.id)));
      setTraceHistory(prev => prev.filter((_, i) => i !== traceIdxToRemove));
      if (!msgId.startsWith('temp-')) deleteTraceLogByMessage(token, msgId).catch(() => {});
      if (selectedMsgId === msgId) {
        setSelectedMsgId(null);
        setSelectedTrace(null);
      }
    } catch (err) {
      console.error('删除消息失败:', err);
    }
  }

  function handleEditMessage(msg: Message) {
    if (msg.role !== 'user') return;
    setEditingMsgId(msg.id);
    setEditText(msg.content);
  }

  function handleEditCancel() {
    setEditingMsgId(null);
    setEditText('');
  }

  async function handleEditSubmit(msg: Message) {
    const newText = editText.trim();
    if (!newText || sending) {
      setEditingMsgId(null);
      return;
    }
    setEditingMsgId(null);

    // Find index of this user message
    const idx = messages.findIndex(m => m.id === msg.id);
    if (idx < 0) return;

    // 仅当后续消息确为 assistant 时才配对删除，避免误删下一条用户问题
    const assistantMsg = messages[idx + 1]?.role === 'assistant' ? messages[idx + 1] : null;

    // Build set of IDs to remove (ID-based, not index-based)
    const toRemoveIds = new Set<string>([msg.id]);
    if (assistantMsg) toRemoveIds.add(assistantMsg.id);

    // Delete only this Q+A pair from backend
    if (activeId && assistantMsg && !assistantMsg.id.startsWith('temp-')) {
      try {
        await deleteMessagePair(token, activeId, assistantMsg.id);
      } catch (err) {
        console.error('删除消息失败:', err);
      }
    }

    // Remove only this Q+A pair from UI
    setMessages(prev => prev.filter(m => !toRemoveIds.has(m.id)));
    setSelectedTrace(null);
    setSelectedMsgId(null);

    // Re-send the edited question（保留原问题的图片附件）
    const origImages = msg.evidence?.user_images;
    await doSend(newText, Array.isArray(origImages) ? (origImages as string[]) : undefined);
  }

  async function handleDeleteUserMessage(msgId: string) {
    const idx = messages.findIndex(m => m.id === msgId);
    if (idx < 0) return;
    const assistantMsg = messages[idx + 1]?.role === 'assistant' ? messages[idx + 1] : null;
    const toRemoveIds = new Set<string>([msgId]);
    if (assistantMsg) toRemoveIds.add(assistantMsg.id);
    // 计算这条问答对应的 trace 序号（它之前有多少个 assistant 消息）
    const traceIdxToRemove = messages.slice(0, idx).filter(m => m.role === 'assistant').length;
    if (activeId) {
      try {
        // 优先传助手消息ID（后端自动删前一条用户消息）；无助手消息时直接传用户消息ID
        const targetId = assistantMsg && !assistantMsg.id.startsWith('temp-') ? assistantMsg.id : msgId;
        await deleteMessagePair(token, activeId, targetId);
        if (assistantMsg && !assistantMsg.id.startsWith('temp-')) {
          deleteTraceLogByMessage(token, assistantMsg.id).catch(() => {});
        }
      } catch (err) {
        console.error('删除消息失败:', err);
      }
    }
    setMessages(prev => prev.filter(m => !toRemoveIds.has(m.id)));
    setTraceHistory(prev => prev.filter((_, i) => i !== traceIdxToRemove));
    if (activeId) {
      // 同步删除后端检索过程
      fetch(`${import.meta.env.VITE_API_URL || ''}/api/conversations/trace-log/${activeId}`, { method: 'DELETE' }).catch(() => {});
    }
    if (selectedMsgId === assistantMsg?.id || selectedMsgId === msgId) {
      setSelectedMsgId(null);
      setSelectedTrace(null);
    }
  }

  async function handleFeedback(msgId: string, type: 'like' | 'dislike') {
    const prev = feedback;
    // 乐观更新：相同反馈再次点击 = 取消
    if (prev[msgId] === type) {
      const { [msgId]: _, ...rest } = prev;
      setFeedback(rest);
    } else {
      setFeedback({ ...prev, [msgId]: type });
    }
    try {
      const res = await postFeedback(token, msgId, type);
      // 从服务端响应同步最终状态
      if (res.feedback) {
        setFeedback(prevState => ({ ...prevState, [msgId]: res.feedback as 'like' | 'dislike' }));
      } else {
        setFeedback(prevState => {
          const { [msgId]: _, ...rest } = prevState;
          return rest;
        });
      }
    } catch (err) {
      console.error('反馈失败:', err);
      setFeedback(prev); // 回滚
    }
  }

  function handleLogout() {
    clearAuth();
    navigate('/login');
  }

  return (
    <ErrorBoundary>
    <div className="chat-layout">
      <AppTopBar onLogout={handleLogout} />

      <div className="chat-body">
        <aside
          className={`sidebar ${sidebarPanel.collapsed ? 'collapsed' : ''}`}
          style={{ width: sidebarPanel.collapsed ? 0 : sidebarPanel.width }}
        >
          <div className="sidebar-header">
            <button onClick={handleNewChat}>+ 新建对话</button>
            <button className="panel-collapse-btn" onClick={() => sidebarPanel.setCollapsed(true)} title="收起对话列表">«</button>
          </div>
          <div className="sidebar-search">
            <input
              type="text"
              placeholder="搜索对话..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </div>
          <div className="conv-list">
            {conversations.map((c) => {
              const isGraph = c.title.startsWith('[GraphRAG] ');
              const isFusion = c.title.startsWith('[Fusion] ');
              const titleText = isGraph
                ? c.title.slice('[GraphRAG] '.length)
                : isFusion ? c.title.slice('[Fusion] '.length) : c.title;
              return (
                <div
                  key={c.id}
                  className={`conv-item ${c.id === activeId ? 'active' : ''}`}
                  onClick={() => selectConversation(c.id)}
                >
                  <span className="conv-title-row">
                    {isGraph ? (
                      <span className="graph-conv-badge" title="GraphRAG 知识图谱对话">
                        <svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor"
                          strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <circle cx="5" cy="12" r="2.2" />
                          <circle cx="19" cy="6" r="2.2" />
                          <circle cx="19" cy="18" r="2.2" />
                          <line x1="7.1" y1="11" x2="16.9" y2="7" />
                          <line x1="7.1" y1="13" x2="16.9" y2="17" />
                        </svg>
                        GraphRAG
                      </span>
                    ) : isFusion ? (
                      <span className="mix-conv-badge" title="Mix Model 融合问答（HrRAG + GraphRAG）">
                        <svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor"
                          strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <polygon points="12,2.5 21.5,8 12,13.5 2.5,8" />
                          <circle cx="12" cy="18.2" r="2.4" />
                          <line x1="12" y1="13.5" x2="12" y2="15.8" />
                        </svg>
                        Mix Model
                      </span>
                    ) : (
                      <span className="hrrag-conv-badge" title="HrRAG 分层检索问答">
                        <svg viewBox="0 0 24 24" width="11" height="11" fill="none" stroke="currentColor"
                          strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <polygon points="12,2.5 21.5,8 12,13.5 2.5,8" />
                          <polyline points="2.5,14 12,19.5 21.5,14" />
                        </svg>
                        HrRAG
                      </span>
                    )}
                    <span className="conv-title-text">{titleText}</span>
                  </span>
                  <button className="del-btn" onClick={(e) => handleDelete(c.id, e)}>×</button>
                </div>
              );
            })}
          </div>
        </aside>
        <div
          className={`panel-resizer ${sidebarPanel.collapsed ? 'collapsed' : ''} ${sidebarPanel.dragging ? 'dragging' : ''}`}
          onMouseDown={sidebarPanel.collapsed ? undefined : sidebarPanel.startResize}
          onClick={sidebarPanel.collapsed ? () => sidebarPanel.setCollapsed(false) : undefined}
          title={sidebarPanel.collapsed ? '展开对话列表' : '拖动调整宽度'}
        >
          {sidebarPanel.collapsed && <span className="panel-resizer-icon">»</span>}
        </div>

        <main className="chat-main">
          <div className="messages">
            {messages.length === 0 && !isStreaming && (
              <div className="chat-qa-empty">
                <p>基于 HrRAG 知识库的智能问答</p>
                <p className="sub">输入问题，系统将通过分层检索召回相关条款和表格</p>
                {presetQuestions.length > 0 && (
                <div className="preset-box">
                  <div className="preset-box-title">
                    <IconBolt size={13} />
                    <span>推荐问题</span>
                  </div>
                  {presetQuestions.map((q) => (
                    <button
                      key={q}
                      type="button"
                      className="preset-q"
                      onClick={() => handlePresetSend(q)}
                      disabled={sending}
                    >
                      <span className="preset-q-text">{q}</span>
                      <IconChevronRight size={14} className="preset-q-arrow" />
                    </button>
                  ))}
                </div>
                )}
              </div>
            )}
            {(() => {
              let assistantIdx = 0;
              return messages.map((m) => {
                const traceForThis = m.role === 'assistant' ? traceHistory[assistantIdx++] : null;
                return (
                  <Fragment key={m.id}>
                    {traceForThis && (
                      <div className="msg assistant" style={{ marginBottom: 4 }}>
                        <div className="think-block" style={{ marginBottom: 8 }}>
                          <button className="think-header" onClick={(e) => {
                            const el = (e.currentTarget.parentElement as HTMLElement)?.querySelector('.think-content') as HTMLElement;
                            if (el) el.style.display = el.style.display === 'none' ? '' : 'none';
                          }}>
                            <span className="think-icon"><IconBolt size={14} /></span>
                            <span>{m.layer === 'graph_rag' ? '图谱检索过程' : m.layer === 'hybrid' ? 'Mix Model 检索过程' : 'A-RAG 检索过程'}</span>
                            <span className="think-toggle"><IconChevronDown size={14} /></span>
                          </button>
                          <div className="think-content" style={{ padding: '8px 12px' }}>
                            {traceForThis.split('\n').filter(Boolean).map((s, i) => (
                              <div key={i} style={{ fontSize: 12.5, lineHeight: 1.9, color: '#475569' }}>{s}</div>
                            ))}
                          </div>
                        </div>
                      </div>
                    )}
                    <div key={m.id} className={`msg ${m.role}`}>
                <div
                  className={`bubble ${m.role === 'assistant' && m.id === selectedMsgId ? 'selected' : ''}`}
                  onClick={() => handleSelectMessage(m)}
                  onDoubleClick={() => m.role === 'user' && handleEditMessage(m)}
                  title={m.role === 'user' ? '双击编辑' : ''}
                >
                  {m.role === 'assistant' ? (
                    <>
                      {Array.isArray(m.agentic_steps) && m.agentic_steps.length > 0 && (
                        <div className="think-block" style={{ marginBottom: 8 }}>
                          <button className="think-header" onClick={(e) => {
                            const el = (e.currentTarget.parentElement as HTMLElement).querySelector('.think-content') as HTMLElement;
                            if (el) el.style.display = el.style.display === 'none' ? '' : 'none';
                          }}>
                            <span className="think-icon"><IconBolt size={14} /></span>
                            <span>A-RAG 检索过程</span>
                            <span className="think-toggle"><IconChevronDown size={14} /></span>
                          </button>
                          <div className="think-content" style={{ padding: '8px 12px' }}>
                            {m.agentic_steps.map((s: string, i: number) => (
                              <div key={i} style={{ fontSize: 12.5, lineHeight: 1.9, color: '#475569' }}>{s}</div>
                            ))}
                          </div>
                        </div>
                      )}
                      {renderMessageContent(m.content, highlightedCites)}
                      {m.enhanced === false && (
                        <div className="enhance-processing">
                          <span className="purple-spinner" />
                          正在处理来源与图片…
                        </div>
                      )}
                      {m.layer === 'graph_rag' ? (() => {
                        const gev = (m.evidence || {}) as Record<string, unknown>;
                        return (
                          <GraphTraversalPanel
                            sources={gev.sources as GraphSource[] | undefined}
                            traversal={gev.traversal as GraphTraversal[] | undefined}
                            confidence={m.confidence ?? (gev.confidence as number | undefined) ?? null}
                            timing={gev.timing as GraphTiming | undefined}
                            tokens={typeof gev.tokens === 'number' ? (gev.tokens as number) : null}
                          />
                        );
                      })() : m.layer === 'hybrid' ? (
                        <>
                          <FusionEvidencePanel
                            evidence={m.evidence as Record<string, unknown> | null | undefined}
                            confidence={m.confidence}
                          />
                          <BubbleFoot
                            evidence={m.evidence as Record<string, unknown> | null | undefined}
                            highlightedNums={highlightedCites}
                            highlightMap={highlightMap}
                            onToggleHighlight={togglePageHighlight}
                            resignedImageUrls={resignedImageUrls}
                            onImgError={handleTraceImageError}
                            onImgClick={(url, alt, boxes) => setLightboxImage({ url, alt, boxes })}
                          />
                        </>
                      ) : (
                        <BubbleFoot
                          evidence={m.evidence as Record<string, unknown> | null | undefined}
                          highlightedNums={highlightedCites}
                          highlightMap={highlightMap}
                          onToggleHighlight={togglePageHighlight}
                          resignedImageUrls={resignedImageUrls}
                          onImgError={handleTraceImageError}
                          onImgClick={(url, alt, boxes) => setLightboxImage({ url, alt, boxes })}
                        />
                      )}
                    </>
                  ) :
                    editingMsgId === m.id ? (
                      <textarea
                        className="edit-textarea"
                        value={editText}
                        onChange={(e) => setEditText(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && !e.shiftKey) {
                            e.preventDefault();
                            handleEditSubmit(m);
                          } else if (e.key === 'Escape') {
                            e.preventDefault();
                            handleEditCancel();
                          }
                        }}
                        onBlur={() => handleEditCancel()}
                        autoFocus
                        rows={2}
                      />
                    ) : (() => {
                      const uimgs = (m.evidence as Record<string, unknown> | null | undefined)?.user_images;
                      const imgs = Array.isArray(uimgs) ? (uimgs as string[]) : [];
                      return (
                        <>
                          {imgs.length > 0 && (
                            <div className="msg-user-images">
                              {imgs.map((u, i) => (
                                <img
                                  key={i}
                                  src={u}
                                  alt={`上传图片 ${i + 1}`}
                                  className="msg-user-image"
                                  onClick={() => setLightboxImage({ url: u, alt: `上传图片 ${i + 1}` })}
                                />
                              ))}
                            </div>
                          )}
                          {m.content}
                        </>
                      );
                    })()
                  }
                </div>
                {m.role === 'user' && editingMsgId !== m.id && (
                  <div className="msg-actions">
                    <button className="msg-action-btn" onClick={() => handleEditMessage(m)} title="编辑"><IconEdit size={15} /></button>
                    <button className="msg-action-btn" onClick={() => handleDeleteUserMessage(m.id)} title="删除此问答"><IconTrash size={15} /></button>
                  </div>
                )}
                {m.role === 'assistant' && m.layer && (
                  <div className="msg-meta">
                    {m.layer === 'graph_rag' ? '图谱检索' : m.layer === 'hybrid' ? 'Mix Model' : m.layer} · 置信度 {((m.confidence ?? latestConfidence ?? 0) * 100).toFixed(0)}%
                  </div>
                )}
                {m.role === 'assistant' && !m.id.startsWith('temp-err') && (
                  <div className={`msg-actions ${feedback[m.id] ? 'active' : ''}`}>
                    <button className="msg-action-btn" onClick={() => handleCopy(m.id, m.content)} title="复制">
                      {copiedMsgId === m.id ? <IconCheck size={15} /> : <IconCopy size={15} />}
                      {copiedMsgId === m.id && <span className="copied-tip show">已复制</span>}
                    </button>
                    <button className="msg-action-btn" onClick={() => handleRegenerate(m)} title="重新生成" disabled={sending}><IconRefresh size={15} /></button>
                    <button className="msg-action-btn" onClick={() => handleDeleteMessage(m.id)} title="删除"><IconTrash size={15} /></button>
                    <button
                      className={`msg-action-btn like ${feedback[m.id] === 'like' ? 'active' : ''}`}
                      onClick={() => handleFeedback(m.id, 'like')}
                      title="赞"
                    ><IconThumbUp size={15} /></button>
                    <button
                      className={`msg-action-btn dislike ${feedback[m.id] === 'dislike' ? 'active' : ''}`}
                      onClick={() => handleFeedback(m.id, 'dislike')}
                      title="踩"
                    ><IconThumbDown size={15} /></button>
                  </div>
                )}
              </div>
                  </Fragment>
                );
              });
            })()}
            {isStreaming && (
              <div className="msg assistant" style={{ marginBottom: 4 }}>
                <div className="think-block" style={{ marginBottom: 8 }}>
                  <button className="think-header" onClick={(e) => {
                    const el = (e.currentTarget.parentElement as HTMLElement)?.querySelector('.think-content') as HTMLElement;
                    if (el) el.style.display = el.style.display === 'none' ? '' : 'none';
                  }}>
                    <span className="think-icon"><IconBolt size={14} /></span>
                    <span>{mode === 'graphrag' ? '图谱检索过程' : mode === 'fusion' ? 'Mix Model 检索过程' : 'A-RAG 检索过程'}</span>
                    <span className="think-toggle"><IconChevronDown size={14} /></span>
                  </button>
                  <div className="think-content" style={{ padding: '8px 12px' }}>
                    {traceLive.split('\n').filter(Boolean).map((s, i) => (
                      <div key={i} style={{ fontSize: 12.5, lineHeight: 1.9, color: '#475569' }}>{s}</div>
                    ))}
                    {!traceLive && (
                      <div style={{ fontSize: 12.5, lineHeight: 1.9, color: '#94a3b8' }}>⏳ 正在检索…</div>
                    )}
                  </div>
                </div>
              </div>
            )}
            {streaming && (
              <div className="msg assistant">
                <div className="bubble">
                  {renderMessageContent(streaming, highlightedCites)}
                  {streamingEvidence && (
                    <BubbleFoot
                      evidence={streamingEvidence}
                      highlightedNums={highlightedCites}
                      highlightMap={highlightMap}
                      onToggleHighlight={togglePageHighlight}
                      resignedImageUrls={resignedImageUrls}
                      onImgError={handleTraceImageError}
                      onImgClick={(url, alt, boxes) => setLightboxImage({ url, alt, boxes })}
                    />
                  )}
                  {mode === 'graphrag' && (streamingGraphSources.length > 0 || streamingGraphTraversal.length > 0) && (
                    <GraphTraversalPanel
                      sources={streamingGraphSources}
                      traversal={streamingGraphTraversal}
                      confidence={streamingGraphConfidence}
                      timing={streamingGraphTiming}
                    />
                  )}
                  {mode === 'fusion' && (streamingDocSources.length > 0 || streamingGraphSources.length > 0 || streamingGraphTraversal.length > 0) && (
                    <FusionEvidencePanel
                      evidence={{
                        doc_sources: streamingDocSources,
                        graph_sources: streamingGraphSources,
                        traversal: streamingGraphTraversal,
                        confidence: { graph: streamingGraphConfidence ?? undefined },
                      }}
                      timing={streamingGraphTiming}
                    />
                  )}
                  <span className="typing" />
                </div>
              </div>
            )}
          </div>

          <div className="input-bar">
            {messages.length > 0 && presetQuestions.length > 0 && (
              <div style={{ marginBottom: 8 }}>
                <button
                  type="button"
                  onClick={() => setPresetOpen(v => !v)}
                  style={{ fontSize: 12.5, color: '#64748b', background: 'none', border: 'none', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4, padding: '2px 0' }}
                >
                  <IconChevronRight size={12} style={{ transform: presetOpen ? 'rotate(90deg)' : '', transition: 'transform .2s' }} />
                  <IconBolt size={12} /> 推荐问题
                </button>
                {presetOpen && (
                  <div style={{ marginTop: 6, display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {presetQuestions.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => handlePresetSend(q)}
                        style={{ fontSize: 12.5, padding: '4px 10px', borderRadius: 14, border: '1px solid #e2e8f0', background: '#f8fafc', color: '#475569', cursor: 'pointer' }}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* 待发送队列 */}
            {pendingQueue.length > 0 && (
              <div style={{ marginBottom: 8 }}>
                <button
                  type="button"
                  onClick={() => setPendingOpen(v => !v)}
                  style={{ fontSize: 12.5, color: '#7c3aed', background: '#f5f3ff', border: '1px solid #ddd6fe', borderRadius: 8, padding: '4px 10px', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 4 }}
                >
                  <IconChevronRight size={12} style={{ transform: pendingOpen ? 'rotate(90deg)' : '', transition: 'transform .2s' }} />
                  等待发送 {pendingQueue.length}
                </button>
                {pendingOpen && (
                  <div style={{ marginTop: 6, display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {pendingQueue.map((item, i) => (
                      <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 8, background: '#faf5ff', border: '1px solid #e9d5ff', borderRadius: 10, padding: '6px 10px' }}>
                        <span style={{ fontSize: 12.5, color: '#475569', flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.q}{item.images?.length ? `（🖼️ ${item.images.length} 张图片）` : ''}</span>
                        <button
                          type="button"
                          title="撤销"
                          onClick={() => setQueue(prev => prev.filter((_, idx) => idx !== i))}
                          style={{ background: 'none', border: 'none', cursor: 'pointer', color: '#94a3b8', display: 'flex', padding: 2 }}
                        ><IconClose size={14} /></button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div style={{ borderTop: '1px solid #e2e8f0', margin: '0 0 8px 0' }} />
            {/* 图片附件预览条（可删除、点击放大） */}
            {attachments.length > 0 && (
              <div className="composer-attachments">
                {attachments.map((u, i) => (
                  <div key={i} className="composer-attachment">
                    <img src={u} alt={`附件 ${i + 1}`} onClick={() => setLightboxImage({ url: u, alt: `附件 ${i + 1}` })} />
                    <button
                      type="button"
                      className="composer-attachment__remove"
                      title="移除图片"
                      onClick={() => setAttachments(prev => prev.filter((_, idx) => idx !== i))}
                    ><IconClose size={12} /></button>
                  </div>
                ))}
                <span className="composer-attachments__hint">{attachments.length}/{MAX_ATTACH_IMAGES}</span>
              </div>
            )}
            {/* 语音降级提示（不支持/无权限/识别失败时显式提示，4s 后自动消失） */}
            {voiceHint && (
              <div className="voice-hint" role="status">{voiceHint}</div>
            )}
            <form onSubmit={handleSend} className="composer-form">
              {/* 知识库（会话级选择，全站统一；退出重新登录后回落默认库） */}
              <PillMenu
                icon={<IconBook size={17} />}
                title="知识库"
                buttonTitle={`当前知识库：${currentKbName}（仅本次登录会话生效；GraphRAG 通道与知识库文档管理仍跟随默认库）`}
                value={activeKbId}
                options={[
                  { value: '', label: defaultKbName ? `默认库·${defaultKbName}` : '默认知识库', hint: '跟随系统设置' },
                  ...kbList.filter((kb) => kb.id !== defaultKbId).map((kb) => ({ value: kb.id, label: kb.name, hint: kb.embed_display })),
                ]}
                onChange={setCurrentKbId}
              />
              {/* 回答模式 */}
              <PillMenu
                icon={<IconRadio size={17} />}
                title="回答模式"
                buttonTitle={`当前模式：${mode === 'hrrag' ? 'HrRAG（文档检索）' : mode === 'graphrag' ? 'GraphRAG（知识图谱）' : 'Mix Model（HrRAG+GraphRAG 双通道融合）'}`}
                value={mode}
                options={[
                  { value: 'hrrag', label: 'HrRAG', hint: '文档检索' },
                  { value: 'graphrag', label: 'GraphRAG', hint: '知识图谱' },
                  { value: 'fusion', label: 'Mix Model', hint: 'HrRAG+GraphRAG 融合' },
                ]}
                onChange={(v) => handleModeChange(v as 'hrrag' | 'graphrag' | 'fusion')}
                disabled={sending}
              />
              {/* 回答模型 */}
              <PillMenu
                icon={<IconRobot size={17} />}
                title="回答模型"
                buttonTitle={`当前模型：${availableModels.find((m) => m.id === selectedModel)?.name ?? selectedModel}`}
                value={selectedModel}
                options={availableModels.map((m) => ({ value: m.id, label: m.name }))}
                onChange={(v) => {
                  // 与后端默认一致视为未主动改选（继续跟随管理员的全局默认）
                  modelTouchedRef.current = v !== backendDefaultModelRef.current;
                  setSelectedModel(v);
                }}
              />
              {/* Wiki 文件路由（默认跟随系统设置，可显式开/关；GraphRAG 模式不支持） */}
              <PillMenu
                icon={<IconBolt size={17} />}
                title="Wiki 文件路由"
                buttonTitle={`Wiki 文件路由：${wikiRouting === null ? '跟随系统设置' : wikiRouting ? '已开启' : '已关闭'}（默认跟随管理员在系统设置对当前知识库的开关，开启后所有账号默认使用；显式关闭可退出；GraphRAG 模式不支持）`}
                value={wikiRouting === null ? 'auto' : wikiRouting ? 'on' : 'off'}
                options={[
                  { value: 'auto', label: '跟随系统设置（默认）', hint: '管理员开启后所有账号默认走 Wiki；不携带启用参数' },
                  { value: 'on', label: '开启（Wiki＋决策模型）', hint: '显式启用文件选档路由；失败时同库自动降级' },
                  { value: 'off', label: '关闭（旧链路）', hint: '显式关闭：即使系统设置开启也不走 Wiki' },
                ]}
                onChange={(v) => {
                  const next = v === 'auto' ? null : v === 'on';
                  setWikiRouting(next);
                  if (next === null) localStorage.removeItem('epistis_wiki_routing');
                  else localStorage.setItem('epistis_wiki_routing', next ? '1' : '0');
                }}
                disabled={sending || mode === 'graphrag'}
              />
              {/* 上传图片（多模态问答，最多 4 张，支持粘贴截图） */}
              <button
                type="button"
                className="attach-btn"
                title={attachments.length >= MAX_ATTACH_IMAGES ? `最多上传 ${MAX_ATTACH_IMAGES} 张图片` : `上传图片（最多 ${MAX_ATTACH_IMAGES} 张，也可直接粘贴截图）`}
                onClick={() => attachInputRef.current?.click()}
                disabled={attachments.length >= MAX_ATTACH_IMAGES}
                aria-label="上传图片"
              >
                <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="3" y="3" width="18" height="18" rx="3" />
                  <circle cx="8.5" cy="8.5" r="1.5" />
                  <polyline points="21 15 16 10 5 21" />
                </svg>
              </button>
              <input
                ref={attachInputRef}
                type="file"
                accept="image/*"
                multiple
                style={{ display: 'none' }}
                onChange={(e) => {
                  if (e.target.files?.length) void handleAttachFiles(e.target.files);
                  e.target.value = '';
                }}
              />
              {/* 语音输入（Web Speech API 实时转写，纯前端，音频不出本机；点击开始/再次点击停止） */}
              <button
                type="button"
                className={`voice-btn ${listening ? 'recording' : ''}`}
                title={listening ? '停止语音输入' : '语音输入（实时转写为文字，可继续编辑后发送）'}
                onClick={toggleVoiceInput}
                aria-label={listening ? '停止语音输入' : '语音输入'}
                aria-pressed={listening}
              >
                <IconMic size={17} />
              </button>
              <textarea
                ref={composerInputRef}
                value={input}
                onChange={(e) => {
                  setInput(e.target.value);
                  e.target.style.height = 'auto';
                  e.target.style.height = Math.min(e.target.scrollHeight, 160) + 'px';
                }}
                onPaste={handleComposerPaste}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    if (input.trim() || attachments.length) handleSend(e as unknown as React.FormEvent);
                  }
                }}
                rows={1}
                placeholder={sending ? '响应中，可继续输入并排队等待发送…' : '输入问题（可点左侧图标或粘贴图片），如：管材拉伸屈服应力、断裂伸长率两项新增指标数值分别是多少？'}
                style={{ resize: 'none', minHeight: 36, maxHeight: 160, overflowY: 'auto', lineHeight: 1.5, padding: '7px 4px', background: 'transparent' }}
              />
              {sending ? (
                input.trim() || attachments.length ? (
                  <button type="button" className="queue-round-btn" onClick={enqueueCurrent} title="排队发送" aria-label="排队发送">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                      <circle cx="12" cy="12" r="9" />
                      <polyline points="12 7 12 12 15.5 14" />
                    </svg>
                  </button>
                ) : (
                  <button type="button" className="stop-round-btn" onClick={handleStop} title="停止生成" aria-label="停止生成">
                    <span className="stop-round-icon" />
                  </button>
                )
              ) : (
                <button type="submit" className="send-round-btn" disabled={!input.trim() && !attachments.length} aria-label="发送">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                    <line x1="12" y1="19" x2="12" y2="5" />
                    <polyline points="5 12 12 5 19 12" />
                  </svg>
                </button>
              )}
            </form>
          </div>
        </main>

        <div
          className={`panel-resizer ${tracePanel.collapsed ? 'collapsed' : ''} ${tracePanel.dragging ? 'dragging' : ''}`}
          onMouseDown={tracePanel.collapsed ? undefined : tracePanel.startResize}
          onClick={tracePanel.collapsed ? () => tracePanel.setCollapsed(false) : undefined}
          title={tracePanel.collapsed ? '展开溯源信息' : '拖动调整宽度'}
        >
          {tracePanel.collapsed && <span className="panel-resizer-icon">«</span>}
        </div>
        <aside
          className={`trace-panel ${tracePanel.collapsed ? 'collapsed' : ''}`}
          style={{ width: tracePanel.collapsed ? 0 : tracePanel.width }}
        >
          <div className="trace-panel-header">
            <h3>溯源信息</h3>
            <button className="panel-collapse-btn" onClick={() => tracePanel.setCollapsed(true)} title="收起溯源信息">»</button>
          </div>
          {!selectedTrace ? (
            <div className="empty">点击助手消息查看溯源</div>
          ) : (
            <>
              {selectedTrace.message.layer && (
                <div className="trace-field">
                  <label>命中层</label>
                  <div className="value">{selectedTrace.message.layer}</div>
                </div>
              )}
              {selectedTrace.message.confidence != null && (
                <div className="trace-field">
                  <label>置信度</label>
                  <div className="confidence-bar-wrap">
                    <div className="confidence-bar">
                      <div className="confidence-fill" style={{ width: `${(selectedTrace.message.confidence ?? latestConfidence ?? 0) * 100}%` }} />
                    </div>
                    <span className="confidence-value">{((selectedTrace.message.confidence ?? latestConfidence ?? 0) * 100).toFixed(0)}%</span>
                  </div>
                </div>
              )}
              {selectedTrace.trace && (
                <>
                  <div className="trace-field">
                    <label>模型</label>
                    <div className="value">{selectedTrace.trace.model}</div>
                  </div>
                  <div className="trace-field">
                    <label>来源</label>
                    <div className="value">{selectedTrace.trace.source}</div>
                  </div>
                  {selectedTrace.trace.latency_ms != null &&
                    !((selectedTrace.message.evidence as Record<string, unknown> | undefined)?.timing) && (
                    <div className="trace-field">
                      <label>响应时间</label>
                      <div className="value">{selectedTrace.trace.latency_ms} ms</div>
                    </div>
                  )}
                  <div className="trace-field">
                    <button
                      type="button"
                      className="context-toggle-btn"
                      onClick={() => setShowContext((v) => !v)}
                    >
                      检索上下文（点击{showContext ? '收起' : '展开'}）
                    </button>
                    {showContext && (() => {
                      const sources = parseContextSources(selectedTrace.trace.context);
                      const citedNums = parseSourceNumbers(selectedTrace.message.content);
                      if (sources.length > 0) {
                        return (
                          <div className="source-cards">
                            {sources.map(s => {
                              const isCited = citedNums.includes(s.num);
                              return (
                                <div key={s.num} className={`source-card ${isCited ? 'cited' : ''}`}>
                                  <div className="source-card-header">
                                    <span className={`source-card-num ${isCited ? 'cited' : ''}`}>{s.num}</span>
                                    <span className="source-card-src">{s.source}</span>
                                  </div>
                                  <div className="source-card-info">{s.info}</div>
                                  <div className="source-card-meta">
                                    <span className="source-card-score">score: {s.score.toFixed(3)}</span>
                                    <span className="source-card-file" title={s.fileName}>{s.fileName}</span>
                                  </div>
                                  {s.text && <div className="source-card-preview">{s.text}</div>}
                                </div>
                              );
                            })}
                          </div>
                        );
                      }
                      return (
                        <pre className="trace-json trace-context-full">
                          {selectedTrace.trace.context}
                        </pre>
                      );
                    })()}
                  </div>
                </>
              )}
              {selectedTrace.message.evidence && (() => {
                const ev = selectedTrace.message.evidence as Record<string, unknown>;
                // ── 图谱溯源（GraphRAG）：检索来源卡片 + 遍历路径 + 响应时间 ──
                const gSources = ev.sources as GraphSource[] | undefined;
                const gTraversal = ev.traversal as GraphTraversal[] | undefined;
                const gTiming = ev.timing as GraphTiming | undefined;
                const isGraph = selectedTrace.message.layer === 'graph_rag';
                const isFusion = selectedTrace.message.layer === 'hybrid';
                const pageImages = ev.page_images as Array<{ url?: string; page_label?: string }> | undefined;
                const candidatesWithImages = ev.candidates_with_images as Array<{
                  index?: number;
                  standard_code?: string;
                  clause_id?: string;
                  page_label?: string;
                  page_num?: number;
                  image_status?: string;
                  chunk_text?: string;
                  page_images?: Array<{ url?: string; page_num?: number; page_label?: string }>;
                }> | undefined;
                // 统一展示项：有图 → 图片项；被引用但无图 → pending 占位项
                type DisplayItem = {
                  url?: string;
                  page_label?: string;
                  standard_code?: string;
                  clause_id?: string;
                  pending?: boolean;
                  page_num?: number;
                  chunk_text?: string;
                };
                const allItems: DisplayItem[] = [];
                // 旧结构：直接给出 page_images（均有 url）
                if (Array.isArray(pageImages)) {
                  for (const img of pageImages) {
                    if (img && typeof img === 'object') allItems.push(img);
                  }
                }
                // 新结构：按候选分块，携带 image_status / chunk_text（💡 高亮用）
                if (Array.isArray(candidatesWithImages)) {
                  for (const c of candidatesWithImages) {
                    if (!c || typeof c !== 'object') continue;
                    // 防御：page_images 可能被后端塌缩成字符串（如 "[0 images]"），
                    // 必须确保是数组再调用 .filter，否则渲染抛错会导致整页白屏。
                    const rawImgs = Array.isArray(c.page_images) ? c.page_images : [];
                    const imgs = rawImgs.filter((im) => im && im.url);
                    if (imgs.length > 0) {
                      for (const img of imgs) {
                        allItems.push({
                          ...img,
                          standard_code: c.standard_code,
                          clause_id: c.clause_id,
                          page_num: c.page_num ?? img.page_num,
                          chunk_text: c.chunk_text,
                        });
                      }
                    } else {
                      // 无可用图片：生成占位项，展示「图片数据待上传」
                      allItems.push({
                        pending: true,
                        page_label: c.page_label,
                        standard_code: c.standard_code,
                        clause_id: c.clause_id,
                        page_num: c.page_num,
                        chunk_text: c.chunk_text,
                      });
                    }
                  }
                }
                // 按 standard_code + page 去重（同页多条时合并 chunk_text / page_num），避免同一页重复展示
                const dedupMap = new Map<string, DisplayItem>();
                for (const img of allItems) {
                  const key = `${img.standard_code || ''}_${img.page_label || ''}_${img.pending ? 'p' : 'i'}`;
                  const exist = dedupMap.get(key);
                  if (!exist) {
                    dedupMap.set(key, img);
                  } else {
                    if (!exist.chunk_text && img.chunk_text) exist.chunk_text = img.chunk_text;
                    if (!exist.page_num && img.page_num) exist.page_num = img.page_num;
                  }
                }
                const dedupItems = Array.from(dedupMap.values());
                return (
                  <>
                    {/* Wiki 路由结果（普通/融合通用）：应用状态、选中文件、降级原因与质量警告 */}
                    {ev.routing && typeof ev.routing === 'object' && (() => {
                      const r = ev.routing as Record<string, unknown>;
                      const selected = Array.isArray(r.selected_documents)
                        ? (r.selected_documents as Array<Record<string, unknown>>) : [];
                      const warnings = Array.isArray(r.quality_warnings) ? (r.quality_warnings as string[]) : [];
                      return (
                        <div className="trace-field">
                          <label>Wiki 路由</label>
                          <div className="value">{formatWikiRouting(r)}</div>
                          {selected.length > 0 && (
                            <div className="timing-segments">
                              {selected.map((d, i) => (
                                <span key={i} className="timing-seg" title={String(d.title ?? '')}>
                                  {String(d.code ?? '')}{d.role ? `（${String(d.role)}）` : ''}
                                </span>
                              ))}
                            </div>
                          )}
                          {warnings.length > 0 && (
                            <div className="timing-segments">
                              {warnings.map((w, i) => <span key={i} className="timing-seg">{w}</span>)}
                            </div>
                          )}
                        </div>
                      );
                    })()}
                    {/* 融合溯源（方案 B）：文档 + 图谱双通道分区并列 */}
                    {isFusion ? (
                      <FusionEvidencePanel evidence={ev} collapsible={false} />
                    ) : null}
                    {/* 图谱溯源：响应时间 + 检索来源卡片 + 遍历路径（仅图谱问答消息） */}
                    {isGraph && (gSources?.length || gTraversal?.length) ? (
                      <>
                        {(gTiming || selectedTrace.trace?.latency_ms != null) && (
                          <div className="trace-field">
                            <label>响应时间</label>
                            <div className="timing-segments">
                              {gTiming?.routing_ms != null && <span className="timing-seg">路由 {gTiming.routing_ms} ms</span>}
                              {gTiming?.retrieve_ms != null && <span className="timing-seg">检索 {gTiming.retrieve_ms} ms</span>}
                              {gTiming?.first_token_ms != null && <span className="timing-seg">首字 {gTiming.first_token_ms} ms</span>}
                              {(gTiming?.total_ms ?? selectedTrace.trace?.latency_ms) != null && (
                                <span className="timing-seg">总计 {(gTiming?.total_ms ?? selectedTrace.trace?.latency_ms)} ms</span>
                              )}
                            </div>
                          </div>
                        )}
                        {typeof ev.tokens === 'number' && (
                          <div className="trace-field">
                            <label>Tokens</label>
                            <div className="timing-segments">
                              <span className="timing-seg">本轮共 {ev.tokens as number} tokens</span>
                            </div>
                          </div>
                        )}
                        {gSources && gSources.length > 0 && (
                          <div className="trace-field">
                            <label>检索来源</label>
                            <div className="source-cards">
                              {gSources.slice(0, 10).map((s, i) => {
                                const rank = s.rank ?? i + 1;
                                const info = [
                                  s.standard_code,
                                  s.clause_id ? `条款 ${s.clause_id}` : '',
                                  s.table_id ? `表 ${s.table_id}` : '',
                                ].filter(Boolean).join(' · ');
                                const preview = s.text || s.text_preview || '';
                                return (
                                  <div key={i} className="source-card">
                                    <div className="source-card-header">
                                      <span className="source-card-num">{rank}</span>
                                      <span className="source-card-src">{sourceTypeLabel(s.type)}</span>
                                    </div>
                                    {info && <div className="source-card-info">{info}</div>}
                                    <div className="source-card-meta">
                                      <span className="source-card-score">score: {(s.score ?? 0).toFixed(3)}</span>
                                    </div>
                                    {preview && (
                                      <div className="source-card-preview">
                                        {preview.slice(0, 300)}{preview.length > 300 ? '…' : ''}
                                      </div>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}
                        {gTraversal && gTraversal.length > 0 && (
                          <div className="trace-field">
                            <label>遍历路径</label>
                            <div className="traversal-paths">
                              {gTraversal.slice(0, 5).map((t, i) => (
                                <div key={i} className="traversal-path-item">
                                  {t.path.slice(0, 5).map((p, j) => (
                                    <span key={j}>
                                      {j > 0 && <span className="path-arrow"> → </span>}
                                      <span className="path-node">{p.length > 25 ? p.slice(0, 25) + '...' : p}</span>
                                    </span>
                                  ))}
                                  <span className="path-hops">({t.hops} 跳)</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </>
                    ) : null}
                    {/* 普通问答（L3）：响应时间三段拆分 + 本轮 tokens（统一在溯源信息面板展示，不进回答气泡） */}
                    {!isGraph && !isFusion && (() => {
                      const nTiming = ev.timing as GraphTiming | undefined;
                      const nTokens = typeof ev.tokens === 'number' ? (ev.tokens as number) : null;
                      const hasSeg = !!(nTiming && (nTiming.routing_ms != null || nTiming.retrieve_ms != null || nTiming.first_token_ms != null || nTiming.total_ms != null));
                      if (!hasSeg && nTokens == null) return null;
                      return (
                        <>
                          {hasSeg && (
                            <div className="trace-field">
                              <label>响应时间</label>
                              <div className="timing-segments">
                                {nTiming?.routing_ms != null && <span className="timing-seg">路由 {nTiming.routing_ms} ms</span>}
                                {nTiming?.retrieve_ms != null && <span className="timing-seg">检索 {nTiming.retrieve_ms} ms</span>}
                                {nTiming?.first_token_ms != null && <span className="timing-seg">首字 {nTiming.first_token_ms} ms</span>}
                                {nTiming?.total_ms != null && <span className="timing-seg">总计 {nTiming.total_ms} ms</span>}
                              </div>
                            </div>
                          )}
                          {nTokens != null && (
                            <div className="trace-field">
                              <label>Tokens</label>
                              <div className="timing-segments">
                                <span className="timing-seg">本轮共 {nTokens} tokens</span>
                              </div>
                            </div>
                          )}
                        </>
                      );
                    })()}
                    {/* 页面图片溯源展示（仅在功能开启时显示；无图时展示占位文本） */}
                    {imageEvidenceEnabled && dedupItems.length > 0 && (
                      <div className="trace-field">
                        <label>溯源图片</label>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, padding: '8px 0' }}>
                          {dedupItems.map((img, i) => {
                            const hlKey = `${img.standard_code || ''}|${img.page_label || ''}|${hashChunkText(img.chunk_text)}`;
                            const hl = highlightMap[hlKey];
                            const canHighlight = !!img.url && !!img.chunk_text && !!img.page_num;
                            const boxes = hl?.on ? (hl.boxes ?? []) : [];
                            const altText = `${img.standard_code || ''} 第 ${img.page_label || '?'} 页`;
                            return (
                              <div key={i} style={{ textAlign: 'center' }}>
                                <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'center', gap: 4 }}>
                                  {img.url ? (
                                    <div style={{ position: 'relative', display: 'inline-block', lineHeight: 0 }}>
                                      <img
                                        src={resignedImageUrls[img.url] ?? img.url}
                                        alt={altText}
                                        loading="lazy"
                                        onError={() => handleTraceImageError(img.url!)}
                                        style={{
                                          maxWidth: 200, maxHeight: 260,
                                          borderRadius: 6, border: '1px solid #e5e7eb',
                                          cursor: 'pointer',
                                        }}
                                        onClick={() => setLightboxImage({ url: resignedImageUrls[img.url!] ?? img.url!, alt: altText, boxes: hl?.on ? (hl.boxes ?? []) : undefined })}
                                      />
                                      {/* 💡 高亮红框：页面百分比坐标绝对定位叠加 */}
                                      {boxes.map((b, bi) => (
                                        <div
                                          key={bi}
                                          style={{
                                            position: 'absolute',
                                            left: `${b.x0}%`, top: `${b.y0}%`,
                                            width: `${Math.max(0, b.x1 - b.x0)}%`, height: `${Math.max(0, b.y1 - b.y0)}%`,
                                            border: '3px solid #e11d48', borderRadius: 4, boxSizing: 'border-box',
                                            pointerEvents: 'none',
                                          }}
                                        />
                                      ))}
                                      {hl?.loading && (
                                        <div
                                          style={{
                                            position: 'absolute', inset: 0, borderRadius: 6,
                                            display: 'flex', alignItems: 'center', justifyContent: 'center',
                                            background: 'rgba(255,255,255,0.65)', fontSize: 12, color: '#6b7280',
                                            lineHeight: 1.4,
                                          }}
                                        >
                                          计算高亮…
                                        </div>
                                      )}
                                    </div>
                                  ) : (
                                    <div
                                      style={{
                                        width: 200, height: 120,
                                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                                        borderRadius: 6, border: '1px dashed #d1d5db',
                                        background: '#f9fafb', color: '#9ca3af', fontSize: 13,
                                      }}
                                    >
                                      图片数据待上传
                                    </div>
                                  )}
                                  {canHighlight && (
                                    <button
                                      title={hl?.on ? '取消高亮' : '高亮检索上下文在本页的对应位置'}
                                      onClick={() => togglePageHighlight(hlKey, img)}
                                      style={{
                                        width: 26, height: 26, flexShrink: 0, padding: 0,
                                        borderRadius: '50%', fontSize: 14, lineHeight: 1,
                                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                                        border: hl?.on ? '1px solid #f59e0b' : '1px solid #d1d5db',
                                        background: hl?.on ? '#fef3c7' : 'transparent',
                                        cursor: 'pointer',
                                      }}
                                    >
                                      💡
                                    </button>
                                  )}
                                </div>
                                <div style={{ fontSize: 11, color: '#6b7280', marginTop: 2 }}>
                                  {img.standard_code ? `${img.standard_code} ` : ''}p.{img.page_label || '?'}
                                  {img.clause_id ? ` §${img.clause_id}` : ''}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                    <div className="trace-field">
                      <label>Evidence</label>
                      <pre className="trace-json">
                        {JSON.stringify(sanitizeEvidence(ev), null, 2)}
                      </pre>
                    </div>
                  </>
                );
              })()}
            </>
          )}
        </aside>
      </div>
      {/* 图片放大预览浮层 */}
      {lightboxImage && (
        <div className="img-lightbox" onClick={() => setLightboxImage(null)}>
          <div className="img-lightbox-body" onClick={(e) => e.stopPropagation()}>
            <button className="img-lightbox-close" onClick={() => setLightboxImage(null)} title="关闭"><IconClose size={18} /></button>
            <div style={{ position: 'relative', display: 'inline-block', lineHeight: 0 }}>
              <img src={lightboxImage.url} alt={lightboxImage.alt} />
              {/* 💡 高亮红框（放大视图同步叠加） */}
              {(lightboxImage.boxes ?? []).map((b, bi) => (
                <div
                  key={bi}
                  style={{
                    position: 'absolute',
                    left: `${b.x0}%`, top: `${b.y0}%`,
                    width: `${Math.max(0, b.x1 - b.x0)}%`, height: `${Math.max(0, b.y1 - b.y0)}%`,
                    border: '4px solid #e11d48', borderRadius: 6, boxSizing: 'border-box',
                    pointerEvents: 'none',
                  }}
                />
              ))}
            </div>
            <div className="img-lightbox-footer">
              <span className="img-lightbox-alt">{lightboxImage.alt}</span>
              <a className="img-lightbox-dl" href={lightboxImage.url} download target="_blank" rel="noreferrer">⬇ 下载</a>
            </div>
          </div>
        </div>
      )}
    </div>
    </ErrorBoundary>
  );
}