import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  type CompareCase,
  type CompareMetrics,
  type CompareResultRow,
  type EvalSessionDetail,
  type EvalSessionSummary,
  parseCompareFile,
  runCompare,
  getCompareTask,
  attachCompareStream,
  cancelCompare,
  getEvalHistory,
  getEvalSession,
  deleteEvalSession,
  renameEvalSession,
  getPublicProfileInfo,
} from '../api';
import { getToken } from '../auth';
import AppTopBar from '../components/AppTopBar';

// 与 Eval.tsx 保持一致的双环境模型列表（复制而非 import，避免懒加载 chunk 耦合）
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
const MAX_COLS = 5;

// 回答质量分档颜色：0-2.5 错误(红) / 2.5-5 不完整(橙) / 5-7.5 基本正确(蓝) / 7.5-10 正确(绿)
function qualityColor(score: number): string {
  if (score < 2.5) return '#ef4444';
  if (score < 5) return '#f59e0b';
  if (score < 7.5) return '#3b82f6';
  return '#22c55e';
}

const BAND_CLS: Record<string, string> = {
  错误: 'cmp-band-error',
  回答不完整: 'cmp-band-incomplete',
  基本正确: 'cmp-band-basic',
  正确: 'cmp-band-correct',
};

type CellPhase = 'waiting' | 'generating' | 'scoring' | 'done';
type Tab = 'run' | 'history';

function newCase(index: number, colCount: number): CompareCase {
  return {
    index,
    query: '',
    answers: Array.from({ length: colCount }, () => ''),
    case_type: '',
    context: '',
  };
}

function blankRow(index: number): CompareResultRow {
  return { index, query: '', answers: [{ text: '', score: null }], best_idx: null };
}

function download(filename: string, text: string, mime = 'text/plain') {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function mdCell(s: string): string {
  return (s || '').replace(/\|/g, '\\|').replace(/\n/g, '<br>');
}

/** 结果导出 Markdown：| 序号 | Query | 答案1(含评分) | … | 类型 | 检索上下文 | */
function rowsToMarkdown(rows: CompareResultRow[], answerCount: number): string {
  const cols = Array.from({ length: answerCount }, (_, j) => `答案${j + 1}`);
  const lines = [
    `| 序号 | Query | ${cols.join(' | ')} | 类型 | 检索上下文 |`,
    `| --- | --- | ${cols.map(() => '---').join(' | ')} | --- | --- |`,
  ];
  for (const r of rows) {
    const cells = Array.from({ length: answerCount }, (_, j) => {
      const a = r.answers[j];
      if (!a) return '';
      const scoreTxt = a.score != null
        ? `<br>**评分：${a.score.toFixed(1)}/10${a.band ? `（${a.band}）` : ''}**`
        : (a.reason ? `<br>（${a.reason}）` : '');
      return mdCell(a.text) + scoreTxt;
    });
    lines.push(`| ${r.index} | ${mdCell(r.query)} | ${cells.join(' | ')} | ${mdCell(r.case_type || '')} | ${mdCell(r.context || '')} |`);
  }
  return lines.join('\n');
}

function templateMarkdown(colCount: number): string {
  const cols = Array.from({ length: colCount }, (_, j) => `答案${j + 1}`);
  const head = `| 序号 | Query | ${cols.length ? cols.join(' | ') + ' | ' : ''}类型 | 检索上下文 |`;
  const sep = `| --- | --- | ${cols.length ? cols.map(() => '---').join(' | ') + ' | ' : ''}--- | --- |`;
  const sample = `| 1 | 示例问题 | ${cols.length ? cols.map(() => '待对比答案').join(' | ') + ' | ' : ''}条款 | 相关标准原文… |`;
  return [head, sep, sample].join('\n');
}

// ── 评分徽章 ──
function ScoreChip({ score }: { score: number }) {
  return (
    <span className="cmp-score-chip" style={{ background: qualityColor(score) }}>
      {score.toFixed(1)}
    </span>
  );
}

// ── 单个答案格：等待 / 生成中 / 评分中 / 已评分 四态实时展示 ──
function AnswerCell({ col, ans, phase, best, live }: {
  col: number;
  ans?: CompareResultRow['answers'][number];
  phase: CellPhase;
  best: boolean;
  live: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const text = ans?.text || '';
  const long = text.length > 160;
  const shown = expanded || !long ? text : `${text.slice(0, 160)}…`;
  const busy = phase === 'generating' || phase === 'scoring';
  return (
    <div className={`cmp-answer ${best ? 'best' : ''} ${busy ? 'active' : ''}`}>
      <div className="cmp-answer-head">
        <span className="cmp-answer-col">答案{col}</span>
        {best && <span className="cmp-best">最优</span>}
        {phase === 'generating' && <span className="cmp-phase"><span className="cmp-spinner" />生成中</span>}
        {phase === 'scoring' && <span className="cmp-phase"><span className="cmp-spinner" />评分中</span>}
        {live && phase === 'waiting' && ans?.score == null && <span className="cmp-phase idle">等待评分</span>}
        {ans?.score != null && <ScoreChip score={ans.score} />}
      </div>
      {ans?.band && <div className={`cmp-band ${BAND_CLS[ans.band] || ''}`}>{ans.band}</div>}
      <div className="cmp-answer-text">
        {text ? shown : (phase === 'generating' ? '正在调用 RAG 问答生成答案…' : '（等待中）')}
      </div>
      {long && (
        <button className="cmp-expand" onClick={() => setExpanded(v => !v)}>
          {expanded ? '收起' : '展开全文'}
        </button>
      )}
      {ans?.reason && <div className="cmp-reason">{ans.reason}</div>}
      {!!ans?.ms && <div className="cmp-ms">{ans.ms}ms</div>}
    </div>
  );
}

// ── 单题卡片：答案列网格 + 检索上下文展开 ──
function CaseCard({ row, phases, answerCount, live }: {
  row: CompareResultRow;
  phases: Record<string, CellPhase>;
  answerCount: number;
  live: boolean;
}) {
  const [showCtx, setShowCtx] = useState(false);
  const n = Math.max(answerCount, row.answers.length, 1);
  return (
    <div className="cmp-card">
      <div className="cmp-card-head">
        <span className="cmp-card-idx">#{row.index}</span>
        <span className="cmp-query">{row.query || `问题 #${row.index}`}</span>
        {row.case_type && <span className="cmp-type-chip">{row.case_type}</span>}
        {row.generated && <span className="cmp-gen-badge">自动问答</span>}
        {!!row.latency_ms && <span className="cmp-latency">{(row.latency_ms / 1000).toFixed(1)}s</span>}
      </div>
      <div className="cmp-answers" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}>
        {Array.from({ length: n }, (_, j) => (
          <AnswerCell
            key={j}
            col={j + 1}
            ans={row.answers[j]}
            phase={phases[`${row.index}-${j}`] || 'waiting'}
            best={row.best_idx === j}
            live={live}
          />
        ))}
      </div>
      {row.context && (
        <div className="cmp-context">
          <button className="cmp-context-toggle" onClick={() => setShowCtx(v => !v)}>
            {showCtx ? '▾ 收起检索上下文' : '▸ 展开检索上下文'}（{row.context.length}字）
          </button>
          {showCtx && <pre className="cmp-context-body">{row.context}</pre>}
        </div>
      )}
    </div>
  );
}

// ── 对比指标面板：总均分 + 逐列均分条 / 胜出 / 分档 ──
function CmpMetricsPanel({ metrics }: { metrics: CompareMetrics }) {
  return (
    <div className="eval-metrics cmp-metrics">
      <h4>
        对比结果 · {metrics.total}题 × {metrics.answer_count}列
        {metrics.cancelled ? ' · 部分完成' : ''}
      </h4>
      <div className="eval-metric-row">
        <span>总均分</span>
        <strong style={{ color: qualityColor(metrics.overall_avg) }}>{metrics.overall_avg.toFixed(2)}/10</strong>
      </div>
      <div className="eval-metric-row"><span>评分答案</span><strong>{metrics.scored_answers}</strong></div>
      {!!metrics.generated_count && (
        <div className="eval-metric-row"><span>自动问答</span><strong>{metrics.generated_count}题</strong></div>
      )}
      <div className="eval-metric-row"><span>并列</span><strong>{metrics.ties}</strong></div>
      <hr className="eval-divider" />
      {metrics.columns.map(c => (
        <div key={c.col} className="cmp-col-metric">
          <div className="cmp-col-metric-head">
            <span>答案{c.col}</span>
            <strong style={{ color: qualityColor(c.avg) }}>{c.avg.toFixed(2)}</strong>
            <span className="cmp-wins">胜 {c.wins}</span>
          </div>
          <div className="cmp-col-bar">
            <div className="cmp-col-fill" style={{ width: `${Math.min(100, c.avg * 10)}%`, background: qualityColor(c.avg) }} />
          </div>
          <div className="cmp-col-bands">
            <span className="cmp-band-error">错 {c.bands.error}</span>
            <span className="cmp-band-incomplete">缺 {c.bands.incomplete}</span>
            <span className="cmp-band-basic">基 {c.bands.basic}</span>
            <span className="cmp-band-correct">正 {c.bands.correct}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

// ── 实时看板 ──
function Board({ rows, phases, answerCount, live }: {
  rows: CompareResultRow[];
  phases: Record<string, CellPhase>;
  answerCount: number;
  live: boolean;
}) {
  return (
    <div className="cmp-board">
      {rows.map(r => (
        <CaseCard key={r.index} row={r} phases={phases} answerCount={answerCount} live={live} />
      ))}
    </div>
  );
}

export default function EvalCompare() {
  const token = getToken() || '';
  const navigate = useNavigate();

  // ── 配置 ──
  const [activeProfile, setActiveProfile] = useState('pro');
  const [evalModel, setEvalModel] = useState(PRO_MODELS[0].id);
  const [colCount, setColCount] = useState(2);
  const [cases, setCases] = useState<CompareCase[]>([newCase(1, 2)]);
  const [fileName, setFileName] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  // ── 运行态 ──
  const [tab, setTab] = useState<Tab>('run');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [progress, setProgress] = useState({ completed: 0, total: 0 });
  const [metrics, setMetrics] = useState<CompareMetrics | null>(null);
  const [rowMap, setRowMap] = useState<Record<number, CompareResultRow>>({});
  const [rowOrder, setRowOrder] = useState<number[]>([]);
  const [phases, setPhases] = useState<Record<string, CellPhase>>({});
  const [answerCountLive, setAnswerCountLive] = useState(2);
  const [logs, setLogs] = useState<string[]>([]);
  const [logsOpen, setLogsOpen] = useState(true);
  const abortRef = useRef<AbortController | null>(null);
  const casesRef = useRef<CompareCase[]>([]);
  const reattachRef = useRef<() => void>(() => {});
  const logRef = useRef<HTMLDivElement>(null);

  // ── 历史 ──
  const [history, setHistory] = useState<EvalSessionSummary[]>([]);
  const [histLoading, setHistLoading] = useState(false);
  const [histError, setHistError] = useState('');
  const [histDetail, setHistDetail] = useState<{
    summary: EvalSessionDetail;
    rows: CompareResultRow[];
    metrics: CompareMetrics | null;
  } | null>(null);
  const [editingId, setEditingId] = useState('');
  const [editingName, setEditingName] = useState('');

  const models = activeProfile === 'uat' ? UAT_MODELS : PRO_MODELS;
  const hasResults = rowOrder.length > 0;
  const boardRows = rowOrder.map(i => rowMap[i]).filter(Boolean);

  // ── SSE 事件处理：start/generate_start/generated/answer_start/answer/progress/log/done/error ──
  const handleEvent = useCallback((ev: Record<string, unknown>) => {
    const t = String(ev.type || '');
    const ensureRow = (idx: number) => {
      setRowMap(m => (m[idx] ? m : { ...m, [idx]: blankRow(idx) }));
      setRowOrder(o => (o.includes(idx) ? o : [...o, idx]));
    };
    if (t === 'start') {
      const total = Number(ev.total) || 0;
      const ac = Number(ev.answer_count) || 1;
      setRunning(true);
      setError('');
      setMetrics(null);
      setLogs([]);
      setProgress({ completed: 0, total });
      setAnswerCountLive(ac);
      const src = casesRef.current;
      if (src.length) {
        // 新发起：用本地用例预建看板（query/答案文本立即可见）
        const map: Record<number, CompareResultRow> = {};
        const order: number[] = [];
        const ph: Record<string, CellPhase> = {};
        src.forEach(c => {
          const texts = c.answers.length ? c.answers : [''];
          map[c.index] = {
            index: c.index, query: c.query, case_type: c.case_type, context: c.context,
            answers: texts.map(a => ({ text: a, score: null })),
            best_idx: null, generated: c.answers.length === 0,
          };
          order.push(c.index);
          texts.forEach((_, j) => { ph[`${c.index}-${j}`] = c.answers.length ? 'waiting' : 'generating'; });
        });
        setRowMap(map);
        setRowOrder(order);
        setPhases(ph);
      } else {
        // 重连回放：无本地用例，按事件懒构建（progress 事件回填完整行）
        setRowMap({});
        setRowOrder([]);
        setPhases({});
      }
    } else if (t === 'generate_start') {
      const idx = Number(ev.index);
      ensureRow(idx);
      setPhases(p => ({ ...p, [`${idx}-0`]: 'generating' }));
    } else if (t === 'generated') {
      const idx = Number(ev.index);
      const text = String(ev.text || '');
      const ctx = String(ev.context || '');
      const err = String(ev.error || '');
      ensureRow(idx);
      setRowMap(m => {
        const r = m[idx] || blankRow(idx);
        const answers = [...(r.answers || [])];
        answers[0] = { text, score: null, reason: err ? `[问答生成失败: ${err}]` : undefined };
        return { ...m, [idx]: { ...r, answers, context: r.context || ctx, generated: true } };
      });
      setPhases(p => ({ ...p, [`${idx}-0`]: err ? 'done' : 'waiting' }));
    } else if (t === 'answer_start') {
      const idx = Number(ev.index);
      const j = Number(ev.answer_idx);
      ensureRow(idx);
      setPhases(p => ({ ...p, [`${idx}-${j}`]: 'scoring' }));
    } else if (t === 'answer') {
      const idx = Number(ev.index);
      const j = Number(ev.answer_idx);
      ensureRow(idx);
      setRowMap(m => {
        const r = m[idx] || blankRow(idx);
        const answers = [...(r.answers || [])];
        while (answers.length <= j) answers.push({ text: '', score: null });
        answers[j] = {
          ...answers[j],
          score: ev.score == null ? null : Number(ev.score),
          band: String(ev.band || ''),
          reason: String(ev.reason || ''),
          ms: Number(ev.ms || 0),
        };
        return { ...m, [idx]: { ...r, answers } };
      });
      setPhases(p => ({ ...p, [`${idx}-${j}`]: 'done' }));
    } else if (t === 'progress') {
      const row = ev.result as CompareResultRow | undefined;
      if (row) {
        setRowMap(m => ({ ...m, [row.index]: row }));
        setRowOrder(o => (o.includes(row.index) ? o : [...o, row.index]));
      }
      setProgress({ completed: Number(ev.completed || 0), total: Number(ev.total || 0) });
    } else if (t === 'log') {
      setLogs(l => [...l.slice(-499), String(ev.message || '')]);
    } else if (t === 'done') {
      setMetrics((ev.metrics as CompareMetrics) || null);
      setRunning(false);
      setPhases({});
    } else if (t === 'error') {
      setError(String(ev.message || '任务异常'));
      setRunning(false);
    }
  }, []);

  // ── 评判模型随管理后台配置同步 ──
  const loadApiProfile = useCallback(async () => {
    try {
      const info = await getPublicProfileInfo(token);
      setActiveProfile(info.profile);
      localStorage.setItem(API_PROFILE_STORAGE_KEY, info.profile);
      const ms = info.profile === 'uat' ? UAT_MODELS : PRO_MODELS;
      if (info.eval_model && ms.find(m => m.id === info.eval_model)) {
        setEvalModel(info.eval_model);
      } else {
        setEvalModel(ms[0].id);
      }
    } catch {
      const saved = localStorage.getItem(API_PROFILE_STORAGE_KEY);
      if (saved) {
        setActiveProfile(saved);
        setEvalModel((saved === 'uat' ? UAT_MODELS : PRO_MODELS)[0].id);
      }
    }
  }, [token]);

  useEffect(() => { loadApiProfile(); }, [loadApiProfile]);

  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === API_PROFILE_STORAGE_KEY && e.newValue) loadApiProfile();
    };
    const onChanged = () => loadApiProfile();
    window.addEventListener('storage', onStorage);
    window.addEventListener('apiProfileChanged', onChanged);
    return () => {
      window.removeEventListener('storage', onStorage);
      window.removeEventListener('apiProfileChanged', onChanged);
    };
  }, [loadApiProfile]);

  // ── 重连：挂载时若后端仍有运行中对比任务，附着回放 ──
  const reattach = useCallback(async () => {
    const ac = new AbortController();
    abortRef.current = ac;
    casesRef.current = [];
    setRunning(true);
    try {
      await attachCompareStream(token, handleEvent, ac.signal);
    } catch {
      if (!ac.signal.aborted) setRunning(false);
    }
  }, [token, handleEvent]);
  reattachRef.current = reattach;

  useEffect(() => {
    let disposed = false;
    getCompareTask(token)
      .then(t => { if (!disposed && t.running) reattachRef.current(); })
      .catch(() => {});
    return () => { disposed = true; };
  }, [token]);

  // 卸载仅脱离 SSE 流，不中断后端任务
  useEffect(() => () => { abortRef.current?.abort(); }, []);

  // 日志自动滚动到底部
  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [logs]);

  // ── 历史（仅 mode=compare 的会话）──
  const loadHistory = useCallback(() => {
    setHistLoading(true);
    setHistError('');
    getEvalHistory(token)
      .then(items => setHistory(items.filter(s => s.metrics?.mode === 'compare')))
      .catch(e => setHistError(e instanceof Error ? e.message : '获取历史失败'))
      .finally(() => setHistLoading(false));
  }, [token]);

  useEffect(() => {
    if (tab === 'history' && !histDetail) loadHistory();
  }, [tab, histDetail, loadHistory]);

  async function openHist(id: string) {
    setHistError('');
    try {
      const d = await getEvalSession(token, id);
      setHistDetail({
        summary: d,
        rows: (d.results || []) as unknown as CompareResultRow[],
        metrics: (d.metrics as unknown as CompareMetrics)?.mode === 'compare'
          ? (d.metrics as unknown as CompareMetrics) : null,
      });
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '获取详情失败');
    }
  }

  async function removeHist(id: string) {
    if (!window.confirm('确定删除该对比记录？')) return;
    try {
      await deleteEvalSession(token, id);
      if (histDetail?.summary.id === id) setHistDetail(null);
      loadHistory();
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '删除失败');
    }
  }

  async function saveRename(id: string) {
    const name = editingName.trim();
    setEditingId('');
    if (!name) return;
    try {
      await renameEvalSession(token, id, name);
      loadHistory();
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '重命名失败');
    }
  }

  // ── 文件上传解析 ──
  async function handleFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setError('');
    try {
      const parsed = await parseCompareFile(token, file);
      const ac = Math.min(parsed.answer_count, MAX_COLS);
      setColCount(ac);
      setCases(parsed.cases.map((c, i) => ({
        ...c,
        index: i + 1,
        answers: ac === 0 ? [] : Array.from({ length: ac }, (_, j) => c.answers[j] || ''),
      })));
      setFileName(file.name);
      resetResults();
    } catch (err) {
      setError(err instanceof Error ? err.message : '文件解析失败');
    }
  }

  function resetResults() {
    setRowMap({});
    setRowOrder([]);
    setPhases({});
    setMetrics(null);
    setLogs([]);
    setProgress({ completed: 0, total: 0 });
  }

  // ── 列数调整（0=仅问题自动问答 / 1=单答案 / 2-5=对比）──
  function changeCols(next: number) {
    const n = Math.max(0, Math.min(MAX_COLS, next));
    setColCount(n);
    setCases(cs => cs.map(c => ({
      ...c,
      answers: Array.from({ length: n }, (_, j) => c.answers[j] || ''),
    })));
  }

  function updateCase(i: number, patch: Partial<CompareCase>) {
    setCases(cs => cs.map((c, k) => (k === i ? { ...c, ...patch } : c)));
  }

  function updateAnswer(i: number, j: number, v: string) {
    setCases(cs => cs.map((c, k) => {
      if (k !== i) return c;
      const answers = [...c.answers];
      answers[j] = v;
      return { ...c, answers };
    }));
  }

  // ── 发起对比 ──
  async function handleStart() {
    const cs: CompareCase[] = cases.map((c, i) => ({
      ...c,
      index: i + 1,
      query: c.query.trim(),
      answers: colCount === 0 ? [] : c.answers.map(a => (a || '').trim()),
      case_type: (c.case_type || '').trim(),
      context: (c.context || '').trim(),
    }));
    if (!cs.length) { setError('请至少添加 1 条用例'); return; }
    for (const c of cs) {
      if (!c.query) { setError(`用例 ${c.index} 缺少 Query`); return; }
      if (colCount > 0 && !c.answers.some(a => a)) {
        setError(`用例 ${c.index} 至少填写 1 个答案（仅问题评分请将答案列数调为 0）`);
        return;
      }
    }
    casesRef.current = cs;
    setError('');
    setMetrics(null);
    setLogs([]);
    setProgress({ completed: 0, total: cs.length });
    setRunning(true);
    const ac = new AbortController();
    abortRef.current = ac;
    try {
      await runCompare(token, cs, evalModel, handleEvent, ac.signal);
    } catch (e) {
      if (ac.signal.aborted) {
        setRunning(false);
      } else {
        setError(e instanceof Error ? e.message : '对比请求失败');
        setRunning(false);
      }
    }
  }

  async function handleStop() {
    await cancelCompare(token);
    abortRef.current?.abort();
    setRunning(false);
  }

  const pct = progress.total > 0 ? Math.round((progress.completed / progress.total) * 100) : 0;
  const modeHint = colCount === 0
    ? '仅问题模式：先批量 RAG 问答生成答案，再按无标准答案口径独立评分（检索上下文自动回填）'
    : colCount === 1
      ? '单答案模式：按无标准答案口径独立评分'
      : `${colCount} 个答案按无标准答案口径独立评分对比，互不影响`;

  // ════════════════ 渲染 ════════════════
  return (
    <div className="eval-layout">
      <AppTopBar />
      <div className="eval-body">
        {/* ── 左栏：配置 ── */}
        <aside className="eval-config">
          <button className="eval-back-btn cmp-back" onClick={() => navigate('/eval')}>← 返回评测</button>
          <h3>答案对比评测</h3>

          <div className="eval-section">
            <label className="eval-label">用例输入</label>
            <input ref={fileInputRef} type="file" accept=".md,.markdown,.txt" hidden onChange={handleFile} />
            <button className="eval-upload-btn" onClick={() => fileInputRef.current?.click()} disabled={running}>
              上传 Markdown 表格
            </button>
            {fileName && <p className="eval-hint eval-ok">已加载：{fileName}（{cases.length} 题）</p>}
            <p className="eval-hint">
              格式：| 序号 | Query | 答案1 | 答案2 | … | 类型 | 检索上下文 |<br />
              仅含 Query 列时自动切换「问答评分」模式
            </p>
            <button
              className="eval-history-action-btn cmp-template-btn"
              onClick={() => download('对比用例模板.md', templateMarkdown(colCount), 'text/markdown')}
            >
              下载模板
            </button>
          </div>

          <div className="eval-section">
            <label className="eval-label">答案列数（0-5）</label>
            <div className="cmp-colstepper">
              <button onClick={() => changeCols(colCount - 1)} disabled={running || colCount <= 0}>−</button>
              <span className="cmp-colstepper-val">{colCount === 0 ? '仅问题' : colCount}</span>
              <button onClick={() => changeCols(colCount + 1)} disabled={running || colCount >= MAX_COLS}>＋</button>
            </div>
            <p className="eval-hint">{modeHint}</p>
          </div>

          <div className="eval-section">
            <label className="eval-label">评判模型</label>
            <select className="eval-select" value={evalModel} onChange={e => setEvalModel(e.target.value)} disabled={running}>
              {models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
            <p className="eval-hint">评分口径：0-2.5 错误 / 2.5-5 不完整 / 5-7.5 基本正确 / 7.5-10 正确；充分利用检索上下文即给予激励分</p>
          </div>

          <div className="eval-section">
            {!running ? (
              <button className="eval-start-btn" onClick={handleStart} disabled={cases.length === 0}>
                {colCount === 0 ? '开始问答评分' : '开始对比'}（{cases.length} 题）
              </button>
            ) : (
              <button className="eval-start-btn cmp-stop-btn" onClick={handleStop}>结束对比</button>
            )}
            {(running || progress.total > 0) && (
              <div className="eval-progress-wrap">
                <div className="eval-progress-bar" style={{ width: `${pct}%` }} />
                <span className="eval-progress-text">{progress.completed}/{progress.total} 题 · {pct}%</span>
              </div>
            )}
            {error && <p className="eval-error">{error}</p>}
          </div>

          {metrics && <CmpMetricsPanel metrics={metrics} />}
        </aside>

        {/* ── 右栏：看板 / 历史 ── */}
        <main className="eval-results">
          <div className="eval-tabs">
            <button className={`eval-tab-btn ${tab === 'run' ? 'active' : ''}`} onClick={() => setTab('run')}>
              本次对比
            </button>
            <button className={`eval-tab-btn ${tab === 'history' ? 'active' : ''}`} onClick={() => { setTab('history'); setHistDetail(null); }}>
              对比历史
            </button>
            {tab === 'run' && hasResults && !running && (
              <div className="cmp-tab-actions">
                <button className="eval-history-action-btn" onClick={() => download('答案对比结果.md', rowsToMarkdown(boardRows, answerCountLive), 'text/markdown')}>
                  导出 MD
                </button>
                <button className="eval-history-action-btn" onClick={() => download('答案对比结果.json', JSON.stringify(boardRows, null, 2), 'application/json')}>
                  导出 JSON
                </button>
                <button className="eval-history-action-btn" onClick={resetResults}>返回编辑</button>
              </div>
            )}
          </div>

          {tab === 'run' && (
            <>
              {!hasResults && !running ? (
                /* ── 可编辑用例表 ── */
                <div className="eval-table-wrap cmp-edit-wrap">
                  <div className="cmp-edit-toolbar">
                    <button className="eval-history-action-btn" onClick={() => setCases(cs => [...cs, newCase(cs.length + 1, colCount)])}>
                      ＋ 添加用例
                    </button>
                    <button className="eval-history-action-btn" onClick={() => setCases([newCase(1, colCount)])}>清空</button>
                    <span className="eval-hint">{cases.length} 题 · {colCount === 0 ? '仅问题（自动问答）' : `${colCount} 个答案列`}</span>
                  </div>
                  <table className="cmp-edit-table">
                    <thead>
                      <tr>
                        <th className="cmp-th-idx">序号</th>
                        <th className="cmp-th-query">Query</th>
                        {Array.from({ length: colCount }, (_, j) => <th key={j}>答案{j + 1}</th>)}
                        <th className="cmp-th-type">类型</th>
                        {colCount > 0 && <th className="cmp-th-ctx">检索上下文</th>}
                        <th className="cmp-th-op"></th>
                      </tr>
                    </thead>
                    <tbody>
                      {cases.map((c, i) => (
                        <tr key={i}>
                          <td className="cmp-td-idx">{i + 1}</td>
                          <td>
                            <textarea
                              className="cmp-cell-input cmp-query-input"
                              value={c.query}
                              placeholder="输入问题…"
                              onChange={e => updateCase(i, { query: e.target.value })}
                            />
                          </td>
                          {Array.from({ length: colCount }, (_, j) => (
                            <td key={j}>
                              <textarea
                                className="cmp-cell-input"
                                value={c.answers[j] || ''}
                                placeholder={`答案${j + 1}…`}
                                onChange={e => updateAnswer(i, j, e.target.value)}
                              />
                            </td>
                          ))}
                          <td>
                            <input
                              className="cmp-cell-input cmp-type-input"
                              value={c.case_type || ''}
                              placeholder="类型"
                              onChange={e => updateCase(i, { case_type: e.target.value })}
                            />
                          </td>
                          {colCount > 0 && (
                            <td>
                              <textarea
                                className="cmp-cell-input cmp-ctx-input"
                                value={c.context || ''}
                                placeholder="检索上下文（评分依据）…"
                                onChange={e => updateCase(i, { context: e.target.value })}
                              />
                            </td>
                          )}
                          <td className="cmp-td-op">
                            <button
                              className="cmp-row-del"
                              title="删除该行"
                              onClick={() => setCases(cs => cs.filter((_, k) => k !== i).map((cc, k) => ({ ...cc, index: k + 1 })))}
                            >
                              ✕
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {cases.length === 0 && <div className="eval-empty">暂无用例，点击「添加用例」或上传 Markdown 表格</div>}
                </div>
              ) : (
                /* ── 实时评分看板 ── */
                <div className="cmp-board-wrap">
                  {boardRows.length === 0 && running && (
                    <div className="eval-empty"><span className="cmp-spinner" /> 正在启动对比任务…</div>
                  )}
                  <Board rows={boardRows} phases={phases} answerCount={answerCountLive} live={running} />
                  {logs.length > 0 && (
                    <div className="cmp-logs">
                      <button className="cmp-logs-toggle" onClick={() => setLogsOpen(v => !v)}>
                        {logsOpen ? '▾' : '▸'} 评判日志（{logs.length}）
                      </button>
                      {logsOpen && (
                        <div className="cmp-logs-body" ref={logRef}>
                          {logs.map((m, i) => <div key={i} className="cmp-log-line">{m}</div>)}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </>
          )}

          {tab === 'history' && (
            histDetail ? (
              /* ── 历史详情 ── */
              <>
                <div className="eval-history-detail-bar">
                  <button className="eval-back-btn" onClick={() => setHistDetail(null)}>← 返回列表</button>
                  <span className="eval-history-detail-title">{histDetail.summary.name}</span>
                  <div className="eval-history-detail-actions">
                    <span className="eval-history-detail-date">{histDetail.summary.created_at}</span>
                    <button className="eval-history-action-btn" onClick={() => download(`${histDetail.summary.name}.md`, rowsToMarkdown(histDetail.rows, histDetail.metrics?.answer_count || Math.max(1, ...histDetail.rows.map(r => r.answers.length))), 'text/markdown')}>
                      导出 MD
                    </button>
                    <button className="eval-history-action-btn danger" onClick={() => removeHist(histDetail.summary.id)}>删除</button>
                  </div>
                </div>
                {histDetail.metrics && <CmpMetricsPanel metrics={histDetail.metrics} />}
                <div className="cmp-board-wrap">
                  <Board rows={histDetail.rows} phases={{}} answerCount={histDetail.metrics?.answer_count || Math.max(1, ...histDetail.rows.map(r => r.answers.length))} live={false} />
                </div>
              </>
            ) : (
              /* ── 历史列表 ── */
              <div className="eval-history-wrap">
                {histError && <p className="eval-error">{histError}</p>}
                {histLoading ? (
                  <div className="eval-empty"><span className="cmp-spinner" /> 加载历史…</div>
                ) : history.length === 0 ? (
                  <div className="eval-empty">暂无对比历史记录</div>
                ) : (
                  <div className="eval-history-list">
                    {history.map(s => {
                      const m = s.metrics as unknown as CompareMetrics;
                      return (
                        <div key={s.id} className="eval-history-card" onClick={() => openHist(s.id)}>
                          <div className="eval-history-card-top">
                            <div className="eval-history-title-group">
                              {editingId === s.id ? (
                                <input
                                  className="eval-history-name-input"
                                  value={editingName}
                                  autoFocus
                                  onClick={e => e.stopPropagation()}
                                  onChange={e => setEditingName(e.target.value)}
                                  onBlur={() => saveRename(s.id)}
                                  onKeyDown={e => { if (e.key === 'Enter') saveRename(s.id); if (e.key === 'Escape') setEditingId(''); }}
                                />
                              ) : (
                                <span className="eval-history-name">{s.name}</span>
                              )}
                            </div>
                            <div className="eval-history-card-actions" onClick={e => e.stopPropagation()}>
                              <button className="eval-history-action-btn" onClick={() => { setEditingId(s.id); setEditingName(s.name); }}>重命名</button>
                              <button className="eval-history-action-btn danger" onClick={() => removeHist(s.id)}>删除</button>
                            </div>
                          </div>
                          <div className="eval-history-card-metrics">
                            <span className="hist-metric"><span className="hist-metric-label">总均分</span><strong style={{ color: qualityColor(m?.overall_avg || 0) }}>{(m?.overall_avg ?? 0).toFixed(2)}</strong></span>
                            <span className="hist-metric"><span className="hist-metric-label">题数</span><strong>{m?.total ?? 0}</strong></span>
                            <span className="hist-metric"><span className="hist-metric-label">答案列</span><strong>{m?.answer_count ?? 0}</strong></span>
                            {!!m?.generated_count && <span className="hist-metric"><span className="hist-metric-label">自动问答</span><strong>{m.generated_count}</strong></span>}
                            <span className="hist-metric"><span className="hist-metric-label">并列</span><strong>{m?.ties ?? 0}</strong></span>
                          </div>
                          <div className="eval-history-card-counts">
                            <span className="eval-history-date">{s.created_at}</span>
                            {(m?.columns || []).map(c => (
                              <span key={c.col}>答案{c.col}：{c.avg.toFixed(2)}（胜{c.wins}）</span>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )
          )}
        </main>
      </div>
    </div>
  );
}