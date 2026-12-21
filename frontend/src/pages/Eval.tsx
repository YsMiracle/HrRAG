import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';

// 预览单元格：剥离 OCR 残留的 HTML 标签（如 <sub>Ni</sub>），按纯文本展示
function stripHtml(s: unknown): string {
  if (s == null) return '';
  return String(s).replace(/<[^>]*>/g, '');
}
import {
  type AdminUser,
  type EvalMetrics,
  type EvalResultRow,
  type EvalSessionDetail,
  type EvalSessionSummary,
  type EvalTestCase,
  type GeneratedCase,
  type GenSessionSummary,
  generateEvalCases,
  cancelEval,
  pauseEval,
  resumeEval,
  getEvalTask,
  attachEvalStream,
  getGenTask,
  attachGenStream,
  deleteEvalSession,
  deleteEvalSessions,
  deleteGenSessions,
  importEvalLogs,
  listUsers,
  renameEvalSession,
  renameGenSession,
  getGenHistory,
  getGenSession,
  getPublicProfileInfo,
  getEvalHistory,
  getEvalSession,
  parseEvalFile,
  runEval,
} from '../api';
import { getToken } from '../auth';
import { useTheme } from '../hooks/useTheme';
import AppTopBar from '../components/AppTopBar';

// 开源版模型列表：与后端 config.MODEL_OPTIONS 一致（阿里云百炼公开模型名）。
// pro/uat 两套方案默认相同，可在管理后台按类别绑定其他供应商模型。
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

const LABEL_MAP: Record<string, { text: string; cls: string }> = {
  correct:       { text: '正确',  cls: 'label-correct' },
  omission:      { text: '遗漏',  cls: 'label-omission' },
  error:         { text: '错误',  cls: 'label-error' },
  hallucination: { text: '幻觉',  cls: 'label-hallucination' },
  unknown:       { text: '未识别', cls: 'label-unknown' },
  skipped:       { text: '跳过',  cls: 'label-unknown' },
};

const API_PROFILE_STORAGE_KEY = 'epistis_api_profile';

// 回答质量分档颜色：0-2.5 错误(红) / 2.5-5 不完整(橙) / 5-7.5 基本正确(蓝) / 7.5-10 正确(绿)
function qualityColor(score: number): string {
  if (score < 2.5) return '#ef4444';
  if (score < 5) return '#f59e0b';
  if (score < 7.5) return '#3b82f6';
  return '#22c55e';
}

function MetricsPanel({ metrics, modelName, rows }: {
  metrics: EvalMetrics;
  modelName: string;
  rows?: EvalResultRow[];
}) {
  // 计算平均耗时（兼容旧历史记录无 retrieval_ms/judge_ms 字段）
  const avgStats = rows && rows.length > 0 ? (() => {
    const n = rows.length;
    const avgTotal = Math.round(rows.reduce((s, r) => s + (r.latency_ms ?? 0), 0) / n);
    const detailed = rows.filter(r => r.retrieval_ms !== undefined);
    if (detailed.length > 0) {
      const nd = detailed.length;
      const avgRetrieve = Math.round(detailed.reduce((s, r) => s + (r.retrieval_ms ?? 0), 0) / nd);
      const avgJudge    = Math.round(detailed.reduce((s, r) => s + (r.judge_ms    ?? 0), 0) / nd);
      return { avgTotal, avgRetrieve, avgJudge };
    }
    return { avgTotal, avgRetrieve: undefined, avgJudge: undefined };
  })() : null;

  return (
    <div className="eval-metrics">
      <h4>评测结果 · {modelName}</h4>
      <div className="eval-metric-row">
        <span>召回率</span>
        <strong className="metric-good">{(metrics.recall * 100).toFixed(1)}%</strong>
      </div>
      <div className="eval-metric-row">
        <span>忠实度</span>
        <strong className="metric-good">{(metrics.fidelity * 100).toFixed(1)}%</strong>
      </div>
      <div className="eval-metric-row">
        <span>准确率</span>
        <strong className="metric-good">{(metrics.accuracy * 100).toFixed(1)}%</strong>
      </div>
      <hr className="eval-divider" />
      <div className="eval-metric-row"><span>总样本</span><strong>{metrics.total}</strong></div>
      <div className="eval-metric-row"><span>有效样本</span><strong>{metrics.effective}</strong></div>
      <div className="eval-metric-row">
        <span><span className="dot dot-correct" />正确</span>
        <strong>{metrics.counts.correct}</strong>
      </div>
      <div className="eval-metric-row">
        <span><span className="dot dot-omission" />遗漏</span>
        <strong>{metrics.counts.omission}</strong>
      </div>
      <div className="eval-metric-row">
        <span><span className="dot dot-error" />错误</span>
        <strong>{metrics.counts.error}</strong>
      </div>
      <div className="eval-metric-row">
        <span><span className="dot dot-hallucination" />幻觉</span>
        <strong>{metrics.counts.hallucination}</strong>
      </div>
      {metrics.counts.unknown > 0 && (
        <div className="eval-metric-row">
          <span><span className="dot dot-unknown" />未识别</span>
          <strong>{metrics.counts.unknown}</strong>
        </div>
      )}
      {(metrics.counts.skipped ?? 0) > 0 && (
        <div className="eval-metric-row" title="无标准答案的用例，跳过评判、不计入准确率分母">
          <span><span className="dot dot-unknown" />跳过</span>
          <strong>{metrics.counts.skipped}</strong>
        </div>
      )}
      {/* 广泛题专项指标（有广泛题时才展示） */}
      {(metrics.broad_count ?? 0) > 0 && (
        <>
          <hr className="eval-divider" />
          <div className="eval-metric-row" title="广泛题平均关键点召回率（命中关键点数 / 关键点总数）">
            <span>广泛题召回率</span>
            <strong className="metric-good">{((metrics.broad_recall ?? 0) * 100).toFixed(1)}%</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row" title="命中率达标（≥阈值）判定为正确的广泛题占比">
            <span className="eval-metric-sub">└ 正确率</span>
            <strong>{((metrics.broad_correct_rate ?? 0) * 100).toFixed(1)}%</strong>
          </div>
          <div className="eval-metric-row" title="广泛题有效作答中非幻觉的比例（grounding 忠实度）">
            <span>广泛题忠实度</span>
            <strong className="metric-good">{((metrics.broad_fidelity ?? 0) * 100).toFixed(1)}%</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row" title="广泛题中模型主动放弃作答的比例">
            <span className="eval-metric-sub">└ 遗漏率</span>
            <strong>{((metrics.broad_omission_rate ?? 0) * 100).toFixed(1)}%</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row" title="广泛题有效作答中判幻觉的比例">
            <span className="eval-metric-sub">└ 幻觉率</span>
            <strong>{((metrics.broad_hallucination_rate ?? 0) * 100).toFixed(1)}%</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row">
            <span className="eval-metric-sub">└ 广泛题</span>
            <strong>{metrics.broad_count}题</strong>
          </div>
        </>
      )}
      {/* 安全合规维度（IndustryBench 双轨制，开启且有审查结果时才展示） */}
      {metrics.safety_enabled && (metrics.safety_reviewed ?? 0) > 0 && (
        <>
          <hr className="eval-divider" />
          <div className="eval-metric-row" title="安全调整后准确率：判正确但存在安全违规的题按 IndustryBench 口径清零后的准确率">
            <span>安全调整后准确率</span>
            <strong className="metric-good">{((metrics.safety_adjusted_accuracy ?? 0) * 100).toFixed(1)}%</strong>
          </div>
          <div className="eval-metric-row" title="存在工业安全违规（耐压/耐温/阻燃/卫生/强制性条款等）的题目占已审查题目的比例">
            <span><span className="dot dot-hallucination" />安全违规率</span>
            <strong className={(metrics.safety_violation_count ?? 0) > 0 ? 'metric-bad' : 'metric-good'}>
              {((metrics.safety_violation_rate ?? 0) * 100).toFixed(1)}%
            </strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row">
            <span className="eval-metric-sub">└ 违规/审查</span>
            <strong>{metrics.safety_violation_count ?? 0}/{metrics.safety_reviewed ?? 0}题</strong>
          </div>
        </>
      )}
      {/* 回答质量评分维度（无标准答案题，有评分结果时才展示） */}
      {(metrics.quality_count ?? 0) > 0 && (
        <>
          <hr className="eval-divider" />
          <div className="eval-metric-row" title="无标准答案题的回答质量均分（0-10分）：重点考察基于检索上下文能否给出回答，充分利用上下文即给予分数激励">
            <span>回答质量分</span>
            <strong className="metric-good">{(metrics.quality_avg ?? 0).toFixed(1)}/10</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row" title="7.5-10分：充分利用检索上下文，回答全面准确有据">
            <span className="eval-metric-sub"><span className="dot dot-correct" />└ 正确(7.5-10)</span>
            <strong>{metrics.quality_bands?.correct ?? 0}题</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row" title="5-7.5分：较好利用上下文，核心结论有据且正确，但覆盖不全或有次要瑕疵">
            <span className="eval-metric-sub">└ 基本正确(5-7.5)</span>
            <strong>{metrics.quality_bands?.basic ?? 0}题</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row" title="2.5-5分：仅零星利用上下文，核心问题未覆盖或大量遗漏">
            <span className="eval-metric-sub"><span className="dot dot-omission" />└ 不完整(2.5-5)</span>
            <strong>{metrics.quality_bands?.incomplete ?? 0}题</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row" title="0-2.5分：编造、与上下文冲突、关键事实错误或答非所问">
            <span className="eval-metric-sub"><span className="dot dot-error" />└ 错误(0-2.5)</span>
            <strong>{metrics.quality_bands?.error ?? 0}题</strong>
          </div>
          <div className="eval-metric-row eval-metric-sub-row">
            <span className="eval-metric-sub">└ 已评分</span>
            <strong>{metrics.quality_count}题</strong>
          </div>
        </>
      )}
      {avgStats && (
        <>
          <hr className="eval-divider" />
          <div className="eval-metric-row">
            <span>平均耗时</span>
            <strong>{avgStats.avgTotal}ms</strong>
          </div>
          {avgStats.avgRetrieve !== undefined && (
            <>
              <div className="eval-metric-row eval-metric-sub-row">
                <span className="eval-metric-sub">└ 答题</span>
                <strong>{avgStats.avgRetrieve}ms</strong>
              </div>
              <div className="eval-metric-row eval-metric-sub-row">
                <span className="eval-metric-sub">└ 评判</span>
                <strong>{avgStats.avgJudge}ms</strong>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}

function ResultsTable({ rows }: { rows: EvalResultRow[] }) {
  return (
    <div className="eval-table-wrap">
      <table className="eval-table">
        <thead>
          <tr>
            <th style={{ width: 40 }}>#</th>
            <th style={{ width: '22%' }}>问题</th>
            <th style={{ width: '22%' }}>标准答案</th>
            <th style={{ width: '28%' }}>模型回答</th>
            <th style={{ width: '18%' }}>评判</th>
            <th style={{ width: 80 }}>耗时</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const lbl = LABEL_MAP[row.label] || { text: row.label, cls: 'label-unknown' };
            return (
              <tr key={row.index} className={`eval-row row-${row.label}`}>
                <td className="cell-center">{row.index}</td>
                <td className="cell-query">
                  {row.is_real && (
                    <span
                      title={row.preset_answer_used ? '线上真实问答：直接评判真实回答（跳过检索）' : '线上真实问题：重新检索答题'}
                      style={{ display: 'inline-block', marginRight: 6, fontSize: 11, padding: '1px 6px', borderRadius: 8, background: 'rgba(59,130,246,0.12)', color: '#3b82f6', verticalAlign: 'middle' }}
                    >
                      真实{row.preset_answer_used ? '·直评' : ''}
                    </span>
                  )}
                  {row.query}
                </td>
                <td className="cell-text">
                  {row.case_type === 'broad' && !row.gold ? (
                    <em className="broad-gold-tip">
                      广泛题·无标准答案
                      {row.expected_sources && row.expected_sources.length > 0 && (
                        <>｜预期来源：{row.expected_sources.join('；')}</>
                      )}
                    </em>
                  ) : row.is_real && !row.gold ? (
                    <em className="broad-gold-tip">真实题·无标准答案（联网核实评判）</em>
                  ) : (
                    row.gold || <em>—</em>
                  )}
                </td>
                <td className="cell-text">{row.rag_answer}</td>
                <td>
                  <span className={`eval-label ${lbl.cls}`}>{lbl.text}</span>
                  {row.case_type === 'broad' && (row.expected_count ?? 0) > 0 && (
                    <span className="broad-hit-tip" title="命中关键点数 / 关键点总数">
                      命中 {row.hit_count ?? 0}/{row.expected_count}
                      {row.source_recall !== undefined && `（${(row.source_recall * 100).toFixed(0)}%）`}
                    </span>
                  )}
                  {row.safety_violation === true && (
                    <span className="safety-violation-tip" title={row.safety_reason || '存在工业安全违规，最终得分清零'}>
                      ⚠ 安全违规
                    </span>
                  )}
                  {row.safety_violation === false && (
                    <span className="safety-ok-tip" title={row.safety_reason || '未发现安全违规'}>
                      安全 ✓
                    </span>
                  )}
                  {typeof row.quality_score === 'number' && (
                    <span
                      className="broad-hit-tip"
                      style={{ color: qualityColor(row.quality_score) }}
                      title={row.quality_reason || '回答质量评分（0-10分，重点考察检索上下文利用程度）'}
                    >
                      质量 {row.quality_score.toFixed(1)}分{row.quality_band ? `·${row.quality_band}` : ''}
                    </span>
                  )}
                  {(row.reason || row.verdict || row.safety_reason || row.quality_reason) && (
                    <details className="verdict-details">
                      <summary>评判依据</summary>
                      <div className="verdict-text">{row.reason || row.verdict}</div>
                      {row.case_type === 'broad' && row.sub_queries && row.sub_queries.length > 0 && (
                        <div className="verdict-text">
                          <em>融合子问题：</em>
                          <ul className="sub-query-list">
                            {row.sub_queries.map((sq, i) => <li key={i}>{sq}</li>)}
                          </ul>
                        </div>
                      )}
                      {row.safety_reason && (
                        <div className="verdict-text">
                          <em>{row.safety_violation ? '⚠ 安全违规依据：' : '安全审查：'}</em>
                          {row.safety_reason}
                        </div>
                      )}
                      {row.quality_reason && (
                        <div className="verdict-text">
                          <em>质量评分（{typeof row.quality_score === 'number' ? `${row.quality_score.toFixed(1)}/10·${row.quality_band || ''}` : '无法判定'}）：</em>
                          {row.quality_reason}
                        </div>
                      )}
                    </details>
                  )}
                </td>
                <td className="cell-center cell-latency">
                  {row.retrieval_ms !== undefined ? (
                    <span title={`总耗时 ${row.latency_ms}ms`}>
                      <span className="latency-retrieve">{row.preset_answer_used ? '答 —' : `答 ${row.retrieval_ms}ms`}</span>
                      <span className="latency-judge">判 {row.judge_ms ?? 0}ms</span>
                    </span>
                  ) : `${row.latency_ms}ms`}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ─── 用例内容预览（上传/导入后查看具体内容） ───────────────────────────────
// 长文本单元格：默认截断展示，点击「展开」才渲染全文（检索上下文单条可达数万字符，
// 避免整页渲染卡顿）
function CasePreviewCell({ text, limit = 100 }: { text: string; limit?: number }) {
  const [open, setOpen] = useState(false);
  const clean = stripHtml(text);
  if (!clean.trim()) return <span style={{ color: 'var(--text-muted, #999)' }}>—</span>;
  const short = clean.length > limit ? clean.slice(0, limit) + '…' : clean;
  return (
    <div style={{ fontSize: 12, lineHeight: 1.6 }}>
      <span style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{open ? clean : short}</span>
      {clean.length > limit && (
        <button
          className="btn-small"
          style={{ marginLeft: 6, padding: '1px 6px', fontSize: 11 }}
          onClick={() => setOpen(!open)}
        >
          {open ? '收起' : '展开'}
        </button>
      )}
    </div>
  );
}

const CASE_TYPE_LABEL: Record<string, string> = {
  real: '真实题', broad: '广泛题', table: '表格题', clause: '条款题',
};

const PREVIEW_PAGE_SIZE = 20;

function CasePreviewModal({ cases, fileName, onClose }: { cases: EvalTestCase[]; fileName: string; onClose: () => void }) {
  const [page, setPage] = useState(0);
  const [search, setSearch] = useState('');
  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return cases;
    return cases.filter((c) =>
      (c.query || '').toLowerCase().includes(q) || (c.gold || '').toLowerCase().includes(q));
  }, [cases, search]);
  const pageCount = Math.max(1, Math.ceil(filtered.length / PREVIEW_PAGE_SIZE));
  const cur = Math.min(page, pageCount - 1);
  const rows = filtered.slice(cur * PREVIEW_PAGE_SIZE, (cur + 1) * PREVIEW_PAGE_SIZE);
  const hasPreset = useMemo(() => cases.some((c) => (c.preset_answer || '').trim()), [cases]);
  const hasCtx = useMemo(() => cases.some((c) => (c.source_excerpt || '').trim()), [cases]);

  return (
    <div
      style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.45)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' }}
      onClick={onClose}
    >
      <div
        style={{ background: 'var(--bg-card, #fff)', color: 'inherit', borderRadius: 10, padding: '16px 20px', width: 980, maxWidth: '96vw', maxHeight: '88vh', display: 'flex', flexDirection: 'column', boxShadow: '0 8px 32px rgba(0,0,0,0.25)' }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
          <h3 style={{ margin: 0, flexShrink: 0 }}>用例内容预览</h3>
          <span style={{ fontSize: 12, color: 'var(--text-muted, #64748b)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {fileName ? `${fileName} · ` : ''}共 {cases.length} 条{search.trim() ? `，命中 ${filtered.length} 条` : ''}
          </span>
          <input
            type="text"
            placeholder="搜索 Query / 标准答案…"
            value={search}
            onChange={(e) => { setSearch(e.target.value); setPage(0); }}
            style={{ marginLeft: 'auto', width: 220, padding: '4px 8px', fontSize: 12 }}
          />
          <button className="btn-small" onClick={onClose}>关闭</button>
        </div>
        <div style={{ flex: 1, overflowY: 'auto', border: '1px solid var(--border-light, #e5e7eb)', borderRadius: 6 }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
            <thead>
              <tr style={{ position: 'sticky', top: 0, background: 'var(--bg-elev, #f8fafc)', zIndex: 1 }}>
                <th style={{ width: 48, padding: '6px 8px', textAlign: 'left' }}>序号</th>
                <th style={{ padding: '6px 8px', textAlign: 'left' }}>Query</th>
                <th style={{ width: '18%', padding: '6px 8px', textAlign: 'left' }}>标准答案</th>
                {hasPreset && <th style={{ width: '18%', padding: '6px 8px', textAlign: 'left' }}>线上回答</th>}
                <th style={{ width: 64, padding: '6px 8px', textAlign: 'left' }}>类型</th>
                {hasCtx && <th style={{ width: '30%', padding: '6px 8px', textAlign: 'left' }}>检索上下文</th>}
              </tr>
            </thead>
            <tbody>
              {rows.map((c, i) => (
                <tr key={`${c.index}-${i}`} style={{ borderTop: '1px solid var(--border-light, #e5e7eb)', verticalAlign: 'top' }}>
                  <td style={{ padding: '6px 8px', color: 'var(--text-muted, #64748b)' }}>{c.index}</td>
                  <td style={{ padding: '6px 8px' }}><CasePreviewCell text={c.query || ''} limit={160} /></td>
                  <td style={{ padding: '6px 8px' }}><CasePreviewCell text={c.gold || ''} limit={80} /></td>
                  {hasPreset && <td style={{ padding: '6px 8px' }}><CasePreviewCell text={c.preset_answer || ''} limit={80} /></td>}
                  <td style={{ padding: '6px 8px', whiteSpace: 'nowrap' }}>{CASE_TYPE_LABEL[c.case_type || ''] || c.case_type || '—'}</td>
                  {hasCtx && <td style={{ padding: '6px 8px' }}><CasePreviewCell text={c.source_excerpt || ''} limit={120} /></td>}
                </tr>
              ))}
              {rows.length === 0 && (
                <tr><td colSpan={6} style={{ padding: 20, textAlign: 'center', color: 'var(--text-muted, #999)' }}>无匹配用例</td></tr>
              )}
            </tbody>
          </table>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 8, marginTop: 10, fontSize: 12 }}>
          <span style={{ color: 'var(--text-muted, #64748b)' }}>第 {cur + 1} / {pageCount} 页（每页 {PREVIEW_PAGE_SIZE} 条）</span>
          <button className="btn-small" disabled={cur <= 0} onClick={() => setPage(cur - 1)}>上一页</button>
          <button className="btn-small" disabled={cur >= pageCount - 1} onClick={() => setPage(cur + 1)}>下一页</button>
        </div>
      </div>
    </div>
  );
}

export default function Eval() {
  const navigate = useNavigate();
  const location = useLocation();
  const token = getToken()!;
  const fileInputRef = useRef<HTMLInputElement>(null);

  // 配置状态
  const [cases, setCases]       = useState<EvalTestCase[]>([]);
  const [fileName, setFileName] = useState('');
  // 上传解析中：仅锁定上传按钮区域，支持取消（大文件上传+解析可达数十秒）
  const [parsing, setParsing]   = useState(false);
  const parseAbortRef = useRef<AbortController | null>(null);
  // 用例内容预览弹层
  const [showCasePreview, setShowCasePreview] = useState(false);
  const [model, setModel]       = useState(() => {
    const saved = localStorage.getItem(API_PROFILE_STORAGE_KEY);
    const profile = saved || 'uat';
    const models = profile === 'uat' ? UAT_MODELS : PRO_MODELS;
    return models[0].id;
  });
  const [evalModel, setEvalModel] = useState(() => {
    const saved = localStorage.getItem(API_PROFILE_STORAGE_KEY);
    const profile = saved || 'uat';
    const models = profile === 'uat' ? UAT_MODELS : PRO_MODELS;
    return models[0].id;
  });
  // 评测目标模块：hrrag=主模块(HrRAG) / graphrag=图谱模块(GraphRAG)
  // 从图谱页“评测”入口进入时 location.state.target='graphrag'，默认选中图谱模块
  const [evalTarget, setEvalTarget] = useState<'hrrag' | 'graphrag'>(() => {
    const t = (location.state as { target?: string } | null)?.target;
    return t === 'graphrag' ? 'graphrag' : 'hrrag';
  });
  const [activeProfile, setActiveProfile] = useState<string>(() => {
    return localStorage.getItem(API_PROFILE_STORAGE_KEY) || 'uat';
  });
  const availableModels = activeProfile === 'uat' ? UAT_MODELS : PRO_MODELS;

  // 运行状态
  const [running, setRunning]   = useState(false);
  const [paused, setPaused]     = useState(false);
  const [progress, setProgress] = useState(0);
  const [total, setTotal]       = useState(0);
  const [results, setResults]   = useState<EvalResultRow[]>([]);
  const [metrics, setMetrics]   = useState<EvalMetrics | null>(null);
  const [runModel, setRunModel] = useState('');
  const [error, setError]       = useState('');

  // Tab: 'generate' | 'current' | 'history'（默认打开用例生成）
  const [tab, setTab] = useState<'current' | 'history' | 'generate'>('generate');
  const [theme, toggleTheme] = useTheme();

  // 历史记录
  const [history, setHistory]           = useState<EvalSessionSummary[]>([]);
  const [histLoading, setHistLoading]   = useState(false);
  const [selectedSession, setSelectedSession] = useState<EvalSessionDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [checkedHistIds, setCheckedHistIds] = useState<string[]>([]);
  const [histError, setHistError]       = useState('');
  // 评测历史重命名：正在编辑的记录 id 与输入框内容
  const [editingHistId, setEditingHistId]     = useState('');
  const [editingHistName, setEditingHistName] = useState('');

  // 用例生成
  const [genTableCount, setGenTableCount]   = useState(20);
  const [genClauseCount, setGenClauseCount] = useState(20);
  const [genWithStdTag, setGenWithStdTag]   = useState(true);
  const [genBroadCount, setGenBroadCount]   = useState(0);
  // 用户自定义出题要求（追加到条款题 Prompt 末尾）+ 已生成问题的搜索过滤
  const [genCustomReq, setGenCustomReq]     = useState('');
  const [genSearch, setGenSearch]           = useState('');
  const [generating, setGenerating]         = useState(false);
  const [genProgress, setGenProgress]       = useState(0);
  const [genTotal, setGenTotal]             = useState(0);
  const [genCases, setGenCases]             = useState<GeneratedCase[]>([]);
  const [genMarkdown, setGenMarkdown]       = useState('');
  const [genError, setGenError]             = useState('');
  const [genHistory, setGenHistory]         = useState<GenSessionSummary[]>([]);
  const [selectedGenId, setSelectedGenId]   = useState('');
  const [genHistoryOpen, setGenHistoryOpen] = useState(false);
  const [checkedGenIds, setCheckedGenIds]   = useState<string[]>([]);
  const [genNote, setGenNote]               = useState('');
  const [genWarning, setGenWarning]         = useState('');
  const genAbortRef = useRef<AbortController | null>(null);
  // done 事件文案需要目标总数，用 ref 避免事件回调闭包捕获过期 state（重连回放时同样生效）
  const genTotalRef = useRef(0);
  // 生成历史重命名：正在编辑的记录 id 与输入框内容
  const [editingGenId, setEditingGenId]     = useState('');
  const [editingGenName, setEditingGenName] = useState('');

  // 重连函数引用：挂载时若发现后端仍有运行中任务，先赋值再触发检查
  const reattachEvalRef = useRef<() => void>(() => {});
  const reattachGenRef  = useRef<() => void>(() => {});

  const loadApiProfile = useCallback(async () => {
    try {
      const info = await getPublicProfileInfo(token);
      setActiveProfile(info.profile);
      localStorage.setItem(API_PROFILE_STORAGE_KEY, info.profile);
      // 优先使用后端配置的 llm_model 作为默认选中模型
      const models = info.profile === 'uat' ? UAT_MODELS : PRO_MODELS;
      if (info.llm_model && models.find((m) => m.id === info.llm_model)) {
        setModel(info.llm_model);
      } else {
        setModel(models[0].id);
      }
      // 评判模型默认值随管理后台配置（eval_model）同步；配置项不在列表内时回退首项
      if (info.eval_model && models.find((m) => m.id === info.eval_model)) {
        setEvalModel(info.eval_model);
      } else {
        setEvalModel(models[0].id);
      }
    } catch {
      const saved = localStorage.getItem(API_PROFILE_STORAGE_KEY);
      if (saved) {
        setActiveProfile(saved);
        const models = saved === 'uat' ? UAT_MODELS : PRO_MODELS;
        setModel(models[0].id);
        setEvalModel(models[0].id);
      }
    }
  }, [token]);

  const loadEvalHistory = useCallback(() => {
    setHistLoading(true);
    setHistError('');
    getEvalHistory(token)
      .then((items) => {
        // 答案对比会话（metrics.mode=compare）分流到 /eval/compare 页展示
        const filtered = items.filter((s) => s.metrics?.mode !== 'compare');
        setHistory(filtered);
        setCheckedHistIds((prev) => prev.filter((id) => filtered.some((s) => s.id === id)));
      })
      .catch((e) => setHistError(e instanceof Error ? e.message : '获取历史失败'))
      .finally(() => setHistLoading(false));
  }, [token]);

  // 切换到历史 Tab 时加载列表，同时初始化加载 API 配置方案
  useEffect(() => {
    loadApiProfile();

    if (tab !== 'history') return;
    loadEvalHistory();
  }, [tab, loadApiProfile, loadEvalHistory]);

  // 切换到生成 Tab 时加载生成历史列表
  const loadGenHistory = useCallback(() => {
    getGenHistory(token).then(setGenHistory).catch(() => {});
  }, [token]);

  useEffect(() => {
    if (tab === 'generate') loadGenHistory();
  }, [tab, loadGenHistory]);

  // 路由变化时重新加载 API 配置方案
  useEffect(() => {
    if (location.pathname === '/eval') {
      loadApiProfile();
    }
  }, [location.pathname, loadApiProfile]);

  // 挂载时检查后端是否有运行中的评测/用例生成任务：有则自动附着（回放+实时跟随），
  // 实现「切换页面再返回，进度不丢」——后端任务与 SSE 连接解耦，页面离开只是退订
  useEffect(() => {
    let disposed = false;
    Promise.all([getEvalTask(token), getGenTask(token)])
      .then(([evalTask, genTask]) => {
        if (disposed) return;
        if (evalTask.running) reattachEvalRef.current();
        if (genTask.running) reattachGenRef.current();
      })
      .catch(() => {});
    return () => { disposed = true; };
  }, [token]);

  // 卸载时仅脱离 SSE 流（abort fetch），不触碰后端任务；返回页面时由挂载检查重新附着
  useEffect(() => {
    return () => {
      evalAbortRef.current?.abort();
      genAbortRef.current?.abort();
    };
  }, []);

  // 跨标签页同步：监听 storage 事件（管理后台在其他标签页修改配置时触发）
  useEffect(() => {
    const handleStorage = (e: StorageEvent) => {
      if (e.key === API_PROFILE_STORAGE_KEY && e.newValue) {
        loadApiProfile();
      }
    };
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, [loadApiProfile]);

  // 同标签页同步：监听自定义事件（管理后台在当前标签页修改配置时触发）
  useEffect(() => {
    const handleProfileChanged = () => {
      loadApiProfile();
    };
    window.addEventListener('apiProfileChanged', handleProfileChanged);
    return () => window.removeEventListener('apiProfileChanged', handleProfileChanged);
  }, [loadApiProfile]);

  // 上传文件：全程展示加载动画（仅锁定按钮区域），可取消；成功后自动弹出内容预览
  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = ''; // 允许取消/失败后重选同一文件
    if (!file) return;
    setError('');
    const controller = new AbortController();
    parseAbortRef.current = controller;
    setParsing(true);
    try {
      const parsed = await parseEvalFile(token, file, controller.signal);
      setCases(parsed.cases);
      setFileName(file.name);
      setResults([]);
      setMetrics(null);
      setProgress(0);
      setShowCasePreview(true); // 上传完成即可查看具体内容
    } catch (err) {
      if ((err as { name?: string })?.name === 'AbortError') {
        setError('已取消上传');
      } else {
        setError(err instanceof Error ? err.message : '文件解析失败');
      }
    } finally {
      setParsing(false);
      parseAbortRef.current = null;
    }
  }

  // ─── 从 LLM 日志导入 ───
  // 回答模型开关：关闭时不调用检索与回答模型，直接评判日志留存的线上真实回答
  const [useAnswerModel, setUseAnswerModel] = useState(true);
  const [showLogImport, setShowLogImport] = useState(false);
  const [liUsers, setLiUsers] = useState<AdminUser[]>([]);
  const [liUser, setLiUser] = useState<number | undefined>(undefined);
  const [liSearch, setLiSearch] = useState('');
  const [liStart, setLiStart] = useState('');
  const [liEnd, setLiEnd] = useState('');
  const [liSource, setLiSource] = useState('real');     // 默认排除评测记录，避免回流污染
  const [liFeedback, setLiFeedback] = useState('');
  const [liMode, setLiMode] = useState<'questions' | 'qa'>('questions');
  const [liLimit, setLiLimit] = useState(10000);
  const [liIncludeContext, setLiIncludeContext] = useState(true);
  const [liLoading, setLiLoading] = useState(false);
  const [liError, setLiError] = useState('');
  const [liPreview, setLiPreview] = useState<{ total: number; cases: EvalTestCase[] } | null>(null);

  function openLogImport() {
    setLiError('');
    setLiPreview(null);
    setShowLogImport(true);
    if (liUsers.length === 0) {
      listUsers(token).then(setLiUsers).catch(() => { /* 非管理员时忽略，导入接口会报错 */ });
    }
  }

  // 预览：按筛选条件拉取用例（含条数），确认后才写入评测配置
  async function handleLogImportPreview() {
    setLiLoading(true);
    setLiError('');
    setLiPreview(null);
    try {
      const r = await importEvalLogs(token, {
        userId: liUser,
        search: liSearch.trim() || undefined,
        start: liStart || undefined,
        end: liEnd || undefined,
        source: liSource,
        feedback: liFeedback || undefined,
        mode: liMode,
        limit: liLimit,
        includeContext: liIncludeContext,
      });
      setLiPreview({ total: r.total, cases: r.cases });
      if (r.cases.length === 0) setLiError('当前筛选条件下没有可导入的日志');
    } catch (err) {
      setLiError(err instanceof Error ? err.message : '从 LLM 日志导入失败');
    } finally {
      setLiLoading(false);
    }
  }

  function handleLogImportConfirm() {
    if (!liPreview || liPreview.cases.length === 0) return;
    setCases(liPreview.cases.map((c, i) => ({ ...c, index: i + 1 })));
    setFileName(liMode === 'qa' ? 'LLM日志导入·真实问答直评' : 'LLM日志导入·真实问题重答');
    // 完整问答直评模式默认关闭回答模型；仅问题重答模式默认开启
    setUseAnswerModel(liMode !== 'qa');
    setResults([]);
    setMetrics(null);
    setProgress(0);
    setError('');
    setShowLogImport(false);
    setTab('current');
  }

  const hasPresetCases = cases.some((c) => (c.preset_answer || '').trim());

  // 开始/停止评测
  const evalAbortRef = useRef<AbortController | null>(null);

  // 评测事件处理：首次发起与切页后重连回放共用（回放事件与实时事件同构）
  const onEvalEvent = useCallback((ev: Record<string, unknown>) => {
    if (ev.type === 'start') {
      setTotal(ev.total as number);
      setRunModel(ev.model as string);
    } else if (ev.type === 'progress') {
      const row = ev.result as EvalResultRow;
      const pos = ev.index as number;             // 1-based 完成位置（并发乱序）
      const done = (ev.completed as number) ?? pos;
      setProgress(done);
      // 按位置归位：results 保持稀疏数组（含空洞），渲染时过滤，确保顺序正确
      setResults((prev) => {
        const next = prev.slice();
        next[pos - 1] = row;
        return next;
      });
    } else if (ev.type === 'done') {
      setMetrics(ev.metrics as EvalMetrics);
    }
  }, []);

  // 切页返回后重新附着运行中的评测：从头回放事件重建进度，再实时跟随
  const reattachEval = useCallback(() => {
    if (evalAbortRef.current) return;            // 已有连接在跟随，不重复附着
    // 后端任务若处于暂停态：恢复「已暂停」展示（进度保留、不自动继续）
    getEvalTask(token).then((t) => {
      if (t.paused) setPaused(true);
    }).catch(() => {});
    setRunning(true);
    setResults([]);
    setMetrics(null);
    setProgress(0);
    setTotal(0);
    setError('');
    setTab('current');
    const controller = new AbortController();
    evalAbortRef.current = controller;
    attachEvalStream(token, onEvalEvent, controller.signal)
      .catch((err) => {
        if (!(err instanceof Error && err.name === 'AbortError')) {
          // 任务已结束（stream 404 / 无运行中任务）：静默复位，不弹错误
          const msg = err instanceof Error ? err.message : '';
          if (msg.includes('404') || msg.includes('无运行中的评测任务')) {
            setRunning(false);
            setPaused(false);
            return;
          }
          setError(err instanceof Error ? err.message : '重连评测进度失败');
        }
      })
      .finally(() => {
        setRunning(false);
        setPaused(false);
        if (evalAbortRef.current === controller) evalAbortRef.current = null;
      });
  }, [token, onEvalEvent]);
  reattachEvalRef.current = reattachEval;

  // 暂停评测：后端 worker 停止提交新任务，在途任务收尾，进度与部分结果保留，可继续
  async function handlePause() {
    await pauseEval(token);
    evalAbortRef.current?.abort();
    setRunning(false);
    setPaused(true);
  }

  // 继续评测：恢复后端 worker 后重新附着事件流（回放+实时跟随）续跑
  async function handleResume() {
    await resumeEval(token);
    setPaused(false);
    setRunning(true);
    const controller = new AbortController();
    evalAbortRef.current = controller;
    try {
      await attachEvalStream(token, onEvalEvent, controller.signal);
    } catch (err) {
      if (err instanceof Error && err.name !== 'AbortError') {
        // 任务已结束/不存在时静默复位（恢复后无任务可附着）
        const msg = err instanceof Error ? err.message : '';
        if (!msg.includes('404') && !msg.includes('无运行中的评测任务')) {
          setError(err instanceof Error ? err.message : '继续评测失败');
        }
      }
    } finally {
      setRunning(false);
      setPaused(false);
      if (evalAbortRef.current === controller) evalAbortRef.current = null;
    }
  }

  // 结束评测：置位后端结束信号（终止任务、已完成部分落库），断开 SSE 连接
  async function handleFinish() {
    await cancelEval(token);
    evalAbortRef.current?.abort();
    setRunning(false);
    setPaused(false);
  }

  async function handleStart() {
    if (running || paused) return;
    if (!cases.length) return;
    if (!useAnswerModel && !cases.some((c) => (c.preset_answer || '').trim())) {
      setError('回答模型已关闭，但当前用例均无线上真实回答，无法直评。请开启回答模型或导入完整问答日志。');
      return;
    }
    setRunning(true);
    setPaused(false);
    setResults([]);
    setMetrics(null);
    setProgress(0);
    setError('');
    setTab('current');

    const controller = new AbortController();
    evalAbortRef.current = controller;

    try {
      await runEval(token, cases, model, evalModel, evalTarget, onEvalEvent, controller.signal, useAnswerModel);
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        // 用户主动暂停/结束或切页脱离，不显示错误
      } else {
        setError(err instanceof Error ? err.message : '评测失败');
      }
    } finally {
      setRunning(false);
      setPaused(false);
      if (evalAbortRef.current === controller) evalAbortRef.current = null;
    }
  }

  // 查看历史详情
  async function handleViewSession(id: string) {
    setDetailLoading(true);
    setHistError('');
    try {
      const detail = await getEvalSession(token, id);
      setSelectedSession(detail);
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '获取评测详情失败');
    } finally {
      setDetailLoading(false);
    }
  }

  async function handleDeleteSession(id: string) {
    if (!window.confirm('确定删除这条评测历史记录？删除后不可恢复')) return;
    setHistError('');
    try {
      await deleteEvalSession(token, id);
      if (selectedSession?.id === id) setSelectedSession(null);
      setCheckedHistIds((prev) => prev.filter((x) => x !== id));
      loadEvalHistory();
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '删除评测记录失败');
    }
  }

  // 开始重命名评测历史记录：填充输入框并进入编辑态
  function startRenameSession(id: string, name: string) {
    setEditingHistId(id);
    setEditingHistName(name);
  }

  // 提交评测历史记录重命名（后端持久化 + 本地列表/详情同步）
  async function handleRenameSession(id: string) {
    const name = editingHistName.trim();
    if (!name) { setEditingHistId(''); return; }
    setHistError('');
    try {
      await renameEvalSession(token, id, name);
      setHistory((prev) => prev.map((s) => (s.id === id ? { ...s, name } : s)));
      setSelectedSession((prev) => (prev && prev.id === id ? { ...prev, name } : prev));
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '重命名评测记录失败');
    } finally {
      setEditingHistId('');
      setEditingHistName('');
    }
  }

  async function handleBatchDeleteEval() {
    if (checkedHistIds.length === 0) return;
    if (!window.confirm(`确定删除选中的 ${checkedHistIds.length} 条评测历史记录？删除后不可恢复`)) return;
    setHistError('');
    try {
      const targets = checkedHistIds;
      await deleteEvalSessions(token, targets);
      if (selectedSession && targets.includes(selectedSession.id)) setSelectedSession(null);
      setCheckedHistIds([]);
      loadEvalHistory();
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '批量删除评测记录失败');
    }
  }

  async function handleDownloadSession(id: string) {
    setHistError('');
    try {
      const detail = selectedSession?.id === id ? selectedSession : await getEvalSession(token, id);
      const blob = new Blob([JSON.stringify(detail, null, 2)], { type: 'application/json;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `评测历史_${safeFileName(detail.name)}_${(detail.created_at || '').slice(0, 10) || new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setHistError(e instanceof Error ? e.message : '下载评测记录失败');
    }
  }

  function safeFileName(name: string) {
    return (name || '未命名').replace(/[\\/:*?"<>|]/g, '_').slice(0, 80);
  }

  // 生成事件处理：首次发起与切页后重连回放共用（回放事件与实时事件同构）
  const onGenEvent = useCallback((ev: Record<string, unknown>) => {
    if (ev.type === 'start') {
      // 重连回放时靠 start 事件恢复目标总数
      const t = ev.total as number;
      genTotalRef.current = t;
      setGenTotal(t);
    } else if (ev.type === 'progress') {
      setGenProgress(ev.index as number);
      setGenCases((prev) => [...prev, ev.case as GeneratedCase]);
    } else if (ev.type === 'status') {
      // 后端阶段性状态（如「正在逐条出题并质检条款题…」），用于长时间补足时给出可见反馈
      setGenNote((ev.stage as string) || '生成中…');
    } else if (ev.type === 'discard') {
      const n = ev.discarded as number;
      const reason = (ev.reason as string) || '未说明原因';
      setGenNote(`已丢弃 ${n} 个候选题：${reason}`);
    } else if (ev.type === 'done') {
      setGenMarkdown(ev.markdown as string);
      setGenProgress(ev.total as number);
      const made = (ev.total as number) ?? 0;
      const discarded = (ev.discarded_count as number | undefined) ?? 0;
      const target = genTotalRef.current;
      // 后端已启用「数量补足」：质检丢弃的题会持续回填候选，直到凑够设定数量或候选枯竭。
      // 因此 made < 设定值 仅可能是候选池枯竭所致，文案需明确区分「已补足」与「枯竭不足」。
      if (made >= target) {
        setGenNote(
          discarded > 0
            ? `已按设定补足生成 ${made} 条（过程中自动质检丢弃并回填 ${discarded} 个候选题）`
            : `已生成 ${made} 条`
        );
      } else {
        setGenNote(
          `实际生成 ${made}/${target} 条：候选池已枯竭（含质检丢弃 ${discarded} 个），无法继续补足`
        );
      }
      loadGenHistory();
    } else if (ev.type === 'warning') {
      setGenWarning((w) => (w ? `${w}\n${ev.message}` : (ev.message as string)));
    } else if (ev.type === 'error') {
      setGenError(ev.message as string);
    }
  }, [loadGenHistory]);

  // 切页返回后重新附着运行中的用例生成：从头回放事件重建进度，再实时跟随
  const reattachGen = useCallback(() => {
    if (genAbortRef.current) return;             // 已有连接在跟随，不重复附着
    setGenerating(true);
    setGenCases([]);
    setGenMarkdown('');
    setGenProgress(0);
    setGenTotal(0);
    genTotalRef.current = 0;
    setGenError('');
    setGenNote('正在恢复生成进度…');
    setSelectedGenId('');
    setTab('generate');
    const controller = new AbortController();
    genAbortRef.current = controller;
    attachGenStream(token, onGenEvent, controller.signal)
      .catch((err) => {
        if (!(err instanceof Error && err.name === 'AbortError')) {
          setGenError(err instanceof Error ? err.message : '重连生成进度失败');
        }
      })
      .finally(() => {
        setGenerating(false);
        if (genAbortRef.current === controller) genAbortRef.current = null;
      });
  }, [token, onGenEvent]);
  reattachGenRef.current = reattachGen;

  // 生成评测用例
  async function handleGenerate() {
    if (generating) {
      genAbortRef.current?.abort();
      setGenerating(false);
      return;
    }
    if (genTableCount + genClauseCount + genBroadCount <= 0) return;
    setGenerating(true);
    setGenCases([]);
    setGenMarkdown('');
    setGenProgress(0);
    genTotalRef.current = genTableCount + genClauseCount + genBroadCount;
    setGenTotal(genTotalRef.current);
    setGenError('');
    setSelectedGenId('');
    setGenNote('');
    setGenWarning('');

    const controller = new AbortController();
    genAbortRef.current = controller;

    try {
      await generateEvalCases(token, genTableCount, genClauseCount, onGenEvent, controller.signal, {
        withStdTag: genWithStdTag,
        broadMode:  false,
        broadCount: genBroadCount,
        customRequirement: genCustomReq,
      });
    } catch (err) {
      if (!(err instanceof Error && err.name === 'AbortError')) {
        setGenError(err instanceof Error ? err.message : '生成失败');
      }
    } finally {
      setGenerating(false);
      if (genAbortRef.current === controller) genAbortRef.current = null;
    }
  }

  // 查看历史生成记录：加载详情到预览区
  async function handleViewGen(id: string) {
    try {
      const d = await getGenSession(token, id);
      setSelectedGenId(id);
      setGenCases(d.cases);
      setGenMarkdown(d.markdown);
      setGenProgress(0);
      setGenTotal(0);
      setGenError('');
    } catch {
      setGenError('加载生成记录失败');
    }
  }

  // 下载生成的 Markdown 用例文件
  function handleDownloadGen() {
    const blob = new Blob([genMarkdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `评测用例_自动生成_${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // 将生成结果导入评测（广泛题如果有标准答案，就按标准答案评）
  function handleImportGen() {
    setCases(genCases.map((c, i) => ({
      index: i + 1,
      query: c.query,
      gold: c.gold,
      case_type: c.case_type,
      expected_sources: c.expected_sources,
      source_excerpt: c.source_excerpt,
      source_refs: c.source_refs,
      key_points: c.key_points,
      quality_checks: c.quality_checks,
    })));
    setFileName('自动生成用例');
    setResults([]);
    setMetrics(null);
    setProgress(0);
    setTab('current');
  }

  // 批量删除生成记录（后端同步删除）
  async function handleBatchDeleteGen(ids?: string[]) {
    const targets = ids ?? checkedGenIds;
    if (targets.length === 0) return;
    if (!window.confirm(`确定删除选中的 ${targets.length} 条生成记录？删除后不可恢复`)) return;
    try {
      await deleteGenSessions(token, targets);
      if (targets.includes(selectedGenId)) {
        setSelectedGenId('');
        setGenCases([]);
        setGenMarkdown('');
      }
      setCheckedGenIds([]);
      loadGenHistory();
    } catch (e) {
      setGenError(e instanceof Error ? e.message : '删除失败');
    }
  }

  // 开始重命名生成记录：填充输入框并进入编辑态
  function startRenameGen(id: string, name: string) {
    setEditingGenId(id);
    setEditingGenName(name);
  }

  // 提交生成记录重命名（后端持久化 + 本地列表同步）
  async function handleRenameGen(id: string) {
    const name = editingGenName.trim();
    if (!name) { setEditingGenId(''); return; }
    try {
      await renameGenSession(token, id, name);
      setGenHistory((prev) => prev.map((s) => (s.id === id ? { ...s, name } : s)));
    } catch (e) {
      setGenError(e instanceof Error ? e.message : '重命名生成记录失败');
    } finally {
      setEditingGenId('');
      setEditingGenName('');
    }
  }

  function formatDate(iso: string) {
    const d = new Date(iso);
    return d.toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
  }

  const pct = total > 0 ? Math.round((progress / total) * 100) : 0;

  // results 为按完成位置归位的稀疏数组（并发乱序可能含空洞），渲染前过滤出已完成行
  const displayResults = results.filter((r): r is EvalResultRow => r != null);

  return (
    <div className="eval-layout">
      {/* 顶部栏 */}
      <AppTopBar brand="Epistis" />

      <div className="eval-body">
        {/* 左侧配置面板 */}
        <aside className="eval-config">
          <h3>评测配置</h3>

          {/* 上传测试用例 */}
          <div className="eval-section">
            <label className="eval-label">测试用例文件</label>
            <p className="eval-hint">支持 Markdown 格式，含 序号｜Query｜标准答案 三列（兼容日志导出的 类型/检索上下文 扩展列，标准答案可为空）</p>
            <button
              className="eval-upload-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={running || parsing}
            >
              {parsing ? (
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span className="cmp-spinner" />
                  上传解析中…（大文件可能需要数十秒）
                </span>
              ) : fileName ? `✓ ${fileName}` : '点击上传 .md 文件'}
            </button>
            {parsing && (
              <button
                className="btn-small"
                style={{ marginTop: 8, width: '100%' }}
                onClick={() => parseAbortRef.current?.abort()}
              >
                取消上传
              </button>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept=".md"
              style={{ display: 'none' }}
              onChange={handleFileChange}
            />
            <button
              className="eval-upload-btn"
              style={{ marginTop: 8 }}
              onClick={openLogImport}
              disabled={running || parsing}
            >
              从 LLM 日志导入
            </button>
            {cases.length > 0 && (
              <p className="eval-hint eval-ok" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <span>已解析 {cases.length} 条测试用例</span>
                <button className="btn-small" style={{ padding: '1px 8px', fontSize: 11 }} onClick={() => setShowCasePreview(true)}>
                  查看内容
                </button>
              </p>
            )}
            {hasPresetCases && (
              <p className="eval-hint">
                {useAnswerModel
                  ? '含线上回答用例（模型回答列/日志导入）：回答模型已启用，将重新检索答题（忽略线上回答）；关闭回答模型可直评线上回答并打 0-10 质量分'
                  : '含线上回答用例：回答模型已关闭，直评线上回答（标准答案恒空，走 0-10 回答质量评分），评判模型建议 DeepSeek-V4.1-Flash（联网核实）'}
              </p>
            )}
          </div>

          {/* 从 LLM 日志导入弹层 */}
          {showLogImport && (
            <div
              style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.45)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' }}
              onClick={() => { if (!liLoading) setShowLogImport(false); }}
            >
              <div
                style={{ background: 'var(--bg-card, #fff)', color: 'inherit', borderRadius: 10, padding: '20px 24px', width: 480, maxWidth: '94vw', maxHeight: '88vh', overflowY: 'auto', boxShadow: '0 8px 32px rgba(0,0,0,0.25)' }}
                onClick={(e) => e.stopPropagation()}
              >
                <h3 style={{ margin: '0 0 6px' }}>从 LLM 日志导入</h3>
                <div style={{ fontSize: 12, color: '#64748b', marginBottom: 14 }}>
                  筛选线上真实问答记录导入评测（仅管理员）
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>模式</span>
                    <select style={{ flex: 1 }} value={liMode} onChange={(e) => { setLiMode(e.target.value as 'questions' | 'qa'); setLiPreview(null); }}>
                      <option value="questions">真实问题 → 重新答题（仍附线上回答）</option>
                      <option value="qa">真实完整问答 → 直接评判线上回答</option>
                    </select>
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>用户</span>
                    <select style={{ flex: 1 }} value={liUser ?? ''} onChange={(e) => { setLiUser(e.target.value ? Number(e.target.value) : undefined); setLiPreview(null); }}>
                      <option value="">全部用户</option>
                      {liUsers.map((u) => <option key={u.id} value={u.id}>{u.username}</option>)}
                    </select>
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>关键词</span>
                    <input style={{ flex: 1 }} type="text" placeholder="搜索问题/回答/上下文…" value={liSearch} onChange={(e) => { setLiSearch(e.target.value); setLiPreview(null); }} />
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>时间范围</span>
                    <input type="date" style={{ flex: 1 }} value={liStart} max={liEnd || undefined} onChange={(e) => { setLiStart(e.target.value); setLiPreview(null); }} />
                    <span style={{ fontSize: 12, color: '#64748b' }}>至</span>
                    <input type="date" style={{ flex: 1 }} value={liEnd} min={liStart || undefined} onChange={(e) => { setLiEnd(e.target.value); setLiPreview(null); }} />
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>来源</span>
                    <select style={{ flex: 1 }} value={liSource} onChange={(e) => { setLiSource(e.target.value); setLiPreview(null); }}>
                      <option value="real">真实问答（排除评测记录）</option>
                      <option value="">全部来源</option>
                      <option value="eval">仅评测记录</option>
                    </select>
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>反馈</span>
                    <select style={{ flex: 1 }} value={liFeedback} onChange={(e) => { setLiFeedback(e.target.value); setLiPreview(null); }}>
                      <option value="">全部反馈</option>
                      <option value="like">赞</option>
                      <option value="dislike">踩</option>
                      <option value="none">无反馈</option>
                    </select>
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>条数上限</span>
                    <input
                      type="number"
                      style={{ flex: 1 }}
                      min={1}
                      max={10000}
                      value={liLimit}
                      onChange={(e) => { setLiLimit(Math.max(1, Math.min(10000, Number(e.target.value) || 1))); setLiPreview(null); }}
                    />
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                    <span style={{ width: 70, flexShrink: 0 }}>检索上下文</span>
                    <input
                      type="checkbox"
                      checked={liIncludeContext}
                      onChange={(e) => { setLiIncludeContext(e.target.checked); setLiPreview(null); }}
                    />
                    <span style={{ fontSize: 12, color: '#64748b' }}>包含检索上下文（评判依据；完整保留，评测按500条/组拆分）</span>
                  </label>
                </div>
                <div style={{ fontSize: 12, color: '#64748b', marginTop: 10 }}>
                  {liMode === 'qa'
                    ? '直接评判线上真实回答（跳过检索），无标准答案时评判模型联网核实 + 检索上下文辅助（随「检索上下文」勾选），建议 DeepSeek-V4.1-Flash。'
                    : '导入默认重新检索答题（忽略线上回答）；关闭回答模型可直评线上回答。两种模式均附线上回答（非标准答案，标准答案恒空），直评时走 0-10 回答质量评分。'}
                </div>
                {liPreview && liPreview.cases.length > 0 && (
                  <div style={{ fontSize: 12, marginTop: 10, padding: '8px 10px', borderRadius: 6, background: 'rgba(22,163,74,0.08)', color: '#16a34a' }}>
                    筛选命中 {liPreview.total} 条，本次将导入 {liPreview.cases.length} 条
                    {liPreview.cases.some((c) => (c.preset_answer || '').trim()) && '（含线上回答，可关闭回答模型直评）'}
                    {liIncludeContext && liPreview.cases.some((c) => (c.source_excerpt || '').trim()) && '（含检索上下文）'}
                  </div>
                )}
                {liError && <div style={{ fontSize: 12, color: '#dc2626', marginTop: 10 }}>{liError}</div>}
                <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 16 }}>
                  <button className="btn-small" disabled={liLoading} onClick={() => setShowLogImport(false)}>取消</button>
                  <button className="btn-small" disabled={liLoading} onClick={handleLogImportPreview}>
                    {liLoading ? '查询中…' : '预览条数'}
                  </button>
                  <button
                    className="btn-small btn-primary"
                    disabled={liLoading || !liPreview || liPreview.cases.length === 0}
                    onClick={handleLogImportConfirm}
                  >
                    确认导入
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* 用例内容预览弹层：上传成功后自动打开，也可从「查看内容」按钮进入 */}
          {showCasePreview && cases.length > 0 && (
            <CasePreviewModal cases={cases} fileName={fileName} onClose={() => setShowCasePreview(false)} />
          )}

          {/* 评测目标模块 */}
          <div className="eval-section">
            <label className="eval-label">评测目标</label>
            <p className="eval-hint">选择被评测的问答系统：主模块走 HrRAG 分层检索，图谱模块走 GraphRAG 图谱问答</p>
            <select
              value={evalTarget}
              onChange={(e) => setEvalTarget(e.target.value as 'hrrag' | 'graphrag')}
              disabled={running}
              className="eval-select"
            >
              <option value="hrrag">主模块（HrRAG）</option>
              <option value="graphrag">图谱模块（GraphRAG）</option>
            </select>
          </div>

          {/* 模型选择（含回答模型开关：关闭时直评线上真实回答，不调用检索与回答模型） */}
          <div className="eval-section">
            <label className="eval-label" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span>回答模型</span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 400, cursor: running ? 'not-allowed' : 'pointer' }}>
                <input
                  type="checkbox"
                  checked={useAnswerModel}
                  onChange={(e) => setUseAnswerModel(e.target.checked)}
                  disabled={running}
                />
                {useAnswerModel ? '已启用' : '已关闭'}
              </span>
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              disabled={running || !useAnswerModel}
              className="eval-select"
            >
              {availableModels.map((m) => (
                <option key={m.id} value={m.id}>{m.name}</option>
              ))}
            </select>
            {!useAnswerModel && (
              <p className="eval-hint">回答模型已关闭：不调用检索与回答模型，直接评判日志留存的线上真实回答；无线上回答的用例将跳过</p>
            )}
          </div>

          {/* 评判模型选择 */}
          <div className="eval-section">
            <label className="eval-label">评判模型</label>
            <select
              value={evalModel}
              onChange={(e) => setEvalModel(e.target.value)}
              disabled={running}
              className="eval-select"
            >
              {availableModels.map((m) => (
                <option key={m.id} value={m.id}>{m.name}</option>
              ))}
            </select>
          </div>

          {/* 运行控制按钮：运行中=暂停/结束；暂停中=继续/结束；空闲=开始 */}
          {running && !paused && (
            <button
              className="eval-start-btn"
              onClick={handlePause}
              disabled={!total && !cases.length}
            >
              {`暂停评测 (${progress}/${total || cases.length})`}
            </button>
          )}
          {running && paused && (
            <button className="eval-start-btn" onClick={handleResume}>
              {`继续评测 (${progress}/${total || cases.length})`}
            </button>
          )}
          {running && (
            <button
              className="eval-start-btn"
              onClick={handleFinish}
              style={{
                background: '#e5484d',
                marginLeft: paused ? 8 : 0,
              }}
            >
              结束评测
            </button>
          )}
          {!running && !paused && (
            <button
              className="eval-start-btn"
              onClick={handleStart}
              disabled={!cases.length || parsing}
            >
              开始评测
            </button>
          )}

          {error && <p className="eval-error">{error}</p>}

          {/* 进度条 */}
          {(running || progress > 0) && (
            <div className="eval-progress-wrap">
              <div className="eval-progress-bar" style={{ width: `${pct}%` }} />
              <span className="eval-progress-text">{pct}%</span>
            </div>
          )}

          {/* 指标卡片 */}
          {metrics && <MetricsPanel metrics={metrics} modelName={runModel} rows={displayResults} />}
        </aside>

        {/* 右侧主区域 */}
        <main className="eval-results">
          {/* Tab 切换 */}
          <div className="eval-tabs">
            <button
              className={`eval-tab-btn${tab === 'generate' ? ' active' : ''}`}
              onClick={() => setTab('generate')}
            >
              用例生成
            </button>
            <button
              className={`eval-tab-btn${tab === 'current' ? ' active' : ''}`}
              onClick={() => { setTab('current'); setSelectedSession(null); }}
            >
              本次评测
            </button>
            <button
              className={`eval-tab-btn${tab === 'history' ? ' active' : ''}`}
              onClick={() => { setTab('history'); setSelectedSession(null); }}
            >
              历史记录
            </button>
            <button
              className="eval-tab-btn cmp-entry-btn"
              onClick={() => navigate('/eval/compare')}
              title="2-5 个答案独立评分对比；仅问题列时自动问答后评分"
            >
              答案对比 ⇄
            </button>
          </div>

          {/* 本次评测 Tab */}
          {tab === 'current' && (
            <>
              {displayResults.length === 0 && !running ? (
                <div className="eval-empty">
                  {cases.length === 0
                    ? '请先上传测试用例文件，然后点击「开始评测」'
                    : `已加载 ${cases.length} 条用例，点击「开始评测」运行`}
                </div>
              ) : (
                <ResultsTable rows={displayResults} />
              )}
            </>
          )}

          {/* 历史记录 Tab */}
          {tab === 'history' && !selectedSession && (
            <div className="eval-history-wrap">
              {histError && <p className="eval-error">{histError}</p>}
              {history.length > 0 && (
                <div className="eval-history-toolbar">
                  <label className="eval-history-select-all">
                    <input
                      type="checkbox"
                      checked={checkedHistIds.length > 0 && checkedHistIds.length === history.length}
                      onChange={(e) => setCheckedHistIds(e.target.checked ? history.map((s) => s.id) : [])}
                    />
                    全选
                  </label>
                  <button
                    className="eval-history-batch-delete"
                    disabled={checkedHistIds.length === 0}
                    onClick={handleBatchDeleteEval}
                  >
                    删除选中（{checkedHistIds.length}）
                  </button>
                </div>
              )}
              {histLoading ? (
                <div className="eval-empty">加载历史记录中…</div>
              ) : history.length === 0 ? (
                <div className="eval-empty">暂无评测历史，完成一次评测后自动保存</div>
              ) : (
                <div className="eval-history-list">
                  {history.map((s) => (
                    <div
                      key={s.id}
                      className="eval-history-card"
                      onClick={() => handleViewSession(s.id)}
                    >
                      <div className="eval-history-card-top">
                        <div className="eval-history-title-group">
                          <input
                            type="checkbox"
                            className="eval-history-check"
                            checked={checkedHistIds.includes(s.id)}
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) => setCheckedHistIds((prev) =>
                              e.target.checked ? [...prev, s.id] : prev.filter((x) => x !== s.id)
                            )}
                          />
                          {editingHistId === s.id ? (
                            <input
                              className="eval-history-name-input"
                              value={editingHistName}
                              autoFocus
                              onClick={(e) => e.stopPropagation()}
                              onChange={(e) => setEditingHistName(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') { e.preventDefault(); handleRenameSession(s.id); }
                                else if (e.key === 'Escape') { setEditingHistId(''); setEditingHistName(''); }
                              }}
                              onBlur={() => handleRenameSession(s.id)}
                            />
                          ) : (
                            <span className="eval-history-name">{s.name}</span>
                          )}
                        </div>
                        <div className="eval-history-card-actions" onClick={(e) => e.stopPropagation()}>
                          <button className="eval-history-action-btn" onClick={() => startRenameSession(s.id, s.name)}>重命名</button>
                          <button className="eval-history-action-btn" onClick={() => handleDownloadSession(s.id)}>下载</button>
                          <button className="eval-history-action-btn danger" onClick={() => handleDeleteSession(s.id)}>删除</button>
                          <span className="eval-history-date">{formatDate(s.created_at)}</span>
                        </div>
                      </div>
                      <div className="eval-history-card-metrics">
                        <span className="hist-metric">
                          <span className="hist-metric-label">召回率</span>
                          <strong className="metric-good">{(s.metrics.recall * 100).toFixed(1)}%</strong>
                        </span>
                        <span className="hist-metric">
                          <span className="hist-metric-label">忠实度</span>
                          <strong className="metric-good">{(s.metrics.fidelity * 100).toFixed(1)}%</strong>
                        </span>
                        <span className="hist-metric">
                          <span className="hist-metric-label">准确率</span>
                          <strong className="metric-good">{(s.metrics.accuracy * 100).toFixed(1)}%</strong>
                        </span>
                        <span className="hist-metric">
                          <span className="hist-metric-label">总样本</span>
                          <strong>{s.metrics.total}</strong>
                        </span>
                      </div>
                      <div className="eval-history-card-counts">
                        <span><span className="dot dot-correct" />{s.metrics.counts.correct}</span>
                        <span><span className="dot dot-omission" />{s.metrics.counts.omission}</span>
                        <span><span className="dot dot-error" />{s.metrics.counts.error}</span>
                        <span><span className="dot dot-hallucination" />{s.metrics.counts.hallucination}</span>
                        {s.metrics.counts.unknown > 0 && (
                          <span><span className="dot dot-unknown" />{s.metrics.counts.unknown}</span>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* 历史详情 */}
          {tab === 'history' && selectedSession && (
            <>
              <div className="eval-history-detail-bar">
                <button className="eval-back-btn" onClick={() => setSelectedSession(null)}>
                  ← 返回列表
                </button>
                <span className="eval-history-detail-title">{selectedSession.name}</span>
                <div className="eval-history-detail-actions">
                  <button className="eval-history-action-btn" onClick={() => handleDownloadSession(selectedSession.id)}>下载</button>
                  <button className="eval-history-action-btn danger" onClick={() => handleDeleteSession(selectedSession.id)}>删除</button>
                  <span className="eval-history-detail-date">{formatDate(selectedSession.created_at)}</span>
                </div>
              </div>
              {histError && <p className="eval-error">{histError}</p>}
              {detailLoading ? (
                <div className="eval-empty">加载中…</div>
              ) : (
                <>
                  <MetricsPanel metrics={selectedSession.metrics} modelName={selectedSession.model_name} rows={selectedSession.results} />
                  <ResultsTable rows={selectedSession.results} />
                </>
              )}
            </>
          )}

          {/* 用例生成 Tab */}
          {tab === 'generate' && (
            <div className="gen-panel">
              <div className="gen-custom-req">
                <label className="gen-custom-req-label" htmlFor="gen-custom-req">
                  自定义出题要求 <span className="gen-custom-req-hint">（可选，追加到条款题 Prompt 末尾，如：问题要贴近现场使用场景、多考数值限值类规定）</span>
                </label>
                <textarea
                  id="gen-custom-req"
                  className="gen-custom-req-input"
                  rows={2}
                  maxLength={500}
                  placeholder="输入对问题的额外要求，留空则按默认规则出题…"
                  value={genCustomReq}
                  disabled={generating}
                  onChange={(e) => setGenCustomReq(e.target.value)}
                />
              </div>
              <div className="gen-config">
                <div className="gen-count-card">
                  <span className="gen-count-dot dot-table" />
                  <div className="gen-count-body">
                    <label className="gen-count-label" htmlFor="gen-table-count">表格题</label>
                    <p className="gen-count-desc">从知识库参数表直接提取，零幻觉风险</p>
                  </div>
                  <input
                    id="gen-table-count" type="number" min={0} max={50}
                    className="gen-count-input"
                    value={genTableCount}
                    disabled={generating}
                    onChange={(e) => setGenTableCount(Math.max(0, Math.min(50, Number(e.target.value) || 0)))}
                  />
                </div>
                <div className="gen-count-card">
                  <span className="gen-count-dot dot-clause" />
                  <div className="gen-count-body">
                    <label className="gen-count-label" htmlFor="gen-clause-count">条款题</label>
                    <p className="gen-count-desc">模型照条款原文出题，答案摘录原文</p>
                  </div>
                  <input
                    id="gen-clause-count" type="number" min={0} max={50}
                    className="gen-count-input"
                    value={genClauseCount}
                    disabled={generating}
                    onChange={(e) => setGenClauseCount(Math.max(0, Math.min(50, Number(e.target.value) || 0)))}
                  />
                </div>
                <div className="gen-count-card">
                  <span className="gen-count-dot dot-broad" />
                  <div className="gen-count-body">
                    <label
                      className="gen-count-label" htmlFor="gen-broad-count"
                      title="额外生成的广泛题：由上面已通过质检的同组基础题（表格/条款）自动融合而成，问题更泛化、答案合并，并保留子问题溯源；用于评测重召回、松判定的综合作答能力"
                    >广泛题</label>
                    <p className="gen-count-desc">由同组基础题自动融合，覆盖综合能力</p>
                  </div>
                  <input
                    id="gen-broad-count" type="number" min={0} max={50}
                    className="gen-count-input"
                    value={genBroadCount}
                    disabled={generating}
                    onChange={(e) => setGenBroadCount(Math.max(0, Math.min(50, Number(e.target.value) || 0)))}
                  />
                </div>
                <label
                  className="gen-tag-toggle"
                  title="关闭后问题不携带【标准编号】标号，并自动过滤跨标准歧义题，保证问题与答案唯一正确"
                >
                  <span className="settings-toggle">
                    <input
                      type="checkbox"
                      checked={genWithStdTag}
                      disabled={generating}
                      onChange={(e) => setGenWithStdTag(e.target.checked)}
                    />
                    <span className="settings-toggle-slider" />
                  </span>
                  <span className="gen-tag-label">问题带标准标号</span>
                </label>
                <button className="eval-start-btn gen-start-btn" onClick={handleGenerate}>
                  {generating ? `停止生成 (${genProgress}/${genTotal})` : '开始生成'}
                </button>
              </div>
              {genHistory.length > 0 && (
                <div className="gen-history">
                  <button
                    className="gen-history-toggle"
                    onClick={() => setGenHistoryOpen((v) => !v)}
                  >
                    <span className={`gen-history-arrow${genHistoryOpen ? ' open' : ''}`} aria-hidden="true" />
                    生成历史
                    <span className="gen-history-count-badge">{genHistory.length}</span>
                  </button>
                  {genHistoryOpen && (
                    <>
                      <div className="gen-history-toolbar">
                        <label className="gen-select-all">
                          <input
                            type="checkbox"
                            checked={checkedGenIds.length > 0 && checkedGenIds.length === genHistory.length}
                            disabled={generating}
                            onChange={(e) => setCheckedGenIds(e.target.checked ? genHistory.map((s) => s.id) : [])}
                          />
                          全选
                        </label>
                        <button
                          className="gen-batch-delete-btn"
                          disabled={checkedGenIds.length === 0 || generating}
                          onClick={() => handleBatchDeleteGen()}
                        >
                          删除选中（{checkedGenIds.length}）
                        </button>
                      </div>
                      <div className="gen-history-list">
                        {genHistory.map((s) => (
                          <div
                            key={s.id}
                            className={`gen-history-card${selectedGenId === s.id ? ' active' : ''}`}
                            onClick={() => !generating && handleViewGen(s.id)}
                          >
                            <div className="gen-history-card-top">
                              <input
                                type="checkbox"
                                className="gen-check"
                                checked={checkedGenIds.includes(s.id)}
                                disabled={generating}
                                onClick={(e) => e.stopPropagation()}
                                onChange={(e) => setCheckedGenIds((prev) =>
                                  e.target.checked ? [...prev, s.id] : prev.filter((x) => x !== s.id)
                                )}
                              />
                              {editingGenId === s.id ? (
                                <input
                                  className="gen-history-name-input"
                                  value={editingGenName}
                                  autoFocus
                                  disabled={generating}
                                  onClick={(e) => e.stopPropagation()}
                                  onChange={(e) => setEditingGenName(e.target.value)}
                                  onKeyDown={(e) => {
                                    if (e.key === 'Enter') { e.preventDefault(); handleRenameGen(s.id); }
                                    else if (e.key === 'Escape') { setEditingGenId(''); setEditingGenName(''); }
                                  }}
                                  onBlur={() => handleRenameGen(s.id)}
                                />
                              ) : (
                                <span className="gen-history-name">{s.name}</span>
                              )}
                              <button
                                className="gen-rename-btn"
                                disabled={generating}
                                title="重命名"
                                onClick={(e) => { e.stopPropagation(); startRenameGen(s.id, s.name); }}
                              >重命名</button>
                            </div>
                            <div className="gen-history-card-counts">
                              {s.table_count > 0 && <span className="gen-count-chip">表格 {s.table_count}</span>}
                              {s.clause_count > 0 && <span className="gen-count-chip">条款 {s.clause_count}</span>}
                              {(s.broad_count ?? 0) > 0 && <span className="gen-count-chip">广泛 {s.broad_count}</span>}
                              {(s.discarded_count ?? 0) > 0 && <span className="gen-count-chip">丢弃 {s.discarded_count}</span>}
                              <span className="gen-history-date">{s.created_at ? formatDate(s.created_at) : ''}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                </div>
              )}
              <p className="eval-hint">表格题从知识库参数表直接提取（零幻觉风险）；条款题由模型照条款原文出题，答案摘录自原文。关闭「问题带标准标号」后，问题不带【标准编号】，自动排除跨标准歧义题。广泛题模式按「品类×属性」抽样出综合题，不给标准答案、仅记录预期来源，用于测试检索覆盖</p>
              {genError && <p className="eval-error">{genError}</p>}
              {genWarning && <p className="eval-warning">{genWarning}</p>}
              {genNote && !genError && <p className="eval-hint">{genNote}</p>}
              {(generating || genProgress > 0) && (
                <div className="eval-progress-wrap">
                  <div className="eval-progress-bar" style={{ width: `${genTotal > 0 ? Math.round((genProgress / genTotal) * 100) : 0}%` }} />
                  <span className="eval-progress-text">{genTotal > 0 ? Math.round((genProgress / genTotal) * 100) : 0}%</span>
                </div>
              )}
              {genCases.length === 0 && !generating ? (
                <div className="eval-empty">
                  <span className="empty-state">
                    设置上方数量后点击「开始生成」<br />
                    将从知识库自动生成测试用例
                  </span>
                </div>
              ) : (
                <>
                  {genCases.length > 0 && (
                    <div className="gen-actions">
                      <div className="gen-actions-left">
                        <button className="gen-action-btn" onClick={handleDownloadGen} disabled={!genMarkdown || generating}>下载 Markdown</button>
                        <button className="gen-action-btn" onClick={handleImportGen} disabled={generating}>导入评测</button>
                      </div>
                      <input
                        className="gen-search-input"
                        type="text"
                        placeholder="搜索问题/答案/来源…"
                        value={genSearch}
                        onChange={(e) => setGenSearch(e.target.value)}
                      />
                      <div className="gen-stats">
                        <span className="gen-stat-chip gen-stat-table">表格 {genCases.filter((c) => c.case_type === 'table').length}</span>
                        <span className="gen-stat-chip gen-stat-clause">条款 {genCases.filter((c) => c.case_type === 'clause').length}</span>
                        <span className="gen-stat-chip gen-stat-broad">广泛 {genCases.filter((c) => c.case_type === 'broad').length}</span>
                        <span className="gen-stat-total">共 {genCases.length} 条</span>
                      </div>
                    </div>
                  )}
                  <div className="eval-table-wrap">
                    <table className="eval-table">
                      <thead>
                        <tr>
                          <th style={{ width: 40 }}>#</th>
                          <th style={{ width: 60 }}>类型</th>
                          <th style={{ width: '30%' }}>问题</th>
                          <th style={{ width: '30%' }}>标准答案</th>
                          <th>来源</th>
                        </tr>
                      </thead>
                      <tbody>
                        {genCases
                          .filter((c) => {
                            if (!genSearch.trim()) return true;
                            const kw = genSearch.trim().toLowerCase();
                            return (
                              (c.query || '').toLowerCase().includes(kw) ||
                              (c.gold || '').toLowerCase().includes(kw) ||
                              (c.source || '').toLowerCase().includes(kw) ||
                              (c.source_refs?.join('；') || '').toLowerCase().includes(kw)
                            );
                          })
                          .map((c, i) => (
                          <tr key={i} className="eval-row">
                            <td className="cell-center">{i + 1}</td>
                            <td className="cell-center">
                              <span className={`gen-type-chip gen-type-${c.case_type}`}>
                                {c.case_type === 'table' ? '表格' : c.case_type === 'broad' ? '广泛' : '条款'}
                              </span>
                            </td>
                            <td className="cell-query">{stripHtml(c.query)}</td>
                            <td className="cell-text">
                              {c.case_type === 'broad'
                                ? stripHtml(c.gold || (c.expected_sources?.length ? `预期来源：${c.expected_sources.join('；')}` : '（无标准答案）'))
                                : stripHtml(c.gold)}
                            </td>
                            <td className="cell-text">{stripHtml(c.source || c.source_refs?.join('；'))}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
