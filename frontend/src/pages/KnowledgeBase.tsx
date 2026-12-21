import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { applyKbRegistry, initKbStore, setCurrentKbId, useCurrentKbId, useDefaultKbId } from '../kbStore';
import {
  type KBChunk,
  type WikiStatus,
  type WikiBatch,
  type WikiCard,
  buildMissingWiki,
  getWikiStatus,
  getWikiBatch,
  controlWikiBatch,
  getPublicProfileInfo,
  getWikiCard,
  type KBDocument,
  type KBMeta,
  type OssFileItem,
  type OssImportStatus,
  type BatchMoveStatus,
  type UploadBuildStatus,
  type BatchRebuildStatus,
  type ExtractPageImagesStatus,
  type RecallResult,
  type RouteItem,
  type KbEntry,
  type KbRegistryData,
  type KbSearchRef,
  getKbSearchRefs,
  setKbSearchRefs,
  listKbRegistry,
  createKbRegistry,
  renameKbRegistry,
  countKBDocuments,
  listAllKBDocCodes,
  deleteDocument,
  batchDeleteDocuments,
  renameDocumentCode,
  batchRebuildDocuments,
  markDocumentsCompleted,
  getBatchRebuildStatus,
    pauseBatchRebuild,
    resumeBatchRebuild,
    terminateBatchRebuild,
  extractPageImages,
  getExtractPageImagesStatus,
  pauseExtractPageImages,
  resumeExtractPageImages,
  cancelExtractPageImages,
  downloadDocument,
  moveDocument,
  batchMoveDocuments,
  movePrecheck,
  refMoveDocuments,
  refRemoveDocuments,
  setDocCategory,
  type DocCategory,
  listDocCategories,
  createDocCategory,
  updateDocCategory,
  deleteDocCategory,
  type MoveMode,
  getBatchMoveStatus,
  pauseBatchMove,
  resumeBatchMove,
  terminateBatchMove,
  editChunk,
  fullRebuild,
  getDocChunks,
  getKBMeta,
  getFullRebuildStatus,
  getFullRebuildProgress,
  pauseFullRebuild,
  resumeFullRebuild,
  terminateFullRebuild,
  getOssImportStatus,
  getUploadBuildStatus,
  resetUploadBuildStatus,
  importOssFiles,
  pauseOssImport,
  resumeOssImport,
  terminateOssImport,
  refreshOssUrls,
  listKBDocuments,
  listOssFiles,
  listOssFilesFromXlsx,
  exportOssEncryptedManifest,
  listRoutes,
  recallSearch,
  rebuildDocument,
  setSliceMethod,
  batchToggleDocuments,
  toggleDocument,
  uploadDocument,
  uploadDocumentFromUrl,
} from '../api';
import { getStoredUser, getToken } from '../auth';
import { useTheme } from '../hooks/useTheme';
import AppTopBar from '../components/AppTopBar';
import { IconBook, IconBolt, IconGear, IconWarning, IconCheck, IconClose, IconRefresh, IconDoc, IconChevronDown, IconArrowRight, IconDownload, IconTrash, IconEdit, IconUpload, IconFolder } from '../components/icons';

// 接入管理页对外展示的 API 服务地址（与当前访问域名保持一致）
const ACCESS_API_BASE = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:8000';

// 容器内部地址（可选：docker-compose / K8s 集群内服务间调用地址，
// 通过构建期环境变量 VITE_ACCESS_INTERNAL_BASE 配置；未配置时不展示）
const ACCESS_INTERNAL_BASE = (import.meta.env.VITE_ACCESS_INTERNAL_BASE as string | undefined) || '';

type Tab = 'docs' | 'search' | 'access';
type ParseStatus = 'completed' | 'failed' | 'pending' | 'building' | 'partial';

// ─── 文件类别注册表（动态类别）共享缓存 ─────────────────────────────────────
// 模块级单例缓存 + 订阅：主页面/各弹窗/管理条共用一份类别列表，避免逐组件重复请求；
// 管理员在管理弹窗 CRUD 后调用 refreshDocCategories() 广播，所有订阅者即时更新。
const BUILTIN_CAT_LABELS: Record<string, string> = { standard_files: '标准文件', brand_manual: '品牌手册' };
let _docCatsCache: DocCategory[] | null = null;
let _docCatsLoading: Promise<DocCategory[]> | null = null;
const _docCatsListeners = new Set<(cats: DocCategory[]) => void>();

function refreshDocCategories(): Promise<DocCategory[]> {
  if (_docCatsLoading) return _docCatsLoading;
  const token = getToken();
  if (!token) return Promise.resolve(_docCatsCache ?? []);
  _docCatsLoading = listDocCategories(token)
    .then((cats) => {
      _docCatsCache = cats;
      _docCatsListeners.forEach((l) => l(cats));
      return cats;
    })
    .finally(() => { _docCatsLoading = null; });
  return _docCatsLoading;
}

/** 订阅动态类别列表（首次挂载自动拉取；CRUD 后自动广播更新） */
function useDocCategories(): DocCategory[] {
  const [cats, setCats] = useState<DocCategory[]>(_docCatsCache ?? []);
  useEffect(() => {
    let on = true;
    const listener = (next: DocCategory[]) => { if (on) setCats(next); };
    _docCatsListeners.add(listener);
    if (_docCatsCache) setCats(_docCatsCache);
    else refreshDocCategories().catch(() => { /* 失败保留内置兜底展示 */ });
    return () => { on = false; _docCatsListeners.delete(listener); };
  }, []);
  return cats;
}

/** 类别 id → 展示名（读共享缓存；未加载/已删除回退内置名或 id 原文） */
function catLabel(id: string): string {
  const c = (id || '').trim();
  if (!c) return BUILTIN_CAT_LABELS.standard_files;
  const hit = (_docCatsCache ?? []).find((x) => x.id === c);
  return hit?.label || BUILTIN_CAT_LABELS[c] || c;
}

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { label: string; cls: string }> = {
    completed: { label: '完成', cls: 'status-ok' },
    failed:    { label: '失败', cls: 'status-fail' },
    partial:   { label: '基本完成', cls: 'status-partial' },
    building:  { label: '解析中', cls: 'status-building' },
    pending:   { label: '待解析', cls: 'status-pending' },
  };
  const { label, cls } = map[status] ?? { label: status, cls: 'status-pending' };
  return (
    <span className={`kbm-status ${cls}`}>
      {label}
      {status === 'building' && <span className="kbm-status-pulse" />}
    </span>
  );
}

function Toggle({ checked, onChange }: { checked: boolean; onChange: () => void }) {
  return (
    <button
      type="button"
      className={`kbm-toggle ${checked ? 'on' : 'off'}`}
      onClick={onChange}
      title={checked ? '已启用，点击禁用' : '已禁用，点击启用'}
    />
  );
}

// ─── 分块弹窗 ─────────────────────────────────────────────────────────────────
const WIKI_KIND_LABEL: Record<string, string> = {
  scope: '适用范围', material: '材质', use: '用途', exclude: '排除',
  attribute: '属性', alias: '别名', title: '标题',
};

function ChunksModal({
  code,
  token,
  sliceMethod,
  kbId,
  onClose,
}: {
  code: string;
  token: string;
  sliceMethod: string;
  kbId?: string;
  onClose: () => void;
}) {
  const [chunks, setChunks] = useState<KBChunk[]>([]);
  const [loading, setLoading] = useState(true);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState('');
  const [saving, setSaving] = useState(false);
  const [search, setSearch] = useState('');
  // 分块所属库分支：SimpleRAG → simple（细粒度向量库），否则 main（多级索引 page_index）
  const branch = sliceMethod === 'SimpleRAG' ? 'simple' : 'main';

  useEffect(() => {
    getDocChunks(token, code, branch, kbId)
      .then(setChunks)
      .catch(() => setChunks([]))
      .finally(() => setLoading(false));
  }, [token, code, branch, kbId]);

  // Wiki 卡片检查：置顶展示于分块弹窗（所有登录用户可读；未构建/失败如实提示，不阻断分块查看）
  const [wikiCard, setWikiCard] = useState<WikiCard | null>(null);
  const [wikiState, setWikiState] = useState<'loading' | 'ready' | 'missing' | 'error'>('loading');
  const [wikiError, setWikiError] = useState('');
  const [wikiOpen, setWikiOpen] = useState(true);

  useEffect(() => {
    if (!kbId) { setWikiState('missing'); setWikiCard(null); return; }
    const controller = new AbortController();
    setWikiState('loading');
    setWikiCard(null);
    setWikiError('');
    getWikiCard(token, kbId, code, controller.signal)
      .then((card) => { setWikiCard(card); setWikiState('ready'); })
      .catch((err) => {
        if (controller.signal.aborted) return;
        const message = err instanceof Error ? err.message : '获取 Wiki 卡片失败';
        if (message.includes('wiki_card_not_found')) setWikiState('missing');
        else { setWikiState('error'); setWikiError(message); }
      });
    return () => controller.abort();
  }, [token, code, kbId]);

  const filtered = search
    ? chunks.filter(
        (c) =>
          c.chunk_id.toLowerCase().includes(search.toLowerCase()) ||
          c.title.toLowerCase().includes(search.toLowerCase()) ||
          c.text.toLowerCase().includes(search.toLowerCase()),
      )
    : chunks;

  async function handleSave(chunk: KBChunk) {
    setSaving(true);
    try {
      await editChunk(token, code, chunk.chunk_id, editText, kbId, branch);
      setChunks((prev) =>
        prev.map((c) => (c.chunk_id === chunk.chunk_id ? { ...c, text: editText } : c)),
      );
      setEditingId(null);
    } catch (e) {
      alert(e instanceof Error ? e.message : '保存失败');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="kbm-overlay" onClick={onClose}>
      <div className="kbm-modal kbm-modal-lg" onClick={(e) => e.stopPropagation()}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">
            {code} — 分块列表（共 {chunks.length} 块）
          </span>
          <button className="kbm-modal-close" onClick={onClose}><IconClose size={18} /></button>
        </div>
        <div className="kbm-modal-search">
          <input
            placeholder="搜索分块 ID / 标题 / 内容..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          {search && <button onClick={() => setSearch('')}>×</button>}
        </div>
        {/* Wiki 卡片检查入口：置顶于分块列表之上（文件适用性导航，不作为属性事实来源） */}
        <div className="kbm-wiki-card">
          <div className="kbm-wiki-head" onClick={() => setWikiOpen((v) => !v)}>
            <span className="kbm-wiki-title">🧭 Wiki 卡片（文件导航）</span>
            {wikiState === 'loading' && <span className="kbm-wiki-badge">加载中…</span>}
            {wikiState === 'missing' && <span className="kbm-wiki-badge warn">未构建</span>}
            {wikiState === 'error' && <span className="kbm-wiki-badge warn">获取失败</span>}
            {wikiState === 'ready' && wikiCard && (
              <>
                <span className="kbm-wiki-badge ok">已发布</span>
                {wikiCard.review_required && <span className="kbm-wiki-badge warn">需复核</span>}
              </>
            )}
            <span className="kbm-wiki-fold">{wikiOpen ? '收起 ▲' : '展开 ▼'}</span>
          </div>
          {wikiOpen && (
            <div className="kbm-wiki-body">
              {wikiState === 'loading' && <div className="kbm-wiki-note">正在加载 Wiki 卡片…</div>}
              {wikiState === 'missing' && (
                <div className="kbm-wiki-note">该文件尚未发布 Wiki 卡片，管理员可在工具栏点击“构建 Wiki”补建（仅构建没有卡片的文件）。</div>
              )}
              {wikiState === 'error' && <div className="kbm-wiki-note">获取 Wiki 卡片失败：{wikiError}</div>}
              {wikiState === 'ready' && wikiCard && (
                <>
                  <div className="kbm-wiki-meta">
                    <span>{wikiCard.title || wikiCard.code}</span>
                    <span>版本 {wikiCard.revision.slice(0, 8)}</span>
                    <span>来源 {wikiCard.model === 'rules' ? '规则抽取' : `模型 ${wikiCard.model_display || wikiCard.model}`}</span>
                    {wikiCard.source_file && <span>{wikiCard.source_file}</span>}
                  </div>
                  {wikiCard.quality_warnings.length > 0 && (
                    <div className="kbm-wiki-warnings">
                      {wikiCard.quality_warnings.map((w, i) => <span key={i} className="kbm-wiki-badge warn">{w}</span>)}
                    </div>
                  )}
                  {[...wikiCard.overrides.map((a) => ({ ...a, manual: true })),
                    ...wikiCard.automatic.map((a) => ({ ...a, manual: false }))].map((ann, i) => (
                    <div key={i} className="kbm-wiki-ann">
                      <span className="kbm-wiki-ann-kind">{WIKI_KIND_LABEL[ann.kind] ?? ann.kind}{ann.manual ? ' · 人工' : ''}</span>
                      <span className="kbm-wiki-ann-text">{ann.text}</span>
                      <span className="kbm-wiki-ann-ev">{ann.evidence_ids.join(' / ')}</span>
                    </div>
                  ))}
                  {wikiCard.evidence.length > 0 && (
                    <details className="kbm-wiki-evidence">
                      <summary>原文证据指针（{wikiCard.evidence.length}）</summary>
                      {wikiCard.evidence.map((ev) => (
                        <div key={ev.id} className="kbm-wiki-ev-item">
                          <div className="kbm-wiki-ev-meta">
                            <span className="kbm-chunk-id">{ev.id}</span>
                            <span>{ev.kind === 'table' ? '表格' : '条款'} {ev.ref}</span>
                            {ev.title && <span>{ev.title}</span>}
                            <span>{ev.page_label ? `印刷页${ev.page_label}` : `p.${ev.page_num}`}</span>
                          </div>
                          <pre className="kbm-chunk-text">{ev.quote}</pre>
                        </div>
                      ))}
                    </details>
                  )}
                  <div className="kbm-wiki-note">Wiki 仅用于文件适用性与原文导航，属性取值以下方原文分块为准。</div>
                </>
              )}
            </div>
          )}
        </div>
        <div className="kbm-modal-body">
          {loading ? (
            <div className="kbm-empty">加载中...</div>
          ) : filtered.length === 0 ? (
            <div className="kbm-empty">暂无分块</div>
          ) : (
            filtered.map((chunk) => (
              <div key={chunk.chunk_id} className="kbm-chunk-item">
                <div className="kbm-chunk-meta">
                  <span className={`kbm-chunk-type ${chunk.chunk_type}`}>{chunk.chunk_type === 'figure' ? '图片' : chunk.chunk_type === 'clause' ? '条款' : chunk.chunk_type === 'table' ? '表格' : chunk.chunk_type}</span>
                  <span className="kbm-chunk-id">{chunk.chunk_id}</span>
                  <span className="kbm-chunk-title">{chunk.title}</span>
                  <span className="kbm-chunk-page">
                    {chunk.page_label ? `印刷页${chunk.page_label}` : `p.${chunk.page_num}`}
                  </span>
                  {editingId !== chunk.chunk_id && !(branch === 'main' && chunk.chunk_type === 'table') && (
                    <button
                      className="kbm-action-btn"
                      onClick={() => { setEditingId(chunk.chunk_id); setEditText(chunk.text); }}
                    >
                      编辑
                    </button>
                  )}
                </div>
                {editingId === chunk.chunk_id ? (
                  <div className="kbm-chunk-edit">
                    <textarea
                      value={editText}
                      onChange={(e) => setEditText(e.target.value)}
                      rows={6}
                    />
                    <div className="kbm-chunk-edit-btns">
                      <button className="kbm-action-btn" onClick={() => handleSave(chunk)} disabled={saving}>
                        {saving ? '保存中...' : '保存'}
                      </button>
                      <button className="kbm-action-btn ghost" onClick={() => setEditingId(null)}>取消</button>
                    </div>
                  </div>
                ) : (
                  <pre className="kbm-chunk-text">{chunk.text}</pre>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

// ─── 设置弹窗 ─────────────────────────────────────────────────────────────────
function SettingsModal({
  doc,
  token,
  currentKb,
  onClose,
  onSaved,
}: {
  doc: KBDocument;
  token: string;
  currentKb: string;
  onClose: () => void;
  onSaved: (code: string, method: string, docCategory: string) => void;
}) {
  const [method, setMethod] = useState(doc.slice_method);
  // 文件类别标签：仅改标签不重建，与库类别解耦（迁移后保留原标签）；
  // 选项来自动态类别注册表（管理员可增删改），存量已删除类别回退 id 原文展示
  const categories = useDocCategories();
  const [category, setCategory] = useState<string>(doc.doc_category || 'standard_files');
  const [saving, setSaving] = useState(false);
  const catOptions = categories.some((c) => c.id === category) || !category
    ? categories
    : [...categories, { id: category, label: catLabel(category), builtin: false }];

  async function handleSave() {
    setSaving(true);
    try {
      if (method !== doc.slice_method) {
        await setSliceMethod(token, doc.code, method);
      }
      if (category !== (doc.doc_category || 'standard_files')) {
        await setDocCategory(token, doc.code, category, currentKb);
      }
      onSaved(doc.code, method, category);
      onClose();
    } catch (e) {
      alert(e instanceof Error ? e.message : '设置失败');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="kbm-overlay" onClick={onClose}>
      <div className="kbm-modal" onClick={(e) => e.stopPropagation()}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">文档设置 — {doc.source_file}</span>
          <button className="kbm-modal-close" onClick={onClose}><IconClose size={18} /></button>
        </div>
        <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
          <div className="kbm-settings-field">
            <label className="kbm-settings-label">切片方法</label>
            <div className="kbm-settings-radio-group">
              {['HrRAG', 'SimpleRAG'].map((m) => (
                <label key={m} className={`kbm-radio-item ${method === m ? 'active' : ''}`}>
                  <input
                    type="radio"
                    name="slice_method"
                    value={m}
                    checked={method === m}
                    onChange={() => setMethod(m)}
                  />
                  <span className="kbm-radio-label">{m}</span>
                  <span className="kbm-radio-desc">
                    {m === 'HrRAG'
                      ? '多级索引策略：按标准文档结构（条款+表格）精准切块'
                      : '简单 RAG 策略：按自然段落切块，适合通用文档'}
                  </span>
                </label>
              ))}
            </div>
          </div>
          <div className="kbm-settings-field" style={{ marginTop: 16 }}>
            <label className="kbm-settings-label">文件类别（类型标签）</label>
            <div className="kbm-settings-radio-group">
              {catOptions.map((c) => (
                <label key={c.id} className={`kbm-radio-item ${category === c.id ? 'active' : ''}`}>
                  <input
                    type="radio"
                    name="doc_category"
                    value={c.id}
                    checked={category === c.id}
                    onChange={() => setCategory(c.id)}
                  />
                  <span className="kbm-radio-label">{c.label}</span>
                  <span className="kbm-radio-desc">
                    {c.id === 'standard_files'
                      ? '国标条款等标准类文件'
                      : c.id === 'brand_manual'
                        ? '品牌产品手册类文件'
                        : '自定义类别（解析按标准条款切块）'}
                  </span>
                </label>
              ))}
            </div>
            <div className="kbm-radio-desc" style={{ marginTop: 6 }}>
              仅更改类型标签，不重新解析、不重建，保存后立即生效。
            </div>
          </div>
        </div>
        <div className="kbm-modal-footer">
          <button className="kbm-action-btn ghost" onClick={onClose}>取消</button>
          <button className="kbm-action-btn primary" onClick={handleSave} disabled={saving}>
            {saving ? '保存中...' : '保存'}
          </button>
        </div>
      </div>
    </div>
  );
}

// ─── 迁移/复制文档弹窗 ────────────────────────────────────────────────────────
function MoveModal({ doc, token, kbList, currentKb, onClose, onMoved }: {
  doc: KBDocument;
  token: string;
  kbList: KbEntry[];
  currentKb: string;
  onClose: () => void;
  onMoved: (mode: MoveMode) => void;
}) {
  // 源库：会话级选择可能为空（跟随默认库），再退注册表 active 标记兜底
  const srcId = currentKb || kbList.find((k) => k.active)?.id || '';
  // 目标库候选：排除源库（不能迁移到自身）
  const candidates = kbList.filter((k) => k.id !== srcId);
  const [targetKb, setTargetKb] = useState<string>(candidates[0]?.id ?? '');
  // 候选集变化（注册表延迟加载/源库解析变化）时防御性纠正，保证 targetKb 指向有效候选
  useEffect(() => {
    if (!candidates.some((k) => k.id === targetKb)) {
      setTargetKb(candidates[0]?.id ?? '');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kbList, srcId]);
  const [moving, setMoving] = useState(false);
  const [warn, setWarn] = useState<string[]>([]);
  // 迁移方式：ref=引用迁移（默认，零搬运登记检索路由）/ physical=物理迁移（数据副本）
  const [kind, setKind] = useState<'ref' | 'physical'>('ref');
  // 迁移模式：move=整体迁移（源库移除）/ copy=复制（源库保留）
  const [mode, setMode] = useState<MoveMode>('move');
  // 冲突预检查：仅「编号一致且文件类别一致」才判定为重复文件；有冲突时由用户选择跳过/覆盖
  const [conflicts, setConflicts] = useState<string[]>([]);
  const [conflictPolicy, setConflictPolicy] = useState<'skip' | 'overwrite'>('skip');
  const [prechecking, setPrechecking] = useState(false);

  // 目标库变化时预检查重复文件（仅物理迁移；引用迁移重复自动跳过，无需预检）
  useEffect(() => {
    if (!targetKb || !srcId || kind === 'ref') { setConflicts([]); return; }
    let alive = true;
    setPrechecking(true);
    movePrecheck(token, [doc.code], srcId, targetKb)
      .then((r) => { if (alive) setConflicts(r.conflicts || []); })
      .catch(() => { if (alive) setConflicts([]); })
      .finally(() => { if (alive) setPrechecking(false); });
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetKb, srcId, doc.code, kind]);

  const srcKb = kbList.find((k) => k.id === srcId);
  const dstKb = kbList.find((k) => k.id === targetKb);
  const sameEmbed = !!srcKb && !!dstKb && srcKb.embed_display === dstKb.embed_display;
  // 迁移一律为「平移」：搬运现有切块与向量、只改归属，切块内容与标准号不变，不重新解析。
  // 库类别不同（如 品牌手册 → 全品类）同样平移；仅 Embedding 是否兼容决定向量原样搬运还是重嵌入。
  const directMove = sameEmbed;
  const hasConflict = conflicts.length > 0;

  async function handleMove() {
    if (!targetKb) { alert('请选择目标知识库'); return; }
    if (kind === 'ref') {
      if (!confirm(`确认将「${doc.source_file}」引用到「${dstKb?.name || targetKb}」？\n（引用迁移：秒级完成、零搬运，源库文档保留；检索目标库时自动召回该文档）`)) return;
      setMoving(true);
      try {
        const r = await refMoveDocuments(token, [doc.code], srcId, targetKb);
        onMoved('copy');  // 引用语义同 copy：源库保留，刷新列表而非乐观删除
        alert(r.added
          ? `已引用「${doc.code}」到目标库（源库数据保留）。`
          : `未引用：${r.skipped_reasons[doc.code] || '已被引用或重复'}`);
        onClose();
      } catch (e) {
        alert(e instanceof Error ? e.message : '引用迁移失败');
      } finally {
        setMoving(false);
      }
      return;
    }
    const verb = mode === 'copy' ? '复制' : '迁移';
    let confirmMsg = `确认将「${doc.source_file}」${verb}到「${dstKb?.name || targetKb}」？`;
    if (mode === 'copy') confirmMsg += '\n（复制模式：源库文档将保留）';
    if (hasConflict) confirmMsg += `\n目标库已存在同编号且同类别的重复文档，将按「${conflictPolicy === 'overwrite' ? '覆盖' : '跳过'}」处理。`;
    if (!confirm(confirmMsg)) return;
    setMoving(true);
    setWarn([]);
    try {
      const res = await moveDocument(token, doc.code, srcId, targetKb, mode,
        hasConflict ? conflictPolicy : 'fail');
      if (res.skipped) {
        alert(`目标库已存在同编号且同类别的重复文档，「${doc.code}」已跳过。`);
        onClose();
        return;
      }
      if (res.warnings && res.warnings.length) setWarn(res.warnings);
      onMoved(mode);
      const notes: string[] = [];
      if (res.warnings && res.warnings.length) {
        notes.push(`告警：${res.warnings.join('；')}`);
      }
      if (notes.length) alert(`${mode === 'copy' ? '复制' : '平移'}完成（切块内容与标准号不变）。\n${notes.join('\n')}`);
      onClose();
    } catch (e) {
      alert(e instanceof Error ? e.message : (mode === 'copy' ? '复制失败' : '迁移失败'));
    } finally {
      setMoving(false);
    }
  }

  return (
    <div className="kbm-overlay" onClick={onClose}>
      <div className="kbm-modal" onClick={(e) => e.stopPropagation()}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">
            <IconArrowRight size={16} /> 迁移/复制文档 — {doc.source_file}
          </span>
          <button className="kbm-modal-close" onClick={onClose}><IconClose size={18} /></button>
        </div>
        <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
          <div className="kbm-settings-field">
            <label className="kbm-settings-label">迁移方式</label>
            <div className="kbm-settings-radio-group">
              <label className={`kbm-radio-item ${kind === 'ref' ? 'active' : ''}`}>
                <input type="radio" name="move_kind" checked={kind === 'ref'} onChange={() => setKind('ref')} disabled={moving} />
                <span className="kbm-radio-label">引用迁移（推荐）</span>
                <span className="kbm-radio-desc">秒级完成 · 零搬运 · 源库保留；检索目标库时自动召回源库内容</span>
              </label>
              <label className={`kbm-radio-item ${kind === 'physical' ? 'active' : ''}`}>
                <input type="radio" name="move_kind" checked={kind === 'physical'} onChange={() => setKind('physical')} disabled={moving} />
                <span className="kbm-radio-label">物理迁移</span>
                <span className="kbm-radio-desc">搬运向量与分块数据到目标库（独立副本）</span>
              </label>
            </div>
          </div>
          {kind === 'physical' && (
          <div className="kbm-settings-field" style={{ marginTop: 16 }}>
            <label className="kbm-settings-label">物理迁移模式</label>
            <div className="kbm-settings-radio-group">
              <label className={`kbm-radio-item ${mode === 'move' ? 'active' : ''}`}>
                <input type="radio" name="move_mode" checked={mode === 'move'} onChange={() => setMode('move')} disabled={moving} />
                <span className="kbm-radio-label">整体迁移</span>
                <span className="kbm-radio-desc">搬运到目标库后从源库移除</span>
              </label>
              <label className={`kbm-radio-item ${mode === 'copy' ? 'active' : ''}`}>
                <input type="radio" name="move_mode" checked={mode === 'copy'} onChange={() => setMode('copy')} disabled={moving} />
                <span className="kbm-radio-label">复制</span>
                <span className="kbm-radio-desc">目标库新建副本，源库文档完整保留</span>
              </label>
            </div>
          </div>
          )}
          <div className="kbm-settings-field" style={{ marginTop: 16 }}>
            <label className="kbm-settings-label">目标知识库</label>
            {candidates.length === 0 ? (
              <div className="kbm-radio-desc">暂无其他知识库可迁移，请先在「知识库管理」创建。</div>
            ) : (
              <select
                className="kbr-input"
                value={targetKb}
                onChange={(e) => setTargetKb(e.target.value)}
                disabled={moving}
              >
                {candidates.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.name}（{k.id}）{k.category && k.category !== 'standard_files' ? ` · ${catLabel(k.category)}` : ''}
                  </option>
                ))}
              </select>
            )}
            <div className="kbm-radio-desc" style={{ marginTop: 10 }}>
              {kind === 'ref'
                ? '✓ 引用：不搬运任何数据，仅在目标库登记检索路由；问答时按源库 Embedding 模型自动召回，源库更新即时可见。'
                : directMove
                  ? '✓ 平移：直接搬运向量与分块到目标库，只改归属，切块内容与标准号保持不变（秒级完成，不重新解析）。'
                  : '⚠ 两库 Embedding 模型不同：将用原切块文本在目标库重新嵌入向量（不重新解析 PDF，切块内容与标准号不变，耗时稍长）。'}
            </div>
            {kind === 'physical' && prechecking && (
              <div className="kbm-radio-desc" style={{ marginTop: 8 }}>正在检查目标库是否存在重复文件…</div>
            )}
            {kind === 'physical' && hasConflict && (
              <div style={{
                marginTop: 12, padding: '10px 12px', background: '#fffbeb',
                border: '1px solid #fcd34d', borderRadius: 8, fontSize: 12.5,
              }}>
                <div style={{ fontWeight: 600, color: '#b45309', marginBottom: 6 }}>
                  ⚠ 目标库已存在同编号且同类别的重复文档：{conflicts.join('、')}
                </div>
                <div style={{ fontSize: 11.5, color: '#92400e', marginBottom: 6 }}>
                  仅编号与文件类别均一致才判定为重复；同编号但类别不同的文档不算重复，将直接迁移替换。
                </div>
                <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                    <input type="radio" name="conflict_policy" checked={conflictPolicy === 'skip'} onChange={() => setConflictPolicy('skip')} disabled={moving} />
                    跳过（保留目标库已有文档）
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                    <input type="radio" name="conflict_policy" checked={conflictPolicy === 'overwrite'} onChange={() => setConflictPolicy('overwrite')} disabled={moving} />
                    覆盖（删除目标库旧文档，以本次为准）
                  </label>
                </div>
              </div>
            )}
            {warn.length > 0 && (
              <div className="kbm-radio-desc" style={{ marginTop: 8, color: 'var(--orange)' }}>
                告警：{warn.join('；')}
              </div>
            )}
          </div>
        </div>
        <div className="kbm-modal-footer">
          <button className="kbm-action-btn ghost" onClick={onClose} disabled={moving}>取消</button>
          <button
            className="kbm-action-btn primary"
            onClick={handleMove}
            disabled={moving || candidates.length === 0}
          >
            <IconArrowRight size={15} /> {moving ? (kind === 'ref' ? '引用中...' : mode === 'copy' ? '复制中...' : '迁移中...') : (kind === 'ref' ? '确认引用' : mode === 'copy' ? '确认复制' : '确认迁移')}
          </button>
        </div>
      </div>
    </div>
  );
}

// ─── 批量迁移/复制弹窗 ────────────────────────────────────────────────────────
function BatchMoveModal({ codes, token, kbList, currentKb, onClose, onMoved }: {
  codes: string[];
  token: string;
  kbList: KbEntry[];
  currentKb: string;
  onClose: () => void;
  onMoved: (movedCodes: string[], rebuildTriggered: boolean, mode: MoveMode) => void;
}) {
  // 源库：会话级选择可能为空（跟随默认库），再退注册表 active 标记兜底
  const srcId = currentKb || kbList.find((k) => k.active)?.id || '';
  // 目标库候选：排除源库（不能迁移到自身）
  const candidates = kbList.filter((k) => k.id !== srcId);
  const [targetKb, setTargetKb] = useState<string>(candidates[0]?.id ?? '');
  useEffect(() => {
    if (!candidates.some((k) => k.id === targetKb)) {
      setTargetKb(candidates[0]?.id ?? '');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kbList, srcId]);
  const [moving, setMoving] = useState(false);
  // 迁移方式：ref=引用迁移（默认，零搬运登记检索路由）/ physical=物理迁移（数据副本）
  const [kind, setKind] = useState<'ref' | 'physical'>('ref');
  const [status, setStatus] = useState<BatchMoveStatus | null>(null);
  const [msg, setMsg] = useState('');
  const pollRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const movedReported = useRef(false);  // 保证 onMoved 仅回调一次（列表乐观更新）
  // 迁移模式：move=整体迁移（源库移除）/ copy=复制（源库保留）
  const [mode, setMode] = useState<MoveMode>('move');
  // 冲突预检查：仅「编号一致且文件类别一致」才判定为重复文件；有冲突时由用户选择跳过/覆盖
  const [conflicts, setConflicts] = useState<string[]>([]);
  const [conflictPolicy, setConflictPolicy] = useState<'skip' | 'overwrite'>('skip');
  const [prechecking, setPrechecking] = useState(false);
  const codesKey = codes.join('|');

  // 目标库/所选文档变化时预检查重复文件（仅物理迁移；引用迁移重复自动跳过）
  useEffect(() => {
    if (!targetKb || !srcId || codes.length === 0 || kind === 'ref') { setConflicts([]); return; }
    let alive = true;
    setPrechecking(true);
    movePrecheck(token, codes, srcId, targetKb)
      .then((r) => { if (alive) setConflicts(r.conflicts || []); })
      .catch(() => { if (alive) setConflicts([]); })
      .finally(() => { if (alive) setPrechecking(false); });
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetKb, srcId, codesKey, kind]);

  // 组件卸载时停止轮询
  useEffect(() => {
    return () => { if (pollRef.current) clearTimeout(pollRef.current); };
  }, []);

  // 打开弹窗时：若后台已有迁移进行中，恢复进度视图并继续轮询
  useEffect(() => {
    let alive = true;
    getBatchMoveStatus(token)
      .then((st) => {
        if (!alive) return;
        if (st.running) {
          setMoving(true);
          setStatus(st);
          pollStatus();
        }
      })
      .catch(() => {});
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const srcKb = kbList.find((k) => k.id === srcId);
  const dstKb = kbList.find((k) => k.id === targetKb);
  const sameEmbed = !!srcKb && !!dstKb && srcKb.embed_display === dstKb.embed_display;
  // 迁移一律为「平移」：只改归属、搬运切块与向量，切块内容与标准号不变，不重新解析。
  const directMove = sameEmbed;
  const hasConflict = conflicts.length > 0;

  function reportMoved(st: BatchMoveStatus) {
    if (movedReported.current) return;
    movedReported.current = true;
    onMoved(st.moved || [], !!st.rebuild_triggered, st.mode || 'move');
  }

  function pollStatus() {
    getBatchMoveStatus(token)
      .then((st) => {
        setStatus(st);
        if (st.running) {
          pollRef.current = setTimeout(pollStatus, 1200);
        } else {
          setMoving(false);
          reportMoved(st);
          const verb = (st.mode || 'move') === 'copy' ? '复制' : '迁移';
          const notes: string[] = [];
          notes.push(`成功${verb} ${st.done} 个${st.failed ? `，失败 ${st.failed} 个` : ''}${st.skipped ? `，跳过 ${st.skipped} 个（目标库已存在）` : ''}。`);
          if (st.cancelled) notes.push('（已终止，未处理文档保留在源库）');
          if (st.warnings && st.warnings.length) notes.push(`告警：${st.warnings.join('；')}`);
          setMsg(notes.join(' '));
        }
      })
      .catch(() => {
        pollRef.current = setTimeout(pollStatus, 3000);
      });
  }

  async function handleMove() {
    if (!targetKb) { alert('请选择目标知识库'); return; }
    if (kind === 'ref') {
      if (!confirm(`确认将所选 ${codes.length} 个文档引用到「${dstKb?.name || targetKb}」？\n（引用迁移：秒级完成、零搬运，源库文档全部保留）`)) return;
      setMoving(true);
      setMsg('');
      try {
        const r = await refMoveDocuments(token, codes, srcId, targetKb);
        onMoved([], false, 'copy');  // 引用语义同 copy：源库保留，刷新列表
        setMsg(`已引用 ${r.added} 个文档${r.skipped ? `，跳过 ${r.skipped} 个（已被引用或重复）` : ''}。`);
      } catch (e) {
        setMsg(e instanceof Error ? e.message : '引用迁移失败');
      } finally {
        setMoving(false);
      }
      return;
    }
    const verb = mode === 'copy' ? '复制' : '迁移';
    let confirmMsg = `确认将所选 ${codes.length} 个文档${verb}到「${dstKb?.name || targetKb}」？`;
    if (mode === 'copy') confirmMsg += '\n（复制模式：源库文档将保留）';
    if (hasConflict) confirmMsg += `\n目标库已存在 ${conflicts.length} 个同编号且同类别的重复文档，将按「${conflictPolicy === 'overwrite' ? '覆盖' : '跳过'}」处理。`;
    if (!confirm(confirmMsg)) return;
    setMoving(true);
    setMsg('');
    movedReported.current = false;
    try {
      await batchMoveDocuments(token, codes, srcId, targetKb, mode,
        hasConflict ? conflictPolicy : 'fail');
      pollStatus();
    } catch (e) {
      setMoving(false);
      setMsg(e instanceof Error ? e.message : '批量迁移请求失败');
    }
  }

  async function handlePause() {
    try { setStatus(await pauseBatchMove(token)); }
    catch (e) { setMsg(e instanceof Error ? e.message : '暂停失败'); }
  }

  async function handleResume() {
    try { setStatus(await resumeBatchMove(token)); }
    catch (e) { setMsg(e instanceof Error ? e.message : '继续失败'); }
  }

  async function handleTerminate() {
    const processed = status ? status.done + status.failed + (status.skipped || 0) : 0;
    if (!confirm(`确定终止迁移吗？处理完当前文档后即停止，已处理的 ${processed} 个文档会保留，未处理的将不再迁移。`)) return;
    try { setStatus(await terminateBatchMove(token)); setMsg('正在终止…处理完当前文档后停止'); }
    catch (e) { setMsg(e instanceof Error ? e.message : '终止失败'); }
  }

  const processed = status ? status.done + status.failed + (status.skipped || 0) : 0;
  const started = !!status;  // 已开始（进行中或已结束）→ 展示进度视图

  return (
    <div className="kbm-overlay" onClick={moving ? undefined : onClose}>
      <div className="kbm-modal" onClick={(e) => e.stopPropagation()}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">
            <IconArrowRight size={16} /> 批量迁移/复制 — 已选 {codes.length} 个文档
          </span>
          <button className="kbm-modal-close" onClick={onClose}><IconClose size={18} /></button>
        </div>
        <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
          {!started ? (
            <>
            <div className="kbm-settings-field">
              <label className="kbm-settings-label">迁移方式</label>
              <div className="kbm-settings-radio-group">
                <label className={`kbm-radio-item ${kind === 'ref' ? 'active' : ''}`}>
                  <input type="radio" name="batch_move_kind" checked={kind === 'ref'} onChange={() => setKind('ref')} disabled={moving} />
                  <span className="kbm-radio-label">引用迁移（推荐）</span>
                  <span className="kbm-radio-desc">秒级完成 · 零搬运 · 源库保留；检索目标库时自动召回源库内容</span>
                </label>
                <label className={`kbm-radio-item ${kind === 'physical' ? 'active' : ''}`}>
                  <input type="radio" name="batch_move_kind" checked={kind === 'physical'} onChange={() => setKind('physical')} disabled={moving} />
                  <span className="kbm-radio-label">物理迁移</span>
                  <span className="kbm-radio-desc">搬运向量与分块数据到目标库（独立副本）</span>
                </label>
              </div>
            </div>
            {kind === 'physical' && (
            <div className="kbm-settings-field" style={{ marginTop: 16 }}>
              <label className="kbm-settings-label">物理迁移模式</label>
              <div className="kbm-settings-radio-group">
                <label className={`kbm-radio-item ${mode === 'move' ? 'active' : ''}`}>
                  <input type="radio" name="batch_move_mode" checked={mode === 'move'} onChange={() => setMode('move')} disabled={moving} />
                  <span className="kbm-radio-label">整体迁移</span>
                  <span className="kbm-radio-desc">搬运到目标库后从源库移除</span>
                </label>
                <label className={`kbm-radio-item ${mode === 'copy' ? 'active' : ''}`}>
                  <input type="radio" name="batch_move_mode" checked={mode === 'copy'} onChange={() => setMode('copy')} disabled={moving} />
                  <span className="kbm-radio-label">复制</span>
                  <span className="kbm-radio-desc">目标库新建副本，源库文档完整保留</span>
                </label>
              </div>
            </div>
            )}
            <div className="kbm-settings-field" style={{ marginTop: 16 }}>
              <label className="kbm-settings-label">目标知识库</label>
              {candidates.length === 0 ? (
                <div className="kbm-radio-desc">暂无其他知识库可迁移，请先在「知识库管理」创建。</div>
              ) : (
                <select
                  className="kbr-input"
                  value={targetKb}
                  onChange={(e) => setTargetKb(e.target.value)}
                  disabled={moving}
                >
                  {candidates.map((k) => (
                    <option key={k.id} value={k.id}>
                      {k.name}（{k.id}）{k.category && k.category !== 'standard_files' ? ` · ${catLabel(k.category)}` : ''}
                    </option>
                  ))}
                </select>
              )}
              <div className="kbm-radio-desc" style={{ marginTop: 10 }}>
                {kind === 'ref'
                  ? '✓ 引用：不搬运任何数据，仅在目标库登记检索路由；问答时按源库 Embedding 模型自动召回，源库更新即时可见。'
                  : directMove
                    ? '✓ 平移：直接搬运向量与分块到目标库，只改归属，切块内容与标准号保持不变（秒级完成，不重新解析）。'
                    : '⚠ 两库 Embedding 模型不同：将用原切块文本在目标库重新嵌入向量（不重新解析 PDF，切块内容与标准号不变，耗时稍长）。'}
              </div>
              {kind === 'physical' && prechecking && (
                <div className="kbm-radio-desc" style={{ marginTop: 8 }}>正在检查目标库是否存在重复文件…</div>
              )}
              {kind === 'physical' && hasConflict && (
                <div style={{
                  marginTop: 12, padding: '10px 12px', background: '#fffbeb',
                  border: '1px solid #fcd34d', borderRadius: 8, fontSize: 12.5,
                }}>
                  <div style={{ fontWeight: 600, color: '#b45309', marginBottom: 6 }}>
                    ⚠ 目标库已存在 {conflicts.length} 个同编号且同类别的重复文档：{conflicts.slice(0, 5).join('、')}{conflicts.length > 5 ? ` 等 ${conflicts.length} 个` : ''}
                  </div>
                  <div style={{ fontSize: 11.5, color: '#92400e', marginBottom: 6 }}>
                    仅编号与文件类别均一致才判定为重复；同编号但类别不同的文档不算重复，将直接迁移替换。
                  </div>
                  <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                      <input type="radio" name="batch_conflict_policy" checked={conflictPolicy === 'skip'} onChange={() => setConflictPolicy('skip')} disabled={moving} />
                      跳过（保留目标库已有文档）
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                      <input type="radio" name="batch_conflict_policy" checked={conflictPolicy === 'overwrite'} onChange={() => setConflictPolicy('overwrite')} disabled={moving} />
                      覆盖（删除目标库旧文档，以本次为准）
                    </label>
                  </div>
                </div>
              )}
            </div>
            </>
          ) : (
            <div style={{ padding: '10px 12px', background: '#f0fdf4', borderRadius: 8, fontSize: 12.5 }}>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                进度：{processed}/{status!.total}（成功 {status!.done} · 失败 {status!.failed}{status!.skipped ? ` · 跳过 ${status!.skipped}` : ''}）
                {status!.running && status!.paused && <span style={{ color: '#b45309' }}> — 已暂停</span>}
                {status!.cancelled && <span style={{ color: '#dc2626' }}> — {status!.running ? '正在终止…' : '已终止'}</span>}
              </div>
              {/* 进度条 */}
              <div style={{ height: 6, background: '#e5e7eb', borderRadius: 4, overflow: 'hidden', marginBottom: 6 }}>
                <div style={{
                  height: '100%',
                  width: `${status!.total ? Math.round((processed / status!.total) * 100) : 0}%`,
                  background: '#22c55e', transition: 'width .3s',
                }} />
              </div>
              {status!.current && <div style={{ color: '#374151' }}>当前：{status!.current}</div>}
              {status!.logs.length > 0 && (
                <div style={{
                  marginTop: 6, maxHeight: 140, overflowY: 'auto', fontSize: 11.5,
                  color: '#6b7280', whiteSpace: 'pre-wrap',
                }}>
                  {status!.logs.slice(-10).map((l, i) => <div key={i}>{l}</div>)}
                </div>
              )}
              {/* 迁移控制：暂停 / 继续 / 终止 */}
              {status!.running && (
                <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                  {status!.paused ? (
                    <button className="kbm-action-btn primary" onClick={handleResume} disabled={status!.cancelled}>
                      继续
                    </button>
                  ) : (
                    <button className="kbm-action-btn ghost" onClick={handlePause} disabled={status!.cancelled}>
                      暂停
                    </button>
                  )}
                  <button
                    className="kbm-action-btn danger"
                    onClick={handleTerminate}
                    disabled={status!.cancelled}
                    style={{ background: '#fee2e2', color: '#b91c1c', border: '1px solid #fecaca' }}
                  >
                    {status!.cancelled ? '正在终止…' : '终止'}
                  </button>
                </div>
              )}
            </div>
          )}
          {msg && (
            <div className={`kbm-upload-msg ${msg.includes('失败') || msg.includes('错误') ? 'err' : 'ok'}`} style={{ marginTop: 12 }}>
              {msg}
            </div>
          )}
        </div>
        <div className="kbm-modal-footer">
          <button className="kbm-action-btn ghost" onClick={onClose}>
            {moving ? '关闭（后台继续迁移）' : '关闭'}
          </button>
          {!started && (
            <button
              className="kbm-action-btn primary"
              onClick={handleMove}
              disabled={moving || candidates.length === 0}
            >
              <IconArrowRight size={15} /> {moving ? '启动中...' : kind === 'ref' ? `确认引用 (${codes.length})` : `${mode === 'copy' ? '确认复制' : '确认迁移'} (${codes.length})`}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function UploadModal({ token, onClose, onUploaded, currentKb, kbList }: { token: string; onClose: () => void; onUploaded: () => void; currentKb: string; kbList: KbEntry[] }) {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [msg, setMsg] = useState<React.ReactNode>('');
  const [dragging, setDragging] = useState(false);
  const [autoBuild, setAutoBuild] = useState(true);
  // 入库时构建 Wiki（默认勾选）：解析成功后自动入队 Wiki；未勾选则周期同步也跳过
  const [buildWiki, setBuildWiki] = useState(true);
  const inputRef = useRef<HTMLInputElement>(null);
  // 目标知识库：上传的文件将注册并构建到该库（默认跟随会话级当前库 / 注册表活跃库）
  const activeKbId = currentKb || kbList.find((k) => k.active)?.id || '';
  const [targetKb, setTargetKb] = useState<string>(activeKbId);
  useEffect(() => {
    if (!targetKb || !kbList.some((k) => k.id === targetKb)) {
      setTargetKb(activeKbId || (kbList[0]?.id ?? ''));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kbList, currentKb]);
  // 上传模式：本地上传 / OSS 链接（服务端从 URL 拉取，构建完成后删除本地副本，源文件以 OSS 为准）
  const [mode, setMode] = useState<'file' | 'url'>('file');
  const [url, setUrl] = useState('');
  // 上传触发的构建进度（对齐 OSS 批量导入的进度展示）：非空时弹窗切换到进度视图
  const [buildStatus, setBuildStatus] = useState<UploadBuildStatus | null>(null);
  const buildPollRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // 组件卸载时停止轮询
  useEffect(() => {
    return () => { if (buildPollRef.current) clearTimeout(buildPollRef.current); };
  }, []);

  // 打开弹窗时：若后台已有上传构建记录（进行中或刚结束），恢复进度视图
  // （与 OssImportModal 一致：只要 total>0 就展示；进行中才继续轮询）
  useEffect(() => {
    let alive = true;
    const apply = (st: UploadBuildStatus) => {
      if (st.running) {
        setBuildStatus(st);
        pollBuildStatus();
      } else if (st.total > 0) {
        setBuildStatus(st);
      }
    };
    const fetchOnce = (retry: boolean) => {
      getUploadBuildStatus(token)
        .then((st) => { if (alive) apply(st); })
        .catch(() => {
          // 瞬时失败（网络抖动/服务重启中）重试一次，避免进度视图被误隐藏
          if (retry && alive) setTimeout(() => fetchOnce(false), 1200);
        });
    };
    fetchOnce(true);
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function pollBuildStatus() {
    getUploadBuildStatus(token)
      .then((st) => {
        setBuildStatus(st);
        if (st.running) {
          buildPollRef.current = setTimeout(pollBuildStatus, 1500);
        } else {
          onUploaded(); // 刷新文档列表与统计
          setMsg(
            st.interrupted
              ? `构建被中断：成功 ${st.done}，失败 ${st.failed}（未完成文件可在文档列表中重新触发解析）`
              : `构建完成：成功 ${st.done} 个${st.failed ? `，失败 ${st.failed} 个` : ''}`,
          );
        }
      })
      .catch(() => {
        buildPollRef.current = setTimeout(pollBuildStatus, 3000);
      });
  }

  function isValidFile(f: File) {
    return f.name.toLowerCase().endsWith('.pdf') || f.name.toLowerCase().endsWith('.zip');
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    if (f && isValidFile(f)) setFile(f);
    else alert('仅支持 PDF 文件或 ZIP 压缩包');
  }

  async function handleUpload() {
    if (mode === 'url') {
      const trimmed = url.trim();
      if (!trimmed) return;
      if (!/^https?:\/\//i.test(trimmed)) {
        setMsg('链接必须以 http:// 或 https:// 开头');
        return;
      }
      setUploading(true);
      setMsg('');
      try {
        const res = await uploadDocumentFromUrl(token, trimmed, autoBuild, targetKb, buildWiki);
        // 已触发构建 → 切换到进度视图（与 OSS 批量导入一致，可关窗后台继续）
        if (res.build_status === 'building') {
          setUploading(false);
          setMsg('');
          onUploaded();
          pollBuildStatus();
          return;
        }
        let statusInfo = '';
        if (res.build_triggered && res.build_status === 'building') {
          statusInfo = '（已从链接拉取并自动触发构建，完成后刷新文档列表即可检索）';
        } else if (res.build_status === 'failed') {
          statusInfo = '（构建失败，请重试或在文档列表中手动触发）';
        }
        setMsg(<>{res.message}{statusInfo && <span style={{ color: '#059669', marginLeft: 6 }}>{statusInfo}</span>}</>);
        onUploaded();
        setTimeout(onClose, autoBuild ? 2500 : 1800);
      } catch (e) {
        setMsg(e instanceof Error ? e.message : 'URL 上传失败');
      } finally {
        setUploading(false);
      }
      return;
    }
    if (!file) return;
    setUploading(true);
    setMsg('');
    try {
      const res = await uploadDocument(token, file, autoBuild, targetKb, buildWiki);
      // 已触发构建（单 PDF 或 ZIP 内任一文件）→ 切换到进度视图
      const triggered = res.files
        ? res.files.some((f) => f.build_status === 'building')
        : res.build_status === 'building';
      if (triggered) {
        setUploading(false);
        setMsg('');
        onUploaded();
        pollBuildStatus();
        return;
      }
      let statusInfo = '';
      if (res.count && res.files) {
        const building = res.files.filter(f => f.build_status === 'building').length;
        const pending = res.files.filter(f => f.build_status === 'pending').length;
        const failed = res.files.filter(f => f.build_status === 'failed').length;
        if (autoBuild) {
          statusInfo = `（构建中 ${building} 个，${pending ? '待构建 ' + pending + ' 个' : ''}${failed ? '，失败 ' + failed + ' 个' : ''}）`;
        }
      } else if (res.standard_code) {
        if (res.build_triggered && res.build_status === 'building') {
          statusInfo = '（已自动触发构建，完成后刷新文档列表即可检索）';
        } else if (res.build_status === 'failed') {
          statusInfo = '（构建失败，请重试或在文档列表中手动触发）';
        } else if (autoBuild && res.build_status) {
          statusInfo = `（构建状态：${res.build_status}）`;
        }
      }
      setMsg(<>{res.message}{statusInfo && <span style={{ color: '#059669', marginLeft: 6 }}>{statusInfo}</span>}</>);
      onUploaded();
      setTimeout(onClose, autoBuild ? 2500 : 1800);
    } catch (e) {
      setMsg(e instanceof Error ? e.message : '上传失败');
    } finally {
      setUploading(false);
    }
  }

  const isZip = file?.name.toLowerCase().endsWith('.zip');
  const buildProcessed = buildStatus ? buildStatus.done + buildStatus.failed : 0;

  // 「已完成未确认」状态下关闭弹窗时同步重置云端进度：
  // 避免每次打开弹窗（含重新部署后）都从云端 KV 恢复出历史完成页
  const handleClose = () => {
    if (buildStatus && !buildStatus.running) {
      resetUploadBuildStatus(token).catch(() => {});
    }
    onClose();
  };

  return (
    <div
      className="kbm-overlay"
      onClick={() => {
        // 构建进行中：点击遮罩不关窗（保证进度窗口稳定显示，
        // 避免误点后丢失进度视图）；需后台运行时用右上角关闭/底部按钮
        if (!buildStatus?.running) handleClose();
      }}
    >
      <div className="kbm-modal" onClick={(e) => e.stopPropagation()}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">
            导入文档
            {buildStatus?.running && <span style={{ marginLeft: 8, fontSize: 12, color: '#059669', fontWeight: 400 }}>
              （构建中，可关闭窗口，稍后可随时回来查看进度）
            </span>}
          </span>
          <button className="kbm-modal-close" onClick={handleClose}><IconClose size={18} /></button>
        </div>
        <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
          {buildStatus ? (
            /* 构建进度视图（对齐 OSS 批量导入的进度展示） */
            <div style={{
              padding: '10px 12px', background: '#f0fdf4', borderRadius: 8,
              fontSize: 12.5, marginBottom: 10,
            }}>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                进度：{buildProcessed}/{buildStatus.total}（成功 {buildStatus.done} · 失败 {buildStatus.failed}）
                {buildStatus.interrupted && <span style={{ color: '#dc2626' }}> — 已中断（服务重启）</span>}
              </div>
              {buildStatus.current && buildStatus.running && <div style={{ color: '#374151' }}>当前：{buildStatus.current}</div>}
              {buildStatus.logs.length > 0 && (
                <div style={{
                  marginTop: 6, maxHeight: 160, overflowY: 'auto', fontSize: 11.5,
                  color: '#6b7280', whiteSpace: 'pre-wrap',
                }}>
                  {buildStatus.logs.slice(-8).map((l, i) => <div key={i}>{l}</div>)}
                </div>
              )}
              {!buildStatus.running && (
                <div style={{ marginTop: 8 }}>
                  <button
                    className="kbm-action-btn ghost"
                    onClick={() => {
                      // 确认构建结果：清空云端进度，后续打开弹窗回到初始表单
                      resetUploadBuildStatus(token).catch(() => {});
                      setBuildStatus(null);
                    }}
                  >
                    继续上传新文件
                  </button>
                </div>
              )}
            </div>
          ) : (
          <>
          {/* 目标知识库：上传的文件将注册并构建到该库 */}
          <div style={{
            display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14,
            padding: '8px 12px', background: '#eef2ff', borderRadius: 8, fontSize: 13,
          }}>
            <span style={{ color: '#374151', fontWeight: 600, whiteSpace: 'nowrap' }}>目标知识库：</span>
            {kbList.length === 0 ? (
              <span style={{ color: '#6b7280' }}>加载中…（暂无可用知识库）</span>
            ) : (
              <select
                className="kbr-input"
                value={targetKb}
                onChange={(e) => setTargetKb(e.target.value)}
                disabled={uploading}
                style={{ flex: 1 }}
              >
                {kbList.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.name}（{k.id}）{k.category && k.category !== 'standard_files' ? ` · ${catLabel(k.category)}` : ''}
                  </option>
                ))}
              </select>
            )}
          </div>
          <div style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
            <button
              type="button"
              className={`kbm-action-btn ${mode === 'file' ? 'primary' : 'ghost'}`}
              style={{ flex: 1, padding: '7px 0', fontSize: 13 }}
              onClick={() => setMode('file')}
            >本地上传</button>
            <button
              type="button"
              className={`kbm-action-btn ${mode === 'url' ? 'primary' : 'ghost'}`}
              style={{ flex: 1, padding: '7px 0', fontSize: 13 }}
              onClick={() => setMode('url')}
            >OSS 链接</button>
          </div>
          {mode === 'url' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <input
                type="url"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                placeholder="粘贴文件直链，如 https://your-bucket.oss-cn-hangzhou.aliyuncs.com/PROD/STANDARD_FILE/.../GBT_9123-2010.pdf?..."
                style={{
                  width: '100%', boxSizing: 'border-box', padding: '10px 12px',
                  border: '1px solid #d1d5db', borderRadius: 8, fontSize: 13,
                  outline: 'none',
                }}
              />
              <span style={{ fontSize: 11.5, color: '#6b7280' }}>
                服务端从链接拉取 PDF 并构建，构建完成后自动删除本地副本（源文件以 OSS 为准，下载时直接使用该链接）
              </span>
            </div>
          ) : (
          <div
            className={`kbm-drop-zone ${dragging ? 'drag-over' : ''} ${file ? 'has-file' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".pdf,.zip"
              style={{ display: 'none' }}
              onChange={(e) => {
                const f = e.target.files?.[0] ?? null;
                if (f && !isValidFile(f)) { alert('仅支持 PDF 文件或 ZIP 压缩包'); return; }
                setFile(f);
              }}
            />
            {file ? (
              <div className="kbm-drop-file">
                <span className="kbm-drop-icon"><IconDoc size={18} /></span>
                <span className="kbm-drop-name">{file.name}</span>
                <span className="kbm-drop-size">
                  {(file.size / 1024 / 1024).toFixed(2)} MB
                </span>
                {isZip && (
                  <span style={{ fontSize: 11, color: '#4f46e5', marginTop: 4 }}>ZIP 压缩包 · 将自动提取其中的 PDF 文件</span>
                )}
              </div>
            ) : (
              <div className="kbm-drop-hint">
                <span className="kbm-drop-icon">⬆</span>
                <span>拖拽文件到此处，或点击选择</span>
                <span className="kbm-drop-sub">支持 .pdf 单文件，或包含多个 PDF 的 .zip 压缩包</span>
              </div>
            )}
          </div>
          )}
          <label style={{
            display: 'flex', alignItems: 'center', gap: 8,
            margin: '16px 2px 0', fontSize: 13.5, color: '#374151',
            cursor: 'pointer', userSelect: 'none',
          }}>
            <input
              type="checkbox"
              checked={autoBuild}
              onChange={(e) => setAutoBuild(e.target.checked)}
              style={{ width: 16, height: 16, accentColor: '#4f46e5' }}
            />
            <span>上传后自动构建知识库</span>
            <span style={{ fontSize: 11.5, color: '#6b7280', marginLeft: 'auto' }}>
              {autoBuild ? '上传后立即开始解析，耗时取决于文件页数' : '仅上传文件，后续需手动触发构建'}
            </span>
          </label>
          <label style={{
            display: 'flex', alignItems: 'center', gap: 8,
            margin: '10px 2px 0', fontSize: 13.5, color: '#374151',
            cursor: 'pointer', userSelect: 'none',
          }}>
            <input
              type="checkbox"
              checked={buildWiki}
              onChange={(e) => setBuildWiki(e.target.checked)}
              style={{ width: 16, height: 16, accentColor: '#4f46e5' }}
            />
            <span>入库时构建 Wiki</span>
            <span style={{ fontSize: 11.5, color: '#6b7280', marginLeft: 'auto' }}>
              {buildWiki ? '解析完成后自动生成 Wiki 卡片' : '不自动生成 Wiki，可后续在文档列表手动构建'}
            </span>
          </label>
          </>
          )}
          {msg && <div className={`kbm-upload-msg ${String(msg).includes('失败') || String(msg).includes('错误') ? 'err' : 'ok'}`}>{msg}</div>}
        </div>
        <div className="kbm-modal-footer">
          <button className="kbm-action-btn ghost" onClick={handleClose}>
            {buildStatus?.running ? '关闭（后台继续构建）' : '取消'}
          </button>
          <button
            className="kbm-action-btn primary"
            onClick={handleUpload}
            disabled={uploading || !!buildStatus?.running || (mode === 'file' ? !file : !url.trim())}
          >
            {buildStatus?.running ? '构建中...' : uploading ? (mode === 'url' ? '拉取中...' : '上传中...') : (mode === 'url' ? '拉取并上传' : '上传')}
          </button>
        </div>
      </div>
    </div>
  );
}

// ─── OSS 批量导入弹窗 ──────────────────────────────────────────────────────
function OssImportModal({ token, onClose, onImported, kbList, currentKb }: { token: string; onClose: () => void; onImported: () => void; kbList: KbEntry[]; currentKb: string }) {
  const [limit, setLimit] = useState(10);
  const [prefix, setPrefix] = useState('PROD/STANDARD_FILE/');
  // 拉取来源：prefix=按前缀递增扫描 / xlsx=上传表格提取目录前缀
  const [sourceMode, setSourceMode] = useState<'prefix' | 'xlsx'>('prefix');
  const [xlsxFile, setXlsxFile] = useState<File | null>(null);
  const [xlsxColumn, setXlsxColumn] = useState('G');
  // xlsx 拖拽上传区状态（视觉对齐「导入文档」模块的 drop-zone）
  const [xlsxDragging, setXlsxDragging] = useState(false);
  const xlsxInputRef = useRef<HTMLInputElement>(null);
  const [fetching, setFetching] = useState(false);
  const [files, setFiles] = useState<OssFileItem[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set()); // file_key 集合
  // 已存在文件处理策略：skip=跳过（避免重复构建）/ rebuild=按所选切片方式重新切片构建（默认）
  const [existsMode, setExistsMode] = useState<'skip' | 'rebuild'>('rebuild');
  // 切片方式：默认 HrRAG 多级索引；可勾选切换为 SimpleRAG 简单切块
  const [sliceMethod, setSliceMethod] = useState<'HrRAG' | 'SimpleRAG'>('HrRAG');
  // 目标知识库：导入并构建到该库（默认跟随会话级当前库 / 注册表活跃库）
  const activeKbId = currentKb || kbList.find((k) => k.active)?.id || '';
  const [targetKb, setTargetKb] = useState<string>(activeKbId);
  const [importing, setImporting] = useState(false);
  const [status, setStatus] = useState<OssImportStatus | null>(null);
  // kbList 异步加载完成或当前库变化时，防御性纠正 targetKb 指向有效库
  useEffect(() => {
    // 构建进行中目标库已锁定（发起导入时固定）：不随会话级浏览库切换而纠正，
    // 避免「切换浏览库后进度视图的目标库跟着变」的错觉
    if (status?.running && kbList.some((k) => k.id === targetKb)) return;
    if (!targetKb || !kbList.some((k) => k.id === targetKb)) {
      setTargetKb(activeKbId || (kbList[0]?.id ?? ''));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kbList, currentKb, status]);
  const [msg, setMsg] = useState('');
  const pollRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // 组件卸载时停止轮询
  useEffect(() => {
    return () => { if (pollRef.current) clearTimeout(pollRef.current); };
  }, []);

  // 打开弹窗时：若后台已有导入记录（进行中或刚结束），恢复进度视图
  // 历史 bug：仅当 running=true 才恢复；本地导入文件少，常在「缩小→再点查看进度」
  // 的瞬间刚好结束（running=false），弹窗便退回阶段1拉取表单 = 用户所说“不是构建进度页面”。
  // 修复：只要存在一次导入记录（total>0）就展示进度；进行中才继续轮询。
  useEffect(() => {
    let alive = true;
    getOssImportStatus(token)
      .then((st) => {
        if (!alive) return;
        // 目标库锁定：进度记录携带发起导入时固定的目标库；重开窗口/组件重挂载
        // 时据此恢复展示，修复「切换浏览库后再看进度，目标库跟着变」的问题
        if (st.kb_id) setTargetKb(st.kb_id);
        if (st.running) {
          setImporting(true);
          setStatus(st);
          pollStatus();
        } else if (st.total > 0) {
          // 已结束（完成/终止/被中断恢复）：展示最终进度，不再轮询
          setImporting(false);
          setStatus(st);
        }
      })
      .catch(() => {});
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function fmtSize(b: number): string {
    if (b >= 1024 * 1024) return (b / 1024 / 1024).toFixed(2) + ' MB';
    if (b >= 1024) return (b / 1024).toFixed(1) + ' KB';
    return b + ' B';
  }

  async function handleFetch() {
    const n = Math.max(1, Math.min(1000, Number(limit) || 10));
    setLimit(n);
    setFetching(true);
    setMsg('');
    setFiles([]);
    setSelected(new Set());
    setStatus(null);
    try {
      const res = await listOssFiles(token, n, prefix.trim(), targetKb);
      setFiles(res.items);
      // 默认勾选新文件（含加密文件：导入时经解密服务自动解密）；已存在的不勾（避免重复构建）
      setSelected(new Set(res.items.filter((f) => !f.exists).map((f) => f.file_key)));
      if (res.count === 0) setMsg('未拉取到 PDF 文件（检查 Bucket 内容或前缀）');
      else if ((res.encrypted_count ?? 0) > 0) setMsg(`拉取到 ${res.count} 个 PDF（新文件 ${res.new_count}），其中加密 ${res.encrypted_count} 个将在导入时经解密服务自动解密（解密失败自动跳过），可导出清单`);
    } catch (e) {
      setMsg(e instanceof Error ? e.message : '拉取失败');
    } finally {
      setFetching(false);
    }
  }

  async function handleFetchXlsx() {
    if (!xlsxFile) { setMsg('请先选择 .xlsx / .csv 文件'); return; }
    setFetching(true);
    setMsg('');
    setFiles([]);
    setSelected(new Set());
    setStatus(null);
    try {
      const res = await listOssFilesFromXlsx(token, xlsxFile, (xlsxColumn || 'G').trim(), targetKb);
      setFiles(res.items);
      // 默认勾选新文件（含加密文件：导入时经解密服务自动解密）；已存在的不勾（避免重复构建）
      setSelected(new Set(res.items.filter((f) => !f.exists).map((f) => f.file_key)));
      if (res.count === 0) {
        setMsg(`从 ${res.prefix_count ?? 0} 个目录前缀未拉取到 PDF 文件（检查 Bucket 内容）`);
      } else {
        const miss = res.missing_count ?? 0;
        const enc = res.encrypted_count ?? 0;
        setMsg(
          `表格共 ${res.prefix_count ?? 0} 行，按「一行一文件」拉取到 ${res.count} 个 PDF（新文件 ${res.new_count}）`
          + (miss > 0 ? `，${miss} 行未在 OSS 找到对应文件` : '')
          + (enc > 0 ? `，加密 ${enc} 个将在导入时经解密服务自动解密（解密失败自动跳过，可导出清单）` : ''),
        );
      }
    } catch (e) {
      setMsg(e instanceof Error ? e.message : '解析表格失败');
    } finally {
      setFetching(false);
    }
  }

  function toggleSel(key: string) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key); else next.add(key);
      return next;
    });
  }

  const selectedItems = files.filter((f) => selected.has(f.file_key));
  const existsSelectedCount = selectedItems.filter((f) => f.exists).length;
  const encSelectedCount = selectedItems.filter((f) => f.encrypted).length;
  const newSelectedCount = selectedItems.length - existsSelectedCount;
  // 已存在文件默认折叠展示；limit 只计新文件，因此列表可能比 limit 大
  // 加密文件（头部非 %PDF-）单列一组：导入时经解密服务自动解密，默认勾选；解密失败才自动跳过
  const encryptedFiles = files.filter((f) => f.encrypted);
  const newFiles = files.filter((f) => !f.exists && !f.encrypted);
  const existsFiles = files.filter((f) => f.exists && !f.encrypted);

  function pollStatus() {
    getOssImportStatus(token)
      .then((st) => {
        setStatus(st);
        if (st.running) {
          // 进行中（含暂停态）持续轮询
          pollRef.current = setTimeout(pollStatus, 1500);
        } else {
          setImporting(false);
          onImported(); // 刷新文档列表与统计
          setMsg(
            st.cancelled
              ? `导入已终止：成功 ${st.done}，跳过 ${st.skipped}，失败 ${st.failed}（已构建文件保留）`
              : `导入完成：成功 ${st.done}，跳过 ${st.skipped}${st.failed ? `，失败 ${st.failed}` : ''}`,
          );
        }
      })
      .catch(() => {
        pollRef.current = setTimeout(pollStatus, 3000);
      });
  }

  async function handleImport() {
    if (!selectedItems.length) return;
    if (existsSelectedCount > 0 && existsMode === 'rebuild') {
      if (!confirm(`已存在的 ${existsSelectedCount} 个文件将按当前选择的切片方式（${sliceMethod}）重新切片构建（本地副本构建后删除）。是否继续？`)) return;
    }
    setImporting(true);
    setMsg('');
    setStatus(null);
    try {
      await importOssFiles(
        token,
        selectedItems.map(({ file_key, filename, signed_url }) => ({ file_key, filename, signed_url })),
        existsMode,
        sliceMethod,
        targetKb,
      );
      pollStatus();
    } catch (e) {
      setImporting(false);
      setMsg(e instanceof Error ? e.message : '导入请求失败');
    }
  }

  async function handlePause() {
    try { setStatus(await pauseOssImport(token)); setMsg('已暂停：当前文件构建完成后将在边界暂停'); }
    catch (e) { setMsg(e instanceof Error ? e.message : '暂停失败'); }
  }

  async function handleResume() {
    try { setStatus(await resumeOssImport(token)); setMsg('已继续'); }
    catch (e) { setMsg(e instanceof Error ? e.message : '继续失败'); }
  }

  async function handleExportEncrypted() {
    try {
      await exportOssEncryptedManifest(token);
      setMsg('已导出加密文件清单 CSV（含下载链接，可逐个下载密文后到未加密环境解密）');
    } catch (e) {
      setMsg(e instanceof Error ? e.message : '导出加密清单失败');
    }
  }

  async function handleTerminate() {
    const processed = status ? status.done + status.skipped + status.failed : 0;
    if (!confirm(`确定终止导入吗？处理完当前文件后即停止，已构建的 ${processed} 个文件会保留，未处理的将不再构建。`)) return;
    try { setStatus(await terminateOssImport(token)); setMsg('正在终止…处理完当前文件后停止'); }
    catch (e) { setMsg(e instanceof Error ? e.message : '终止失败'); }
  }

  const processed = status ? status.done + status.skipped + status.failed : 0;

  return (
    <div className="kbm-overlay" onClick={onClose}>
      <div className="kbm-modal" onClick={(e) => e.stopPropagation()} style={{ maxWidth: 640 }}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">
            OSS 批量导入
            {importing && <span style={{ marginLeft: 8, fontSize: 12, color: '#059669', fontWeight: 400 }}>
              {status?.cancelled
                ? '（正在终止…）'
                : status?.paused
                  ? '（已暂停）'
                  : '（构建中，可关闭窗口，稍后可随时回来查看进度）'}
            </span>}
          </span>
          <button className="kbm-modal-close" onClick={onClose}><IconClose size={18} /></button>
        </div>
        <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
          {/* 目标知识库：导入的文件将注册并构建到该库 */}
          <div style={{
            display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14,
            padding: '8px 12px', background: '#eef2ff', borderRadius: 8, fontSize: 13,
          }}>
            <span style={{ color: '#374151', fontWeight: 600, whiteSpace: 'nowrap' }}>目标知识库：</span>
            {kbList.length === 0 ? (
              <span style={{ color: '#6b7280' }}>加载中…（暂无可用知识库）</span>
            ) : (
              <select
                className="kbr-input"
                value={targetKb}
                onChange={(e) => {
                  const nextKb = e.target.value;
                  setTargetKb(nextKb);
                  // 切换目标库后，已拉取清单的 exists/existing_code 是按旧库判定的，
                  // 已过期；清空清单强制按新库重新拉取，确保不同库文件存在记录隔离。
                  if (nextKb !== targetKb && !importing) {
                    setFiles([]);
                    setSelected(new Set());
                    setMsg('');
                  }
                }}
                disabled={importing}
                style={{ flex: 1 }}
              >
                {kbList.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.name}（{k.id}）{k.category && k.category !== 'standard_files' ? ` · ${catLabel(k.category)}` : ''}
                  </option>
                ))}
              </select>
            )}
            {status?.kb_id && (
              <span style={{ color: '#6b7280', fontSize: 11.5, whiteSpace: 'nowrap' }}>
                {status.running ? '（发起构建时锁定）' : '（本次记录的目标库）'}
              </span>
            )}
          </div>
          {/* 阶段 1：拉取参数 */}
          {/* 拉取来源切换：按前缀扫描 / 上传 xlsx 提取目录前缀 */}
          <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
            <button
              type="button"
              className={`kbm-action-btn ${sourceMode === 'prefix' ? 'primary' : 'ghost'}`}
              onClick={() => setSourceMode('prefix')}
              disabled={importing || fetching}
              style={{ padding: '6px 14px', fontSize: 12.5 }}
            >
              按前缀扫描
            </button>
            <button
              type="button"
              className={`kbm-action-btn ${sourceMode === 'xlsx' ? 'primary' : 'ghost'}`}
              onClick={() => setSourceMode('xlsx')}
              disabled={importing || fetching}
              style={{ padding: '6px 14px', fontSize: 12.5 }}
            >
              上传 xlsx/csv 提取路径
            </button>
          </div>

          {sourceMode === 'prefix' ? (
            <div style={{ display: 'flex', gap: 8, marginBottom: 12, alignItems: 'flex-start' }}>
              <input
                type="number" min={1} max={1000}
                value={limit}
                onChange={(e) => setLimit(Number(e.target.value))}
                disabled={importing}
                title="拉取新文件数量上限（1-1000，已存在文件不计入）"
                style={{ width: 110, padding: '8px 10px', border: '1px solid #d1d5db', borderRadius: 8, fontSize: 13 }}
              />
              <textarea
                value={prefix}
                placeholder={'OSS 路径前缀，可填多个（每行一个，或用逗号分隔）\n如：PROD/STANDARD_FILE/32271/\n     PROD/STANDARD_FILE/77179/\n填基目录 PROD/STANDARD_FILE/ 则自动递增扫描'}
                onChange={(e) => setPrefix(e.target.value)}
                disabled={importing}
                rows={3}
                title="可输入一个或多个 OSS 路径：叶子目录（如 PROD/STANDARD_FILE/32271/）直接列举其下 PDF；基目录（PROD/STANDARD_FILE/）按数字子目录递增扫描。多个路径用换行或逗号分隔。"
                style={{ flex: 1, padding: '8px 10px', border: '1px solid #d1d5db', borderRadius: 8, fontSize: 13, resize: 'vertical', fontFamily: 'inherit', lineHeight: 1.5 }}
              />
              <button
                className="kbm-action-btn primary"
                onClick={handleFetch}
                disabled={fetching || importing}
                style={{ padding: '8px 16px', fontSize: 13, whiteSpace: 'nowrap' }}
              >
                {fetching ? '拉取中...' : '拉取列表'}
              </button>
            </div>
          ) : (
            <div style={{ marginBottom: 12 }}>
              {/* 拖拽上传区：视觉与交互对齐「导入文档」模块的 kbm-drop-zone */}
              <div
                className={`kbm-drop-zone ${xlsxDragging ? 'drag-over' : ''} ${xlsxFile ? 'has-file' : ''}`}
                style={{ padding: '26px 20px' }}
                onDragOver={(e) => { e.preventDefault(); if (!importing && !fetching) setXlsxDragging(true); }}
                onDragLeave={() => setXlsxDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setXlsxDragging(false);
                  if (importing || fetching) return;
                  const f = e.dataTransfer.files?.[0] ?? null;
                  if (f && !/\.(xlsx|xlsm|csv)$/i.test(f.name)) { alert('仅支持 .xlsx / .xlsm / .csv 文件'); return; }
                  setXlsxFile(f);
                }}
                onClick={() => { if (!importing && !fetching) xlsxInputRef.current?.click(); }}
              >
                <input
                  ref={xlsxInputRef}
                  type="file"
                  accept=".xlsx,.xlsm,.csv"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const f = e.target.files?.[0] ?? null;
                    if (f && !/\.(xlsx|xlsm|csv)$/i.test(f.name)) { alert('仅支持 .xlsx / .xlsm / .csv 文件'); return; }
                    setXlsxFile(f);
                  }}
                />
                {xlsxFile ? (
                  <div className="kbm-drop-file">
                    <span className="kbm-drop-icon"><IconDoc size={18} /></span>
                    <span className="kbm-drop-name">{xlsxFile.name}</span>
                    <span className="kbm-drop-size">{(xlsxFile.size / 1024 / 1024).toFixed(2)} MB</span>
                  </div>
                ) : (
                  <div className="kbm-drop-hint">
                    <span className="kbm-drop-icon">⬆</span>
                    <span>拖拽 .xlsx / .csv 到此处，或点击选择</span>
                    <span className="kbm-drop-sub">服务端提取指定列的 OSS 路径；大清单推荐 CSV（解析更快）</span>
                  </div>
                )}
              </div>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginTop: 10 }}>
                <label style={{ fontSize: 12.5, color: '#374151', whiteSpace: 'nowrap' }}>路径列</label>
                <input
                  type="text" value={xlsxColumn}
                  onChange={(e) => setXlsxColumn(e.target.value)}
                  disabled={importing || fetching}
                  title="存放 OSS 路径的列字母，默认 G 列"
                  style={{ width: 56, padding: '8px 10px', border: '1px solid #d1d5db', borderRadius: 8, fontSize: 13, textAlign: 'center' }}
                />
                <button
                  className="kbm-action-btn primary"
                  onClick={handleFetchXlsx}
                  disabled={fetching || importing || !xlsxFile}
                  style={{ padding: '8px 16px', fontSize: 13, whiteSpace: 'nowrap' }}
                >
                  {fetching ? '解析中...' : '解析并拉取'}
                </button>
              </div>
              <div style={{ fontSize: 11.5, color: '#6b7280', marginTop: 8 }}>
                上传 .xlsx / .csv，服务端提取指定列（默认 G 列）的 OSS 路径（如
                <code style={{ margin: '0 3px' }}>PROD/STANDARD_FILE/52551/TB_T 3475.5-2019.pdf</code>），
                截断为目录前缀
                <code style={{ margin: '0 3px' }}>PROD/STANDARD_FILE/52551/</code>
                后去重，逐个前缀拉取其中的 PDF 用于批量构建。
              </div>
            </div>
          )}

          {/* 阶段 2：文件列表与导入策略 */}
          {files.length > 0 && (
            <>
              {/* 新文件列表（默认展开） */}
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: 12.5, fontWeight: 600, color: '#059669', marginBottom: 6 }}>
                  新文件（{newFiles.length}）
                </div>
                <div style={{
                  maxHeight: 220, overflowY: 'auto', border: '1px solid #e5e7eb',
                  borderRadius: 8,
                }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
                    <tbody>
                      {newFiles.map((f) => (
                        <tr key={f.file_key} style={{ borderBottom: '1px solid #f3f4f6' }}>
                          <td style={{ padding: '6px 10px', width: 30 }}>
                            <input
                              type="checkbox"
                              checked={selected.has(f.file_key)}
                              onChange={() => toggleSel(f.file_key)}
                              disabled={importing}
                              style={{ width: 14, height: 14, accentColor: '#4f46e5' }}
                            />
                          </td>
                          <td style={{ padding: '6px 6px', wordBreak: 'break-all' }}>{f.filename}</td>
                          <td style={{ padding: '6px 10px', whiteSpace: 'nowrap', color: '#6b7280' }}>{fmtSize(f.size)}</td>
                          <td style={{ padding: '6px 10px', whiteSpace: 'nowrap' }}>
                            <span style={{ color: '#059669' }}>新文件</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* 已存在文件列表（默认折叠） */}
              <details style={{ marginBottom: 12 }}>
                <summary style={{
                  cursor: 'pointer', fontSize: 12.5, fontWeight: 600, color: '#b45309',
                  padding: '6px 2px', userSelect: 'none',
                }}>
                  已存在文件（{existsFiles.length}）— 不占拉取额度，默认不勾选；可展开勾选后按下方策略重建
                </summary>
                <div style={{
                  maxHeight: 160, overflowY: 'auto', border: '1px solid #e5e7eb',
                  borderRadius: 8, marginTop: 4,
                }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
                    <tbody>
                      {existsFiles.map((f) => (
                        <tr key={f.file_key} style={{ borderBottom: '1px solid #f3f4f6' }}>
                          <td style={{ padding: '6px 10px', width: 30 }}>
                            <input
                              type="checkbox"
                              checked={selected.has(f.file_key)}
                              onChange={() => toggleSel(f.file_key)}
                              disabled={importing}
                              style={{ width: 14, height: 14, accentColor: '#4f46e5' }}
                            />
                          </td>
                          <td style={{ padding: '6px 6px', wordBreak: 'break-all' }}>{f.filename}</td>
                          <td style={{ padding: '6px 10px', whiteSpace: 'nowrap', color: '#6b7280' }}>{fmtSize(f.size)}</td>
                          <td style={{ padding: '6px 10px', whiteSpace: 'nowrap' }}>
                            <span style={{ color: '#b45309' }} title={`已存在：${f.existing_code}`}>已存在</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>

              {/* 加密文件列表（头部非 %PDF-，疑似 DLP 透明加密；导入时经解密服务自动解密） */}
              {encryptedFiles.length > 0 && (
                <div style={{ marginBottom: 12 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 4, flexWrap: 'wrap' }}>
                    <span style={{ fontSize: 12.5, fontWeight: 600, color: '#b45309' }}>
                      加密文件（{encryptedFiles.length}）— 疑似 DLP 透明加密，导入时经解密服务自动解密（解密失败自动跳过）
                    </span>
                    <button
                      type="button"
                      onClick={handleExportEncrypted}
                      disabled={importing}
                      style={{
                        fontSize: 12, padding: '3px 10px', borderRadius: 6, cursor: 'pointer',
                        border: '1px solid #dc2626', background: '#fff', color: '#dc2626',
                      }}
                    >
                      导出加密清单 CSV
                    </button>
                  </div>
                  <details>
                    <summary style={{ cursor: 'pointer', fontSize: 12, color: '#6b7280', userSelect: 'none' }}>
                      展开查看列表
                    </summary>
                    <div style={{
                      maxHeight: 160, overflowY: 'auto', border: '1px solid #fecaca',
                      borderRadius: 8, marginTop: 4,
                    }}>
                      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5 }}>
                        <tbody>
                          {encryptedFiles.map((f) => (
                            <tr key={f.file_key} style={{ borderBottom: '1px solid #f3f4f6' }}>
                              <td style={{ padding: '6px 10px', width: 30 }}>
                                <input
                                  type="checkbox"
                                  checked={selected.has(f.file_key)}
                                  onChange={() => toggleSel(f.file_key)}
                                  disabled={importing}
                                  style={{ width: 14, height: 14, accentColor: '#4f46e5' }}
                                />
                              </td>
                              <td style={{ padding: '6px 6px', wordBreak: 'break-all' }}>{f.filename}</td>
                              <td style={{ padding: '6px 10px', whiteSpace: 'nowrap', color: '#6b7280' }}>{fmtSize(f.size)}</td>
                              <td style={{ padding: '6px 10px', whiteSpace: 'nowrap' }}>
                                <span style={{ color: '#b45309' }}>加密（导入时自动解密）</span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>
                </div>
              )}

              {/* 切片方式：默认 HrRAG 多级索引，可切换 SimpleRAG 简单切块 */}
              <div style={{
                display: 'flex', alignItems: 'center', gap: 14, marginBottom: 10,
                padding: '8px 12px', background: '#eef2ff', borderRadius: 8, fontSize: 13,
              }}>
                <span style={{ color: '#374151', fontWeight: 600 }}>切片方式：</span>
                <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                  <input type="radio" checked={sliceMethod === 'HrRAG'} onChange={() => setSliceMethod('HrRAG')} disabled={importing} />
                  HrRAG 多级索引（默认）
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                  <input type="radio" checked={sliceMethod === 'SimpleRAG'} onChange={() => setSliceMethod('SimpleRAG')} disabled={importing} />
                  SimpleRAG 简单切块
                </label>
              </div>

              {/* 已存在文件处理策略 */}
              <div style={{
                display: 'flex', alignItems: 'center', gap: 14, marginBottom: 12,
                padding: '8px 12px', background: '#f9fafb', borderRadius: 8, fontSize: 13,
              }}>
                <span style={{ color: '#374151' }}>已存在文件：</span>
                <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                  <input type="radio" checked={existsMode === 'rebuild'} onChange={() => setExistsMode('rebuild')} disabled={importing} />
                  按所选切片方式重新切片构建（默认）
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer' }}>
                  <input type="radio" checked={existsMode === 'skip'} onChange={() => setExistsMode('skip')} disabled={importing} />
                  跳过（避免重复构建）
                </label>
              </div>
              <div style={{ fontSize: 11.5, color: '#6b7280', marginBottom: 10 }}>
                源文件仅在构建期间暂存，构建完成后自动删除本地副本（源以 OSS 为准）；
                已选 {selectedItems.length} 个（新文件 {newSelectedCount - encSelectedCount} / 加密 {encSelectedCount} / 已存在 {existsSelectedCount}）
              </div>
            </>
          )}

          {/* 阶段 3：导入进度 */}
          {status && (
            <div style={{
              padding: '10px 12px', background: '#f0fdf4', borderRadius: 8,
              fontSize: 12.5, marginBottom: 10,
            }}>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                进度：{processed}/{status.total}（成功 {status.done} · 跳过 {status.skipped} · 失败 {status.failed}）
                {status.running && status.paused && <span style={{ color: '#b45309' }}> — 已暂停</span>}
                {status.cancelled && <span style={{ color: '#dc2626' }}> — {status.running ? '正在终止…' : '已终止'}</span>}
              </div>
              {status.kb_id && (
                <div style={{ color: '#374151', marginBottom: 4 }}>
                  目标知识库：{kbList.find((k) => k.id === status.kb_id)?.name || status.kb_id}
                  （发起构建时锁定，构建写入该库）
                </div>
              )}
              {status.current && <div style={{ color: '#374151' }}>当前：{status.current}</div>}
              {status.logs.length > 0 && (
                <div style={{
                  marginTop: 6, maxHeight: 120, overflowY: 'auto', fontSize: 11.5,
                  color: '#6b7280', whiteSpace: 'pre-wrap',
                }}>
                  {status.logs.slice(-8).map((l, i) => <div key={i}>{l}</div>)}
                </div>
              )}
              {/* 构建控制：暂停 / 继续 / 终止 */}
              {status.running && (
                <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                  {status.paused ? (
                    <button className="kbm-action-btn primary" onClick={handleResume} disabled={status.cancelled}>
                      继续
                    </button>
                  ) : (
                    <button className="kbm-action-btn ghost" onClick={handlePause} disabled={status.cancelled}>
                      暂停
                    </button>
                  )}
                  <button
                    className="kbm-action-btn danger"
                    onClick={handleTerminate}
                    disabled={status.cancelled}
                    style={{ background: '#fee2e2', color: '#b91c1c', border: '1px solid #fecaca' }}
                  >
                    {status.cancelled ? '正在终止…' : '终止'}
                  </button>
                </div>
              )}
            </div>
          )}

          {msg && (
            <div className={`kbm-upload-msg ${String(msg).includes('失败') || String(msg).includes('错误') || String(msg).includes('未拉取') ? 'err' : 'ok'}`}>
              {msg}
            </div>
          )}
        </div>
        <div className="kbm-modal-footer">
          <button className="kbm-action-btn ghost" onClick={onClose}>
            {importing ? '关闭（后台继续构建）' : '关闭'}
          </button>
          <button
            className="kbm-action-btn primary"
            onClick={handleImport}
            disabled={importing || fetching || selectedItems.length === 0}
          >
            {importing ? '导入中...' : `开始导入（${selectedItems.length}）`}
          </button>
        </div>
      </div>
    </div>
  );
}

// ─── 批量重新解析弹窗（与 OSS 批量导入弹窗视觉/功能对齐）──────────────
function BatchRebuildModal({
  token, selectedCount, status, starting, isAdmin, onStart, onStatusRefresh, onDiscardRecord, onClose,
}: {
  token: string;
  selectedCount: number;
  status: BatchRebuildStatus | null;
  starting: boolean;
  isAdmin: boolean;
  onStart: () => Promise<string>;
  onStatusRefresh: () => void;
  onDiscardRecord: () => void;
  onClose: () => void;
}) {
  const [msg, setMsg] = useState('');
  const hasRecord = !!status && status.total > 0;
  const done = status?.done ?? 0;
  const failed = status?.failed ?? 0;
  const skipped = status?.skipped ?? 0;
  const processed = status ? status.done + status.skipped + status.failed : 0;

  async function handleStart() {
    setMsg('');
    try {
      setMsg(await onStart());
    } catch (e) {
      setMsg(e instanceof Error ? e.message : '批量重新解析失败');
    }
  }

  async function handlePause() {
    try { await pauseBatchRebuild(token); setMsg('已暂停：当前文档处理完后将在边界暂停'); onStatusRefresh(); }
    catch (e) { setMsg(e instanceof Error ? e.message : '暂停失败'); }
  }

  async function handleResume() {
    try { await resumeBatchRebuild(token); setMsg('已继续'); onStatusRefresh(); }
    catch (e) { setMsg(e instanceof Error ? e.message : '继续失败'); }
  }

  async function handleTerminate() {
    if (!confirm(`确定终止批量重新解析吗？处理完当前文档后即停止，已完成的 ${done} 个文档会保留，未处理的将不再解析。`)) return;
    try { await terminateBatchRebuild(token); setMsg('正在终止…处理完当前文档后停止'); onStatusRefresh(); }
    catch (e) { setMsg(e instanceof Error ? e.message : '终止失败'); }
  }

  return (
    <div className="kbm-overlay" onClick={onClose}>
      <div className="kbm-modal" onClick={(e) => e.stopPropagation()} style={{ maxWidth: 640 }}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">
            批量重新解析
            {status?.running && <span style={{ marginLeft: 8, fontSize: 12, color: '#059669', fontWeight: 400 }}>
              {status.cancelled
                ? '（正在终止…）'
                : status.paused
                  ? '（已暂停）'
                  : '（构建中，可关闭窗口，稍后可随时回来查看进度）'}
            </span>}
          </span>
          <button className="kbm-modal-close" onClick={onClose}><IconClose size={18} /></button>
        </div>
        <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
          {/* 阶段 1：解析范围说明 */}
          {!hasRecord && (
            <>
              <div style={{ fontSize: 13, color: '#374151', lineHeight: 1.7, marginBottom: 12 }}>
                只重新解析<strong style={{ color: '#059669' }}>分块数为 0</strong> 的失败 / 未解析文档
                {selectedCount > 0 && <>（含勾选的 <strong>{selectedCount}</strong> 个文档）</>}。
                已有分块的「基本完成」文档不会被重复解析；如需置为「完成」请使用「标记为完成」。
                解析在后台逐个执行，进度实时可见。
              </div>
              <div style={{ fontSize: 11.5, color: '#6b7280', marginBottom: 6 }}>
                目标：{selectedCount > 0 ? `所选的 ${selectedCount} 个文档 ∪ ` : ''}所有未解析（待解析 / 解析失败）文档
              </div>
            </>
          )}

          {/* 阶段 2：解析进度 */}
          {hasRecord && (
            <div style={{
              padding: '10px 12px', background: '#f0fdf4', borderRadius: 8,
              fontSize: 12.5, marginBottom: 10,
            }}>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                进度：{processed}/{status!.total}（成功 {done} · 跳过 {skipped} · 失败 {failed}）
                {status!.running && status!.paused && <span style={{ color: '#b45309' }}> — 已暂停</span>}
                {status!.cancelled && <span style={{ color: '#dc2626' }}> — {status!.running ? '正在终止…' : '已终止'}</span>}
              </div>
              {status!.current && <div style={{ color: '#374151' }}>当前：{status!.current}</div>}
              {status!.logs.length > 0 && (
                <div style={{
                  marginTop: 6, maxHeight: 120, overflowY: 'auto', fontSize: 11.5,
                  color: '#6b7280', whiteSpace: 'pre-wrap',
                }}>
                  {status!.logs.slice(-8).map((l, i) => <div key={i}>{l}</div>)}
                </div>
              )}
              {/* 构建控制：暂停 / 继续 / 终止（仅管理员可操作，普通用户只读进度） */}
              {status!.running && isAdmin && (
                <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                  {status!.paused ? (
                    <button className="kbm-action-btn primary" onClick={handleResume} disabled={status!.cancelled}>
                      继续
                    </button>
                  ) : (
                    <button className="kbm-action-btn ghost" onClick={handlePause} disabled={status!.cancelled}>
                      暂停
                    </button>
                  )}
                  <button
                    className="kbm-action-btn danger"
                    onClick={handleTerminate}
                    disabled={status!.cancelled}
                    style={{ background: '#fee2e2', color: '#b91c1c', border: '1px solid #fecaca' }}
                  >
                    {status!.cancelled ? '正在终止…' : '终止'}
                  </button>
                </div>
              )}
            </div>
          )}

          {msg && (
            <div className={`kbm-upload-msg ${String(msg).includes('失败') || String(msg).includes('错误') ? 'err' : 'ok'}`}>
              {msg}
            </div>
          )}
        </div>
        <div className="kbm-modal-footer">
          <button className="kbm-action-btn ghost" onClick={onClose}>
            {status?.running ? '关闭（后台继续构建）' : '关闭'}
          </button>
          {hasRecord && !status!.running && isAdmin && (
            // 上一轮已结束/已终止的旧记录：提供「发起新任务」入口，
            // 避免旧进度页占位导致无法开始新一轮解析（历史 bug）
            <button className="kbm-action-btn primary" onClick={onDiscardRecord}>
              发起新任务
            </button>
          )}
          {!hasRecord && isAdmin && (
            <button
              className="kbm-action-btn primary"
              onClick={handleStart}
              disabled={starting}
            >
              {starting ? '开始中...' : `开始重新解析${selectedCount > 0 ? `（${selectedCount}）` : ''}`}
            </button>
          )}
          {!isAdmin && (
            <span style={{ fontSize: 12, color: '#6b7280' }}>重新解析仅限管理员操作，当前账号仅可查看进度</span>
          )}
        </div>
      </div>
    </div>
  );
}

// ─── 全量重构弹窗 ─────────────────────────────────────────────────────────────
function FullRebuildModal({ token, onClose }: { token: string; onClose: () => void }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [msg, setMsg] = useState('');
  const [phase, setPhase] = useState<'confirm' | 'running'>('confirm');
  const [logs, setLogs] = useState<string[]>([]);
  const [rebuildStatus, setRebuildStatus] = useState('');
  const logEndRef = useRef<HTMLDivElement>(null);
  const pollRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // 滚动到日志底部
  const scrollToBottom = useCallback(() => {
    logEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  // 轮询进度
  const pollProgress = useCallback(() => {
    getFullRebuildProgress(token)
      .then((data) => {
        setLogs(data.logs);
        setRebuildStatus(data.status);
        scrollToBottom();
        if (data.running) {
          pollRef.current = setTimeout(pollProgress, 2000);
        } else {
          // 完成 or 失败，停止轮询
          setLoading(false);
        }
      })
      .catch(() => {
        pollRef.current = setTimeout(pollProgress, 3000);
      });
  }, [token, scrollToBottom]);

  // 清理轮询
  useEffect(() => {
    return () => {
      if (pollRef.current) clearTimeout(pollRef.current);
    };
  }, []);

  async function handleConfirm() {
    if (!username || !password) {
      setMsg('请输入账号和密码');
      return;
    }
    setLoading(true);
    setMsg('');
    try {
      const res = await fullRebuild(token, username, password);
      if (res.status === 'started' || res.status === 'running') {
        setPhase('running');
        setMsg('');
        // 开始轮询进度
        setTimeout(pollProgress, 1000);
      } else {
        setMsg(res.message);
        setLoading(false);
      }
    } catch (e) {
      setMsg(e instanceof Error ? e.message : '全量重构失败');
      setLoading(false);
    }
  }

  // 弹窗打开时检查是否有正在运行的重构
  useEffect(() => {
    getFullRebuildProgress(token).then((data) => {
      if (data.running || (data.status === 'running' && data.logs.length > 0)) {
        setPhase('running');
        setLogs(data.logs);
        setLoading(true);
        setRebuildStatus(data.status);
        scrollToBottom();
        setTimeout(pollProgress, 2000);
      }
    }).catch(() => {});
  }, [token, pollProgress, scrollToBottom]);

  const isFinished = rebuildStatus === 'completed' || rebuildStatus === 'failed' || rebuildStatus === 'cancelled';
  const isPaused = rebuildStatus === 'paused';

  async function handlePause() {
    try {
      await pauseFullRebuild(token);
      setRebuildStatus('paused');
    } catch (e) { alert(e instanceof Error ? e.message : '暂停失败'); }
  }

  async function handleResume() {
    try {
      await resumeFullRebuild(token);
      setRebuildStatus('running');
    } catch (e) { alert(e instanceof Error ? e.message : '恢复失败'); }
  }

  async function handleTerminate() {
    if (!confirm('确认终止全量重构？部分标准可能未完成，可稍后重新执行全量重构。')) return;
    try {
      await terminateFullRebuild(token);
    } catch (e) { alert(e instanceof Error ? e.message : '终止失败'); }
  }


  return (
    <div className="kbm-overlay" onClick={isFinished ? onClose : undefined}>
      <div className="kbm-modal" style={{ maxWidth: 720 }} onClick={(e) => e.stopPropagation()}>
        <div className="kbm-modal-header">
          <span className="kbm-modal-title">
            {phase === 'confirm'
              ? <><IconWarning size={16} /> 全量重构确认</>
              : <><IconGear size={16} /> 全量重构进度</>}
          </span>
          {isFinished && (
            <button className="kbm-modal-close" onClick={onClose}><IconClose size={18} /></button>
          )}
        </div>
        <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
          {phase === 'confirm' && (
            <>
              <div style={{ padding: '12px 16px', background: '#fff3cd', borderRadius: 8, marginBottom: 16, fontSize: 13, color: '#856404' }}>
                全量重构将清除所有现有知识库数据并重新解析所有文档，此操作耗时较长，执行过程中可暂停或终止。
                请输入管理员账号密码以确认操作。
              </div>
              <div className="kbm-settings-field">
                <label className="kbm-settings-label">管理员账号</label>
                <input
                  className="kbm-input"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="请输入管理员用户名"
                  style={{ width: '100%', padding: '8px 12px', borderRadius: 6, border: '1px solid #ddd' }}
                />
              </div>
              <div className="kbm-settings-field" style={{ marginTop: 12 }}>
                <label className="kbm-settings-label">管理员密码</label>
                <input
                  type="password"
                  className="kbm-input"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="请输入管理员密码"
                  style={{ width: '100%', padding: '8px 12px', borderRadius: 6, border: '1px solid #ddd' }}
                />
              </div>
              {msg && (
                <div style={{ marginTop: 12, padding: '8px 12px', borderRadius: 6, fontSize: 13,
                  background: msg.includes('失败') || msg.includes('错误') ? '#f8d7da' : '#d4edda',
                  color: msg.includes('失败') || msg.includes('错误') ? '#721c24' : '#155724' }}>
                  {msg}
                </div>
              )}
            </>
          )}
          {phase === 'running' && (
            <>
              {/* 状态指示条 */}
              <div style={{
                display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12,
                padding: '10px 16px', borderRadius: 8,
                background: rebuildStatus === 'completed' ? '#d4edda'
                  : rebuildStatus === 'failed' ? '#f8d7da'
                  : (isPaused || rebuildStatus === 'cancelled') ? '#fff3cd'
                  : '#e7f0ff',
              }}>
                {loading && !isFinished && !isPaused && (
                  <span style={{
                    width: 14, height: 14, borderRadius: '50%',
                    border: '2px solid #4f46e5', borderTopColor: 'transparent',
                    animation: 'spin 0.8s linear infinite',
                    display: 'inline-block',
                  }} />
                )}
                <span style={{ fontSize: 14, fontWeight: 600,
                  color: rebuildStatus === 'completed' ? '#155724'
                    : rebuildStatus === 'failed' ? '#721c24'
                    : (isPaused || rebuildStatus === 'cancelled') ? '#856404'
                    : '#4f46e5' }}>
                  {rebuildStatus === 'completed' ? '全量重构已完成'
                    : rebuildStatus === 'failed' ? '全量重构失败'
                    : rebuildStatus === 'cancelled' ? '全量重构已终止'
                    : isPaused ? '全量重构已暂停'
                    : '全量重构进行中...'}
                </span>
                <span style={{ fontSize: 12, color: '#999', marginLeft: 'auto' }}>
                  共 {logs.length} 条日志
                </span>
              </div>
              {/* 日志区域 */}
              <div style={{
                background: '#1e1e2e', borderRadius: 8, padding: 12,
                maxHeight: 400, overflow: 'auto',
                fontFamily: 'Consolas, Monaco, monospace', fontSize: 12,
                lineHeight: 1.6,
              }}>
                {logs.length === 0 ? (
                  <div style={{ color: '#888' }}>等待输出...</div>
                ) : (
                  logs.map((line, i) => (
                    <div key={i} style={{
                      color: line.includes('❌') ? '#ff6b6b'
                        : line.includes('✅') ? '#51cf66'
                        : line.includes('⚠️') ? '#ffd43b'
                        : line.includes('Step') || line.includes('====') ? '#74c0fc'
                        : line.includes('✓') ? '#51cf66'
                        : line.includes('✗') ? '#ff6b6b'
                        : '#cdd6f4',
                      whiteSpace: 'pre-wrap', wordBreak: 'break-all',
                    }}>
                      {line}
                    </div>
                  ))
                )}
                <div ref={logEndRef} />
              </div>
            </>
          )}
        </div>
        <div className="kbm-modal-footer">
          {phase === 'confirm' && (
            <>
              <button className="kbm-action-btn ghost" onClick={onClose}>取消</button>
              <button
                className="kbm-action-btn danger"
                onClick={handleConfirm}
                disabled={loading}
                style={{ background: '#dc3545', color: '#fff' }}
              >
                {loading ? '执行中...' : '确认全量重构'}
              </button>
            </>
          )}
          {phase === 'running' && !isFinished && (
            <>
              {isPaused ? (
                <button
                  className="kbm-action-btn"
                  onClick={handleResume}
                  style={{ background: '#2563eb', color: '#fff' }}
                >
                  继续
                </button>
              ) : (
                <button
                  className="kbm-action-btn ghost"
                  onClick={handlePause}
                  style={{ border: '1px solid #2563eb', color: '#2563eb' }}
                >
                  暂停
                </button>
              )}
              <button
                className="kbm-action-btn ghost"
                onClick={handleTerminate}
                style={{ border: '1px solid #dc2626', color: '#dc2626' }}
              >
                终止
              </button>
            </>
          )}
          {phase === 'running' && isFinished && (
            <button
              className="kbm-action-btn"
              onClick={onClose}
              style={{ background: '#4f46e5', color: '#fff' }}
            >
              关闭
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

// ─── 召回问答面板 ─────────────────────────────────────────────────────────────
function RecallPanel({ token }: { token: string }) {
  const [query, setQuery] = useState('');
  const [method, setMethod] = useState('HrRAG');
  const [results, setResults] = useState<RecallResult[]>([]);
  const [semanticQuery, setSemanticQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [searched, setSearched] = useState(false);
  // 召回测试跟随会话级当前知识库（与问答输入栏全站统一；'' = 跟随默认库）
  const activeKbId = useCurrentKbId();
  useEffect(() => {
    initKbStore(token).catch(() => {});
  }, [token]);

  async function handleSearch() {
    if (!query.trim()) return;
    setLoading(true);
    setSearched(true);
    try {
      const res = await recallSearch(token, query, method, 10, activeKbId);
      setResults(res.results);
      setSemanticQuery(res.semantic_query || '');
    } catch (e) {
      alert(e instanceof Error ? e.message : '召回查询失败');
      setResults([]);
      setSemanticQuery('');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ border: '1px solid #e0e0e8', borderRadius: 10, overflow: 'hidden', background: '#fff' }}>
      <div style={{ padding: '12px 16px', background: '#f0f0f8', borderBottom: '1px solid #e0e0e8', display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 14, fontWeight: 600, color: '#333' }}>召回问答</span>
        <div style={{ display: 'flex', gap: 8 }}>
          {['HrRAG', 'SimpleRAG'].map((m) => (
            <button
              key={m}
              type="button"
              className={`kbm-tab ${method === m ? 'active' : ''}`}
              style={{ padding: '4px 12px', fontSize: 12 }}
              onClick={() => setMethod(m)}
            >
              {m}
            </button>
          ))}
        </div>
        <div style={{ flex: 1, minWidth: 200, display: 'flex', gap: 8 }}>
          <input
            placeholder="输入查询内容，查看召回结果..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter') handleSearch(); }}
            style={{ flex: 1, padding: '6px 12px', borderRadius: 6, border: '1px solid #ddd', fontSize: 13 }}
          />
          <button
            className="kbm-action-btn primary"
            onClick={handleSearch}
            disabled={loading || !query.trim()}
            style={{ background: '#4f46e5', color: '#fff' }}
          >
            {loading ? '查询中...' : '查询'}
          </button>
        </div>
      </div>

      {/* 语义查询提取提示 */}
      {searched && semanticQuery && semanticQuery !== query && (
        <div style={{ padding: '6px 16px', background: '#f5f0ff', borderBottom: '1px solid #e0e0e8', fontSize: 11, color: '#7c3aed', display: 'flex', alignItems: 'center', gap: 6 }}>
          <span>🧹 语义查询：</span>
          <code style={{ background: '#ede9fe', padding: '1px 6px', borderRadius: 3 }}>{semanticQuery}</code>
          <span style={{ color: '#aaa' }}>（已剥离标准号，消除嵌入污染）</span>
        </div>
      )}

      <div style={{ maxHeight: 400, overflowY: 'auto' }}>
        {loading ? (
          <div className="kbm-empty">召回中...</div>
        ) : searched && results.length === 0 ? (
          <div className="kbm-empty">无召回结果</div>
        ) : !searched ? (
          <div className="kbm-empty">输入查询内容后点击查询，查看召回结果</div>
        ) : (
          results.map((r) => (
            <div key={r.rank} style={{ padding: '10px 16px', borderBottom: '1px solid #f0f0f4' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4, flexWrap: 'wrap' }}>
                <span style={{ background: '#4f46e5', color: '#fff', borderRadius: '50%', width: 22, height: 22, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 11, fontWeight: 700 }}>
                  {r.rank}
                </span>
                <span style={{ fontSize: 12, color: '#888' }}>score: {r.score}</span>
                {r.overlap_score > 0 && (
                  <span style={{ fontSize: 11, color: '#059669', background: '#d1fae5', padding: '1px 6px', borderRadius: 3 }}>
                    overlap: {r.overlap_score}
                  </span>
                )}
                <span className="kb-code-badge" style={{ fontSize: 11 }}>{r.standard_code}</span>
                {r.clause_id && <span className="kbm-alias-tag">{r.clause_id}</span>}
                {r.table_id && <span className="kbm-alias-tag">{r.table_id}</span>}
                {r.file_name && <span style={{ fontSize: 11, color: '#aaa' }}>{r.file_name}</span>}
                {r.page_label ? (
                  <span style={{ fontSize: 11, color: '#059669' }}>印刷页{r.page_label}</span>
                ) : (
                  <span style={{ fontSize: 11, color: '#999' }}>p.{r.page_num}</span>
                )}
                <span style={{ fontSize: 11, color: method === 'HrRAG' ? '#4f46e5' : '#e85d75' }}>{r.kb_source}</span>
              </div>
              <pre style={{ margin: 0, fontSize: 12, color: '#444', whiteSpace: 'pre-wrap', wordBreak: 'break-all', maxHeight: 120, overflow: 'hidden' }}>
                {r.text.length > 500 ? r.text.slice(0, 500) + '...' : r.text}
              </pre>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

// ─── 图谱管理内嵌组件 ───────────────────────────────────────────────────
function GraphAdminPanel({ token }: { token: string }) {
  const [status, setStatus] = useState<{ built?: boolean; total_nodes?: number; total_edges?: number; total_communities?: number; connected_components?: number; built_at?: string } | null>(null);
  const [buildState, setBuildState] = useState<{ running?: boolean; phase?: string; progress?: number; error?: string; log?: string[] } | null>(null);
  const [polling, setPolling] = useState(false);

  const authH = { 'Content-Type': 'application/json; charset=utf-8', Authorization: `Bearer ${token}` };

  const loadStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/graph/status', { headers: authH });
      if (res.ok) setStatus(await res.json());
    } catch { /* ignore */ }
  }, [token]); // eslint-disable-line

  useEffect(() => { loadStatus(); }, [loadStatus]);

  const triggerBuild = async (mode: string) => {
    try {
      const res = await fetch('/api/graph/build', {
        method: 'POST', headers: authH,
        body: JSON.stringify({ mode }),
      });
      if (res.ok) {
        setPolling(true);
        const interval = setInterval(async () => {
          try {
            const r = await fetch('/api/graph/build/status', { headers: authH });
            if (r.ok) {
              const s = await r.json();
              setBuildState(s);
              if (!s.running) { clearInterval(interval); setPolling(false); loadStatus(); }
            }
          } catch { /* ignore */ }
        }, 1500);
      }
    } catch { /* ignore */ }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* 状态卡片 */}
      <div style={{ background: '#fff', border: '1px solid #e5e7eb', borderRadius: 10, padding: 16 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
          <span style={{
            padding: '4px 12px', borderRadius: 12, fontSize: 12, fontWeight: 600,
            background: status?.built ? '#dcfce7' : '#fef3c7',
            color: status?.built ? '#166534' : '#92400e',
          }}>
            {status?.built ? '已构建' : '未构建'}
          </span>
          {status?.built_at && <span style={{ fontSize: 12, color: '#999' }}>构建于: {status.built_at}</span>}
        </div>
        {status?.built && (
          <div style={{ display: 'flex', gap: 16, fontSize: 13, flexWrap: 'wrap' }}>
            <span>节点: {status.total_nodes ?? 0}</span>
            <span>边: {status.total_edges ?? 0}</span>
            <span>社区: {status.total_communities ?? 0}</span>
            <span>连通分量: {status.connected_components ?? 0}</span>
          </div>
        )}
      </div>

      {/* 构建按钮 */}
      <div style={{ display: 'flex', gap: 12 }}>
        <button
          onClick={() => triggerBuild('structured_only')}
          disabled={polling}
          style={{
            padding: '10px 20px', background: '#667eea', color: '#fff',
            border: 'none', borderRadius: 8, cursor: polling ? 'not-allowed' : 'pointer',
            fontSize: 13, opacity: polling ? 0.5 : 1,
          }}
        >
          结构化构建（快速）
        </button>
        <button
          onClick={() => triggerBuild('full')}
          disabled={polling}
          style={{
            padding: '10px 20px', background: '#fff', color: '#667eea',
            border: '1px solid #667eea', borderRadius: 8, cursor: polling ? 'not-allowed' : 'pointer',
            fontSize: 13, opacity: polling ? 0.5 : 1,
          }}
        >
          完整构建（含 LLM）
        </button>
      </div>

      {/* 进度 */}
      {buildState && (
        <div style={{ background: '#fff', border: '1px solid #e5e7eb', borderRadius: 10, padding: 16 }}>
          <div style={{ height: 8, background: '#e5e7eb', borderRadius: 4, overflow: 'hidden', marginBottom: 8 }}>
            <div style={{
              height: '100%', borderRadius: 4,
              width: `${buildState.progress ?? 0}%`,
              background: 'linear-gradient(90deg, #667eea, #764ba2)',
              transition: 'width 0.3s ease',
            }} />
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#666' }}>
            <span>阶段: {buildState.phase || '准备中'}</span>
            <span>{buildState.progress ?? 0}%</span>
          </div>
          {buildState.error && <div style={{ color: '#e53935', fontSize: 13, marginTop: 8 }}>{buildState.error}</div>}
          <div style={{ maxHeight: 150, overflowY: 'auto', marginTop: 8 }}>
            {(buildState.log || []).slice(-10).map((l: string, i: number) => (
              <div key={i} style={{ fontSize: 11, color: '#666', fontFamily: 'monospace', padding: '2px 0' }}>{l}</div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ─── 检索路由编辑面板（管理弹窗行内折叠：引用其他库指定文档，零数据搬运）────────────
function KbSearchRefsEditor({ token, kb, kbs, onSaved, onError }: {
  token: string;
  kb: KbEntry;
  kbs: KbEntry[];
  onSaved: () => void;
  onError: (msg: string) => void;
}) {
  const [refs, setRefs] = useState<KbSearchRef[]>([]);
  const [loadingRefs, setLoadingRefs] = useState(true);
  const [saving, setSaving] = useState(false);
  // 新增路由：源库 + 文档多选
  const [srcKb, setSrcKb] = useState('');
  const [docSearch, setDocSearch] = useState('');
  const [docs, setDocs] = useState<KBDocument[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [selectingAll, setSelectingAll] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoadingRefs(true);
    getKbSearchRefs(token, kb.id)
      .then((r) => { if (!cancelled) setRefs(r); })
      .catch((e: any) => { if (!cancelled) onError(e.message || '加载检索路由失败'); })
      .finally(() => { if (!cancelled) setLoadingRefs(false); });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, kb.id]);

  // 源库/搜索变化时加载文档（搜索防抖；首屏 100 条，全量用「全选筛选结果」）
  useEffect(() => {
    if (!srcKb) { setDocs([]); return; }
    let cancelled = false;
    setDocsLoading(true);
    const t = setTimeout(() => {
      listKBDocuments(token, docSearch, 1, 100, '', true, srcKb)
        .then((list) => { if (!cancelled) setDocs(list); })
        .catch(() => { if (!cancelled) setDocs([]); })
        .finally(() => { if (!cancelled) setDocsLoading(false); });
    }, docSearch ? 300 : 0);
    return () => { cancelled = true; clearTimeout(t); };
  }, [token, srcKb, docSearch]);

  // 整体替换 PUT；成功后同步本地列表并刷新 registry（路由数 chip）
  const persist = async (next: { kb_id: string; codes: string[] }[]): Promise<boolean> => {
    setSaving(true);
    try {
      await setKbSearchRefs(token, kb.id, next);
      setRefs(next.map((r) => ({ ...r, kb_name: kbs.find((k) => k.id === r.kb_id)?.name || '' })));
      onSaved();
      return true;
    } catch (e: any) {
      onError(e.message || '保存检索路由失败');
      return false;
    } finally {
      setSaving(false);
    }
  };

  const removeRef = (rid: string) => {
    persist(refs.filter((r) => r.kb_id !== rid).map(({ kb_id, codes }) => ({ kb_id, codes })));
  };

  const addRef = async () => {
    if (!srcKb) { onError('请选择源知识库'); return; }
    if (selected.size === 0) { onError('请至少勾选一个引用文档'); return; }
    const next = refs.map(({ kb_id, codes }) => ({ kb_id, codes }));
    const existing = next.find((r) => r.kb_id === srcKb);
    if (existing) existing.codes = Array.from(new Set([...existing.codes, ...selected]));
    else next.push({ kb_id: srcKb, codes: Array.from(selected) });
    if (await persist(next)) setSelected(new Set());
  };

  const selectAllFiltered = async () => {
    if (!srcKb) return;
    setSelectingAll(true);
    try {
      const { codes } = await listAllKBDocCodes(token, docSearch, srcKb);
      setSelected(new Set(codes));
    } catch (e: any) {
      onError(e.message || '获取全量文档编号失败');
    } finally {
      setSelectingAll(false);
    }
  };

  return (
    <div style={{ gridColumn: '1 / -1', borderTop: '1px dashed var(--border-color)', paddingTop: 10, marginTop: 4 }}>
      <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 8 }}>
        检索路由不搬运数据：本库问答/召回将同时命中所选源库文档（源库更新即时可见；源库删除/停用文档自动不再召回）。
      </div>
      {loadingRefs ? (
        <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>路由加载中…</div>
      ) : (
        <>
          {refs.length === 0 && (
            <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>暂无路由，可在下方新增。</div>
          )}
          {refs.map((r) => (
            <div key={r.kb_id} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6, fontSize: 12.5, flexWrap: 'wrap' }}>
              <span className="kbr-chip" title={r.kb_id}>{r.kb_name || r.kb_id}</span>
              <span style={{ color: 'var(--text-secondary)' }}>引用 {r.codes.length} 个文档</span>
              {!r.kb_name && <span style={{ color: '#dc2626', fontSize: 11.5 }}>（源库已删除，召回自动跳过）</span>}
              <button className="kbr-btn" disabled={saving} onClick={() => removeRef(r.kb_id)}>移除</button>
            </div>
          ))}
        </>
      )}
      {/* 新增路由：选源库 → 搜索/勾选文档 → 保存 */}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center', marginTop: 8 }}>
        <select
          className="kbr-input"
          style={{ maxWidth: 240 }}
          value={srcKb}
          onChange={(e) => { setSrcKb(e.target.value); setSelected(new Set()); setDocSearch(''); }}
        >
          <option value="">选择源知识库…</option>
          {kbs.filter((k) => k.id !== kb.id).map((k) => (
            <option key={k.id} value={k.id}>{k.name}</option>
          ))}
        </select>
        {srcKb && (
          <input
            className="kbr-input"
            style={{ maxWidth: 220 }}
            placeholder="搜索编号/文件名…"
            value={docSearch}
            onChange={(e) => setDocSearch(e.target.value)}
          />
        )}
      </div>
      {srcKb && (
        <div style={{ marginTop: 8, border: '1px solid var(--border-color)', borderRadius: 8, maxHeight: 220, overflowY: 'auto', padding: '6px 10px' }}>
          {docsLoading ? (
            <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>文档加载中…</div>
          ) : docs.length === 0 ? (
            <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>无匹配文档。</div>
          ) : (
            <>
              {docs.map((d) => (
                <label key={d.code} style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '3px 0', fontSize: 12.5, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={selected.has(d.code)}
                    onChange={(e) => {
                      const n = new Set(selected);
                      if (e.target.checked) n.add(d.code); else n.delete(d.code);
                      setSelected(n);
                    }}
                  />
                  <span style={{ fontFamily: 'var(--font-mono)', flexShrink: 0 }}>{d.code}</span>
                  <span style={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={d.source_file}>{d.source_file}</span>
                  <span className="kbr-chip" style={{ flexShrink: 0 }}>{catLabel(d.doc_category || 'standard_files')}</span>
                  {!d.enabled && <span className="kbr-chip" style={{ color: '#b45309', flexShrink: 0 }}>已停用</span>}
                </label>
              ))}
              {docs.length >= 100 && (
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', padding: '4px 0' }}>
                  仅展示前 100 条，可用搜索缩小范围或「全选筛选结果」。
                </div>
              )}
            </>
          )}
        </div>
      )}
      {srcKb && (
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginTop: 8, flexWrap: 'wrap' }}>
          <button className="kbr-btn" disabled={docsLoading || selectingAll} onClick={selectAllFiltered}>
            {selectingAll ? '获取中…' : '全选筛选结果'}
          </button>
          <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>已选 {selected.size} 个</span>
          <button className="kbr-btn primary" disabled={saving || selected.size === 0} onClick={addRef}>
            {saving ? '保存中…' : '保存路由'}
          </button>
        </div>
      )}
    </div>
  );
}

// ─── 主页面 ───────────────────────────────────────────────────────────────────
// ─── 知识库注册管理条（多知识库选择 / 新建 / 改名 / 会话级切换当前库）────────────────
function KbRegistryBar({ isAdmin }: { isAdmin: boolean }) {
  const token = getToken()!;
  const [data, setData] = useState<KbRegistryData | null>(null);
  const [loading, setLoading] = useState(true);
  const [showManage, setShowManage] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  // 改名内联编辑
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameVal, setRenameVal] = useState('');
  // 检索路由行内折叠编辑（同时仅展开一个库）
  const [refsEditingId, setRefsEditingId] = useState<string | null>(null);
  // 新建表单
  const [newName, setNewName] = useState('');
  const [newId, setNewId] = useState('');
  const [newEmbed, setNewEmbed] = useState('');
  const [newCategory, setNewCategory] = useState('standard_files');
  // 文件类别管理（动态注册表：管理员新建/改名/删除）
  const categories = useDocCategories();
  const [catNewLabel, setCatNewLabel] = useState('');
  const [catEditingId, setCatEditingId] = useState<string | null>(null);
  const [catEditVal, setCatEditVal] = useState('');
  const [catBusy, setCatBusy] = useState(false);

  const handleCatCreate = async () => {
    const label = catNewLabel.trim();
    if (!label) { setErr('请填写类别名称'); return; }
    setCatBusy(true);
    try {
      await createDocCategory(token, label);
      setCatNewLabel('');
      setErr('');
      await refreshDocCategories();
    } catch (e: any) {
      setErr(e.message || '新建类别失败');
    } finally {
      setCatBusy(false);
    }
  };

  const handleCatRename = async (id: string) => {
    const label = catEditVal.trim();
    if (!label) { setErr('类别名称不能为空'); return; }
    setCatBusy(true);
    try {
      await updateDocCategory(token, id, label);
      setCatEditingId(null);
      setErr('');
      await refreshDocCategories();
    } catch (e: any) {
      setErr(e.message || '类别改名失败');
    } finally {
      setCatBusy(false);
    }
  };

  const handleCatDelete = async (id: string, label: string) => {
    if (!window.confirm(`确认删除类别「${label}」？\n该类别下的文件与知识库不会被删除，但类别展示将回退为类别 ID（${id}），且无法再按此类别筛选。`)) return;
    setCatBusy(true);
    try {
      await deleteDocCategory(token, id);
      setErr('');
      await refreshDocCategories();
    } catch (e: any) {
      setErr(e.message || '删除类别失败');
    } finally {
      setCatBusy(false);
    }
  };

  const load = useCallback(() => {
    setLoading(true);
    listKbRegistry(token)
      .then((d) => {
        setErr('');
        applyKbRegistry(d.kbs ?? [], d.active ?? '', d.degraded ?? false);
        // 降级快照仅含内置库：已有完整数据时不覆盖，避免管理页列表瞬时缺失用户库
        setData((prev) => (d.degraded && prev ? prev : d));
      })
      .catch((e: any) => setErr(e.message || '加载知识库列表失败'))
      .finally(() => setLoading(false));
  }, [token]);

  useEffect(() => { load(); }, [load]);

  const activeId = data?.active ?? '';   // 系统默认库（服务端活跃库，管理后台-系统设置配置）
  const currentKb = useCurrentKbId();    // 会话级选择；'' = 跟随默认库
  const effectiveId = currentKb || activeId;
  const kbs = data?.kbs ?? [];

  // 切换会话级当前知识库：仅本次登录会话生效（问答/召回全站统一），退出重新登录后回落默认库
  const handleSwitch = (kbId: string) => {
    if (!kbId || kbId === effectiveId) return;
    setCurrentKbId(kbId);
  };

  const handleRename = async (kbId: string) => {
    const name = renameVal.trim();
    if (!name) { setErr('知识库名称不能为空'); return; }
    setBusy(true);
    try {
      await renameKbRegistry(token, kbId, name);
      setRenamingId(null);
      load();
    } catch (e: any) {
      setErr(e.message || '改名失败');
    } finally {
      setBusy(false);
    }
  };

  const handleCreate = async () => {
    const name = newName.trim();
    const id = newId.trim();
    if (!name) { setErr('请填写知识库名称'); return; }
    if (!/^[A-Za-z_]+$/.test(id)) { setErr('调用 ID 仅支持英文字母与下划线'); return; }
    if (!newEmbed) { setErr('请选择 Embedding 模型'); return; }
    setBusy(true);
    try {
      await createKbRegistry(token, name, id, newEmbed, newCategory);
      setNewName(''); setNewId(''); setNewEmbed(''); setNewCategory('standard_files');
      load();
    } catch (e: any) {
      setErr(e.message || '新建知识库失败');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="kbm-kbreg">
      <span className="kbm-kbreg-label">知识库</span>
      <select
        className="kbm-kbreg-select"
        value={effectiveId}
        disabled={loading}
        onChange={(e) => handleSwitch(e.target.value)}
        title="切换当前知识库：仅本次登录会话生效（问答/召回/文档管理均跟随所选库，各库独立），退出重新登录后恢复系统默认库；默认库由管理员在系统设置中配置"
      >
        {kbs.map((kb) => (
          <option key={kb.id} value={kb.id}>{kb.name}（{kb.embed_display}）</option>
        ))}
      </select>
      {currentKb && currentKb !== activeId && (
        <span className="kbm-kbreg-hint" title="问答/召回/下方文档管理均使用会话选择的库（各库独立）；GraphRAG 图谱通道仍跟随默认库">会话库 ≠ 默认库</span>
      )}
      {isAdmin && (
        <button className="kbm-tool-btn" onClick={() => { setErr(''); setShowManage(true); }}>
          管理知识库
        </button>
      )}

      {showManage && (
        <div className="kbm-overlay" onClick={() => setShowManage(false)}>
          <div className="kbm-modal kbr-manage" onClick={(e) => e.stopPropagation()}>
            <div className="kbr-head">
              <span className="kbr-title">知识库管理</span>
              <p className="kbr-sub">
                每个知识库拥有独立的向量表与元数据命名空间；切换当前库仅影响本次登录会话的问答与召回检索，默认库（文档管理作用域）由管理员在系统设置中配置。
              </p>
              <button className="kbm-modal-close" onClick={() => setShowManage(false)}><IconClose size={18} /></button>
            </div>
            <div className="kbr-body">
              {err && <div className="kbr-err" role="alert">{err}</div>}

              {/* 现有知识库列表 */}
              <section>
                <div className="kbr-section-label">
                  知识库列表
                  {!loading && <span className="kbr-count">{kbs.length}</span>}
                </div>
                {loading ? (
                  <div className="kbr-empty">加载中…</div>
                ) : kbs.length === 0 ? (
                  <div className="kbr-empty">暂无知识库，请在下方新建。</div>
                ) : (
                  <div className="kbr-list">
                    {kbs.map((kb: KbEntry) => (
                      <div key={kb.id} className={`kbr-row ${kb.id === effectiveId ? 'active' : ''}`}>
                        <div className="kbr-row-main">
                          {renamingId === kb.id ? (
                            <input
                              className="kbr-input"
                              value={renameVal}
                              onChange={(e) => setRenameVal(e.target.value)}
                              autoFocus
                            />
                          ) : (
                            <span className="kbr-name" title={kb.name}>{kb.name}</span>
                          )}
                          <div className="kbr-meta">
                            <span className="kbr-chip" title={`调用 ID：${kb.id}`}>ID: {kb.id}</span>
                            <span className="kbr-chip embed" title={`Embedding：${kb.embed_display}`}>{kb.embed_display}</span>
                            {(kb.search_refs?.length ?? 0) > 0 && (
                              <span className="kbr-chip" title="检索路由：引用的源库数（问答时补充召回源库文档，零数据搬运）">路由 {kb.search_refs!.length}</span>
                            )}
                            {kb.id === activeId && <span className="kbr-pill-active" title="系统默认库（管理后台-系统设置中配置）">默认</span>}
                            {kb.id === effectiveId && kb.id !== activeId && <span className="kbr-pill-active">当前</span>}
                          </div>
                        </div>
                        <span className="kbr-actions">
                          <button
                            className="kbr-btn"
                            disabled={busy}
                            onClick={() => { setRefsEditingId(refsEditingId === kb.id ? null : kb.id); setErr(''); }}
                          >{refsEditingId === kb.id ? '收起路由' : '检索路由'}</button>
                          {renamingId === kb.id ? (
                            <>
                              <button className="kbr-btn primary" disabled={busy} onClick={() => handleRename(kb.id)}>保存</button>
                              <button className="kbr-btn" disabled={busy} onClick={() => setRenamingId(null)}>取消</button>
                            </>
                          ) : (
                            <button
                              className="kbr-btn"
                              disabled={busy}
                              onClick={() => { setRenamingId(kb.id); setRenameVal(kb.name); setErr(''); }}
                            >重命名</button>
                          )}
                          {kb.id !== effectiveId && (
                            <button className="kbr-btn" disabled={busy} onClick={() => handleSwitch(kb.id)}>切换到此库</button>
                          )}
                        </span>
                        {refsEditingId === kb.id && (
                          <KbSearchRefsEditor
                            token={token}
                            kb={kb}
                            kbs={kbs}
                            onSaved={load}
                            onError={(m) => setErr(m)}
                          />
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </section>

              {/* 新建知识库表单 */}
              <section>
                <div className="kbr-section-label">新建知识库</div>
                <div className="kbr-form">
                  <div className="kbr-field">
                    <label className="kbr-field-label" htmlFor="kbr-new-name">名称</label>
                    <input
                      id="kbr-new-name"
                      className="kbr-input"
                      placeholder="如：轴承知识库"
                      value={newName}
                      onChange={(e) => setNewName(e.target.value)}
                    />
                  </div>
                  <div className="kbr-field">
                    <label className="kbr-field-label" htmlFor="kbr-new-id">调用 ID</label>
                    <input
                      id="kbr-new-id"
                      className="kbr-input"
                      placeholder="仅英文字母与下划线"
                      value={newId}
                      onChange={(e) => setNewId(e.target.value)}
                    />
                  </div>
                  <div className="kbr-field full">
                    <label className="kbr-field-label" htmlFor="kbr-new-embed">Embedding 模型</label>
                    <select
                      id="kbr-new-embed"
                      className="kbr-input"
                      value={newEmbed}
                      onChange={(e) => setNewEmbed(e.target.value)}
                    >
                      <option value="">选择 Embedding 模型…</option>
                      {(data?.embed_models ?? []).map((m) => (
                        <option key={m.id || m.display} value={m.display}>{m.display}</option>
                      ))}
                    </select>
                  </div>
                  <div className="kbr-field full">
                    <label className="kbr-field-label" htmlFor="kbr-new-category">类别</label>
                    <select
                      id="kbr-new-category"
                      className="kbr-input"
                      value={newCategory}
                      onChange={(e) => setNewCategory(e.target.value)}
                    >
                      {(categories.length ? categories : [{ id: 'standard_files', label: '标准文件', builtin: true }, { id: 'brand_manual', label: '品牌手册', builtin: true }]).map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.label}{c.id === 'brand_manual' ? '（专属 VLM 全量提取·产品/索引切块）' : c.id === 'standard_files' ? '（国标条款切块）' : '（标准条款切块）'}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="kbr-field full kbr-form-actions">
                    <button className="kbr-btn primary" disabled={busy} onClick={handleCreate}>
                      {busy ? '创建中…' : '新建知识库'}
                    </button>
                  </div>
                </div>
                <p className="kbr-hint">
                  新建时将在 PolarDB 与现有知识库同一 schema 层级统一创建向量表；图谱随后缀按库隔离，图片溯源为全库共用资源。调用 ID 创建后不可修改。
                </p>
              </section>

              {/* 文件类别管理（动态注册表：新建/改名/删除；内置类别不可删除） */}
              <section>
                <div className="kbr-section-label">
                  文件类别管理
                  <span className="kbr-count">{categories.length}</span>
                </div>
                <p className="kbr-hint" style={{ marginTop: 0 }}>
                  类别用于知识库解析切块规则与文件类型标签：品牌手册走专属 VLM 全量提取，其余类别（含自定义）走标准条款切块。内置类别不可删除；删除自定义类别后，其下文件/知识库展示回退为类别 ID。
                </p>
                <div className="kbr-list">
                  {categories.map((c) => (
                    <div key={c.id} className="kbr-row">
                      <div className="kbr-row-main">
                        {catEditingId === c.id ? (
                          <input
                            className="kbr-input"
                            value={catEditVal}
                            onChange={(e) => setCatEditVal(e.target.value)}
                            autoFocus
                            maxLength={20}
                          />
                        ) : (
                          <span className="kbr-name" title={c.id}>{c.label}</span>
                        )}
                        <div className="kbr-meta">
                          <span className="kbr-chip" title={`类别 ID：${c.id}`}>ID: {c.id}</span>
                          {c.builtin && <span className="kbr-chip" title="系统内置类别：解析链路依赖，不可删除">内置</span>}
                        </div>
                      </div>
                      <span className="kbr-actions">
                        {catEditingId === c.id ? (
                          <>
                            <button className="kbr-btn primary" disabled={catBusy} onClick={() => handleCatRename(c.id)}>保存</button>
                            <button className="kbr-btn" disabled={catBusy} onClick={() => setCatEditingId(null)}>取消</button>
                          </>
                        ) : (
                          <>
                            <button
                              className="kbr-btn"
                              disabled={catBusy}
                              onClick={() => { setCatEditingId(c.id); setCatEditVal(c.label); setErr(''); }}
                            >改名</button>
                            {!c.builtin && (
                              <button className="kbr-btn" disabled={catBusy} onClick={() => handleCatDelete(c.id, c.label)}>删除</button>
                            )}
                          </>
                        )}
                      </span>
                    </div>
                  ))}
                </div>
                <div className="kbr-form" style={{ marginTop: 8 }}>
                  <div className="kbr-field full">
                    <label className="kbr-field-label" htmlFor="kbr-new-cat-label">新建类别</label>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <input
                        id="kbr-new-cat-label"
                        className="kbr-input"
                        placeholder="类别名称（最长 20 字符，如：企业标准）"
                        value={catNewLabel}
                        maxLength={20}
                        onChange={(e) => setCatNewLabel(e.target.value)}
                        onKeyDown={(e) => { if (e.key === 'Enter') handleCatCreate(); }}
                      />
                      <button className="kbr-btn primary" disabled={catBusy} onClick={handleCatCreate}>
                        {catBusy ? '处理中…' : '新建类别'}
                      </button>
                    </div>
                  </div>
                </div>
              </section>
            </div>
            <div className="kbr-foot">
              <button className="kbr-btn" onClick={() => setShowManage(false)}>关闭</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function KnowledgeBase() {
  const navigate = useNavigate();
  const token = getToken()!;
  const currentUser = getStoredUser();
  const isAdmin = currentUser?.role === 'admin';
  // 文档管理区跟随会话级当前知识库（'' = 默认库）：保证各库文件列表/数量独立，切库不累加
  const currentKb = useCurrentKbId();
  // 会话未显式切库时 currentKb=''（跟随默认库）；迁移等需显式库 ID 的操作按默认库解析
  const fallbackKbId = useDefaultKbId();
  const wikiKbId = currentKb || fallbackKbId;
  const wikiCurrentRef = useRef(wikiKbId);
  wikiCurrentRef.current = wikiKbId;
  const wikiController = useRef<AbortController | null>(null);
  const wikiSubmitting = useRef(false);
  const [wikiBusy, setWikiBusy] = useState(false);
  const [wikiControlBusy, setWikiControlBusy] = useState(false);
  const [wikiStatus, setWikiStatus] = useState<WikiStatus | null>(null);
  const [wikiBatch, setWikiBatch] = useState<WikiBatch | null>(null);
  const [wikiError, setWikiError] = useState('');
  const [wikiRefresh, setWikiRefresh] = useState(0);
  // 构建参数弹窗：范围（仅补缺失/强制重建）、是否用模型、集群全局并发槽位
  const [showWikiBuild, setShowWikiBuild] = useState(false);
  const [wikiBuildScope, setWikiBuildScope] = useState<'missing' | 'force'>('missing');
  // 勾选定向构建：打开弹窗时快照列表勾选（空 = 全库）；弹窗内可切回全库
  const [wikiBuildCodes, setWikiBuildCodes] = useState<string[]>([]);
  const [wikiUseModel, setWikiUseModel] = useState(true);
  const [wikiConcurrency, setWikiConcurrency] = useState(2);
  // 构建模型选择：空＝跟随后端默认；列表来自公开 profile-info（与问答页同源），仅影响本批
  const [wikiModel, setWikiModel] = useState('');
  const [wikiModelOptions, setWikiModelOptions] = useState<{ id: string; name: string }[]>([]);
  const [wikiModelDefault, setWikiModelDefault] = useState('');
  // 与 OSS 批量导入一致：本库批次未终态即“构建中”，弹窗切进度视图、可关窗后台继续
  const wikiRunning = !!wikiBatch && wikiBatch.kb_id === wikiKbId && !wikiBatch.terminal;
  // 构建中轮询提速至 1.5s（与 OSS 批量导入一致），空闲保持 5s
  const wikiRunningRef = useRef(false);
  wikiRunningRef.current = wikiRunning;
  const wikiProcessed = wikiBatch
    ? (wikiBatch.counts.complete || 0) + (wikiBatch.counts.failed || 0) + (wikiBatch.counts.superseded || 0)
      + (wikiBatch.counts.skipped || 0) + (wikiBatch.counts.blocked || 0) + (wikiBatch.counts.cancelled || 0)
    : 0;
  // 并发显示：优先实时 status；提交后 status 尚未返回时用 build 响应锁定值（避免“设 8 显 2”）
  const wikiSlots = wikiStatus?.kb_id === wikiKbId ? (wikiStatus.build_concurrency ?? 2)
    : wikiBatch?.kb_id === wikiKbId ? (wikiBatch.build_concurrency ?? 2) : 2;

  useEffect(() => {
    const controller = new AbortController();
    wikiController.current = controller;
    wikiSubmitting.current = false;
    setWikiBusy(false);
    // 不清空 wikiStatus/wikiBatch：展示均有 kb_id 守卫，切库不会串显；
    // 提交后刷新轮询时保留进度视图，避免闪烁（与 OSS 进度窗口体验一致）
    setWikiError('');
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      if (!isAdmin || !wikiKbId) return;
      // 单轮独立超时：任一接口慢/挂起不拖死整条轮询链（进度仍按节奏更新）
      const attempt = new AbortController();
      const relay = () => attempt.abort();
      controller.signal.addEventListener('abort', relay);
      const guard = setTimeout(() => attempt.abort(), 8000);
      try {
        const batchId = localStorage.getItem(`wiki-batch:${wikiKbId}`);
        // status/batch 并行：status 慢时批次进度不被阻塞（曾因此浮窗冻结在骨架）
        const [statusResult, batchResult] = await Promise.allSettled([
          getWikiStatus(token, wikiKbId, attempt.signal),
          batchId ? getWikiBatch(token, wikiKbId, batchId, attempt.signal) : Promise.resolve(null),
        ]);
        if (controller.signal.aborted || wikiCurrentRef.current !== wikiKbId) return;
        if (statusResult.status === 'fulfilled') setWikiStatus(statusResult.value);
        if (batchResult.status === 'fulfilled') {
          const value = batchResult.value;
          // 旧批次记录不携带锁定并发：同库继承上一次值，避免批次 GET 覆盖后“设 8 显 2”
          setWikiBatch((prev) => value && prev?.kb_id === value.kb_id && value.build_concurrency == null
            ? { ...value, build_concurrency: prev.build_concurrency } : value);
        }
        const rejected = [statusResult, batchResult].find((r) => r.status === 'rejected') as PromiseRejectedResult | undefined;
        if (rejected) {
          // 仅 status 超时/失败而批次进度正常：静默重试（status 仅展示指标），不用红字打断进度反馈
          const batchHealthy = batchResult.status === 'fulfilled' && batchResult.value != null;
          if (batchHealthy) {
            setWikiError('');
          } else {
            setWikiError(attempt.signal.aborted ? 'Wiki 状态读取超时，自动重试中'
              : rejected.reason instanceof Error ? rejected.reason.message : 'Wiki 状态读取失败');
          }
        } else {
          setWikiError('');
        }
      } catch (error) {
        if (!controller.signal.aborted && wikiCurrentRef.current === wikiKbId) {
          setWikiError(error instanceof Error ? error.message : 'Wiki 状态读取失败');
        }
      } finally {
        clearTimeout(guard);
        controller.signal.removeEventListener('abort', relay);
        if (!controller.signal.aborted) timer = setTimeout(poll, wikiRunningRef.current ? 1500 : 5000);
      }
    };
    void poll();
    return () => { controller.abort(); if (timer) clearTimeout(timer); };
  }, [wikiKbId, isAdmin, token, wikiRefresh]);

  function openWikiBuild() {
    if (!isAdmin || !wikiKbId) return;
    setWikiBuildScope('missing');
    setWikiUseModel(true);
    setWikiConcurrency(wikiSlots);
    setWikiBuildCodes([...selectedCodes]);
    setWikiModel('');
    // 模型下拉与问答页同源（profile-info 公开端点）；失败降级仅「跟随后端默认」
    getPublicProfileInfo(token).then((info) => {
      setWikiModelOptions((info.options?.llm_model || []).filter((opt) => opt.id)
        .map((opt) => ({ id: opt.id!, name: opt.display || opt.id! })));
      setWikiModelDefault(info.llm_model_display || info.llm_model || '');
    }).catch(() => { setWikiModelOptions([]); setWikiModelDefault(''); });
    setWikiError('');
    setShowWikiBuild(true);
  }

  async function handleBuildWiki() {
    const targetKb = wikiKbId;
    const controller = wikiController.current;
    if (!isAdmin || !targetKb || wikiSubmitting.current || wikiRunning || !controller || controller.signal.aborted) return;
    wikiSubmitting.current = true;
    setWikiBusy(true);
    setWikiError('');
    try {
      const batch = await buildMissingWiki(token, targetKb, {
        missing_only: wikiBuildScope === 'missing',
        force: wikiBuildScope === 'force',
        use_model: wikiUseModel,
        concurrency: wikiConcurrency,
        // 指定构建模型（空＝跟随后端默认）；仅影响本批，不改全局默认模型
        ...(wikiModel ? { model: wikiModel } : {}),
        // 勾选定向：仅构建所选文件（后端与 all_documents 互斥，单批上限 200）
        ...(wikiBuildCodes.length ? { document_codes: wikiBuildCodes } : {}),
      }, controller.signal);
      if (controller.signal.aborted || wikiCurrentRef.current !== targetKb) return;
      localStorage.setItem(`wiki-batch:${targetKb}`, batch.id);
      // 与 OSS 批量导入一致：提交后弹窗不关闭，直接切换为进度视图；关窗后由页面横幅提供「回到构建窗口」
      setWikiBatch(batch);
      setWikiRefresh(value => value + 1);
    } catch (error) {
      if (!controller.signal.aborted && wikiCurrentRef.current === targetKb) {
        setWikiError(error instanceof Error ? error.message : 'Wiki 提交失败');
      }
    } finally {
      if (!controller.signal.aborted && wikiCurrentRef.current === targetKb) {
        wikiSubmitting.current = false;
        setWikiBusy(false);
      }
    }
  }

  // 批次暂停/继续/终止：与批量重新解析一致，终止需二次确认；响应即最新批次快照
  async function handleWikiControl(action: 'pause' | 'resume' | 'terminate') {
    const batch = wikiBatch;
    if (!isAdmin || !batch || batch.kb_id !== wikiKbId || wikiControlBusy) return;
    if (action === 'terminate' && !window.confirm('确定终止本批 Wiki 构建？待处理文件将被取消，已发布卡片不受影响，可重新提交构建。')) return;
    setWikiControlBusy(true);
    setWikiError('');
    try {
      const updated = await controlWikiBatch(token, wikiKbId, batch.id, action);
      if (wikiCurrentRef.current === wikiKbId) setWikiBatch(updated);
    } catch (error) {
      if (wikiCurrentRef.current === wikiKbId) {
        setWikiError(error instanceof Error ? error.message : 'Wiki 构建控制失败');
      }
    } finally {
      setWikiControlBusy(false);
    }
  }
  useEffect(() => { initKbStore(token).catch(() => {}); }, [token]);
  // 迁移弹窗目标库候选：加载知识库注册表（含 category，用于下拉展示）
  const [kbList, setKbList] = useState<KbEntry[]>([]);
  useEffect(() => {
    listKbRegistry(token).then((d) => {
      // 同步喂全站 kbStore：initKbStore 首拉失败/降级跳过后默认库曾永久为空，
      // 导致 wikiKbId='' → 构建 Wiki 按钮禁用且 Wiki 轮询不启动（按钮失效根因）
      applyKbRegistry(d.kbs ?? [], d.active ?? '', d.degraded ?? false);
      setKbList(d.kbs || []);
    }).catch(() => {});
  }, [token]);

  const [tab, setTab] = useState<Tab>('docs');
  const [theme, toggleTheme] = useTheme();
  const [meta, setMeta] = useState<KBMeta | null>(null);
  const [docs, setDocs] = useState<KBDocument[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);  // 用户可选每页条数
  const [loading, setLoading] = useState(true);

  // 排序状态
  type SortKey = 'source_file' | 'chunk_count' | 'slice_method' | 'enabled' | 'parse_status' | 'file_type' | 'file_size' | 'created_at' | 'updated_at' | 'doc_category';
  const [sortKey, setSortKey] = useState<SortKey | null>(null);
  const [sortAsc, setSortAsc] = useState(true);
  // 用 ref 保持最新排序状态，供 loadDocs / 轮询等闭包读取
  const sortRef = useRef<{ key: SortKey | null; asc: boolean }>({ key: null, asc: true });

  // 文件类别筛选（多选：空数组=全部；元素为动态类别注册表 id）：
  // 按文档自身类型标签过滤（迁移后保留原标签），与库类别解耦；
  // 表头「文件类别」筛选按钮内多选，逗号分隔传后端（列表/计数/全量全选同口径）
  const docCats = useDocCategories();
  const [docCategory, setDocCategory] = useState<string[]>([]);
  const catRef = useRef<string[]>([]);
  const [catFilterOpen, setCatFilterOpen] = useState(false);
  // Wiki 构建状态筛选（''=全部 / built=已发布卡片 / missing=未发布）：与后端 wiki_status 同口径
  type WikiStatusFilter = '' | 'built' | 'missing';
  const [wikiFilter, setWikiFilter] = useState<WikiStatusFilter>('');
  const wikiFilterRef = useRef<WikiStatusFilter>('');
  // 来源筛选（''=全部 / local=本库原生 / external=迁入・复制件+引用条目）：与后端 origin 同口径
  type OriginFilter = '' | 'local' | 'external';
  const [originFilter, setOriginFilter] = useState<OriginFilter>('');
  const originFilterRef = useRef<OriginFilter>('');

  function handleSort(key: SortKey) {
    const newAsc = sortKey === key ? !sortAsc : true;
    const newKey = key;
    setSortKey(newKey);
    setSortAsc(newAsc);
    sortRef.current = { key: newKey, asc: newAsc };
    setPage(1);
    loadDocs(search, 1, newKey, newAsc);
  }

  // 弹窗状态
  const [chunksCode, setChunksCode] = useState<string | null>(null);
  const [settingsDoc, setSettingsDoc] = useState<KBDocument | null>(null);
  const [moveDoc, setMoveDoc] = useState<KBDocument | null>(null);
  const [showUpload, setShowUpload] = useState(false);
  const [showOssImport, setShowOssImport] = useState(false);
  const [showBatchRebuild, setShowBatchRebuild] = useState(false);
  const [showFullRebuild, setShowFullRebuild] = useState(false);
  // OSS 导入在弹窗关闭后仍在后台构建：保存后台状态用于显示「回到构建窗口」横幅
  const [ossBgStatus, setOssBgStatus] = useState<OssImportStatus | null>(null);
    // 上传构建在弹窗关闭后仍在后台进行：保存后台状态用于显示「回到构建窗口」横幅
    const [uploadBgStatus, setUploadBgStatus] = useState<UploadBuildStatus | null>(null);

  // 批量勾选
  const [selectedCodes, setSelectedCodes] = useState<Set<string>>(new Set());
  // 跨页全量全选：范围＝当前筛选（搜索/类别/Wiki 状态）下全部文件，与预览栏总数同口径；
  // 表头勾选框仍仅作用于当前页（跨页累积），二者互补
  const [selectAllBusy, setSelectAllBusy] = useState(false);
  const handleSelectAllFiltered = async () => {
    setSelectAllBusy(true);
    try {
      const res = await listAllKBDocCodes(token, search, currentKb, docCategory.join(','), wikiFilter, originFilter);
      setSelectedCodes(new Set(res.codes));
    } catch (e) {
      alert(e instanceof Error ? e.message : '全量全选失败');
    } finally {
      setSelectAllBusy(false);
    }
  };
  const [batchDeleting, setBatchDeleting] = useState(false);
  // 行内编号编辑：editingCode=正在编辑的 doc.code（null=未编辑），editingValue=输入框当前值
  const [editingCode, setEditingCode] = useState<string | null>(null);
  const [editingValue, setEditingValue] = useState('');
  // 防重复保存：Enter/Escape 已处理后，随后的 blur 不再重复触发
  const renameHandledRef = useRef(false);
  const [batchMoveOpen, setBatchMoveOpen] = useState(false);
  const [batchRebuilding, setBatchRebuilding] = useState(false);
  const [markingCompleted, setMarkingCompleted] = useState(false);
  // 批量重新解析进度（类似 OSS 导入进度跟踪）
  const [batchRebuildStatus, setBatchRebuildStatus] = useState<BatchRebuildStatus | null>(null);
  const batchPollRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // 页面图片提取状态
  const [extractingImages, setExtractingImages] = useState(false);
  const [extractImageStatus, setExtractImageStatus] = useState<ExtractPageImagesStatus | null>(null);
  const extractPollRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // OSS 签名 URL 刷新状态
  const [refreshingOss, setRefreshingOss] = useState(false);
  const handleRefreshOssUrls = async () => {
    setRefreshingOss(true);
    try {
      const result = await refreshOssUrls(token);
      alert(`OSS 签名 URL 刷新完成：\n成功 ${result.refreshed} 个，失败 ${result.failed} 个，跳过 ${result.skipped} 个`);
      loadDocs(search, page);
    } catch (e: any) {
      alert(`刷新失败：${e.message}`);
    } finally {
      setRefreshingOss(false);
    }
  };

  // 批量重新解析进度轮询
  function pollBatchRebuild() {
    getBatchRebuildStatus(token)
      .then((st) => {
        setBatchRebuildStatus(st);
        if (st.running) {
          // 先清掉可能存在的旧定时器：避免多处入口（挂载检查/弹窗打开/409 attach）
          // 并发启动多条轮询链
          if (batchPollRef.current) clearTimeout(batchPollRef.current);
          batchPollRef.current = setTimeout(pollBatchRebuild, 2000);
        } else {
          batchPollRef.current = null;
          setBatchRebuilding(false);
          loadDocs(search, page);
        }
      })
      .catch(() => {
        if (batchPollRef.current) clearTimeout(batchPollRef.current);
        batchPollRef.current = setTimeout(pollBatchRebuild, 5000);
      });
  }

  // 弹窗内暂停/继续/终止后手动刷新一次状态（不打断既有轮询）
  async function refreshBatchRebuildStatus() {
    try {
      const st = await getBatchRebuildStatus(token);
      setBatchRebuildStatus(st);
      if (st.running) setBatchRebuilding(true);
      else setBatchRebuilding(false);
    } catch { /* 忽略瞬时失败，轮询会兜底 */ }
  }

  // 组件挂载时检查是否有进行中的批量重建
  useEffect(() => {
    let alive = true;
    getBatchRebuildStatus(token)
      .then((st) => {
        if (!alive) return;
        if (st.running) {
          setBatchRebuilding(true);
          setBatchRebuildStatus(st);
          pollBatchRebuild();
        }
        // 已结束/已终止的旧记录不再预加载：否则打开弹窗时会被旧进度页占位，
        // 吞掉「开始重新解析」入口（历史 bug）
      })
      .catch(() => {});
    return () => {
      alive = false;
      if (batchPollRef.current) clearTimeout(batchPollRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 打开批量重新解析弹窗时拉取一次最新状态：任务可能在其他服务进程/其他会话
  // 发起（多 worker 部署下挂载时那次检查可能恰好落到无记录的进程而漏检），
  // 进行中则补启动轮询，让弹窗直接展示实时进度而非空白的「开始」页
  useEffect(() => {
    if (!showBatchRebuild) return;
    let alive = true;
    getBatchRebuildStatus(token)
      .then((st) => {
        if (!alive) return;
        // 只接纳「运行中」状态：已结束/已终止的旧记录不得在打开时回填，
        // 否则弹窗停在旧进度页且无发起新任务入口（历史 bug：
        // 无条件 setBatchRebuildStatus(st) 覆盖了工具栏按钮的清空动作）
        if (st.running) {
          setBatchRebuildStatus(st);
          setBatchRebuilding(true);
          if (!batchPollRef.current) pollBatchRebuild();
        }
      })
      .catch(() => {});
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showBatchRebuild]);

  // 页面图片提取进度轮询
  function pollExtractImages() {
    getExtractPageImagesStatus(token)
      .then((st) => {
        setExtractImageStatus(st);
        if (st.running) {
          extractPollRef.current = setTimeout(pollExtractImages, 2000);
        } else {
          setExtractingImages(false);
        }
      })
      .catch(() => {
        extractPollRef.current = setTimeout(pollExtractImages, 5000);
      });
  }

  // 组件挂载时检查是否有进行中的图片提取
  useEffect(() => {
    let alive = true;
    getExtractPageImagesStatus(token)
      .then((st) => {
        if (!alive) return;
        if (st.running) {
          setExtractingImages(true);
          setExtractImageStatus(st);
          pollExtractImages();
        } else if (st.total > 0) {
          setExtractImageStatus(st);
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
      if (extractPollRef.current) clearTimeout(extractPollRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleExtractPageImages() {
    const codes = [...selectedCodes];
    const scopePart = codes.length > 0 ? `所选的 ${codes.length} 个文档` : '所有已构建文档';
    if (!confirm(`确认提取${scopePart}的页面图片到 OSS？\n首次提取需要渲染 PDF，耗时较长。`)) return;
    setExtractingImages(true);
    setExtractImageStatus(null);
    try {
      await extractPageImages(token, codes);
      pollExtractImages();
    } catch (e) {
      setExtractingImages(false);
      alert(e instanceof Error ? e.message : '提取页面图片失败');
    }
  }

  // 路由规则
  const [routes, setRoutes] = useState<RouteItem[]>([]);
  const [routesTotal, setRoutesTotal] = useState(0);
  const [routesLoading, setRoutesLoading] = useState(false);
  const [routeCategory, setRouteCategory] = useState<string>('all');
  const [routesExpanded, setRoutesExpanded] = useState(false);

  // 追踪「已发起删除但服务器尚未确认」的 code 集合，防止轮询把已删文档拉回来
  const pendingDeleteCodes = useRef<Set<string>>(new Set());

  // meta 按库本地缓存（键 kb-meta:{currentKb||'_default_'}）：切库时先读缓存秒显正确
  // 文件数量，避免顶部栏在后端冷加载期间残留上一个库的数量；所有刷新回调统一写缓存。
  const setMetaCached = useCallback((m: KBMeta | null) => {
    setMeta(m);
    if (m) {
      try { localStorage.setItem(`kb-meta:${currentKb || '_default_'}`, JSON.stringify(m)); } catch { /* 配额满忽略 */ }
    }
  }, [currentKb]);

  // 请求序号防竞态：快速切换筛选/翻页/搜索时，旧请求晚返回不得覆盖新结果；
  // 轻量轮询（light）用独立序号，且不使在途的用户请求失效（只丢弃自己）
  const docsSeqRef = useRef(0);
  const docsLightSeqRef = useRef(0);

  const loadDocs = useCallback(async (q: string, p: number, sk?: SortKey | null, sa?: boolean, keepData = false, psz?: number, cat?: string[], wf?: WikiStatusFilter, light = false, og?: OriginFilter) => {
    const seq = light ? ++docsLightSeqRef.current : ++docsSeqRef.current;
    const userSeq = docsSeqRef.current;
    const stale = () => (light
      ? seq !== docsLightSeqRef.current || userSeq !== docsSeqRef.current
      : seq !== docsSeqRef.current);
    const sKey = sk !== undefined ? sk : sortRef.current.key;
    const sAsc = sa !== undefined ? sa : sortRef.current.asc;
    // 允许调用方显式指定每页条数：切换 pageSize 的 onChange 里 setPageSize 尚未生效，
    // 闭包捕获的仍是旧值，不显式传入会按旧 pageSize 请求导致列表不变
    const effSize = psz ?? pageSize;
    // 类别筛选同理：切换筛选的 onClick 里 setState 尚未生效，优先用显式传入值；
    // 多选数组 → 逗号分隔字符串传后端（空数组=全部）
    const effCat = (cat ?? catRef.current).join(',');
    const effWiki = wf ?? wikiFilterRef.current;
    const effOrigin = og ?? originFilterRef.current;
    // 先显示 localStorage 缓存，避免首次进入/翻页白屏（缓存键含 kb_id，避免切库时旧库列表混入）
    const cacheKey = `kb-docs:${currentKb || '_default_'}:${q || '_'}:${p}:${effSize}:${sKey || '_'}:${sAsc}:${effCat || '_'}:${effWiki || '_'}:${effOrigin || '_'}`;
    if (!keepData && !light) {
      try {
        const cached = localStorage.getItem(cacheKey);
        if (cached) {
          const parsed = JSON.parse(cached);
          if (Array.isArray(parsed.list)) {
            setDocs(parsed.list.filter((d: KBDocument) => !pendingDeleteCodes.current.has(d.code)));
            setTotal(parsed.total ?? parsed.list.length);
          }
        }
      } catch { /* 忽略缓存损坏 */ }
      setLoading(true);
    }
    try {
      if (light) {
        // 轻量刷新（building 轮询）：仅拉列表，不请求 count、不写缓存、不动 loading，
        // 与用户请求共用防竞态序号，过期响应直接丢弃，不覆盖新筛选结果
        const list = await listKBDocuments(token, q, p, effSize, sKey ?? '', sAsc, currentKb, effCat, effWiki, effOrigin);
        if (stale()) return;
        setDocs(list.filter((d) => !pendingDeleteCodes.current.has(d.code)));
        return;
      }
      const [list, cnt] = await Promise.all([
        listKBDocuments(token, q, p, effSize, sKey ?? '', sAsc, currentKb, effCat, effWiki, effOrigin),
        countKBDocuments(token, q, currentKb, effCat, effWiki, effOrigin),
      ]);
      if (stale()) return;
      // 统一过滤删除中的文档（轮询/缓存/响应同口径），防乐观删除被拉回
      const filtered = list.filter((d) => !pendingDeleteCodes.current.has(d.code));
      setDocs(filtered);
      setTotal(cnt);
      try { localStorage.setItem(cacheKey, JSON.stringify({ list: filtered, total: cnt })); } catch { /* 配额满忽略 */ }
    } catch (e) {
      console.error(e);
    } finally {
      if (!keepData && !light && seq === docsSeqRef.current) setLoading(false);
    }
  }, [token, pageSize, currentKb]);

  // 有文档处于 building 状态或 Wiki 批次构建中时，每 4 秒自动轻刷状态（走 loadDocs 轻量模式：
  // 筛选取 ref 实时值、防竞态丢弃过期响应，不再直接 setDocs 覆盖筛选结果）；
  // Wiki 后端逐文件实时 publish 落库，轻刷使完成文件的 wiki_built 徽标即时可见，不必等批次结束
  const hadBuildingRef = useRef(false);
  const hadWikiRunningRef = useRef(false);
  useEffect(() => {
    const hasBuilding = docs.some((d) => d.parse_status === 'building');
    if (hadBuildingRef.current && !hasBuilding) {
      // 全部解析完成后一并刷新 meta
      getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
    }
    hadBuildingRef.current = hasBuilding;
    if (hadWikiRunningRef.current && !wikiRunning) {
      // 批次刚终态：再轻刷一次收住尾部完成（后端发布实时，列表口径缓存 TTL ≤5s）
      loadDocs(search, page, undefined, undefined, true, undefined, undefined, undefined, true)
        .catch(() => { /* 忽略 */ });
    }
    hadWikiRunningRef.current = wikiRunning;
    if (!hasBuilding && !wikiRunning) return;
    const timer = setInterval(() => {
      loadDocs(search, page, undefined, undefined, true, undefined, undefined, undefined, true)
        .catch(() => { /* 忽略 */ });
    }, 4000);
    return () => clearInterval(timer);
  }, [docs, token, search, page, currentKb, loadDocs, setMetaCached, wikiRunning]);

  useEffect(() => {
    // 切库时先清空旧库列表，避免新库数据返回前短暂残留上一个库的文件（看起来像累加）
    setDocs([]); setTotal(0);
    // meta 先读按库本地缓存：有缓存秒显正确数量，无缓存置空显示占位而非上一个库的旧值
    try {
      const cachedMeta = localStorage.getItem(`kb-meta:${currentKb || '_default_'}`);
      setMeta(cachedMeta ? JSON.parse(cachedMeta) : null);
    } catch { setMeta(null); }
    getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
    loadDocs(search, page);
  }, [token, currentKb]);

  // OSS 批量导入后台轮询：弹窗关闭后仍监听构建进度，用于展示「回到构建窗口」横幅
  useEffect(() => {
    if (showOssImport) return; // 弹窗打开时由弹窗内轮询负责
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      try {
        const st = await getOssImportStatus(token);
        if (cancelled) return;
        setOssBgStatus(st);
        timer = setTimeout(poll, st.running ? 3000 : 8000);
      } catch {
        if (!cancelled) timer = setTimeout(poll, 5000);
      }
    };
    poll();
    return () => { cancelled = true; if (timer) clearTimeout(timer); };
  }, [token, showOssImport]);

  // 上传构建后台轮询：导入文档弹窗关闭时，页面级轮询上传构建进度用于显示横幅
  useEffect(() => {
    if (showUpload) return; // 弹窗打开时由弹窗内轮询负责
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      try {
        const st = await getUploadBuildStatus(token);
        if (cancelled) return;
        setUploadBgStatus(st);
        timer = setTimeout(poll, st.running ? 3000 : 8000);
      } catch {
        if (!cancelled) timer = setTimeout(poll, 5000);
      }
    };
    poll();
    return () => { cancelled = true; if (timer) clearTimeout(timer); };
  }, [token, showUpload]);

  useEffect(() => {
    if (tab === 'search' && routes.length === 0) {
      setRoutesLoading(true);
      listRoutes(token, 1, 200)
        .then((r) => { setRoutes(r.items); setRoutesTotal(r.total); })
        .catch(() => {})
        .finally(() => setRoutesLoading(false));
    }
  }, [tab, token]);

  function handleSearch(q: string) {
    setSearch(q);
    setPage(1);
    loadDocs(q, 1);
  }

  // 文件类别多选筛选：同步 ref 后显式传入新值，避免闭包读到旧筛选；
  // 勾选/取消单个类别即时生效，空选=全部；可与 Wiki/来源筛选叠加
  function applyCategoryFilter(next: string[]) {
    setDocCategory(next);
    catRef.current = next;
    setPage(1);
    loadDocs(search, 1, undefined, undefined, false, undefined, next);
  }

  function toggleCategoryFilter(id: string) {
    const cur = catRef.current;
    applyCategoryFilter(cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]);
  }

  // 清空全部筛选（类别/Wiki 状态/来源）：工具栏「清空筛选」按钮
  function handleClearAllFilters() {
    setDocCategory([]);
    catRef.current = [];
    setWikiFilter('');
    wikiFilterRef.current = '';
    setOriginFilter('');
    originFilterRef.current = '';
    setPage(1);
    loadDocs(search, 1, undefined, undefined, false, undefined, [], '', false, '');
  }

  // 切换 Wiki 构建状态筛选：与类别筛选一致，同步 ref 后显式传入新值；
  // 组内不设「全部」按钮（避免与类别筛选重复），再点当前选中项即取消筛选回全部
  function handleWikiFilter(w: WikiStatusFilter) {
    const next = w === wikiFilterRef.current ? '' : w;
    setWikiFilter(next);
    wikiFilterRef.current = next;
    setPage(1);
    loadDocs(search, 1, undefined, undefined, false, undefined, undefined, next);
  }

  // 切换来源筛选（本库文件/外部文件）：组内互斥、再点选中项即取消；可与类别/Wiki 筛选叠加
  function handleOriginFilter(o: OriginFilter) {
    const next = o === originFilterRef.current ? '' : o;
    setOriginFilter(next);
    originFilterRef.current = next;
    setPage(1);
    loadDocs(search, 1, undefined, undefined, false, undefined, undefined, undefined, false, next);
  }

  function handlePage(p: number) {
    setPage(p);
    // 翻页：保留旧表格数据，仅按钮 disabled，避免整表闪烁
    loadDocs(search, p, undefined, undefined, true);
  }

  async function handleToggle(doc: KBDocument) {
    try {
      const res = await toggleDocument(token, doc.code, currentKb);
      setDocs((prev) => prev.map((d) => d.code === doc.code ? { ...d, enabled: res.enabled } : d));
    } catch (e) {
      alert(e instanceof Error ? e.message : '切换失败');
    }
  }

  // 批量启用/停用：作用于跨页累积的全部勾选文档，仅改启用标记，不删除数据、不重建
  const [batchToggling, setBatchToggling] = useState(false);
  async function handleBatchToggle(enabled: boolean) {
    const codes = [...selectedCodes];
    if (codes.length === 0) return;
    const verb = enabled ? '启用' : '停用';
    if (!confirm(`确认${verb}所选 ${codes.length} 个文档？${enabled
      ? '启用后检索将重新召回这些文档。'
      : '停用后检索将不再召回这些文档（数据保留，可随时重新启用）。'}`)) return;
    setBatchToggling(true);
    const codeSet = new Set(codes);
    // 乐观更新当前页可见行，随后刷新保证跨页/筛选状态一致
    setDocs((prev) => prev.map((d) => codeSet.has(d.code) ? { ...d, enabled } : d));
    try {
      await batchToggleDocuments(token, codes, enabled, currentKb);
      Object.keys(localStorage).filter((k) => k.startsWith('kb-docs:')).forEach((k) => localStorage.removeItem(k));
      loadDocs(search, page);
    } catch (e) {
      alert(e instanceof Error ? e.message : `批量${verb}失败`);
      loadDocs(search, page);
    } finally {
      setBatchToggling(false);
    }
  }

  async function handleRebuild(doc: KBDocument) {
    // 权限守卫：重新解析仅限管理员（后端同步 403 拦截）
    if (!isAdmin) { alert('重新解析仅限管理员操作'); return; }
    // 正在解析时提示将中断并重新开始，其余情况普通确认
    const isBuilding = doc.parse_status === 'building';
    const tip = isBuilding
      ? `文档「${doc.source_file}」正在解析中，将中断当前解析并重新开始，是否继续？`
      : `确认重新解析文档「${doc.source_file}」？`;
    if (!confirm(tip)) return;
    try {
      // force=true：若正在解析则先中断当前解析再重新开始
      const res = await rebuildDocument(token, doc.code, true, currentKb);
      // 立即更新状态为 building，自动轮询会跟踪进度
      setDocs((prev) => prev.map((d) =>
        d.code === doc.code ? { ...d, parse_status: res.status as ParseStatus } : d
      ));
      if (res.status === 'failed') alert(res.message);
    } catch (e) {
      alert(e instanceof Error ? e.message : '重建失败');
    }
  }

  async function handleDelete(doc: KBDocument) {
    if (!confirm(`确认删除文档「${doc.source_file}」？此操作不可恢复。`)) return;
    pendingDeleteCodes.current.add(doc.code);
    setSelectedCodes(prev => { const s = new Set(prev); s.delete(doc.code); return s; });
    setDocs((prev) => prev.filter((d) => d.code !== doc.code));
    setTotal((prev) => prev - 1);
    try {
      const res = await deleteDocument(token, doc.code, currentKb);
      // 清掉列表缓存，避免刷新后从 localStorage 复活已删除文档
      Object.keys(localStorage).filter(k => k.startsWith('kb-docs:')).forEach(k => localStorage.removeItem(k));
      // 刷新统计信息
      getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
      if (res?.warnings?.length) {
        // 删除已生效但部分存储层清理未完成：如实告知残留风险
        alert(`文档已删除，但存在 ${res.warnings.length} 项清理警告（部分底层数据可能残留）：\n${res.warnings.join('\n')}\n若后续检索或列表中仍出现该文档，请再次执行删除。`);
      }
    } catch (e) {
      alert(e instanceof Error ? e.message : '删除失败');
      loadDocs(search, page);
    } finally {
      pendingDeleteCodes.current.delete(doc.code);
    }
  }

  async function handleRemoveRef(doc: KBDocument) {
    // 引用行专属：仅移除本库检索路由登记，源库向量/分片/物理文件不受影响
    if (!confirm(`确认移除对「${doc.source_file}」的引用？\n（仅取消本库引用登记，源库文档与数据完整保留）`)) return;
    try {
      await refRemoveDocuments(token, [doc.code], currentKb, doc.source_kb_id || '');
      setSelectedCodes(prev => { const s = new Set(prev); s.delete(doc.code); return s; });
      Object.keys(localStorage).filter(k => k.startsWith('kb-docs:')).forEach(k => localStorage.removeItem(k));
      loadDocs(search, page);
      getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
    } catch (e) {
      alert(e instanceof Error ? e.message : '移除引用失败');
    }
  }

  async function handleBatchDelete() {
    const codes = [...selectedCodes];
    if (codes.length === 0) return;
    if (!confirm(`确认删除所选的 ${codes.length} 个文档？此操作不可恢复。`)) return;
    setBatchDeleting(true);
    // 乐观更新：先从本地移除
    codes.forEach(c => pendingDeleteCodes.current.add(c));
    setDocs(prev => prev.filter(d => !codes.includes(d.code)));
    setTotal(prev => prev - codes.length);
    setSelectedCodes(new Set());
    try {
      const res = await batchDeleteDocuments(token, codes, currentKb);
      // 刷新统计信息
      getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
      if (res.failed.length > 0 || res.warnings?.length) {
        // 透出逐文档失败原因与清理警告，避免笼统提示无法定位问题
        const parts = [res.message];
        if (res.failed_reasons && Object.keys(res.failed_reasons).length > 0) {
          parts.push('失败原因：\n' + Object.entries(res.failed_reasons).map(([c, r]) => `• ${c}：${r}`).join('\n'));
        }
        if (res.warnings?.length) {
          parts.push('清理警告（建议重试删除以彻底清理）：\n' + res.warnings.map(w => `• ${w}`).join('\n'));
        }
        alert(parts.join('\n\n'));
        loadDocs(search, page);
      }
    } catch (e) {
      alert(e instanceof Error ? e.message : '批量删除失败');
      loadDocs(search, page);
    } finally {
      codes.forEach(c => pendingDeleteCodes.current.delete(c));
      setBatchDeleting(false);
    }
  }

  // 行内编辑保存：修改文档编号（standard_code），跨所有数据源原地改名
  async function handleRenameCode(doc: KBDocument) {
    const newCode = editingValue.trim();
    if (!newCode || newCode === doc.code) {
      setEditingCode(null);
      return;
    }
    try {
      await renameDocumentCode(token, doc.code, newCode, currentKb);
      // 本地状态同步：更新行 code、已勾选集合（避免 key/选择错位）
      setDocs(prev => prev.map(d => d.code === doc.code ? { ...d, code: newCode } : d));
      setSelectedCodes(prev => {
        if (!prev.has(doc.code)) return prev;
        const s = new Set(prev);
        s.delete(doc.code);
        s.add(newCode);
        return s;
      });
      setEditingCode(null);
      getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
    } catch (e) {
      alert(e instanceof Error ? e.message : '修改编号失败');
    }
  }

  // 批量重新解析：勾选的文档 ∪ 所有分块数为 0 的失败/未解析文档
  // （说明与确认已移入 BatchRebuildModal 弹窗，此处只负责发起与轮询）
  async function handleBatchRebuild(): Promise<string> {
    // 权限守卫：批量重新解析仅限管理员（后端同步 403 拦截）
    if (!isAdmin) return '批量重新解析仅限管理员操作';
    const codes = [...selectedCodes];
    setBatchRebuilding(true);
    setBatchRebuildStatus(null);
    try {
      const res = await batchRebuildDocuments(token, codes, true, currentKb);
      // 后端已将目标文档（含跨页未解析文件）置为 building，刷新当前页立即可见
      loadDocs(search, page);
      // 启动进度轮询
      if (res.started > 0) {
        pollBatchRebuild();
      } else {
        setBatchRebuilding(false);
      }
      return res.message;
    } catch (e) {
      // 409=已有批量重新解析进行中（可能在其他服务进程执行）：
      // attach 到运行中任务的进度轮询并刷新文档列表，而非单纯报错
      // （历史 bug：此处直接 throw，弹窗只显示错误文本，看不到进行中的进度）
      if ((e as Error & { httpStatus?: number }).httpStatus === 409) {
        // 先确认后端确有「运行中」任务再 attach：避免残留旧状态（如已终止但
        // 未清理的挂死任务）时弹出旧进度窗（历史 bug：409 无条件切进度展示）
        let actuallyRunning = true;
        try {
          const st = await getBatchRebuildStatus(token);
          actuallyRunning = !!st.running;
        } catch { actuallyRunning = true; /* 状态查询瞬时失败：保持原有进度展示行为 */ }
        if (!actuallyRunning) {
          setBatchRebuilding(false);
          setBatchRebuildStatus(null);
          throw new Error('后端存在残留的批量重新解析状态（将自动清理），请稍后重试');
        }
        pollBatchRebuild();
        loadDocs(search, page);
        return (e instanceof Error ? e.message : '已有批量重新解析进行中') + '，已切换到进度展示';
      }
      setBatchRebuilding(false);
      throw e;
    }
  }

  // 将"基本完成"（已有分块）的文档手动标记为"完成"，支持批量、多选
  async function handleMarkCompleted(codes: string[]) {
    const targets = codes.filter(Boolean);
    if (targets.length === 0) return;
    if (!confirm(
      `确认将所选 ${targets.length} 个文档标记为"完成"？\n` +
      `仅对已有分块（基本完成）的文档生效，无分块者将被跳过。`
    )) return;
    setMarkingCompleted(true);
    try {
      const res = await markDocumentsCompleted(token, targets);
      setSelectedCodes(new Set());
      loadDocs(search, page);
      getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
      alert(res.message);
    } catch (e) {
      alert(e instanceof Error ? e.message : '标记完成失败');
    } finally {
      setMarkingCompleted(false);
    }
  }

  function handleSliceSaved(code: string, method: string, docCategory?: string) {
    setDocs((prev) => prev.map((d) => d.code === code
      ? { ...d, slice_method: method, ...(docCategory ? { doc_category: docCategory } : {}) }
      : d));
    // 切换切片规则后分块数口径变化（HrRAG=条款+表格 / SimpleRAG=简单切块），
    // 重新拉取文档列表使分块数列刷新
    loadDocs(search, page);
  }

  const totalPages = Math.ceil(total / pageSize);
  const [jumpPage, setJumpPage] = useState('');

  /** 生成带省略号的页码序列：[1, '…', 4, 5, 6, '…', 122] */
  function pageNumbers(): (number | string)[] {
    if (totalPages <= 9) return Array.from({ length: totalPages }, (_, i) => i + 1);
    const pages: (number | string)[] = [1];
    const start = Math.max(2, page - 2);
    const end = Math.min(totalPages - 1, page + 2);
    if (start > 2) pages.push('…');
    for (let i = start; i <= end; i++) pages.push(i);
    if (end < totalPages - 1) pages.push('…');
    if (totalPages > 1) pages.push(totalPages);
    return pages;
  }

  return (
    <div className="kb-layout">
      {/* ── 顶栏（全站共享）+ 知识库模块信息条 ── */}
      <AppTopBar />
      <div className="kbm-modulebar">
        <div className="kbm-modulebar-info">
          <span className="kbm-modulebar-icon"><IconBook size={16} /></span>
          <div className="kbm-modulebar-text">
            <div className="kbm-modulebar-name">{meta?.name ?? 'HrRAG知识库'}</div>
            {meta && (
              <div
                className="kbm-modulebar-meta"
                title={`ID: ${meta.kb_id} | 文件数量: ${meta.total_files} | 分块数: ${meta.total_chunks} | 切片方法: ${meta.slice_method} | 知识引擎: ${meta.engine} | 负责人: ${meta.owner} | 创建人: ${meta.creator} | 更新时间: ${meta.updated_at}`}
              >
                ID: {meta.kb_id} &nbsp;|&nbsp; 文件数量: {meta.total_files} &nbsp;|&nbsp; 分块数: {meta.total_chunks} &nbsp;|&nbsp; 切片方法: {meta.slice_method} &nbsp;|&nbsp; 知识引擎: {meta.engine} &nbsp;|&nbsp; 负责人: {meta.owner} &nbsp;|&nbsp; 创建人: {meta.creator} &nbsp;|&nbsp; 更新时间: {meta.updated_at}
              </div>
            )}
          </div>
        </div>
        <KbRegistryBar isAdmin={isAdmin} />
        {isAdmin && (
          <button className="btn btn-danger btn-sm" onClick={() => setShowFullRebuild(true)}>
            <IconBolt size={15} /> 全量重构
          </button>
        )}
      </div>

      {/* ── 标签页 ── */}
      <div className="kbm-tabs-bar">
        {(['docs', 'search', 'access'] as Tab[]).map((t) => (
          <button
            key={t}
            className={`kbm-tab ${tab === t ? 'active' : ''}`}
            onClick={() => setTab(t)}
          >
            {t === 'docs' ? '文档管理' : t === 'search' ? '知识检索' : '接入管理'}
          </button>
        ))}
      </div>

      <div className="kb-body">
        {/* ══════ 文档管理标签 ══════ */}
        {tab === 'docs' && (
          <>
            {/* Wiki 覆盖统计/批次明细不在工具栏展示（避免长状态块挤压列表）；
                进度统一由后台横幅 + 构建浮窗承载 */}
            <div className="kbm-toolbar">
              {/* 第一行：操作按钮，均匀分布铺满整行 */}
              <div className="kbm-toolbar-actions">
              {isAdmin && <button className="kbm-tool-btn" onClick={openWikiBuild}
                disabled={!wikiKbId || wikiBusy}
                title={selectedCodes.size > 0 ? `仅构建列表勾选的 ${selectedCodes.size} 个文件；可配置范围/模型/并发，构建中可随时打开查看进度`
                  : '配置构建范围/模型/并发；构建中可随时打开查看进度（不重新解析原文件）'}>
                <IconBook size={15} />{wikiBusy ? '提交中…' : wikiRunning ? (wikiBatch?.control === 'paused' ? 'Wiki 已暂停' : 'Wiki 构建中…') : selectedCodes.size > 0 ? `构建 Wiki (${selectedCodes.size})` : '构建 Wiki'}
              </button>}
              <button className="kbm-tool-btn" onClick={() => setShowUpload(true)}><IconUpload size={15} />导入文档</button>
              <button
                className="kbm-tool-btn"
                onClick={() => setShowOssImport(true)}
                title="从 OSS Bucket 批量拉取文件并构建"
              ><IconFolder size={15} />OSS 批量导入</button>
              {isAdmin && <button
                className="kbm-tool-btn"
                onClick={() => {
                  // 上次批次已完成/已终止：清空旧结果，重新打开为「开始新任务」阶段；
                  // 进行中/暂停中则保留进度视图（回到构建窗口）
                  if (batchRebuildStatus && !batchRebuildStatus.running) setBatchRebuildStatus(null);
                  setShowBatchRebuild(true);
                }}
                disabled={batchRebuilding}
                title="只重新解析分块数为 0 的失败/未解析文档（含勾选文档与所有跨页未解析文档，后台顺序执行）"
              >
                <IconRefresh size={15} />
                {batchRebuilding
                  ? '构建中...'
                  : selectedCodes.size > 0 ? `批量重新解析 (${selectedCodes.size})` : '批量重新解析'}
              </button>}
              <button
                className="kbm-tool-btn"
                onClick={handleExtractPageImages}
                disabled={extractingImages}
                title="将勾选文档（或全部）的页面渲染为 JPEG 并上传 OSS，供溯源展示"
              >
                <IconDoc size={15} />{extractingImages ? '提取中...' : '提取页面图片'}
              </button>
              <button
                className="kbm-tool-btn"
                onClick={handleRefreshOssUrls}
                disabled={refreshingOss}
                title="重新签名 registry 中所有源文件的 OSS URL，解决链接过期问题"
              >
                <IconRefresh size={15} />{refreshingOss ? '刷新中...' : '刷新 OSS 签名'}
              </button>
              {selectedCodes.size > 0 && (
                <button
                  className="kbm-tool-btn"
                  onClick={() => handleMarkCompleted([...selectedCodes])}
                  disabled={markingCompleted}
                  title="将所选文档中已有分块（基本完成）的文档手动标记为完成"
                >
                  <IconCheck size={15} />{markingCompleted ? '标记中...' : `标记为完成 (${selectedCodes.size})`}
                </button>
              )}
              {selectedCodes.size > 0 && (
                <button
                  className="kbm-tool-btn"
                  onClick={() => handleBatchToggle(true)}
                  disabled={batchToggling}
                  title="批量启用所选文档：检索重新召回（仅改启用标记，不重建）"
                >
                  <IconCheck size={15} />{batchToggling ? '处理中...' : `启用所选 (${selectedCodes.size})`}
                </button>
              )}
              {selectedCodes.size > 0 && (
                <button
                  className="kbm-tool-btn"
                  onClick={() => handleBatchToggle(false)}
                  disabled={batchToggling}
                  title="批量停用所选文档：检索不再召回（数据保留，可随时重新启用）"
                >
                  <IconClose size={15} />{batchToggling ? '处理中...' : `停用所选 (${selectedCodes.size})`}
                </button>
              )}
              {selectedCodes.size > 0 && (
                <button
                  className="kbm-tool-btn"
                  onClick={() => setBatchMoveOpen(true)}
                  title="将所选文档批量迁移到同一目标知识库"
                >
                  <IconArrowRight size={15} />{`迁移所选 (${selectedCodes.size})`}
                </button>
              )}
              {selectedCodes.size > 0 && (
                <button
                  className="kbm-tool-btn danger"
                  onClick={handleBatchDelete}
                  disabled={batchDeleting}
                >
                  <IconTrash size={15} />{batchDeleting ? '删除中...' : `删除所选 (${selectedCodes.size})`}
                </button>
              )}
              </div>
              {/* 第二行：筛选分段容器（类别筛选 + 刷新）+ 搜索框，铺满整行 */}
              <div className="kbm-toolbar-filters">
                <div className="kbm-filter-group">
                  {/* 文件类别筛选已移至表头「文件类别」多选筛选按钮（动态类别注册表）；
                      此处仅保留一键清空全部筛选（类别/Wiki 状态/来源） */}
                  {(docCategory.length > 0 || wikiFilter !== '' || originFilter !== '') && (
                    <button
                      className="kbm-filter-tab"
                      onClick={handleClearAllFilters}
                      title="清空类别/Wiki 状态/来源筛选，显示全部文件"
                    >清空筛选</button>
                  )}
                  {/* Wiki 构建状态筛选：built=已发布卡片 / missing=未发布（后端 wiki_status 同口径）；
                      不设「全部」按钮（与类别筛选组重复），再点选中项即回全部 */}
                  <div style={{ display: 'flex', gap: 4 }} role="group" aria-label="按 Wiki 构建状态筛选">
                    {([['built', '已建 Wiki'], ['missing', '未建 Wiki']] as [WikiStatusFilter, string][]).map(([val, label]) => (
                      <button
                        key={val}
                        className={`kbm-filter-tab ${wikiFilter === val ? 'active' : ''}`}
                        title={wikiFilter === val ? '再点一次取消 Wiki 状态筛选'
                          : val === 'built' ? '只看已发布 Wiki 卡片的文件' : '只看尚未发布 Wiki 卡片的文件'}
                        onClick={() => handleWikiFilter(val)}
                      >{label}</button>
                    ))}
                  </div>
                  {/* 来源筛选：本库文件=本库原生 / 外部文件=迁入・复制件及引用条目；
                      不设「全部」按钮，再点选中项即回全部；可与类别/Wiki 筛选叠加 */}
                  <div style={{ display: 'flex', gap: 4 }} role="group" aria-label="按文件来源筛选">
                    {([['local', '本库文件'], ['external', '外部文件']] as [OriginFilter, string][]).map(([val, label]) => (
                      <button
                        key={val}
                        className={`kbm-filter-tab ${originFilter === val ? 'active' : ''}`}
                        title={originFilter === val ? '再点一次取消来源筛选'
                          : val === 'local' ? '只看本库原生文件（不含迁入/复制件与引用条目）'
                          : '只看从其他库迁入/复制的文件及引用条目'}
                        onClick={() => handleOriginFilter(val)}
                      >{label}</button>
                    ))}
                  </div>
                  <button className="kbm-refresh-btn" onClick={() => loadDocs(search, page)} title="刷新">
                    ↻
                  </button>
                  {/* 全量全选：选中当前筛选下所有文件（跨页）；选定标签时范围即该标签下全部文件 */}
                  <button
                    className="kbm-filter-tab"
                    onClick={handleSelectAllFiltered}
                    disabled={selectAllBusy || total === 0}
                    title="全选当前筛选下的全部文件（跨页）；启用类别/Wiki 状态/搜索筛选时，范围仅为筛选命中的文件"
                  >{selectAllBusy ? '全选中…' : `全选 (${total})`}</button>
                  {selectedCodes.size > 0 && (
                    <button
                      className="kbm-filter-tab"
                      onClick={() => setSelectedCodes(new Set())}
                      title="清空所有已勾选文件（含其他页累积的选择）"
                    >清空选择 ({selectedCodes.size})</button>
                  )}
                </div>
                <div className="kb-search-box kbm-filter-search">
                  <span className="kb-search-icon">🔍</span>
                  <input
                    placeholder="输入关键字搜索文档"
                    value={search}
                    onChange={(e) => handleSearch(e.target.value)}
                  />
                  {search && <button className="kb-search-clear" onClick={() => handleSearch('')}>×</button>}
                </div>
              </div>
            </div>

            {/* 页面图片提取进度条 */}
            {extractImageStatus && (extractImageStatus.running || extractImageStatus.total > 0) && (
              <div style={{
                margin: '0 0 12px', padding: '10px 14px',
                background: 'var(--kb-card-bg, #f9fafb)',
                border: '1px solid var(--kb-border, #e5e7eb)',
                borderRadius: 8, fontSize: 13,
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <span style={{ fontWeight: 600 }}>
                    {extractImageStatus.cancelled
                      ? `提取已终止（${extractImageStatus.done} 成功，${extractImageStatus.skipped} 跳过，${extractImageStatus.failed} 失败）`
                      : extractImageStatus.paused
                        ? `提取已暂停（${extractImageStatus.done + extractImageStatus.failed + extractImageStatus.skipped}/${extractImageStatus.total}）`
                        : extractImageStatus.running
                          ? `提取页面图片中…（${extractImageStatus.done + extractImageStatus.failed + extractImageStatus.skipped}/${extractImageStatus.total}）`
                          : `提取完成（${extractImageStatus.done} 成功，${extractImageStatus.skipped} 跳过，${extractImageStatus.failed} 失败）`
                    }
                  </span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span style={{ fontSize: 11, color: 'var(--kb-muted, #6b7280)' }}>
                      {extractImageStatus.current}
                    </span>
                    {extractImageStatus.running && (
                      <>
                        {extractImageStatus.paused ? (
                          <button
                            onClick={async () => {
                              try {
                                await resumeExtractPageImages(token);
                              } catch (e) { alert(e instanceof Error ? e.message : '恢复失败'); }
                            }}
                            style={{
                              padding: '2px 8px', fontSize: 11, borderRadius: 4,
                              border: '1px solid var(--kb-accent, #2563eb)',
                              background: 'var(--kb-accent, #2563eb)', color: '#fff', cursor: 'pointer',
                            }}
                          >恢复</button>
                        ) : (
                          <button
                            onClick={async () => {
                              try {
                                await pauseExtractPageImages(token);
                              } catch (e) { alert(e instanceof Error ? e.message : '暂停失败'); }
                            }}
                            style={{
                              padding: '2px 8px', fontSize: 11, borderRadius: 4,
                              border: '1px solid var(--kb-border, #d1d5db)',
                              background: 'transparent', cursor: 'pointer',
                              color: 'var(--kb-text, #333)',
                            }}
                          >暂停</button>
                        )}
                        <button
                          onClick={async () => {
                            if (!confirm('确认终止图片提取？')) return;
                            try {
                              await cancelExtractPageImages(token);
                            } catch (e) { alert(e instanceof Error ? e.message : '终止失败'); }
                          }}
                          style={{
                            padding: '2px 8px', fontSize: 11, borderRadius: 4,
                            border: '1px solid #dc2626',
                            background: 'transparent', cursor: 'pointer',
                            color: '#dc2626',
                          }}
                        >终止</button>
                      </>
                    )}
                  </div>
                </div>
                <div style={{
                  height: 6, borderRadius: 3, overflow: 'hidden',
                  background: 'var(--kb-border, #e5e7eb)',
                }}>
                  <div style={{
                    height: '100%', borderRadius: 3,
                    width: `${extractImageStatus.total > 0
                      ? Math.round(((extractImageStatus.done + extractImageStatus.failed + extractImageStatus.skipped) / extractImageStatus.total) * 100)
                      : 0}%`,
                    background: extractImageStatus.cancelled
                      ? '#dc2626'
                      : extractImageStatus.failed > 0 && !extractImageStatus.running
                        ? '#f59e0b'
                        : extractImageStatus.paused
                          ? '#f59e0b'
                          : 'var(--kb-accent, #2563eb)',
                    transition: 'width 0.3s ease',
                  }} />
                </div>
                {extractImageStatus.logs.length > 0 && (
                  <div style={{
                    marginTop: 6, maxHeight: 80, overflowY: 'auto',
                    fontSize: 11, color: 'var(--kb-muted, #6b7280)',
                    fontFamily: 'monospace',
                  }}>
                    {extractImageStatus.logs.slice(-5).map((log, i) => (
                      <div key={i}>{log}</div>
                    ))}
                  </div>
                )}
                {!extractImageStatus.running && (
                  <button
                    onClick={() => setExtractImageStatus(null)}
                    style={{
                      marginTop: 6, padding: '2px 10px', fontSize: 11,
                      border: '1px solid var(--kb-border, #d1d5db)',
                      borderRadius: 4, background: 'transparent', cursor: 'pointer',
                      color: 'var(--kb-muted, #6b7280)',
                    }}
                  >
                    关闭
                  </button>
                )}
              </div>
            )}

            {/* 表格：取消横向滚动，固定列宽布局自适应容器宽度，窄屏降级隐藏次要列 */}
            <div className="kb-table-wrap kbm-doc-table-wrap">
              <table className="kb-table kbm-doc-table">
                <thead>
                  <tr>
                    <th style={{ width: 36, textAlign: 'center' }}>
                      <input
                        type="checkbox"
                        checked={docs.some(d => !d.is_ref) && docs.filter(d => !d.is_ref).every(d => selectedCodes.has(d.code))}
                        ref={el => { if (el) el.indeterminate = selectedCodes.size > 0 && !docs.filter(d => !d.is_ref).every(d => selectedCodes.has(d.code)); }}
                        onChange={e => {
                          // 仅作用于当前页：勾选=并入当前页、取消=移除当前页，保留其他页已选，
                          // 使跨页累积的选择能被批量删除/迁移/重建完整处理
                          // （修复：原 new Set 覆盖/清空导致翻页全选后仅剩当前页）
                          // 引用行（is_ref）不参与勾选：无本库物理数据，物理批量操作不适用
                          setSelectedCodes(prev => {
                            const s = new Set(prev);
                            if (e.target.checked) docs.filter(d => !d.is_ref).forEach(d => s.add(d.code));
                            else docs.forEach(d => s.delete(d.code));
                            return s;
                          });
                        }}
                        title="全选/取消当前页（跨页全量全选请用工具栏「全选」按钮）"
                      />
                    </th>
                    <th className="kb-sort-th" onClick={() => handleSort('source_file')}>文档名称{sortKey === 'source_file' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" style={{ position: 'relative' }}>
                      <span onClick={() => handleSort('doc_category')} title="按文件类别排序">
                        文件类别{sortKey === 'doc_category' ? (sortAsc ? ' ↑' : ' ↓') : ''}
                      </span>
                      {/* 类别多选筛选按钮：勾选即时生效，空选=全部；选项来自动态类别注册表 */}
                      <button
                        className={`kbm-filter-tab${docCategory.length > 0 ? ' active' : ''}`}
                        style={{ marginLeft: 6, padding: '1px 6px', fontSize: 11, verticalAlign: 'middle' }}
                        onClick={(e) => { e.stopPropagation(); setCatFilterOpen((v) => !v); }}
                        title="按文件类别筛选（可多选；不勾选=全部）"
                        aria-label="按文件类别筛选"
                      >
                        <IconChevronDown size={12} />{docCategory.length > 0 ? ` ${docCategory.length}` : ''}
                      </button>
                      {catFilterOpen && (
                        <>
                          <div style={{ position: 'fixed', inset: 0, zIndex: 60 }} onClick={() => setCatFilterOpen(false)} />
                          <div
                            style={{
                              position: 'absolute', top: '100%', left: 0, zIndex: 61, minWidth: 210,
                              background: 'var(--bg-elev, #fff)', border: '1px solid var(--border-color)',
                              borderRadius: 8, boxShadow: '0 8px 24px rgba(0,0,0,0.18)',
                              padding: 8, textAlign: 'left', fontWeight: 400, cursor: 'default',
                            }}
                            onClick={(e) => e.stopPropagation()}
                          >
                            <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', padding: '2px 6px 6px' }}>
                              仅展示所选类别（不勾选=全部）
                            </div>
                            <div style={{ maxHeight: 240, overflowY: 'auto' }}>
                              {(docCats.length ? docCats : [{ id: 'standard_files', label: '标准文件', builtin: true }, { id: 'brand_manual', label: '品牌手册', builtin: true }]).map((c) => (
                                <label key={c.id} style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '4px 6px', fontSize: 12.5, cursor: 'pointer', borderRadius: 6 }}>
                                  <input
                                    type="checkbox"
                                    checked={docCategory.includes(c.id)}
                                    onChange={() => toggleCategoryFilter(c.id)}
                                  />
                                  <span>{c.label}</span>
                                </label>
                              ))}
                            </div>
                            <div style={{ display: 'flex', gap: 6, marginTop: 6, borderTop: '1px solid var(--border-color)', paddingTop: 6 }}>
                              <button className="kbm-filter-tab" onClick={() => applyCategoryFilter((docCats.length ? docCats : [{ id: 'standard_files' }, { id: 'brand_manual' }]).map((c) => c.id))}>全选</button>
                              <button className="kbm-filter-tab" onClick={() => applyCategoryFilter([])}>清空</button>
                              <button className="kbm-filter-tab" style={{ marginLeft: 'auto' }} onClick={() => setCatFilterOpen(false)}>收起</button>
                            </div>
                          </div>
                        </>
                      )}
                    </th>
                    <th className="kb-sort-th" onClick={() => handleSort('chunk_count')} style={{ textAlign: 'center' }}>分块数{sortKey === 'chunk_count' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" onClick={() => handleSort('slice_method')}>切片方法{sortKey === 'slice_method' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" onClick={() => handleSort('enabled')} style={{ textAlign: 'center' }}>启用{sortKey === 'enabled' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" onClick={() => handleSort('parse_status')} style={{ textAlign: 'center' }}>解析状态{sortKey === 'parse_status' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" onClick={() => handleSort('file_type')}>文档类型{sortKey === 'file_type' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" onClick={() => handleSort('file_size')}>文档大小{sortKey === 'file_size' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" onClick={() => handleSort('created_at')}>创建日期{sortKey === 'created_at' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th className="kb-sort-th" onClick={() => handleSort('updated_at')}>更新日期{sortKey === 'updated_at' ? (sortAsc ? ' ↑' : ' ↓') : ''}</th>
                    <th style={{ textAlign: 'center' }}>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {loading ? (
                    <tr><td colSpan={12} style={{ textAlign: 'center', padding: 40, color: '#aaa' }}>加载中...</td></tr>
                  ) : docs.length === 0 ? (
                    <tr><td colSpan={12} style={{ textAlign: 'center', padding: 40, color: '#aaa' }}>暂无数据</td></tr>
                  ) : docs.map((doc) => (
                    <tr key={doc.code} className={doc.parse_status === 'failed' ? 'row-failed' : ''}>
                      <td style={{ textAlign: 'center' }}>
                        <input
                          type="checkbox"
                          checked={selectedCodes.has(doc.code)}
                          disabled={!!doc.is_ref}
                          title={doc.is_ref ? '引用文档不参与批量操作，请用行内「移除引用」' : undefined}
                          onChange={e => {
                            setSelectedCodes(prev => {
                              const s = new Set(prev);
                              e.target.checked ? s.add(doc.code) : s.delete(doc.code);
                              return s;
                            });
                          }}
                        />
                      </td>
                      <td>
                        <div className="kbm-filename" title={doc.source_file || doc.title}>{doc.source_file}</div>
                        {editingCode === doc.code ? (
                          <input
                            autoFocus
                            className="kbm-filename-sub"
                            style={{ width: '92%', boxSizing: 'border-box', padding: '1px 4px' }}
                            value={editingValue}
                            onChange={e => setEditingValue(e.target.value)}
                            onKeyDown={e => {
                              if (e.key === 'Enter') {
                                e.preventDefault();
                                renameHandledRef.current = true;
                                handleRenameCode(doc);
                              } else if (e.key === 'Escape') {
                                e.preventDefault();
                                renameHandledRef.current = true;
                                setEditingCode(null);
                              }
                            }}
                            onBlur={() => {
                              if (renameHandledRef.current) { renameHandledRef.current = false; return; }
                              handleRenameCode(doc);
                            }}
                          />
                        ) : (
                          <div className="kbm-filename-sub" style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                            <span>{doc.code}</span>
                            {!doc.is_ref && (
                            <button
                              className="kbm-action-btn"
                              style={{ padding: '0 3px', lineHeight: 1 }}
                              title="编辑编号"
                              onClick={() => {
                                renameHandledRef.current = false;
                                setEditingValue(doc.code);
                                setEditingCode(doc.code);
                              }}
                            ><IconEdit size={12} /></button>
                            )}
                          </div>
                        )}
                      </td>
                      <td
                        onClick={() => { if (!doc.is_ref) setSettingsDoc(doc); }}
                        style={{ cursor: doc.is_ref ? 'default' : 'pointer' }}
                        title={doc.is_ref ? '引用文档：类别随源库，不可在本库修改' : '点击更改文件类别（仅改标签，不重建）'}
                      >
                        {/* 文件类型标签：随文档迁移保留（品牌手册迁入标准库仍显示品牌手册） */}
                        {doc.doc_category === 'brand_manual' ? (
                          <span style={{
                            display: 'inline-block', padding: '2px 8px', borderRadius: 999,
                            fontSize: 11, fontWeight: 600, whiteSpace: 'nowrap',
                            color: '#b45309', background: 'rgba(245, 158, 11, 0.12)',
                            border: '1px solid rgba(245, 158, 11, 0.45)',
                          }}>{catLabel(doc.doc_category)}</span>
                        ) : (
                          <span style={{
                            display: 'inline-block', padding: '2px 8px', borderRadius: 999,
                            fontSize: 11, fontWeight: 600, whiteSpace: 'nowrap',
                            color: '#1d4ed8', background: 'rgba(37, 99, 235, 0.10)',
                            border: '1px solid rgba(37, 99, 235, 0.35)',
                          }}>{catLabel(doc.doc_category || 'standard_files')}</span>
                        )}
                        {/* 引用迁移徽标：数据在源库，本库仅登记检索路由（零搬运） */}
                        {doc.is_ref && (
                          <span
                            title="引用文档：数据保留在源库，检索本库时自动召回；移除引用不影响源库"
                            style={{
                              display: 'inline-block', padding: '2px 8px', borderRadius: 999,
                              fontSize: 11, fontWeight: 600, whiteSpace: 'nowrap', marginLeft: 4,
                              color: '#7c3aed', background: 'rgba(124, 58, 237, 0.10)',
                              border: '1px solid rgba(124, 58, 237, 0.35)',
                            }}
                          >引用</span>
                        )}
                        {/* 来源库标签：统一显示「外部文件」避免列宽截断，悬停提示来源库名称与 ID */}
                        {doc.source_kb_name && (
                          <div style={{ marginTop: 3 }}>
                            <span
                              title={`来源知识库：${doc.source_kb_name}${doc.source_kb_id ? `（ID: ${doc.source_kb_id}）` : ''}`}
                              style={{
                                display: 'inline-block', padding: '2px 8px', borderRadius: 999,
                                fontSize: 11, fontWeight: 600, whiteSpace: 'nowrap',
                                color: '#0f766e', background: 'rgba(13, 148, 136, 0.10)',
                                border: '1px solid rgba(13, 148, 136, 0.35)',
                              }}
                            >外部文件</span>
                          </div>
                        )}
                      </td>
                      <td style={{ textAlign: 'center' }}>
                        <span className="kb-count">{doc.chunk_count}</span>
                      </td>
                      <td>{doc.slice_method}</td>
                      <td style={{ textAlign: 'center' }}>
                        {doc.is_ref ? (
                          <span style={{ fontSize: 11, color: '#9ca3af' }} title="引用文档启用状态随源库">—</span>
                        ) : (
                          <Toggle checked={doc.enabled} onChange={() => handleToggle(doc)} />
                        )}
                      </td>
                      <td style={{ textAlign: 'center' }}>
                        <StatusBadge status={doc.parse_status} />
                        {doc.wiki_built && (
                          <div style={{ marginTop: 3 }}>
                            <span
                              title="已发布 Wiki 卡片（构建逐文件实时落库）"
                              style={{
                                fontSize: 10.5, color: '#059669', background: '#ecfdf5',
                                border: '1px solid #a7f3d0', borderRadius: 4,
                                padding: '1px 5px', whiteSpace: 'nowrap',
                              }}
                            >Wiki 已建</span>
                          </div>
                        )}
                      </td>
                      <td>{doc.file_type}</td>
                      <td>{doc.file_size_str}</td>
                      <td className="kbm-date-cell">{doc.created_at}</td>
                      <td className="kbm-date-cell">{doc.updated_at}</td>
                      <td>
                        <div className="kbm-action-row">
                          {doc.is_ref ? (
                            <button className="kbm-action-btn danger" onClick={() => handleRemoveRef(doc)} title="仅移除本库引用登记，源库数据不受影响"><IconTrash size={14} />移除引用</button>
                          ) : (
                            <>
                          {isAdmin && <button className="kbm-action-btn" onClick={() => handleRebuild(doc)}><IconRefresh size={14} />重新解析</button>}
                          {doc.parse_status === 'partial' && (
                            <button
                              className="kbm-action-btn"
                              onClick={() => handleMarkCompleted([doc.code])}
                              disabled={markingCompleted}
                              title="已有分块，核对无误后可直接标记为完成"
                            ><IconCheck size={14} />标记完成</button>
                          )}
                          <button className="kbm-action-btn" onClick={() => setSettingsDoc(doc)}><IconGear size={14} />设置</button>
                          <button className="kbm-action-btn" onClick={() => setChunksCode(doc.code)}><IconDoc size={14} />查看分块</button>
                          <button className="kbm-action-btn" onClick={() => downloadDocument(token, doc.code, doc.oss_url || undefined, currentKb)}><IconDownload size={14} />下载</button>
                          <button className="kbm-action-btn" onClick={() => setMoveDoc(doc)} title="迁移到其他知识库"><IconArrowRight size={14} />移动</button>
                          <button className="kbm-action-btn danger" onClick={() => handleDelete(doc)}><IconTrash size={14} />删除</button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* 分页 */}
            {total > 0 && (
              <div className="kbm-pagination">
                <span className="kbm-page-info">共 {total} 条</span>
                <button
                  className="kbm-page-btn"
                  disabled={page <= 1}
                  onClick={() => handlePage(1)}
                  title="首页"
                >«</button>
                <button
                  className="kbm-page-btn"
                  disabled={page <= 1}
                  onClick={() => handlePage(page - 1)}
                >‹</button>
                {pageNumbers().map((p, i) =>
                  typeof p === 'string' ? (
                    <span key={`e${i}`} className="kbm-page-ellipsis">…</span>
                  ) : (
                    <button
                      key={p}
                      className={`kbm-page-btn ${p === page ? 'active' : ''}`}
                      onClick={() => handlePage(p)}
                    >{p}</button>
                  )
                )}
                <button
                  className="kbm-page-btn"
                  disabled={page >= totalPages}
                  onClick={() => handlePage(page + 1)}
                >›</button>
                <button
                  className="kbm-page-btn"
                  disabled={page >= totalPages}
                  onClick={() => handlePage(totalPages)}
                  title="末页"
                >»</button>
                {totalPages > 1 && (
                  <span className="kbm-page-jump">
                    跳至
                    <input
                      type="text"
                      className="kbm-page-jump-input"
                      value={jumpPage}
                      onChange={(e) => setJumpPage(e.target.value.replace(/\D/g, ''))}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          const p = parseInt(jumpPage, 10);
                          if (p >= 1 && p <= totalPages) {
                            handlePage(p);
                            setJumpPage('');
                          }
                        }
                      }}
                      placeholder=""
                    />
                    页
                  </span>
                )}
                <span className="kbm-page-size">
                  每页
                  <select
                    className="kbm-page-size-select"
                    value={pageSize}
                    onChange={(e) => {
                      const newSize = parseInt(e.target.value, 10);
                      setPageSize(newSize);
                      setPage(1);  // 切换每页条数时回到第一页
                      // 显式传入新条数：loadDocs 闭包里的 pageSize 仍是旧值
                      loadDocs(search, 1, undefined, undefined, false, newSize);
                    }}
                  >
                    <option value={20}>20</option>
                    <option value={50}>50</option>
                    <option value={100}>100</option>
                  </select>
                  条
                </span>
              </div>
            )}
          </>
        )}

        {/* ══════ 知识检索标签 ══════ */}
        {tab === 'search' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16, padding: 16 }}>
            {/* 召回问答 */}
            <RecallPanel token={token} />

            {/* 属性路由规则（可展开/收起，按品类筛选） */}
            <div style={{ border: '1px solid #e0e0e8', borderRadius: 10, overflow: 'hidden', background: '#fff' }}>
              <div
                style={{
                  padding: '12px 16px', background: '#f0f0f8', borderBottom: routesExpanded ? '1px solid #e0e0e8' : 'none',
                  display: 'flex', alignItems: 'center', gap: 12, cursor: 'pointer',
                }}
                onClick={() => setRoutesExpanded((v) => !v)}
              >
                <span style={{ fontSize: 14, fontWeight: 600, color: '#333' }}>
                  属性路由规则（共 {routesTotal} 条）
                </span>
                <span style={{ fontSize: 12, color: '#888' }}>
                  品类 + 属性关键词 → 表格定位
                </span>
                <span className={`think-toggle ${routesExpanded ? 'expanded' : ''}`} style={{ marginLeft: 'auto', fontSize: 13, color: 'var(--primary)' }}>
                  <IconChevronDown size={14} />
                  <span>{routesExpanded ? '收起' : '展开'}</span>
                </span>
              </div>
              {routesExpanded && (
                <>
                  {/* 品类切换栏 */}
                  <div style={{ padding: '8px 16px', display: 'flex', gap: 8, flexWrap: 'wrap', borderBottom: '1px solid #f0f0f4' }}>
                    <button
                      className={`kbm-tab ${routeCategory === 'all' ? 'active' : ''}`}
                      style={{ padding: '4px 12px', fontSize: 12 }}
                      onClick={() => setRouteCategory('all')}
                    >
                      全部
                    </button>
                    {[...new Set(routes.map((r) => r.category))].map((cat) => (
                      <button
                        key={cat}
                        className={`kbm-tab ${routeCategory === cat ? 'active' : ''}`}
                        style={{ padding: '4px 12px', fontSize: 12 }}
                        onClick={() => setRouteCategory(cat)}
                      >
                        {cat}
                      </button>
                    ))}
                  </div>
                  {/* 路由表 */}
                  {routesLoading ? (
                    <div className="kbm-empty">加载中...</div>
                  ) : (
                    <table className="kb-table">
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>品类</th>
                          <th>属性别名</th>
                          <th>标准号</th>
                          <th>表格 ID</th>
                          <th>目标列</th>
                          <th style={{ textAlign: 'center' }}>优先级</th>
                        </tr>
                      </thead>
                      <tbody>
                        {routes
                          .filter((r) => routeCategory === 'all' || r.category === routeCategory)
                          .map((r) => (
                            <tr key={r.id}>
                              <td style={{ color: '#aaa', fontSize: 12 }}>{r.id}</td>
                              <td><span className="kb-category-tag">{r.category}</span></td>
                              <td style={{ maxWidth: 200 }}>
                                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                                  {r.attr_aliases.slice(0, 4).map((a) => (
                                    <span key={a} className="kbm-alias-tag">{a}</span>
                                  ))}
                                  {r.attr_aliases.length > 4 && (
                                    <span className="kbm-alias-tag" style={{ background: '#eee' }}>
                                      +{r.attr_aliases.length - 4}
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td><span className="kb-code-badge">{r.standard_code}</span></td>
                              <td>{r.table_id}</td>
                              <td>{r.target_column}</td>
                              <td style={{ textAlign: 'center' }}>{r.priority}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  )}
                </>
              )}
            </div>
          </div>
        )}

        {/* ══════ 接入管理标签 ══════ */}
        {tab === 'access' && (
          <div className="kb-table-wrap" style={{ padding: 28 }}>
            <div style={{ marginBottom: 20, fontSize: 15, color: '#374151', lineHeight: 1.7 }}>
              本页列出 <b>核心对外接口</b>，全部接口请参考
              <a href={`${ACCESS_API_BASE}/docs`} target="_blank" rel="noreferrer" style={{ margin: '0 4px' }}>Swagger 在线文档</a>
              （需登录后打开）。所有接口采用 <b>Bearer Token（JWT 认证）</b>：
              使用本地账号密码经 <code>POST /api/auth/token</code> 获取 JWT。
            </div>

            <div className="kbm-access-row">
              <span className="kbm-access-label">API 服务地址</span>
              <code className="kbm-access-val">{ACCESS_API_BASE}/api</code>
            </div>
            {ACCESS_INTERNAL_BASE && (
              <div className="kbm-access-row">
                <span className="kbm-access-label">容器内部地址</span>
                <code className="kbm-access-val">{ACCESS_INTERNAL_BASE}/api</code>
                <span style={{ marginLeft: 8, fontSize: 12, color: '#6b7280' }}>
                  （供集群内服务调用，不经过公网网关，接口路径与域名一致）
                </span>
              </div>
            )}
            <div className="kbm-access-row">
              <span className="kbm-access-label">Swagger 文档</span>
              <code className="kbm-access-val">
                <a href={`${ACCESS_API_BASE}/docs`} target="_blank" rel="noreferrer">
                  {ACCESS_API_BASE}/docs
                </a>
              </code>
            </div>
            <div className="kbm-access-row">
              <span className="kbm-access-label">认证方式</span>
              <code className="kbm-access-val">Bearer Token（JWT）→ 先 POST /api/auth/token 拿 access_token</code>
            </div>

            {/* ── 核心接口表 ── */}
            <div style={{ marginTop: 28 }}>
              <h3 style={{ fontSize: 16, margin: 0, marginBottom: 14, color: '#111827' }}>
                ★ 核心接口
              </h3>
              <table className="kb-table" style={{ fontSize: 13 }}>
                <thead>
                  <tr>
                    <th style={{ width: 120 }}>功能</th>
                    <th style={{ width: 160 }}>方法 / 路径</th>
                    <th>说明</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>同步问答</td>
                    <td><code>POST /api/query</code></td>
                    <td>输入 query 返回完整回答 + 置信度 + 证据。适合批量调用。可选入参 <code>kb_id</code>（指定知识库）、<code>images</code>（多模态图片输入，最多 4 张，先经视觉模型改写为检索问题再作答）、<code>enable_wiki_routing</code> / <code>document_codes</code>（Wiki 文件路由：缺省跟随系统设置；显式启用或传文件白名单须同时传有效 <code>kb_id</code>；命中时证据含 <code>routing</code> 路由元信息，触发智能二次召回时另含 <code>agentic_recall</code> 轨迹）、<code>include_page_images</code>（是否返回页面溯源图片）、<code>enable_oss_url</code>（页面图片数据源覆盖：null 跟随管理端 OTS/OSS；true 强制走 OSS 截图渲染，未命中页并行渲染上传后渲染到回答窗口展示；false 不返回图片）。</td>
                  </tr>
                  <tr>
                    <td>流式问答</td>
                    <td><code>POST /api/query/stream</code></td>
                    <td>SSE 流式返回 token，适合前端交互场景。启用 Wiki 时额外下发 <code>routing</code> 事件；检索/生成阶段以 <code>agentic_step</code> 事件下发进度提示。配套停止生成：<code>POST /api/query/stream/cancel</code>（JSON <code>message_id</code>，取自 metadata 事件）。</td>
                  </tr>
                  <tr style={{ background: '#f0f9ff' }}>
                    <td><b>★ 检索上下文</b></td>
                    <td><code>POST /api/kb/context</code></td>
                    <td><b>核心接口</b>：输入 query 返回拼接好的检索 context 字符串（hint + 候选文本，<code>---</code> 分隔），可直接喂给调用方自有 LLM。同时返回候选元数据（标准号、条款、页码等）。可选入参：<code>kb_id</code>（指定知识库，置空默认 base_v4）、<code>enable_wiki_routing</code> / <code>document_codes</code>（Wiki 文件路由，语义与问答接口一致：缺省跟随系统设置，显式启用/白名单须显式传 <code>kb_id</code>；命中时顶层返回 <code>routing</code> 路由元信息）、<code>enable_simple_rag</code>（是否开启 SimpleRAG 检索通道，置空与平台设置保持一致）、<code>enable_keyword_search</code>（是否开启关键词 BM25 检索，<b>本接口默认 false 关闭</b>、仅用向量召回；置 null 跟随平台开关，true 强制开启；在线问答默认开启）、<code>enable_secondary_recall</code>（目录块二次召回，<b>本接口默认 false 关闭</b>；置 null 跟随平台配置，true 强制开启。二次召回会触发关键词检索，首次可能引发关键词索引冷启动重建而变慢，故默认关闭）、<code>enable_oss_url</code>（页面图片数据源覆盖：<b>null 跟随管理端「页面图片溯源」OTS/OSS 选项</b>；true 强制走 OSS 截图渲染路径（未命中页并行渲染上传后返回签名直链）；false 不返回图片）、<code>skip_rerank</code>、<code>top_k</code>。出参 <code>candidates[].oss_url</code>：承载生效数据源的页面图片签名直链（OSS 渲染直链或 OTS 快照直链），无图/关闭/L1_hint 虚拟候选（page_num=0）时为空串；响应另回显 <code>enable_oss_url</code>（是否启用）与 <code>page_image_source</code>（生效数据源）。图片直链为并行批量附加（内部并行探测/渲染/OTS 查询），不会逐候选串行拖慢响应；响应另含 <code>timings_ms</code>（服务端分阶段耗时 ms：<code>build_context</code> 检索链路、<code>oss_url_attach</code> 图片直链附加、<code>total</code> 端到端），用于延迟归因分析。</td>
                  </tr>
                  <tr>
                    <td>结构化召回</td>
                    <td><code>POST /api/kb/recall</code></td>
                    <td>返回 Top-K 结构化候选列表（rank/score/text/standard_code/clause_id/page_num），供外部做二次处理。</td>
                  </tr>
                  <tr style={{ background: '#f0f9ff' }}>
                    <td><b>★ 知识库文件清单</b></td>
                    <td><code>GET /api/kb/files</code></td>
                    <td>
                      输入知识库 ID（query 参数 <code>kb_id</code>，置空默认 base_v4，不存在返回 404），输出该库全部文档的文件名与下载链接：
                      <ul style={{ margin: '6px 0 0 20px', padding: 0 }}>
                        <li><code>files[].standard_code / file_name / title</code>：标准编号（按 code 去重，与文档列表口径一致）、源文件名、标准标题</li>
                        <li><code>files[].url</code>：下载链接。<code>url_type=oss_signed</code> 为 OSS 签名直链（服务端现场重签，<b>免 Token 直接下载</b>，有效期默认 1 年）；<code>url_type=download_api</code> 为后端下载接口相对路径（需拼服务地址前缀并携带 Bearer Token，服务端 302 重定向到 OSS 或返回文件字节流）</li>
                      </ul>
                    </td>
                  </tr>
                  <tr style={{ background: '#f0fdf4' }}>
                    <td><b>★ 上传文件 + 自动构建</b></td>
                    <td><code>POST /api/kb/upload</code></td>
                    <td>
                      上传 .pdf / .zip（ZIP 内含多个 PDF），multipart/form：
                      <ul style={{ margin: '6px 0 0 20px', padding: 0 }}>
                        <li><code>file</code>：要上传的文件</li>
                        <li><code>auto_build=true</code>：上传后立即触发知识库构建（异步）</li>
                      </ul>
                      返回 <code>standard_code</code> 和 <code>build_status</code>（pending / building），构建完成后可通过 <code>GET /api/kb/documents?search=code</code> 查询 parse_status=completed。
                    </td>
                  </tr>
                  <tr style={{ background: '#f0fdf4' }}>
                    <td><b>★ 通过 URL 上传（OSS）</b></td>
                    <td><code>POST /api/kb/upload-url</code></td>
                    <td>
                      传入 OSS 直链（如阿里云签名 URL），服务端下载后注册并构建，JSON body：
                      <ul style={{ margin: '6px 0 0 20px', padding: 0 }}>
                        <li><code>url</code>：文件直链（需以 http:// 或 https:// 开头，指向 .pdf）</li>
                        <li><code>auto_build</code>：默认 true，上传后立即触发构建</li>
                      </ul>
                      OSS 模式：本地仅构建期间暂存源文件，构建完成自动删除；文档列表返回 <code>oss_url</code>，下载直接使用该链接；重新解析时若本地文件已清理，自动从 OSS 重新拉取。
                    </td>
                  </tr>
                  <tr style={{ background: '#fffbeb' }}>
                    <td><b>★ OSS 批量拉取清单</b></td>
                    <td><code>POST /api/kb/oss/list</code></td>
                    <td>
                      按 OSS key 前缀拉取 PDF 清单并生成签名直链，JSON body：
                      <ul style={{ margin: '6px 0 0 20px', padding: 0 }}>
                        <li><code>limit</code>：拉取新文件数量上限（1-1000，仅统计新文件，已存在文件不占额度，默认 10）</li>
                        <li><code>prefix</code>：OSS 路径前缀，<b>支持一次填多个</b>（换行 / 逗号 / 分号分隔）。叶子目录（末段为数字 docId，如 <code>PROD/STANDARD_FILE/32271/</code>）直接列举其下 PDF；基目录（如 <code>PROD/STANDARD_FILE/</code>）按数字子目录递增扫描</li>
                      </ul>
                      返回 <code>items[]</code>（含 <code>file_key</code> / <code>signed_url</code> / <code>exists</code> / <code>existing_code</code>）与 <code>prefix_count</code>；清单云端 KV 留存，多端可见。
                    </td>
                  </tr>
                  <tr style={{ background: '#fffbeb' }}>
                    <td>OSS 清单（xlsx 驱动）</td>
                    <td><code>POST /api/kb/oss/list-from-xlsx</code></td>
                    <td>上传 .xlsx / .xlsm，服务端提取指定列（默认 <code>G</code>）中的 OSS 路径，按目录前缀去重后<strong>每行只解析 1 个 PDF</strong>（优先精确命中 filekey，失效则回退目录遍历取最匹配项），使清单条目数与表格行数对齐。multipart/form：<code>file</code> + <code>column</code>。响应结构同 <code>/oss/list</code>，额外含 <code>prefix_count</code> / <code>prefixes</code> / <code>missing_count</code>。</td>
                  </tr>
                  <tr style={{ background: '#fffbeb' }}>
                    <td><b>★ OSS 批量导入构建</b></td>
                    <td><code>POST /api/kb/oss/import</code></td>
                    <td>
                      将选中清单批量导入并异步构建，JSON body：
                      <ul style={{ margin: '6px 0 0 20px', padding: 0 }}>
                        <li><code>items</code>：取自 <code>/oss/list</code> 或 <code>/oss/list-from-xlsx</code> 的文件（<code>file_key</code> / <code>filename</code> / <code>signed_url</code>，仅 .pdf）</li>
                        <li><code>exists_mode</code>：已存在文件处理，<code>skip</code> 跳过 / <code>rebuild</code> 重新切片构建（默认 skip）</li>
                        <li><code>slice_method</code>：切片方式，<code>HrRAG</code> 多级索引 / <code>SimpleRAG</code> 简单切块（默认 HrRAG）</li>
                        <li><code>kb_id</code>：目标知识库 ID（导入并构建到该库），为空回落到当前活跃库</li>
                      </ul>
                      已有导入进行中（含其他副本）返回 <b>409</b>；源文件以 OSS 为准，本地副本构建后删除。
                    </td>
                  </tr>
                  <tr style={{ background: '#fffbeb' }}>
                    <td>OSS 导入进度</td>
                    <td><code>GET /api/kb/oss/import/status</code></td>
                    <td>多副本感知的导入进度（<code>running</code> / <code>paused</code> / <code>total</code> / <code>done</code> / <code>skipped</code> / <code>failed</code> / <code>current</code> / <code>logs</code>），轮询间隔建议 2~5 秒；<code>running=false</code> 且 <code>finished_at</code> 非空表示结束。配套控制：<code>POST /api/kb/oss/import/pause</code> / <code>resume</code> / <code>terminate</code>。</td>
                  </tr>
                  <tr>
                    <td>重新解析</td>
                    <td><code>POST /api/kb/document/rebuild?code=xxx&force=true</code></td>
                    <td>手动触发构建（如上传时未传 auto_build）或解析失败重试。异步执行，返回 building 后需轮询状态；<code>force=true</code> 时若正在解析中先中断再重新开始。</td>
                  </tr>
                  <tr>
                    <td>查询构建状态</td>
                    <td><code>GET /api/kb/documents?search=code</code></td>
                    <td>返回的 <code>parse_status</code>：pending / building / completed / failed。</td>
                  </tr>
                  <tr>
                    <td>文档列表</td>
                    <td><code>GET /api/kb/documents</code></td>
                    <td>分页、按搜索词过滤。</td>
                  </tr>
                  <tr>
                    <td>Wiki 轻量选档</td>
                    <td><code>POST /api/kb/route</code></td>
                    <td>仅做 Wiki 文件路由选档，返回 <code>{'{'}query, routing{'}'}</code>（选中文件、决策模型、降级原因等），不检索答案上下文、不生成回答。必填 <code>kb_id</code>；可选 <code>enable_wiki_routing</code> / <code>document_codes</code>，语义与问答接口一致。</td>
                  </tr>
                  <tr>
                    <td>知识库元信息</td>
                    <td><code>GET /api/kb/meta</code></td>
                    <td>文档数、条款数、表格数、路由数。</td>
                  </tr>
                  <tr>
                    <td>模型列表</td>
                    <td><code>GET /api/profile-info</code></td>
                    <td>公开端点（无需认证）：返回当前可用 LLM 模型列表，供选择问答接口的 <code>llm_model</code> 入参。</td>
                  </tr>
                  <tr>
                    <td>健康检查</td>
                    <td><code>GET /api/health</code></td>
                    <td>无需认证，用于探测服务可用性。</td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* ── 对接注意事项 ── */}
            <div style={{ marginTop: 28 }}>
              <h3 style={{ fontSize: 16, margin: 0, marginBottom: 14, color: '#111827' }}>
                对接注意事项
              </h3>
              <table className="kb-table" style={{ fontSize: 13 }}>
                <thead>
                  <tr>
                    <th style={{ width: 220 }}>常见问题</th>
                    <th>说明</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>获取 Token 报 422</td>
                    <td><code>/api/auth/token</code> 为 <b>form 表单</b>格式（<code>data=</code>），不是 JSON</td>
                  </tr>
                  <tr>
                    <td>请求报 401</td>
                    <td>未携带 Token 或 Token 已过期（有效期 24 小时），重新获取</td>
                  </tr>
                  <tr>
                    <td><code>/api/query</code> 频繁超时</td>
                    <td>接口含 LLM 生成，耗时较长，客户端超时建议设置为 <b>300 秒</b></td>
                  </tr>
                  <tr>
                    <td>上传后提问答非所问</td>
                    <td>构建为异步过程，轮询 <code>parse_status == completed</code> 后再提问</td>
                  </tr>
                  <tr>
                    <td>上传后文档一直未解析</td>
                    <td>未传 <code>auto_build=true</code>，可调重新解析接口手动触发</td>
                  </tr>
                  <tr>
                    <td>Wiki 路由未生效 / 报 422</td>
                    <td>Wiki 缺省跟随系统设置（管理开关开启后默认走 Wiki，仅显式 <code>enable_wiki_routing=false</code> 退出）；显式传 <code>true</code> 或 <code>document_codes</code> 白名单时<b>必须同时显式传有效 <code>kb_id</code></b>，否则 422。决策模型异常时在返回的 <code>routing.fallback_reason</code> 中回显降级原因并自动回退原检索链路，不中断问答</td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* ── 鉴权示例 ── */}
            <div style={{ marginTop: 28 }}>
              <h3 style={{ fontSize: 16, margin: 0, marginBottom: 12, color: '#111827' }}>
                调用示例
              </h3>
              <pre className="kbm-access-val" style={{
                display: 'block', padding: '14px 18px', borderRadius: 8,
                background: '#0f172a', color: '#e2e8f0', fontSize: 12.5, lineHeight: 1.7,
                overflowX: 'auto', margin: 0,
              }}>{`# 1. 获取 token（OAuth2 密码模式，本地账号）
TOKEN=$(curl -s -X POST ${ACCESS_API_BASE}/api/auth/token \\
  -d 'username=你的用户名&password=你的密码' | jq -r .access_token)

# 2. 获取检索上下文（核心接口）
curl -s -X POST ${ACCESS_API_BASE}/api/kb/context \\
  -H "Authorization: Bearer $TOKEN" \\
  -H 'Content-Type: application/json' \\
  -d '{"query": "DIN 1441-2008 中 d1 为 51 时的尺寸", "top_k": 10}'

# 3. 上传 PDF 并自动构建知识库
curl -s -X POST ${ACCESS_API_BASE}/api/kb/upload \\
  -H "Authorization: Bearer $TOKEN" \\
  -F "file=@DIN_1441-2008.pdf" \\
  -F "auto_build=true"

# 4. 通过 OSS 直链上传并自动构建（源文件保存在 OSS，本地仅构建期间暂存）
curl -s -X POST ${ACCESS_API_BASE}/api/kb/upload-url \\
  -H "Authorization: Bearer $TOKEN" \\
  -H 'Content-Type: application/json' \\
  -d '{"url": "https://your-bucket.oss-cn-hangzhou.aliyuncs.com/PROD/STANDARD_FILE/60398/GBT_9123-2010.pdf?...", "auto_build": true}'

# 5. 问答（同步）
curl -s -X POST ${ACCESS_API_BASE}/api/query \\
  -H "Authorization: Bearer $TOKEN" \\
  -H 'Content-Type: application/json' \\
  -d '{"query": "DIN 1441-2008 中 d1 为 51 时对应的螺栓直径是多少"}'`}</pre>
            </div>

          </div>
        )}
      </div>

      {/* ══════ 弹窗 ══════ */}
      {/* OSS 导入后台构建横幅：弹窗已关闭时提供「回到构建窗口」入口 */}
      {ossBgStatus?.running && !showOssImport && (
        <div className="oss-import-banner" onClick={() => setShowOssImport(true)} role="button" title="点击回到 OSS 构建进度窗口">
          <span className="oss-import-banner-icon"><IconGear size={16} /></span>
          <span className="oss-import-banner-text">
            OSS 批量导入进行中：
            {ossBgStatus.done + ossBgStatus.skipped + ossBgStatus.failed}/{ossBgStatus.total}
            {ossBgStatus.paused ? '（已暂停）' : ''}
            {ossBgStatus.cancelled ? '（正在终止…）' : ''}
          </span>
          <span className="oss-import-banner-action">查看进度 / 暂停 / 终止 ›</span>
        </div>
      )}

      {/* 上传构建后台横幅：导入文档弹窗已关闭时提供「回到构建窗口」入口 */}
      {uploadBgStatus?.running && !showUpload && (
        <div className="oss-import-banner" onClick={() => setShowUpload(true)} role="button" title="点击回到导入文档构建进度窗口">
          <span className="oss-import-banner-icon"><IconGear size={16} /></span>
          <span className="oss-import-banner-text">
            {uploadBgStatus.source || '文档上传构建'}进行中：
            {uploadBgStatus.done + uploadBgStatus.failed}/{uploadBgStatus.total}
          </span>
          <span className="oss-import-banner-action">查看进度 ›</span>
        </div>
      )}

      {/* 批量重新解析后台构建横幅：弹窗已关闭时提供「回到构建窗口」入口 */}
      {batchRebuildStatus?.running && !showBatchRebuild && (
        <div className="oss-import-banner" onClick={() => setShowBatchRebuild(true)} role="button" title="点击回到批量重新解析进度窗口">
          <span className="oss-import-banner-icon"><IconGear size={16} /></span>
          <span className="oss-import-banner-text">
            批量重新解析进行中：
            {batchRebuildStatus.done + batchRebuildStatus.failed}/{batchRebuildStatus.total}
            {batchRebuildStatus.paused ? '（已暂停）' : ''}
            {batchRebuildStatus.cancelled ? '（正在终止…）' : ''}
          </span>
          <span className="oss-import-banner-action">查看进度 / 暂停 / 终止 ›</span>
        </div>
      )}

      {/* Wiki 构建后台横幅（与 OSS 批量导入一致）：弹窗已关闭时提供「回到构建窗口」入口 */}
      {isAdmin && wikiRunning && !showWikiBuild && wikiBatch && (
        <div className="oss-import-banner" onClick={() => setShowWikiBuild(true)} role="button" title="点击回到 Wiki 构建进度窗口">
          <span className="oss-import-banner-icon"><IconGear size={16} /></span>
          <span className="oss-import-banner-text">
            Wiki 构建{wikiBatch.control === 'paused' ? '已暂停' : '进行中'}：
            {wikiBatch.phase === 'enqueuing'
              ? `入队 ${wikiBatch.enqueued + wikiBatch.reused + wikiBatch.blocked} 个未建文件${wikiBatch.skipped ? `（跳过已建 ${wikiBatch.skipped}）` : ''}`
              : `${wikiProcessed}/${wikiBatch.total}`}
          </span>
          <span className="oss-import-banner-action">查看进度 ›</span>
        </div>
      )}

      {chunksCode && (
        <ChunksModal
          code={chunksCode}
          token={token}
          sliceMethod={docs.find((d) => d.code === chunksCode)?.slice_method ?? 'HrRAG'}
          kbId={currentKb || fallbackKbId}
          onClose={() => setChunksCode(null)}
        />
      )}
      {settingsDoc && (
        <SettingsModal
          doc={settingsDoc}
          token={token}
          currentKb={currentKb || fallbackKbId}
          onClose={() => setSettingsDoc(null)}
          onSaved={handleSliceSaved}
        />
      )}
      {moveDoc && (
        <MoveModal
          doc={moveDoc}
          token={token}
          kbList={kbList}
          currentKb={currentKb || fallbackKbId}
          onClose={() => setMoveDoc(null)}
          onMoved={(mode) => {
            Object.keys(localStorage).filter((k) => k.startsWith('kb-docs:')).forEach((k) => localStorage.removeItem(k));
            if (mode === 'copy') {
              // 复制模式：源库文档保留，不能乐观删除列表项，改为刷新列表
              loadDocs(search, page);
              getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
              return;
            }
            const c = moveDoc.code;
            setDocs((prev) => prev.filter((d) => d.code !== c));
            setTotal((prev) => prev - 1);
            getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
            // 迁移触发自动重建时立即拉一次构建进度：后台横幅即刻出现（不等下轮轮询）
            getUploadBuildStatus(token).then(setUploadBgStatus).catch(() => {});
          }}
        />
      )}
      {batchMoveOpen && (
        <BatchMoveModal
          codes={[...selectedCodes]}
          token={token}
          kbList={kbList}
          currentKb={currentKb || fallbackKbId}
          onClose={() => setBatchMoveOpen(false)}
          onMoved={(movedCodes, rebuildTriggered, mode) => {
            Object.keys(localStorage).filter((k) => k.startsWith('kb-docs:')).forEach((k) => localStorage.removeItem(k));
            if (mode === 'copy') {
              // 复制模式：源库文档保留，不能乐观删除列表项/勾选，改为刷新列表
              loadDocs(search, page);
              getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
              if (rebuildTriggered) {
                getUploadBuildStatus(token).then(setUploadBgStatus).catch(() => {});
              }
              return;
            }
            const movedSet = new Set(movedCodes);
            setDocs((prev) => prev.filter((d) => !movedSet.has(d.code)));
            setTotal((prev) => Math.max(0, prev - movedSet.size));
            setSelectedCodes((prev) => {
              const next = new Set(prev);
              movedSet.forEach((c) => next.delete(c));
              return next;
            });
            getKBMeta(token, currentKb).then(setMetaCached).catch(() => {});
            if (rebuildTriggered) {
              getUploadBuildStatus(token).then(setUploadBgStatus).catch(() => {});
            }
          }}
        />
      )}
      {showUpload && (
        <UploadModal
          token={token}
          currentKb={currentKb}
          kbList={kbList}
          onClose={() => {
            setShowUpload(false);
            // 关窗立即拉一次进度：后台横幅即刻出现（不等下轮轮询），
            // 保证「回到构建窗口」入口稳定可见
            getUploadBuildStatus(token).then(setUploadBgStatus).catch(() => {});
          }}
          onUploaded={() => { loadDocs(search, page); getKBMeta(token, currentKb).then(setMetaCached).catch(() => {}); }}
        />
      )}
      {showOssImport && (
        <OssImportModal
          token={token}
          kbList={kbList}
          currentKb={currentKb || fallbackKbId}
          onClose={() => setShowOssImport(false)}
          onImported={() => { loadDocs(search, page); getKBMeta(token, currentKb).then(setMetaCached).catch(() => {}); }}
        />
      )}
      {showBatchRebuild && (
        <BatchRebuildModal
          token={token}
          selectedCount={selectedCodes.size}
          status={batchRebuildStatus}
          starting={batchRebuilding}
          isAdmin={isAdmin}
          onStart={handleBatchRebuild}
          onStatusRefresh={refreshBatchRebuildStatus}
          onDiscardRecord={() => { setBatchRebuildStatus(null); setBatchRebuilding(false); }}
          onClose={() => setShowBatchRebuild(false)}
        />
      )}
      {showFullRebuild && (
        <FullRebuildModal token={token} onClose={() => setShowFullRebuild(false)} />
      )}
      {showWikiBuild && (
        <div className="kbm-overlay" onClick={() => { if (!wikiBusy) setShowWikiBuild(false); }}>
          <div className="kbm-modal" onClick={(e) => e.stopPropagation()} style={{ maxWidth: 640 }}>
            <div className="kbm-modal-header">
              <span className="kbm-modal-title">
                <IconBook size={16} /> 构建 Wiki — {wikiKbId}
                {wikiRunning && <span style={{ marginLeft: 8, fontSize: 12, color: wikiBatch?.control === 'paused' ? '#b45309' : '#059669', fontWeight: 400 }}>
                  {wikiBatch?.control === 'paused' ? '（已暂停，可继续或终止）'
                    : wikiBatch?.phase === 'enqueuing' ? '（入队中…）' : '（构建中，可关闭窗口，稍后可随时回来查看进度）'}
                </span>}
              </span>
              <button className="kbm-modal-close" onClick={() => setShowWikiBuild(false)} disabled={wikiBusy}><IconClose size={18} /></button>
            </div>
            <div className="kbm-modal-body" style={{ padding: '20px 24px' }}>
              <div className="kbm-settings-field">
                <label className="kbm-settings-label">构建范围</label>
                {wikiBuildCodes.length > 0 && (
                  <div style={{ fontSize: 12.5, marginBottom: 6, display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <span>仅构建列表勾选的 <b>{wikiBuildCodes.length}</b> 个文件</span>
                    <button className="kbm-action-btn ghost" style={{ padding: '2px 8px', fontSize: 12 }}
                      onClick={() => setWikiBuildCodes([])} disabled={wikiBusy || wikiRunning}>改为全库构建</button>
                    {wikiBuildCodes.length > 200 && (
                      <span style={{ color: '#dc2626' }}>单批最多 200 个文件，请减少勾选或分批构建</span>
                    )}
                  </div>
                )}
                <div className="kbm-settings-radio-group">
                  <label className={`kbm-radio-item ${wikiBuildScope === 'missing' ? 'active' : ''}`}>
                    <input type="radio" name="wiki_build_scope" value="missing"
                      checked={wikiBuildScope === 'missing'} onChange={() => setWikiBuildScope('missing')} disabled={wikiBusy || wikiRunning} />
                    <span className="kbm-radio-label">仅补缺失（推荐）</span>
                    <span className="kbm-radio-desc">{wikiBuildCodes.length > 0
                      ? '只构建所选文件中尚未发布 Wiki 的，已有卡片不受影响'
                      : '只构建尚未发布 Wiki 的文件，已有卡片不受影响'}</span>
                  </label>
                  <label className={`kbm-radio-item ${wikiBuildScope === 'force' ? 'active' : ''}`}>
                    <input type="radio" name="wiki_build_scope" value="force"
                      checked={wikiBuildScope === 'force'} onChange={() => setWikiBuildScope('force')} disabled={wikiBusy || wikiRunning} />
                    <span className="kbm-radio-label">强制重建</span>
                    <span className="kbm-radio-desc">{wikiBuildCodes.length > 0
                      ? '重新构建所选文件；保留人工标注，覆盖模型生成内容'
                      : '重新构建全部文件；保留人工标注，覆盖模型生成内容'}</span>
                  </label>
                </div>
              </div>
              <div className="kbm-settings-field">
                <label className="kbm-settings-label">生成方式</label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input type="checkbox" checked={wikiUseModel} onChange={(e) => setWikiUseModel(e.target.checked)} disabled={wikiBusy || wikiRunning} />
                  使用模型生成卡片（关闭后仅规则抽取，不调用模型）
                </label>
                {wikiUseModel && (
                  <div style={{ marginTop: 8 }}>
                    <select className="kbr-input" value={wikiModel} disabled={wikiBusy || wikiRunning}
                      onChange={(e) => setWikiModel(e.target.value)}>
                      <option value="">跟随后端默认{wikiModelDefault ? `（${wikiModelDefault}）` : ''}</option>
                      {wikiModelOptions.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                    </select>
                    <div style={{ fontSize: 12, opacity: 0.75, marginTop: 4 }}>
                      仅影响本批构建的模型生成，不修改后端默认模型；不同模型的任务不互相复用。
                    </div>
                  </div>
                )}
              </div>
              <div className="kbm-settings-field">
                <label className="kbm-settings-label">并发槽位（集群全局，当前 {wikiSlots}）</label>
                <select className="kbr-input" value={wikiConcurrency} disabled={wikiBusy || wikiRunning}
                  onChange={(e) => setWikiConcurrency(Number(e.target.value))}>
                  {[1, 2, 4, 8, 16, 32].map((n) => <option key={n} value={n}>{n} 并发</option>)}
                </select>
                <div style={{ fontSize: 12, opacity: 0.75, marginTop: 4 }}>
                  所有知识库与环境共享同一组槽位；提高并发可加快构建，但会增加模型服务压力。
                </div>
              </div>

              {/* 构建进度视图（与 OSS 批量导入的阶段 3 视觉/交互对齐）：有本库批次记录即展示，重开窗口自动恢复 */}
              {wikiBatch?.kb_id === wikiKbId && (wikiBatch.total > 0 || wikiBatch.phase === 'enqueuing') && (
                <div style={{
                  padding: '10px 12px', background: '#f0fdf4', borderRadius: 8,
                  fontSize: 12.5, marginBottom: 10,
                }}>
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>
                    {wikiBatch.phase === 'enqueuing'
                      ? <>入队中…已处理 {wikiBatch.enqueued + wikiBatch.reused + wikiBatch.blocked} 个未建文件
                        （入队 {wikiBatch.enqueued} · 复用 {wikiBatch.reused} · 阻塞 {wikiBatch.blocked}{wikiBatch.skipped ? ` · 跳过已建 ${wikiBatch.skipped}` : ''}）</>
                      : <>进度：{wikiProcessed}/{wikiBatch.total}
                        （已发布 {wikiBatch.counts.complete || 0} · 失败 {wikiBatch.counts.failed || 0}
                        · 阻塞 {wikiBatch.counts.blocked || 0} · 待处理 {(wikiBatch.counts.pending || 0) + (wikiBatch.counts.running || 0)}
                        {(wikiBatch.counts.cancelled || 0) > 0 && <> · 已取消 {wikiBatch.counts.cancelled}</>}）</>}
                    {wikiBatch.terminal && <span style={{ color: wikiBatch.control === 'terminated' ? '#b45309' : '#059669' }}> — {wikiBatch.control === 'terminated'
                      ? '本批已终止，未处理文件已取消'
                      : (wikiBatch.counts.failed || wikiBatch.counts.blocked || wikiBatch.counts.superseded || wikiBatch.counts.cancelled)
                        ? '本批结束，存在未完成文件' : wikiBatch.total ? '本批处理完成' : '没有需要补建的文件'}</span>}
                  </div>
                  <div style={{ color: '#374151', marginBottom: 4 }}>
                    目标知识库：{wikiKbId}（UAT/PRO 共用内容，发起构建时锁定）
                    {wikiBatch.params && <> · {wikiBatch.params.force ? '强制重建' : '仅补缺失'} · {wikiBatch.params.use_model ? '模型生成' : '规则抽取'}
                      {wikiBatch.params.use_model && wikiBatch.params.model
                        ? `（${wikiModelOptions.find((m) => m.id === wikiBatch.params!.model)?.name || wikiBatch.params.model}）` : ''}</>}
                    {' '}· 并发 {wikiSlots}
                  </div>
                  {/* 进度条（与 OSS 一致）：入队完成后按已处理/总数展示；复用 kbm-wiki-progress 主题样式 */}
                  {wikiBatch.phase !== 'enqueuing' && wikiBatch.total > 0 && (
                    <div className="kbm-wiki-progress" role="progressbar" aria-label="Wiki 构建进度"
                      aria-valuenow={Math.min(100, Math.round((wikiProcessed / wikiBatch.total) * 100))} aria-valuemin={0} aria-valuemax={100}>
                      <div className="kbm-wiki-progress-fill"
                        style={{
                          width: `${Math.min(100, Math.round((wikiProcessed / wikiBatch.total) * 100))}%`,
                          ...(wikiBatch.control === 'paused' ? { background: '#f59e0b' } : {}),
                        }} />
                      <span className="kbm-wiki-progress-text">
                        {Math.min(100, Math.round((wikiProcessed / wikiBatch.total) * 100))}%（{wikiProcessed}/{wikiBatch.total}）
                      </span>
                    </div>
                  )}
                  {/* 暂停/继续/终止（与批量重新解析一致）：未终态即可控制，在飞任务优雅跑完 */}
                  {!wikiBatch.terminal && (
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 6, flexWrap: 'wrap' }}>
                      {wikiBatch.control === 'paused' ? (
                        <button className="kbm-action-btn primary" style={{ padding: '4px 12px', fontSize: 12 }}
                          onClick={() => handleWikiControl('resume')} disabled={wikiControlBusy}>
                          {wikiControlBusy ? '提交中…' : '继续构建'}
                        </button>
                      ) : (
                        <button className="kbm-action-btn ghost" style={{ padding: '4px 12px', fontSize: 12 }}
                          onClick={() => handleWikiControl('pause')} disabled={wikiControlBusy}>
                          {wikiControlBusy ? '提交中…' : '暂停'}
                        </button>
                      )}
                      <button className="kbm-action-btn ghost" style={{ padding: '4px 12px', fontSize: 12, color: '#dc2626' }}
                        onClick={() => handleWikiControl('terminate')} disabled={wikiControlBusy}>终止</button>
                      <span style={{ color: '#6b7280' }}>
                        {wikiBatch.control === 'paused' ? '已暂停：待处理文件不再调度，在飞任务跑完后停止'
                          : '暂停后待处理文件不再调度，可随时继续；终止将取消待处理文件'}
                      </span>
                    </div>
                  )}
                  {wikiBatch.phase === 'failed' && <div style={{ color: '#dc2626' }}>入队失败：{wikiBatch.error || 'wiki_batch_enqueue_failed'}，可重新提交构建</div>}
                  {wikiBatch.results.length > 0 && (
                    <div style={{
                      marginTop: 6, maxHeight: 120, overflowY: 'auto', fontSize: 11.5,
                      color: '#6b7280', whiteSpace: 'pre-wrap',
                    }}>
                      {[...wikiBatch.results].sort((a, b) => (b.completed_at || 0) - (a.completed_at || 0)).slice(0, 8).map((result) => (
                        <div key={result.code}>{result.code}：{result.status}{result.reason ? `（${result.reason}）` : ''}{result.error ? `（${result.error}）` : ''}</div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {wikiError && <div role="alert" className="settings-warn">Wiki：{wikiError}</div>}
              <div style={{ fontSize: 12, opacity: 0.75 }}>
                提交后本窗口直接展示进度；可关闭窗口后台继续构建，稍后随时回来查看。不重新解析原文件。
              </div>
            </div>
            <div className="kbm-modal-footer">
              <button className="kbm-action-btn ghost" onClick={() => setShowWikiBuild(false)} disabled={wikiBusy}>
                {wikiRunning ? '关闭（后台继续构建）' : '关闭'}
              </button>
              <button className="kbm-action-btn primary" onClick={handleBuildWiki} disabled={wikiBusy || wikiRunning || !wikiKbId || wikiBuildCodes.length > 200}>
                {wikiBusy ? '提交中…' : wikiRunning ? '构建中...' : '开始构建'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
