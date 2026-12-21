import { useCallback, useEffect, useState, type CSSProperties, type ReactNode } from 'react';
import { Fragment } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import {
  type AdminLog,
  type AdminStats,
  type AdminUser,
  type ApiProfileInfo,
  type BuildConfigInfo,
  type EvalParamsInfo,
  type GraphBuildConfigInfo,
  type KbRegistryData,
  type ModelProvidersView,
  type PermissionKind,
  type PermissionRequest,
  type PromptTemplate,
  type ProviderTestResult,
  type User,
  type WikiSettings,
  activatePromptTemplate,
  createPermissionRequest,
  createPromptTemplate,
  createUser,
  deleteModelProvider,
  deletePromptTemplate,
  deleteUser,
  exportLogs,
  fetchMe,
  getAdminGraphBuildConfig,
  getApiProfileSetting,
  getBuildConfig,
  getEvalParams,
  getHierarchySearchSetting,
  getImageEvidenceSetting,
  getImageSourceSetting,
  getKeywordSearchSetting,
  getLogCount,
  getModelProviders,
  getMyPermissions,
  getOverview,
  getPromptTemplates,
  getSimpleRagSetting,
  getStats,
  getAdminPresetQuestions,
  getWikiRouteComposition,
  getWikiSettings,
  listKbRegistry,
  listLogs,
  listPermissionRequests,
  listUsers,
  resetAdminGraphBuildConfig,
  resetBuildConfig,
  resetPassword,
  resetPromptTemplate,
  reviewPermissionRequest,
  setActiveKb,
  setAdminPresetQuestions,
  setApiProfileSetting,
  setHierarchySearchSetting,
  setImageEvidenceSetting,
  setImageSourceSetting,
  setKeywordSearchSetting,
  setSimpleRagSetting,
  setWikiRouteComposition,
  setWikiSettings as updateWikiSettings,
  testModelProvider,
  updateAdminGraphBuildParam,
  updateBuildParam,
  updateEvalParams,
  updateModelBinding,
  updateProfileParam,
  updatePromptTemplate,
  updateUserModelConfig,
  updateUserRole,
  upsertModelProvider,
} from '../api';
import { clearAuth, getStoredUser, getToken, saveAuth } from '../auth';
import { useTheme } from '../hooks/useTheme';
import AppTopBar from '../components/AppTopBar';
import { IconUser, IconChat, IconDoc, IconBolt, IconChart } from '../components/icons';

type Tab = 'stats' | 'users' | 'logs' | 'settings';

const API_PROFILE_STORAGE_KEY = 'epistis_api_profile';

// 评测参数（全局限速）字段定义：主/图谱统一受同组并发上限约束
const EVAL_PARAM_FIELDS: {
  key: keyof EvalParamsInfo['params'];
  label: string;
  hint: string;
}[] = [
  { key: 'workers', label: '评测总并发', hint: '线程池 worker 数 = 同时处理用例数（主/图谱统一）；各阶段实际并发不超过此值，调大阶段并发需同步调大此项' },
  { key: 'answer_concurrency', label: '回答模型并发度', hint: '检索+答题阶段全局并发上限（默认模型 RPM 40000/TPM 3000万，余量充足可放宽）' },
  { key: 'judge_concurrency', label: '评测模型并发度', hint: '评判+质量评分+安全阶段全局并发上限（评测模型 RPM 3000，推荐 64-128，最高 256，且不超过评测总并发）' },
  { key: 'api_concurrency', label: '检索 API 输出并发度', hint: 'retrieve / graph_query 调用并发上限' },
  { key: 'case_timeout', label: '单条用例超时（秒）', hint: '主模块单条用例超时' },
  { key: 'graph_timeout', label: '图谱单条检索超时（秒）', hint: '图谱模块单条检索超时' },
];

// 长说明文本折叠器：默认收起仅显示单行预览，点击预览或按钮展开/收起（平滑高度动画）
function FoldDesc({ children, style }: { children: ReactNode; style?: CSSProperties }) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`fold-desc${open ? ' open' : ''}`} style={style}>
      <div className="fold-desc-clip">
        <div className="fold-desc-inner">
          <div className="settings-desc">{children}</div>
        </div>
      </div>
      {!open && (
        <div
          className="settings-desc fold-desc-preview"
          title="点击展开详情"
          onClick={() => setOpen(true)}
        >
          {children}
        </div>
      )}
      <button
        type="button"
        className="fold-desc-toggle"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="fold-desc-chevron" aria-hidden="true">▾</span>
        {open ? '收起' : '展开详情'}
      </button>
    </div>
  );
}

export default function Admin() {
  const navigate = useNavigate();
  const location = useLocation();
  // 返回来源模块（从知识图谱进入时回 /graph 并恢复标签页），默认回问答主模块
  const adminBackTo = (location.state as { from?: string } | null)?.from === '/graph' ? '/graph' : '/chat';
  const adminBackTab = (location.state as { tab?: string } | null)?.tab;
  const token = getToken()!;
  const [user, setUser] = useState<User | null>(getStoredUser());
  const [tab, setTab] = useState<Tab>('stats');

  // Stats
  const [stats, setStats] = useState<AdminStats | null>(null);

  // Users
  const [users, setUsers] = useState<AdminUser[]>([]);
  const [newUsername, setNewUsername] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [newRole, setNewRole] = useState('user');
  const [showCreate, setShowCreate] = useState(false);

  // Logs
  const [logs, setLogs] = useState<AdminLog[]>([]);
  const [logPage, setLogPage] = useState(1);
  const [logTotal, setLogTotal] = useState(0);
  const [logFilterUser, setLogFilterUser] = useState<number | undefined>(undefined);
  // 日志搜索：logSearchInput 为输入缓冲，logSearch 为已提交生效的关键词（Enter/搜索按钮触发）
  const [logSearchInput, setLogSearchInput] = useState('');
  const [logSearch, setLogSearch] = useState('');
  const [expandedLog, setExpandedLog] = useState<string | null>(null);
  const [logPageSize, setLogPageSize] = useState(20);
  const [jumpLogPage, setJumpLogPage] = useState('');
  // 日志扩展筛选：时间范围（北京时间日期，含当日）/ 来源 / 反馈
  const [logStart, setLogStart] = useState('');
  const [logEnd, setLogEnd] = useState('');
  const [logSource, setLogSource] = useState('');       // ''=全部 / real=真实问答 / eval=仅评测
  const [logFeedback, setLogFeedback] = useState('');   // ''=全部 / like / dislike / none
  // 导出弹层
  const [showExport, setShowExport] = useState(false);
  const [exportMode, setExportMode] = useState<'questions' | 'qa'>('questions');
  const [exportFormat, setExportFormat] = useState<'md' | 'csv' | 'json'>('md');
  const [exportLimit, setExportLimit] = useState(10000);
  const [exportIncludeContext, setExportIncludeContext] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState('');
  // 导出弹层独立筛选（对齐评测导入弹层：用户/关键词/时间范围/来源/反馈），
  // 打开时从工具栏筛选初始化，弹层内可独立调整，不影响列表筛选
  const [exUser, setExUser] = useState<number | undefined>(undefined);
  const [exSearch, setExSearch] = useState('');
  const [exStart, setExStart] = useState('');
  const [exEnd, setExEnd] = useState('');
  const [exSource, setExSource] = useState('real');     // 对齐导入默认：排除评测记录防回流
  const [exFeedback, setExFeedback] = useState('');
  const [exTotal, setExTotal] = useState<number | null>(null);

  // Settings
  const [imgEvidence, setImgEvidence] = useState(false);
  const [imgEvidenceLoading, setImgEvidenceLoading] = useState(false);
  const [imgSource, setImgSource] = useState<string>('ots_snapshot');
  const [imgSourceLoading, setImgSourceLoading] = useState(false);
  const [hierarchySearch, setHierarchySearch] = useState(false);
  const [hierarchySearchLoading, setHierarchySearchLoading] = useState(false);
  const [simpleRag, setSimpleRag] = useState(true);
  const [simpleRagLoading, setSimpleRagLoading] = useState(false);
  const [rerank, setRerank] = useState(true);
  const [rerankLoading, setRerankLoading] = useState(false);
  const [keywordSearch, setKeywordSearch] = useState(true);
  const [keywordSearchLoading, setKeywordSearchLoading] = useState(false);
  // Wiki 路由检索组成：Top K（≤10）＋标准槽位＋品牌槽位（独立可配，默认 2+2 总 4）
  const [wikiComp, setWikiComp] = useState<{ top_k: number; std_slots: number; brand_slots: number }>({ top_k: 4, std_slots: 2, brand_slots: 2 });
  const [wikiCompLoading, setWikiCompLoading] = useState(false);
  // Wiki＋决策模型路由管理开关（按环境/profile/知识库隔离；此处选库不切换活跃库）
  const [wikiKbId, setWikiKbId] = useState('');
  const [wikiSettings, setWikiSettings] = useState<WikiSettings | null>(null);
  const [wikiLoading, setWikiLoading] = useState(false);
  const [wikiSaving, setWikiSaving] = useState(false);
  const [wikiError, setWikiError] = useState('');
  // 推荐问题（按知识库配置；此处选库不切换活跃库）
  const [presetKbId, setPresetKbId] = useState('');
  const [presetText, setPresetText] = useState('');
  const [presetLoading, setPresetLoading] = useState(false);
  const [presetSaving, setPresetSaving] = useState(false);
  const [presetError, setPresetError] = useState('');
  // 提示词模板（全体用户可切换/新建；仅管理员可编辑/删除/恢复默认）
  const [promptTemplates, setPromptTemplates] = useState<PromptTemplate[]>([]);
  const [promptActiveId, setPromptActiveId] = useState('');
  const [promptSelectedId, setPromptSelectedId] = useState('');
  const [promptName, setPromptName] = useState('');
  const [promptContent, setPromptContent] = useState('');
  const [promptLoading, setPromptLoading] = useState(false);
  const [promptSaving, setPromptSaving] = useState(false);
  const [promptError, setPromptError] = useState('');
  const [promptMsg, setPromptMsg] = useState('');
  const [promptCreating, setPromptCreating] = useState(false);
  const [promptNewName, setPromptNewName] = useState('');
  const [promptNewContent, setPromptNewContent] = useState('');
  // 默认知识库（服务端活跃库：所有用户登录后回落的默认项 + 文档管理作用域）
  const [kbReg, setKbReg] = useState<KbRegistryData | null>(null);
  const [kbRegLoading, setKbRegLoading] = useState(false);
  const [kbSwitching, setKbSwitching] = useState(false);
  const [apiProfile, setApiProfile] = useState<ApiProfileInfo | null>(null);
  const [profileLoading, setProfileLoading] = useState(false);
  const [paramUpdating, setParamUpdating] = useState<string | null>(null);
  const [buildConfig, setBuildConfig] = useState<BuildConfigInfo | null>(null);
  const [buildConfigLoading, setBuildConfigLoading] = useState(false);
  const [buildParamSaving, setBuildParamSaving] = useState<string | null>(null);
  // 缓冲输入值：input 修改时只更新本地 state，Enter/blur 时才提交到后端
  const [pendingValues, setPendingValues] = useState<Record<string, string>>({});

  // GraphRAG 构建参数
  const [graphBuildConfig, setGraphBuildConfig] = useState<GraphBuildConfigInfo | null>(null);
  const [graphBuildConfigLoading, setGraphBuildConfigLoading] = useState(false);
  const [graphParamSaving, setGraphParamSaving] = useState<string | null>(null);
  const [graphPendingValues, setGraphPendingValues] = useState<Record<string, string>>({});
  // 评测参数（全局限速，按 UAT/PRO 环境隔离）
  const [evalParams, setEvalParams] = useState<EvalParamsInfo | null>(null);
  const [evalParamsLoading, setEvalParamsLoading] = useState(false);
  const [evalParamsSaving, setEvalParamsSaving] = useState(false);
  const [evalParamInputs, setEvalParamInputs] = useState<Record<string, string>>({});
  const [theme, toggleTheme] = useTheme();

  // ── 权限分流：admin 全量；普通用户仅统计概览（+经授权的模型接入配置）──
  const isAdmin = user?.role === 'admin';
  const canConfigModel = isAdmin || !!user?.can_config_model;

  // 权限申请（本人）
  const [myRequests, setMyRequests] = useState<PermissionRequest[]>([]);
  const [reqKind, setReqKind] = useState<PermissionKind>('model_config');
  const [reqReason, setReqReason] = useState('');
  const [reqSubmitting, setReqSubmitting] = useState(false);
  const [reqMsg, setReqMsg] = useState('');
  // 权限审批（管理员）
  const [allRequests, setAllRequests] = useState<PermissionRequest[]>([]);
  const [reviewNotes, setReviewNotes] = useState<Record<string, string>>({});
  const [reviewingId, setReviewingId] = useState<string | null>(null);
  // 模型接入（外部供应商 + 类别绑定）
  const [providersView, setProvidersView] = useState<ModelProvidersView | null>(null);
  const [providersLoading, setProvidersLoading] = useState(false);
  const [showProviderForm, setShowProviderForm] = useState(false);
  const [providerForm, setProviderForm] = useState<{ id: string | null; name: string; type: string; api_base: string; api_base_internal: string; api_key: string }>({ id: null, name: '', type: 'openai', api_base: '', api_base_internal: '', api_key: '' });
  const [providerSaving, setProviderSaving] = useState(false);
  const [providerMsg, setProviderMsg] = useState('');
  const [bindingDraft, setBindingDraft] = useState<Record<string, { provider: string; model: string; display: string }>>({});
  const [bindingSaving, setBindingSaving] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<Record<string, ProviderTestResult>>({});
  const [testingCat, setTestingCat] = useState<string | null>(null);
  // 记录各类别最近一次「测试」时草稿是否与已保存绑定不一致（测试用草稿，构建用已保存绑定）
  const [testUnsaved, setTestUnsaved] = useState<Record<string, boolean>>({});

  // 暗色主题下强制使用深色字体（与浅色模式一致），避免白底浅字看不清
  const darkModeTextStyle = theme === 'dark' ? { color: '#333' } : undefined;

  const loadStats = useCallback(async () => {
    try {
      // 管理员走全量统计接口；普通用户走全员可读的概览接口
      const s = await (isAdmin ? getStats(token) : getOverview(token));
      setStats(s);
    } catch { /* ignore */ }
  }, [token, isAdmin]);

  // 本人权限与申请历史（所有登录用户可读）
  const loadMyPermissions = useCallback(async () => {
    try {
      const me = await getMyPermissions(token);
      setMyRequests(me.requests);
    } catch { /* ignore */ }
  }, [token]);

  // 权限申请列表（管理员审批用）
  const loadAllRequests = useCallback(async () => {
    if (!isAdmin) return;
    try {
      setAllRequests(await listPermissionRequests(token));
    } catch { /* ignore */ }
  }, [token, isAdmin]);

  // 外部模型接入配置（模型配置权限守卫）
  const loadProviders = useCallback(async () => {
    if (!canConfigModel) return;
    setProvidersLoading(true);
    try {
      const view = await getModelProviders(token);
      setProvidersView(view);
      const draft: Record<string, { provider: string; model: string; display: string }> = {};
      for (const b of view.bindings) {
        draft[b.category] = { provider: b.provider, model: b.is_external ? b.model : '', display: b.is_external ? (b.display || '') : '' };
      }
      setBindingDraft(draft);
    } catch { /* ignore */ }
    finally { setProvidersLoading(false); }
  }, [token, canConfigModel]);

  const loadUsers = useCallback(async () => {
    try {
      const u = await listUsers(token);
      setUsers(u);
    } catch { /* ignore */ }
  }, [token]);

  const loadLogs = useCallback(async () => {
    try {
      const extra = { start: logStart || undefined, end: logEnd || undefined, source: logSource, feedback: logFeedback || undefined };
      const [l, c] = await Promise.all([
        listLogs(token, logPage, logPageSize, logFilterUser, logSearch, extra),
        getLogCount(token, logFilterUser, logSearch, extra),
      ]);
      setLogs(l);
      setLogTotal(c);
    } catch { /* ignore */ }
  }, [token, logPage, logPageSize, logFilterUser, logSearch, logStart, logEnd, logSource, logFeedback]);

  const handleExportLogs = useCallback(async () => {
    setExporting(true);
    setExportError('');
    try {
      await exportLogs(token, {
        userId: exUser,
        search: exSearch || undefined,
        start: exStart || undefined,
        end: exEnd || undefined,
        source: exSource,
        feedback: exFeedback || undefined,
        mode: exportMode,
        format: exportFormat,
        limit: exportLimit,
        includeContext: exportIncludeContext,
      });
      setShowExport(false);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : '导出失败');
    } finally {
      setExporting(false);
    }
  }, [token, exUser, exSearch, exStart, exEnd, exSource, exFeedback, exportMode, exportFormat, exportLimit, exportIncludeContext]);

  // 导出弹层命中条数预览：弹层内筛选变化后防抖查询计数（口径与导出接口一致）
  useEffect(() => {
    if (!showExport) return;
    let alive = true;
    const t = setTimeout(() => {
      getLogCount(token, exUser, exSearch || undefined, {
        start: exStart || undefined, end: exEnd || undefined,
        source: exSource, feedback: exFeedback || undefined,
      })
        .then((n) => { if (alive) setExTotal(n); })
        .catch(() => { if (alive) setExTotal(null); });
    }, 300);
    return () => { alive = false; clearTimeout(t); };
  }, [showExport, token, exUser, exSearch, exStart, exEnd, exSource, exFeedback]);

  const loadImgEvidence = useCallback(async () => {
    try {
      const enabled = await getImageEvidenceSetting(token);
      setImgEvidence(enabled);
    } catch { /* ignore */ }
    try {
      const src = await getImageSourceSetting(token);
      if (src) setImgSource(src);
    } catch { /* ignore */ }
  }, [token]);

  const loadHierarchySearch = useCallback(async () => {
    try {
      const enabled = await getHierarchySearchSetting(token);
      setHierarchySearch(enabled);
    } catch { /* ignore */ }
  }, [token]);

  const loadKbRegistry = useCallback(async () => {
    setKbRegLoading(true);
    try {
      setKbReg(await listKbRegistry(token));
    } catch { /* ignore */ }
    finally { setKbRegLoading(false); }
  }, [token]);

  const loadWikiSettings = useCallback(async (kbId: string) => {
    if (!kbId) return;
    setWikiLoading(true);
    setWikiError('');
    try {
      setWikiSettings(await getWikiSettings(token, kbId));
    } catch (err) {
      setWikiSettings(null);
      setWikiError(err instanceof Error ? err.message : '获取 Wiki 设置失败');
    } finally {
      setWikiLoading(false);
    }
  }, [token]);

  const loadPresetQuestions = useCallback(async (kbId: string) => {
    if (!kbId) return;
    setPresetLoading(true);
    setPresetError('');
    try {
      const d = await getAdminPresetQuestions(token, kbId);
      setPresetText((d.questions ?? []).join('\n'));
    } catch (err) {
      setPresetText('');
      setPresetError(err instanceof Error ? err.message : '获取推荐问题失败');
    } finally {
      setPresetLoading(false);
    }
  }, [token]);

  // 提示词模板：加载列表＋启用 ID，并选中目标模板（默认选中启用中的）
  const loadPromptTemplates = useCallback(async (selectId?: string) => {
    setPromptLoading(true);
    setPromptError('');
    try {
      const d = await getPromptTemplates(token);
      const list = d.templates ?? [];
      setPromptTemplates(list);
      setPromptActiveId(d.active_id ?? '');
      const target = (selectId && list.find(t => t.id === selectId))
        || list.find(t => t.id === d.active_id)
        || list[0];
      if (target) {
        setPromptSelectedId(target.id);
        setPromptName(target.name);
        setPromptContent(target.content);
      } else {
        setPromptSelectedId('');
        setPromptName('');
        setPromptContent('');
      }
    } catch (err) {
      setPromptError(err instanceof Error ? err.message : '加载提示词模板失败');
    } finally {
      setPromptLoading(false);
    }
  }, [token]);

  const selectPromptTemplate = useCallback((t: PromptTemplate) => {
    setPromptSelectedId(t.id);
    setPromptName(t.name);
    setPromptContent(t.content);
    setPromptError('');
    setPromptMsg('');
  }, []);

  const loadSimpleRag = useCallback(async () => {
    try {
      const enabled = await getSimpleRagSetting(token);
      setSimpleRag(enabled);
    } catch { /* ignore */ }
    try {
      const r = await fetch(`${import.meta.env.VITE_API_URL || ''}/api/admin/settings/rerank`, { headers: { Authorization: `Bearer ${token}` } }).then(r => r.json());
      setRerank(r.enabled ?? true);
    } catch { /* ignore */ }
    try {
      const ks = await getKeywordSearchSetting(token);
      setKeywordSearch(ks);
    } catch { /* ignore */ }
    try {
      setWikiComp(await getWikiRouteComposition(token));
    } catch { /* ignore */ }
  }, [token]);

  const loadApiProfile = useCallback(async () => {
    try {
      const info = await getApiProfileSetting(token);
      setApiProfile(info);
    } catch { /* ignore */ }
  }, [token]);

  const loadBuildConfig = useCallback(async () => {
    try {
      setBuildConfigLoading(true);
      const cfg = await getBuildConfig(token);
      setBuildConfig(cfg);
    } catch { /* ignore */ } finally {
      setBuildConfigLoading(false);
    }
  }, [token]);

  const loadGraphBuildConfig = useCallback(async () => {
    try {
      setGraphBuildConfigLoading(true);
      const cfg = await getAdminGraphBuildConfig(token);
      setGraphBuildConfig(cfg);
    } catch { /* ignore */ } finally {
      setGraphBuildConfigLoading(false);
    }
  }, [token]);

  const loadEvalParams = useCallback(async () => {
    try {
      setEvalParamsLoading(true);
      const info = await getEvalParams(token);
      setEvalParams(info);
      const next: Record<string, string> = {};
      for (const [k, v] of Object.entries(info.params)) next[k] = String(v);
      setEvalParamInputs(next);
    } catch { /* ignore */ } finally {
      setEvalParamsLoading(false);
    }
  }, [token]);

  // 提交单个图谱构建参数
  const commitGraphParam = useCallback(async (key: string, rawValue: string) => {
    if (!graphBuildConfig) return;
    const meta = graphBuildConfig.param_meta[key];
    if (!meta) return;

    let v: number | string;
    if (meta.type === 'string') {
      v = rawValue;
      if (v === graphBuildConfig.values[key]) {
        setGraphPendingValues((prev) => { const next = { ...prev }; delete next[key]; return next; });
        return;
      }
    } else {
      const num = meta.type === 'float' ? parseFloat(rawValue) : parseInt(rawValue, 10);
      if (isNaN(num) || num === graphBuildConfig.values[key]) {
        setGraphPendingValues((prev) => { const next = { ...prev }; delete next[key]; return next; });
        return;
      }
      if (meta.min !== undefined && num < meta.min || meta.max !== undefined && num > meta.max) {
        alert(`${meta.label} 范围: ${meta.min} ~ ${meta.max}`);
        return;
      }
      v = num;
    }

    setGraphParamSaving(key);
    try {
      const cfg = await updateAdminGraphBuildParam(token, key, v);
      setGraphBuildConfig(cfg);
      setGraphPendingValues((prev) => { const next = { ...prev }; delete next[key]; return next; });
    } catch (err) {
      alert((err as Error).message || '更新失败');
    } finally {
      setGraphParamSaving(null);
    }
  }, [token, graphBuildConfig]);

  // 提交单个构建参数（Enter/blur 时触发），pendingValues 中的字符串转为数字后提交
  const commitBuildParam = useCallback(async (key: string, rawValue: string) => {
    if (!buildConfig) return;
    const meta = buildConfig.param_meta[key];
    if (!meta) return;
    const v = meta.type === 'float' ? parseFloat(rawValue) : parseInt(rawValue, 10);
    if (isNaN(v) || v === buildConfig.values[key]) {
      // 无效或与当前值相同：清除缓冲值，不提交
      setPendingValues((prev) => { const next = { ...prev }; delete next[key]; return next; });
      return;
    }
    // 知识库构建参数不设取值范围，仅校验数值合法性（isNaN 已在上方拦截）
    setBuildParamSaving(key);
    try {
      const cfg = await updateBuildParam(token, key, v);
      setBuildConfig(cfg);
      setPendingValues((prev) => { const next = { ...prev }; delete next[key]; return next; });
    } catch (err) {
      alert((err as Error).message || '更新失败');
    } finally {
      setBuildParamSaving(null);
    }
  }, [token, buildConfig]);

  // 挂载时向服务端刷新本人身份（权限可能刚被审批变更），并加载申请历史
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const fresh = await fetchMe(token);
        if (!alive) return;
        setUser(fresh);
        saveAuth(token, fresh);
      } catch { /* ignore */ }
      if (alive) { loadMyPermissions(); }
    })();
    return () => { alive = false; };
  }, [token, loadMyPermissions]);

  useEffect(() => {
    loadStats();
    if (isAdmin) loadAllRequests();
  }, [loadStats, isAdmin, loadAllRequests]);

  // 越权标签页纠正：普通用户仅统计概览；系统设置全体可见（提示词模板分组），其余分组按权限门控
  useEffect(() => {
    if ((tab === 'users' || tab === 'logs') && !isAdmin) setTab('stats');
  }, [tab, isAdmin]);

  // 申请类型纠正：已具备的权限不再作为可选项
  useEffect(() => {
    if (reqKind === 'model_config' && canConfigModel && !isAdmin) setReqKind('admin');
    if (reqKind === 'admin' && isAdmin && !canConfigModel) setReqKind('model_config');
  }, [reqKind, isAdmin, canConfigModel]);

  useEffect(() => {
    if (tab === 'users' && isAdmin) { loadUsers(); loadAllRequests(); }
    // 日志页同样需要用户列表：工具栏用户筛选与导出弹层用户选择共用
    if (tab === 'logs' && isAdmin) { loadLogs(); loadUsers(); }
    if (tab === 'settings' && canConfigModel) {
      loadApiProfile();
      loadProviders();
      if (isAdmin) {
        loadImgEvidence();
        loadHierarchySearch();
        loadSimpleRag();
        loadBuildConfig();
        loadGraphBuildConfig();
        loadEvalParams();
        loadKbRegistry();
      }
    }
  }, [tab, isAdmin, canConfigModel, loadUsers, loadLogs, loadAllRequests, loadImgEvidence, loadHierarchySearch, loadSimpleRag, loadApiProfile, loadProviders, loadBuildConfig, loadGraphBuildConfig, loadEvalParams, loadKbRegistry]);

  // Wiki 设置：默认选中活跃库（仅作配置目标，不切换活跃库）；切库或进入设置页时重新加载
  useEffect(() => {
    if (isAdmin && tab === 'settings' && kbReg && !wikiKbId) setWikiKbId(kbReg.active);
  }, [isAdmin, tab, kbReg, wikiKbId]);

  useEffect(() => {
    if (isAdmin && tab === 'settings' && wikiKbId) loadWikiSettings(wikiKbId);
  }, [isAdmin, tab, wikiKbId, loadWikiSettings]);

  // 推荐问题：默认选中活跃库（仅作配置目标，不切换活跃库）；切库或进入设置页时重新加载
  useEffect(() => {
    if (isAdmin && tab === 'settings' && kbReg && !presetKbId) setPresetKbId(kbReg.active);
  }, [isAdmin, tab, kbReg, presetKbId]);

  useEffect(() => {
    if (isAdmin && tab === 'settings' && presetKbId) loadPresetQuestions(presetKbId);
  }, [isAdmin, tab, presetKbId, loadPresetQuestions]);

  // 提示词模板：全体用户可见，进入设置页即加载
  useEffect(() => {
    if (tab === 'settings') loadPromptTemplates();
  }, [tab, loadPromptTemplates]);

  // 路由变化时重新加载配置（从其他页面返回时生效）
  useEffect(() => {
    if (location.pathname === '/admin' && tab === 'settings' && canConfigModel) {
      loadApiProfile();
      loadProviders();
      if (isAdmin) {
        loadBuildConfig();
        loadGraphBuildConfig();
        loadEvalParams();
      }
    }
  }, [location.pathname, tab, isAdmin, canConfigModel, loadApiProfile, loadProviders, loadBuildConfig, loadGraphBuildConfig, loadEvalParams]);

  // 监听跨标签页配置变更（storage 事件仅在其他标签页触发）
  // 注意：不监听同标签页的 apiProfileChanged 事件，因为 Admin 自身修改后
  // PUT 响应已更新本地状态，重复 GET 反而可能用旧数据覆盖新状态
  useEffect(() => {
    const handleStorage = (e: StorageEvent) => {
      if (e.key === 'epistis_api_profile' && e.newValue && tab === 'settings') {
        if (canConfigModel) { loadApiProfile(); loadProviders(); }
        if (isAdmin) {
          loadBuildConfig();  // 构建参数随 profile 同步刷新
          loadEvalParams();   // 评测参数随 profile 同步刷新
          if (wikiKbId) loadWikiSettings(wikiKbId);  // Wiki 管理开关按 profile 隔离，随切换刷新
        }
      }
    };
    window.addEventListener('storage', handleStorage);
    return () => {
      window.removeEventListener('storage', handleStorage);
    };
  }, [tab, isAdmin, canConfigModel, loadApiProfile, loadProviders, loadBuildConfig, loadGraphBuildConfig, wikiKbId, loadWikiSettings, loadEvalParams]);

  function handleLogout() {
    clearAuth();
    navigate('/login');
  }

  async function handleCreateUser(e: React.FormEvent) {
    e.preventDefault();
    if (!newUsername.trim() || !newPassword.trim()) return;
    try {
      await createUser(token, newUsername.trim(), newPassword, newRole);
      setNewUsername('');
      setNewPassword('');
      setNewRole('user');
      setShowCreate(false);
      await loadUsers();
      await loadStats();
    } catch (err) {
      alert(err instanceof Error ? err.message : '创建失败');
    }
  }

  async function handleDeleteUser(id: number, username: string) {
    // system admin账号禁止注销（后端同步 403 拦截）
    if (users.find((x) => x.id === id)?.is_system_admin) { alert('system admin账号禁止注销'); return; }
    if (!confirm(`确认删除用户 "${username}"？\n该用户的所有对话和日志将被一并删除。`)) return;
    try {
      await deleteUser(token, id);
      await loadUsers();
      await loadStats();
    } catch (err) {
      alert(err instanceof Error ? err.message : '删除失败');
    }
  }

  async function handleResetPassword(id: number, username: string) {
    // system admin密码仅本人可重置，其他管理员无权操作
    if (users.find((x) => x.id === id)?.is_system_admin && id !== user?.id) { alert('无权重置其他system admin的密码'); return; }
    const pwd = prompt(`为用户 "${username}" 设置新密码：`);
    if (!pwd || pwd.length < 4) return;
    try {
      await resetPassword(token, id, pwd);
      alert('密码已重置');
    } catch (err) {
      alert(err instanceof Error ? err.message : '重置失败');
    }
  }

  async function handleUpdateRole(id: number, username: string, role: 'admin' | 'user') {
    // system admin账号权限锁定，任何管理员不可修改（后端同步 403 拦截）
    if (users.find((x) => x.id === id)?.is_system_admin) { alert('system admin账号权限锁定，不可修改'); return; }
    const target = role === 'admin' ? '管理员' : '普通用户';
    if (!confirm(`确认将用户 "${username}" 的权限修改为「${target}」？`)) return;
    try {
      await updateUserRole(token, id, role);
      await loadUsers();
      alert('权限已更新');
    } catch (err) {
      alert(err instanceof Error ? err.message : '修改失败');
    }
  }

  // ── 权限申请（本人提交）──
  async function handleSubmitRequest(e: React.FormEvent) {
    e.preventDefault();
    if (!reqReason.trim() || reqSubmitting) return;
    setReqSubmitting(true);
    setReqMsg('');
    try {
      await createPermissionRequest(token, reqKind, reqReason.trim());
      setReqReason('');
      setReqMsg('申请已提交，请等待管理员审批');
      await loadMyPermissions();
    } catch (err) {
      setReqMsg(err instanceof Error ? err.message : '提交失败');
    } finally {
      setReqSubmitting(false);
    }
  }

  // ── 权限审批（管理员）──
  async function handleReview(id: string, approve: boolean) {
    setReviewingId(id);
    try {
      await reviewPermissionRequest(token, id, approve, reviewNotes[id] || '');
      setReviewNotes((prev) => { const next = { ...prev }; delete next[id]; return next; });
      await Promise.all([loadAllRequests(), loadUsers()]);
    } catch (err) {
      alert(err instanceof Error ? err.message : '审批失败');
    } finally {
      setReviewingId(null);
    }
  }

  // ── 用户模型配置权限直授/回收（管理员）──
  async function handleToggleModelConfig(u: AdminUser) {
    if (u.is_system_admin) { alert('system admin账号权限锁定，不可修改'); return; }
    if (u.role === 'admin') { alert('管理员默认具备模型配置权限，如需回收请先调整角色'); return; }
    const enabled = !u.can_config_model;
    try {
      await updateUserModelConfig(token, u.id, enabled);
      await loadUsers();
    } catch (err) {
      alert(err instanceof Error ? err.message : '操作失败');
    }
  }

  // ── 外部供应商 CRUD ──
  function openProviderForm(p?: { id: string; name: string; type: string; api_base: string; api_base_internal?: string }) {
    setProviderMsg('');
    setProviderForm(p
      ? { id: p.id, name: p.name, type: p.type, api_base: p.api_base, api_base_internal: p.api_base_internal || '', api_key: '' }
      : { id: null, name: '', type: 'openai', api_base: '', api_base_internal: '', api_key: '' });
    setShowProviderForm(true);
  }

  async function handleSaveProvider(e: React.FormEvent) {
    e.preventDefault();
    if (providerSaving) return;
    if (!providerForm.name.trim()) { setProviderMsg('请填写供应商名称'); return; }
    setProviderSaving(true);
    setProviderMsg('');
    try {
      await upsertModelProvider(token, {
        id: providerForm.id || undefined,
        name: providerForm.name.trim(),
        type: providerForm.type,
        api_base: providerForm.api_base.trim() || undefined,
        api_base_internal: providerForm.api_base_internal.trim(),
        api_key: providerForm.api_key.trim() || undefined,
      });
      setShowProviderForm(false);
      await loadProviders();
    } catch (err) {
      setProviderMsg(err instanceof Error ? err.message : '保存失败');
    } finally {
      setProviderSaving(false);
    }
  }

  async function handleDeleteProvider(id: string, name: string) {
    if (!confirm(`确认删除供应商「${name}」？其关联的类别绑定将回退到内部平台。`)) return;
    try {
      await deleteModelProvider(token, id);
      await loadProviders();
      await loadApiProfile();
    } catch (err) {
      alert(err instanceof Error ? err.message : '删除失败');
    }
  }

  // ── 类别绑定保存/连通性测试 ──
  async function handleSaveBinding(category: string) {
    const draft = bindingDraft[category];
    if (!draft || bindingSaving) return;
    if (draft.provider !== 'internal' && !draft.model.trim()) {
      setProviderMsg('绑定外部供应商时必须填写模型 code（接入点）');
      return;
    }
    setBindingSaving(category);
    setProviderMsg('');
    try {
      const view = await updateModelBinding(token, category, draft.provider, draft.model.trim(), draft.display.trim());
      setProvidersView(view);
      setTestUnsaved((prev) => ({ ...prev, [category]: false }));
      const next: Record<string, { provider: string; model: string; display: string }> = {};
      for (const b of view.bindings) next[b.category] = { provider: b.provider, model: b.is_external ? b.model : '', display: b.is_external ? (b.display || '') : '' };
      setBindingDraft(next);
      if (view.warning) setProviderMsg(view.warning);
      await loadApiProfile();
      // 通知其他组件模型配置已变更（与 api-profile 修改保持同一事件机制；
      // 该 key 存放 profile 字符串，不可写入其他结构）
      const profileStr = apiProfile?.profile || localStorage.getItem(API_PROFILE_STORAGE_KEY) || 'uat';
      localStorage.setItem(API_PROFILE_STORAGE_KEY, profileStr);
      window.dispatchEvent(new CustomEvent('apiProfileChanged', { detail: { profile: profileStr } }));
    } catch (err) {
      setProviderMsg(err instanceof Error ? err.message : '绑定失败');
    } finally {
      setBindingSaving(null);
    }
  }

  async function handleTestBinding(category: string) {
    const draft = bindingDraft[category];
    if (!draft || testingCat) return;
    // 记录测试时草稿与已保存绑定是否一致：测试用草稿，构建/问答用已保存绑定
    const saved = providersView?.bindings.find((b) => b.category === category);
    const unsaved = !saved
      || draft.provider !== saved.provider
      || (draft.provider !== 'internal' && (draft.model.trim() !== (saved.is_external ? saved.model : '') || draft.display.trim() !== (saved.is_external ? (saved.display || '') : '')));
    setTestUnsaved((prev) => ({ ...prev, [category]: unsaved }));
    setTestingCat(category);
    setTestResults((prev) => { const next = { ...prev }; delete next[category]; return next; });
    try {
      const r = await testModelProvider(token, category, draft.provider, draft.model.trim());
      setTestResults((prev) => ({ ...prev, [category]: r }));
    } catch (err) {
      setTestResults((prev) => ({ ...prev, [category]: { ok: false, latency_ms: 0, provider: draft.provider, model: draft.model, detail: err instanceof Error ? err.message : '测试失败' } }));
    } finally {
      setTestingCat(null);
    }
  }

  const totalPages = Math.ceil(logTotal / logPageSize);
  function logPageNumbers(): (number | string)[] {
    if (totalPages <= 9) return Array.from({ length: totalPages }, (_, i) => i + 1);
    const pages: (number | string)[] = [1];
    const start = Math.max(2, logPage - 2);
    const end = Math.min(totalPages - 1, logPage + 2);
    if (start > 2) pages.push('…');
    for (let i = start; i <= end; i++) pages.push(i);
    if (end < totalPages - 1) pages.push('…');
    if (totalPages > 1) pages.push(totalPages);
    return pages;
  }

  return (
    <div className="admin-layout">
      <AppTopBar onLogout={handleLogout} />

      <div className="admin-segtabs">
        <div className="seg-tabs">
          <button className={`seg-btn ${tab === 'stats' ? 'active' : ''}`} onClick={() => setTab('stats')}>统计概览</button>
          {isAdmin && (
            <button className={`seg-btn ${tab === 'users' ? 'active' : ''}`} onClick={() => setTab('users')}>用户管理</button>
          )}
          {isAdmin && (
            <button className={`seg-btn ${tab === 'logs' ? 'active' : ''}`} onClick={() => setTab('logs')}>LLM 日志</button>
          )}
          {/* 系统设置全体用户可见：提示词模板分组开放切换/新建，其余分组按权限门控 */}
          <button className={`seg-btn ${tab === 'settings' ? 'active' : ''}`} onClick={() => setTab('settings')}>系统设置</button>
        </div>
      </div>

      <div className="admin-content">
        {/* ─── 统计概览 ─── */}
        {tab === 'stats' && (
          <div className="stats-page">
          <div className="stats-grid">
            <div className="stat-cosmos">
              <div className="stat-cosmos-top">
                <span className="stat-cosmos-label">注册用户</span>
                <span className="stat-cosmos-tile"><IconUser size={18} /></span>
              </div>
              <div className="stat-cosmos-value">{stats?.total_users ?? '-'}</div>
              <div className="stat-cosmos-foot">平台账号总量</div>
            </div>
            <div className="stat-cosmos">
              <div className="stat-cosmos-top">
                <span className="stat-cosmos-label">对话总数</span>
                <span className="stat-cosmos-tile"><IconChat size={18} /></span>
              </div>
              <div className="stat-cosmos-value">{stats?.total_conversations ?? '-'}</div>
              <div className="stat-cosmos-foot">累计会话数</div>
            </div>
            <div className="stat-cosmos">
              <div className="stat-cosmos-top">
                <span className="stat-cosmos-label">消息总数</span>
                <span className="stat-cosmos-tile"><IconDoc size={18} /></span>
              </div>
              <div className="stat-cosmos-value">{stats?.total_messages ?? '-'}</div>
              <div className="stat-cosmos-foot">问答消息条数</div>
            </div>
            <div className="stat-cosmos">
              <div className="stat-cosmos-top">
                <span className="stat-cosmos-label">LLM 调用数</span>
                <span className="stat-cosmos-tile"><IconBolt size={18} /></span>
              </div>
              <div className="stat-cosmos-value">{stats?.total_traces ?? '-'}</div>
              <div className="stat-cosmos-foot">模型推理次数</div>
            </div>
            <div className="stat-cosmos">
              <div className="stat-cosmos-top">
                <span className="stat-cosmos-label">平均延迟</span>
                <span className="stat-cosmos-tile"><IconChart size={18} /></span>
              </div>
              <div className="stat-cosmos-value">
                {stats?.avg_latency_ms != null ? `${stats.avg_latency_ms}` : '-'}
                <span style={{ fontSize: 14, fontWeight: 500, marginLeft: 4, color: 'var(--text-muted)' }}>ms</span>
              </div>
              <div className="stat-cosmos-foot">单次调用耗时</div>
            </div>
          </div>

          {/* ─── 权限中心：当前权限 + 申请入口 + 申请历史（全员可见）─── */}
          <div className="perm-panel">
            <div className="perm-panel-head">
              <h3>权限中心</h3>
              <span className="perm-panel-sub">管理员默认具备全部权限；普通用户可在此发起权限申请</span>
            </div>
            <div className="perm-status-row">
              <div className={`perm-status-card ${isAdmin ? 'granted' : ''}`}>
                <div className="perm-status-name">管理员权限</div>
                <div className="perm-status-desc">用户管理、LLM 日志、系统全部设置项</div>
                <span className={`perm-badge ${isAdmin ? 'ok' : 'none'}`}>{isAdmin ? '已具备' : '未具备'}</span>
              </div>
              <div className={`perm-status-card ${canConfigModel ? 'granted' : ''}`}>
                <div className="perm-status-name">模型接入配置权限</div>
                <div className="perm-status-desc">配置外部模型供应商（OpenAI / DeepSeek / 百炼等）与类别绑定</div>
                <span className={`perm-badge ${canConfigModel ? 'ok' : 'none'}`}>{canConfigModel ? '已具备' : '未具备'}</span>
              </div>
            </div>

            {(!isAdmin || !canConfigModel) && (
              <form className="perm-apply-form" onSubmit={handleSubmitRequest}>
                <div className="perm-apply-fields">
                  <label>
                    申请权限
                    <select value={reqKind} onChange={(e) => setReqKind(e.target.value as PermissionKind)}>
                      {!canConfigModel && <option value="model_config">模型接入配置权限</option>}
                      {!isAdmin && <option value="admin">管理员权限</option>}
                    </select>
                  </label>
                  <label className="perm-reason-label">
                    申请理由
                    <textarea
                      value={reqReason}
                      onChange={(e) => setReqReason(e.target.value)}
                      placeholder="请说明申请该权限的业务场景与用途（必填）"
                      rows={2}
                      maxLength={2000}
                      required
                    />
                  </label>
                  <button type="submit" className="btn-primary" disabled={reqSubmitting || !reqReason.trim()}>
                    {reqSubmitting ? '提交中…' : '提交申请'}
                  </button>
                </div>
                {reqMsg && <div className={`perm-msg ${reqMsg.includes('已提交') ? 'ok' : 'err'}`}>{reqMsg}</div>}
              </form>
            )}

            {myRequests.length > 0 && (
              <div className="perm-history">
                <div className="perm-history-title">我的申请记录</div>
                <table className="perm-table">
                  <thead>
                    <tr><th>申请权限</th><th>理由</th><th>状态</th><th>提交时间</th><th>审批备注</th></tr>
                  </thead>
                  <tbody>
                    {myRequests.map((r) => (
                      <tr key={r.id}>
                        <td>{r.kind_label}</td>
                        <td className="perm-reason-cell" title={r.reason}>{r.reason}</td>
                        <td>
                          <span className={`perm-badge ${r.status === 'approved' ? 'ok' : r.status === 'rejected' ? 'err' : 'pending'}`}>
                            {r.status === 'approved' ? '已批准' : r.status === 'rejected' ? '已驳回' : '待审批'}
                          </span>
                        </td>
                        <td>{r.created_at ? new Date(r.created_at).toLocaleString() : '-'}</td>
                        <td>{r.review_note || '-'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
          </div>
        )}

        {/* ─── 用户管理 ─── */}
        {tab === 'users' && (
          <div className="admin-section">
            {/* 权限申请审批区 */}
            <div className="perm-review-panel">
              <div className="section-bar">
                <h3>权限申请审批{allRequests.filter((r) => r.status === 'pending').length > 0 && (
                  <span className="perm-pending-count">{allRequests.filter((r) => r.status === 'pending').length} 条待审批</span>
                )}</h3>
                <button className="btn-small" onClick={() => loadAllRequests()}>刷新</button>
              </div>
              {allRequests.length === 0 ? (
                <div className="perm-empty">暂无权限申请记录</div>
              ) : (
                <table className="admin-table perm-table">
                  <thead>
                    <tr><th>申请人</th><th>申请权限</th><th>理由</th><th>状态</th><th>提交时间</th><th>审批操作</th></tr>
                  </thead>
                  <tbody>
                    {allRequests.map((r) => (
                      <tr key={r.id}>
                        <td>{r.username}</td>
                        <td>{r.kind_label}</td>
                        <td className="perm-reason-cell" title={r.reason}>{r.reason}</td>
                        <td>
                          <span className={`perm-badge ${r.status === 'approved' ? 'ok' : r.status === 'rejected' ? 'err' : 'pending'}`}>
                            {r.status === 'approved' ? '已批准' : r.status === 'rejected' ? '已驳回' : '待审批'}
                          </span>
                        </td>
                        <td>{r.created_at ? new Date(r.created_at).toLocaleString('zh-CN') : '-'}</td>
                        <td className="action-cell">
                          {r.status === 'pending' ? (
                            <div className="perm-review-actions">
                              <input
                                className="perm-note-input"
                                placeholder="审批备注（可选）"
                                value={reviewNotes[r.id] || ''}
                                onChange={(e) => setReviewNotes((prev) => ({ ...prev, [r.id]: e.target.value }))}
                              />
                              <button className="btn-small" disabled={reviewingId === r.id} onClick={() => handleReview(r.id, true)}>批准</button>
                              <button className="btn-small btn-danger" disabled={reviewingId === r.id} onClick={() => handleReview(r.id, false)}>驳回</button>
                            </div>
                          ) : (
                            <span className="perm-reviewed-info">{r.reviewed_by ? `审批人：${r.reviewed_by}` : ''}{r.review_note ? ` · ${r.review_note}` : ''}</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            <div className="section-bar">
              <h3>用户列表</h3>
              <button className="btn-primary" onClick={() => setShowCreate(!showCreate)}>
                {showCreate ? '取消' : '+ 新建用户'}
              </button>
            </div>

            {showCreate && (
              <form className="create-user-form" onSubmit={handleCreateUser}>
                <input
                  placeholder="用户名"
                  value={newUsername}
                  onChange={(e) => setNewUsername(e.target.value)}
                  required
                />
                <input
                  type="password"
                  placeholder="密码"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  required
                />
                <select value={newRole} onChange={(e) => setNewRole(e.target.value)}>
                  <option value="user">普通用户</option>
                  <option value="admin">管理员</option>
                </select>
                <button type="submit" className="btn-primary">创建</button>
              </form>
            )}

            <table className="admin-table" style={darkModeTextStyle}>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>用户名</th>
                  <th>角色</th>
                  <th>模型配置权限</th>
                  <th>对话数</th>
                  <th>注册时间</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.id}>
                    <td>{u.id}</td>
                    <td>{u.username}</td>
                    <td>
                      {u.is_system_admin ? (
                        <span className="role-badge admin">system admin</span>
                      ) : (
                        <span className={`role-badge ${u.role}`}>{u.role}</span>
                      )}
                    </td>
                    <td>
                      {u.role === 'admin' ? (
                        <span className="perm-badge ok">默认具备</span>
                      ) : (
                        <button
                          className={`perm-toggle ${u.can_config_model ? 'on' : ''}`}
                          onClick={() => handleToggleModelConfig(u)}
                          title={u.can_config_model ? '点击回收模型接入配置权限' : '点击授予模型接入配置权限'}
                        >
                          <span className="perm-toggle-track"><span className="perm-toggle-thumb" /></span>
                          {u.can_config_model ? '已授权' : '未授权'}
                        </button>
                      )}
                    </td>
                    <td>{u.conversation_count}</td>
                    <td>{new Date(u.created_at).toLocaleString('zh-CN')}</td>
                    <td className="action-cell">
                      {(!u.is_system_admin || u.id === user?.id) && (
                        <button
                          className="btn-small"
                          onClick={() => handleResetPassword(u.id, u.username)}
                        >
                          重置密码
                        </button>
                      )}
                      {!u.is_system_admin && u.id !== user?.id && (
                        <button
                          className="btn-small"
                          onClick={() =>
                            handleUpdateRole(u.id, u.username, u.role === 'user' ? 'admin' : 'user')
                          }
                        >
                          {u.role === 'user' ? '设为管理员' : '设为普通用户'}
                        </button>
                      )}
                      {!u.is_system_admin && (
                        <button
                          className="btn-small btn-danger"
                          onClick={() => handleDeleteUser(u.id, u.username)}
                        >
                          删除
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* ─── LLM 日志 ─── */}
        {tab === 'logs' && (
          <div className="admin-section">
            <div className="section-bar">
              <h3>LLM 调用日志（共 {logTotal} 条）</h3>
              <div className="log-filter-bar">
                <input
                  className="log-search-input"
                  type="text"
                  value={logSearchInput}
                  placeholder="搜索问题/回答/上下文/用户名…"
                  onChange={(e) => setLogSearchInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      setLogSearch(logSearchInput.trim());
                      setLogPage(1);
                    }
                  }}
                />
                <button
                  className="btn-small"
                  onClick={() => { setLogSearch(logSearchInput.trim()); setLogPage(1); }}
                >
                  搜索
                </button>
                {(logSearch || logSearchInput) && (
                  <button
                    className="btn-small"
                    onClick={() => { setLogSearchInput(''); setLogSearch(''); setLogPage(1); }}
                  >
                    清除
                  </button>
                )}
                <select
                  value={logFilterUser ?? ''}
                  onChange={(e) => {
                    setLogFilterUser(e.target.value ? Number(e.target.value) : undefined);
                    setLogPage(1);
                  }}
                >
                  <option value="">全部用户</option>
                  {users.map((u) => (
                    <option key={u.id} value={u.id}>{u.username}</option>
                  ))}
                </select>
                <input
                  type="date"
                  title="起始日期（含当日，北京时间）"
                  value={logStart}
                  max={logEnd || undefined}
                  onChange={(e) => { setLogStart(e.target.value); setLogPage(1); }}
                />
                <span style={{ fontSize: 12, color: '#64748b' }}>至</span>
                <input
                  type="date"
                  title="结束日期（含当日，北京时间）"
                  value={logEnd}
                  min={logStart || undefined}
                  onChange={(e) => { setLogEnd(e.target.value); setLogPage(1); }}
                />
                <select
                  title="来源筛选"
                  value={logSource}
                  onChange={(e) => { setLogSource(e.target.value); setLogPage(1); }}
                >
                  <option value="">全部来源</option>
                  <option value="real">真实问答</option>
                  <option value="eval">仅评测</option>
                </select>
                <select
                  title="用户反馈筛选"
                  value={logFeedback}
                  onChange={(e) => { setLogFeedback(e.target.value); setLogPage(1); }}
                >
                  <option value="">全部反馈</option>
                  <option value="like">赞</option>
                  <option value="dislike">踩</option>
                  <option value="none">无反馈</option>
                </select>
                {(logStart || logEnd || logSource || logFeedback) && (
                  <button
                    className="btn-small"
                    onClick={() => { setLogStart(''); setLogEnd(''); setLogSource(''); setLogFeedback(''); setLogPage(1); }}
                  >
                    重置筛选
                  </button>
                )}
                <button className="btn-small btn-primary" onClick={() => {
                  setExportError('');
                  // 弹层筛选从工具栏初始化；来源为「全部」时对齐导入默认 real（排除评测防回流）
                  setExUser(logFilterUser);
                  setExSearch(logSearch);
                  setExStart(logStart);
                  setExEnd(logEnd);
                  setExSource(logSource || 'real');
                  setExFeedback(logFeedback);
                  setExTotal(null);
                  setShowExport(true);
                }}>
                  导出
                </button>
              </div>
            </div>

            {/* 导出弹层：筛选（对齐评测导入）× 内容 × 格式 */}
            {showExport && (
              <div
                style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.45)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' }}
                onClick={() => { if (!exporting) setShowExport(false); }}
              >
                <div
                  style={{ background: 'var(--bg-card, #fff)', color: 'inherit', borderRadius: 10, padding: '20px 24px', width: 480, maxWidth: '94vw', maxHeight: '88vh', overflowY: 'auto', boxShadow: '0 8px 32px rgba(0,0,0,0.25)' }}
                  onClick={(e) => e.stopPropagation()}
                >
                  <h3 style={{ margin: '0 0 6px' }}>导出 LLM 日志</h3>
                  <div style={{ fontSize: 12, color: '#64748b', marginBottom: 14 }}>
                    筛选命中 <b>{exTotal ?? '…'}</b> 条
                    {exSource === '' ? '（含评测记录）' : exSource === 'real' ? '（已排除评测记录）' : exSource === 'eval' ? '（仅评测记录）' : ''}
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>用户</span>
                      <select style={{ flex: 1 }} value={exUser ?? ''} onChange={(e) => setExUser(e.target.value ? Number(e.target.value) : undefined)}>
                        <option value="">全部用户</option>
                        {users.map((u) => <option key={u.id} value={u.id}>{u.username}</option>)}
                      </select>
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>关键词</span>
                      <input style={{ flex: 1 }} type="text" placeholder="搜索问题/回答/上下文…" value={exSearch} onChange={(e) => setExSearch(e.target.value)} />
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>时间范围</span>
                      <input type="date" style={{ flex: 1 }} value={exStart} max={exEnd || undefined} onChange={(e) => setExStart(e.target.value)} />
                      <span style={{ fontSize: 12, color: '#64748b' }}>至</span>
                      <input type="date" style={{ flex: 1 }} value={exEnd} min={exStart || undefined} onChange={(e) => setExEnd(e.target.value)} />
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>来源</span>
                      <select style={{ flex: 1 }} value={exSource} onChange={(e) => setExSource(e.target.value)}>
                        <option value="real">真实问答（排除评测记录）</option>
                        <option value="">全部来源</option>
                        <option value="eval">仅评测记录</option>
                      </select>
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>反馈</span>
                      <select style={{ flex: 1 }} value={exFeedback} onChange={(e) => setExFeedback(e.target.value)}>
                        <option value="">全部反馈</option>
                        <option value="like">赞</option>
                        <option value="dislike">踩</option>
                        <option value="none">无反馈</option>
                      </select>
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>内容</span>
                      <select style={{ flex: 1 }} value={exportMode} onChange={(e) => setExportMode(e.target.value as 'questions' | 'qa')}>
                        <option value="questions">仅问题（导入后重新答题，仍附线上回答）</option>
                        <option value="qa">完整问答（导入后直评线上回答）</option>
                      </select>
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>格式</span>
                      <select style={{ flex: 1 }} value={exportFormat} onChange={(e) => setExportFormat(e.target.value as 'md' | 'csv' | 'json')}>
                        <option value="md">Markdown 用例（评测兼容）</option>
                        <option value="csv">CSV（Excel 分析）</option>
                        <option value="json">JSON（全字段）</option>
                      </select>
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>条数上限</span>
                      <input
                        type="number"
                        style={{ flex: 1 }}
                        min={1}
                        max={10000}
                        value={exportLimit}
                        onChange={(e) => setExportLimit(Math.max(1, Math.min(10000, Number(e.target.value) || 1)))}
                      />
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <span style={{ width: 70, flexShrink: 0 }}>检索上下文</span>
                      <input
                        type="checkbox"
                        checked={exportIncludeContext}
                        onChange={(e) => setExportIncludeContext(e.target.checked)}
                      />
                      <span style={{ fontSize: 12, color: '#64748b' }}>导出检索上下文（评测评判依据；完整保留）</span>
                    </label>
                  </div>
                  {exportFormat === 'md' && (
                    <div style={{ fontSize: 12, color: '#64748b', marginTop: 10 }}>
                      标准答案列恒为空；线上模型回答不是标准答案，独立放「模型回答」列导出供后续评测。
                      {exportMode === 'questions'
                        ? ' 导入评测后默认重新检索答题（关闭回答模型可直评线上回答）。'
                        : ' 导入评测后跳过检索，直接评判线上真实回答。'}
                      {exportIncludeContext ? ' 检索上下文完整保留，供评判参考。' : ''}
                    </div>
                  )}
                  {exportError && <div style={{ fontSize: 12, color: '#dc2626', marginTop: 10 }}>{exportError}</div>}
                  <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 16 }}>
                    <button className="btn-small" disabled={exporting} onClick={() => setShowExport(false)}>取消</button>
                    <button className="btn-small btn-primary" disabled={exporting || !exTotal} onClick={handleExportLogs}>
                      {exporting ? '导出中…' : '确认导出'}
                    </button>
                  </div>
                </div>
              </div>
            )}

            <table className="admin-table log-table" style={darkModeTextStyle}>
              <thead>
                <tr>
                  <th>时间</th>
                  <th>用户</th>
                  <th>问题</th>
                  <th>模型</th>
                  <th>延迟</th>
                  <th>来源</th>
                </tr>
              </thead>
              <tbody>
                {logs.map((log) => (
                  <Fragment key={log.id}>
                    <tr
                      className="log-row"
                      onClick={() => setExpandedLog(expandedLog === log.id ? null : log.id)}
                    >
                      <td className="col-time">{new Date(log.created_at).toLocaleString('zh-CN')}</td>
                      <td>{log.username}</td>
                      <td className="col-query">{log.query}</td>
                      <td className="col-model">{log.model}</td>
                      <td>{log.latency_ms != null ? `${log.latency_ms} ms` : '-'}</td>
                      <td className="col-source">
                        {log.source}
                        {log.feedback === 'like' && (
                          <span style={{ marginLeft: 6, fontSize: 11, padding: '1px 6px', borderRadius: 8, background: 'rgba(22,163,74,0.12)', color: '#16a34a' }}>赞</span>
                        )}
                        {log.feedback === 'dislike' && (
                          <span style={{ marginLeft: 6, fontSize: 11, padding: '1px 6px', borderRadius: 8, background: 'rgba(220,38,38,0.12)', color: '#dc2626' }}>踩</span>
                        )}
                      </td>
                    </tr>
                    {expandedLog === log.id && (
                      <tr className="log-detail-row">
                        <td colSpan={6}>
                          <div className="log-detail">
                            <div className="log-detail-section">
                              <label>模型回答</label>
                              <pre className="trace-json">{log.answer || '（无回答内容）'}</pre>
                            </div>
                            <div className="log-detail-section">
                              <label>检索上下文</label>
                              <pre className="trace-json">{log.context}</pre>
                            </div>
                            <div className="log-detail-section">
                              <label>消息 ID</label>
                              <code>{log.message_id}</code>
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>

            {totalPages > 1 && (
              <div className="pagination" style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginTop: 12 }}>
                <span style={{ fontSize: 12, color: '#64748b' }}>共 {logTotal} 条</span>
                <button disabled={logPage <= 1} onClick={() => setLogPage(1)}>首页</button>
                <button disabled={logPage <= 1} onClick={() => setLogPage(logPage - 1)}>上一页</button>
                {logPageNumbers().map((p, i) =>
                  p === '…' ? (
                    <span key={`e${i}`} style={{ color: '#94a3b8' }}>…</span>
                  ) : (
                    <button key={p} className={p === logPage ? 'active' : ''} onClick={() => setLogPage(p as number)}>{p}</button>
                  )
                )}
                <button disabled={logPage >= totalPages} onClick={() => setLogPage(logPage + 1)}>下一页</button>
                <button disabled={logPage >= totalPages} onClick={() => setLogPage(totalPages)}>末页</button>
                <span style={{ fontSize: 12, color: '#64748b' }}>跳至</span>
                <input
                  style={{ width: 50, padding: '2px 6px' }}
                  value={jumpLogPage}
                  onChange={(e) => setJumpLogPage(e.target.value.replace(/\D/g, ''))}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      const p = parseInt(jumpLogPage, 10);
                      if (p >= 1 && p <= totalPages) { setLogPage(p); setJumpLogPage(''); }
                    }
                  }}
                />
                <span style={{ fontSize: 12, color: '#64748b' }}>页</span>
                <span style={{ fontSize: 12, color: '#64748b', marginLeft: 8 }}>每页</span>
                <select
                  value={logPageSize}
                  onChange={(e) => { setLogPageSize(Number(e.target.value)); setLogPage(1); }}
                >
                  {[10, 20, 50, 100].map(n => <option key={n} value={n}>{n} 条</option>)}
                </select>
              </div>
            )}
          </div>
        )}

        {/* ─── 系统设置 ─── */}
        {tab === 'settings' && (
          <div className="admin-section settings-page">
            <div className="section-bar">
              <h3>系统设置</h3>
            </div>
            {/* 提示词模板：全体用户可见（切换/新建）；编辑/删除/恢复默认仅管理员 */}
            <div className="settings-group">
              <div className="settings-group-head">
                <div className="settings-group-title">提示词模板</div>
                <div className="settings-group-sub">问答主链路系统提示词 · 切换全局生效</div>
              </div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">系统提示词（文档问答 / Wiki 路由 / 图片问答）</div>
                  <FoldDesc>
                    所有用户可切换启用模板或新建模板；仅管理员可编辑/删除/恢复内置默认。切换全局生效，影响所有用户的问答。
                    模板须保留「内联〔来源X〕＋末尾来源编号行」引用规范，否则答案交叉引用与图片溯源将失效。
                  </FoldDesc>
                  {promptLoading && <div className="settings-hint" style={{ marginTop: 8 }}>加载中…</div>}
                  {promptError && <div className="settings-warn" style={{ marginTop: 6 }}>{promptError}</div>}
                  {promptMsg && <div style={{ marginTop: 6, fontSize: 12, color: '#2e7d32' }}>{promptMsg}</div>}
                  {/* 模板列表：点击选中查看/编辑 */}
                  <div style={{ marginTop: 8, display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    {promptTemplates.map(t => (
                      <button
                        key={t.id}
                        className={`btn-small ${promptSelectedId === t.id ? 'btn-primary' : ''}`}
                        onClick={() => selectPromptTemplate(t)}
                        title={`${t.builtin ? '内置模板' : `创建人：${t.created_by}`} · 更新于 ${t.updated_at}`}
                      >
                        {t.name}
                        {promptActiveId === t.id && <span style={{ marginLeft: 6, fontSize: 11 }}>● 启用中</span>}
                        {t.builtin && <span style={{ marginLeft: 6, fontSize: 11, opacity: 0.7 }}>内置</span>}
                      </button>
                    ))}
                    <button
                      className="btn-small"
                      onClick={() => { setPromptCreating(v => !v); setPromptError(''); setPromptMsg(''); }}
                    >{promptCreating ? '收起新建' : '＋ 新建模板'}</button>
                  </div>
                  {/* 新建表单（全体用户） */}
                  {promptCreating && (
                    <div style={{ marginTop: 10, border: '1px dashed #999', borderRadius: 8, padding: 12 }}>
                      <input
                        className="profile-select"
                        style={{ width: '100%', marginBottom: 8, boxSizing: 'border-box' }}
                        placeholder="模板名称（必填，唯一，≤50 字）"
                        value={promptNewName}
                        maxLength={50}
                        onChange={e => setPromptNewName(e.target.value)}
                      />
                      <textarea
                        value={promptNewContent}
                        onChange={e => setPromptNewContent(e.target.value)}
                        placeholder={'提示词内容（必填）。须保留引用规范：内联全角〔来源X〕＋末尾另起一行 `- 来源编号：X,Y`，否则溯源失效。'}
                        style={{ width: '100%', minHeight: 140, resize: 'vertical', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.6, padding: '8px 10px', boxSizing: 'border-box' }}
                      />
                      <div style={{ marginTop: 8, display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                        <button
                          className="btn-primary btn-small"
                          disabled={promptSaving || !promptNewName.trim() || !promptNewContent.trim()}
                          onClick={async () => {
                            setPromptSaving(true);
                            setPromptError('');
                            setPromptMsg('');
                            try {
                              const t = await createPromptTemplate(token, promptNewName.trim(), promptNewContent);
                              setPromptCreating(false);
                              setPromptNewName('');
                              setPromptNewContent('');
                              await loadPromptTemplates(t.id);
                              setPromptMsg(`已创建「${t.name}」（未启用，可点击「启用此模板」切换）。`);
                            } catch (err) {
                              setPromptError(err instanceof Error ? err.message : '新建失败');
                            } finally {
                              setPromptSaving(false);
                            }
                          }}
                        >{promptSaving ? '创建中…' : '创建模板'}</button>
                        <span className="settings-hint">新建后不自动启用，需手动切换。</span>
                      </div>
                    </div>
                  )}
                  {/* 选中模板编辑器 */}
                  {promptSelectedId && (
                    <div style={{ marginTop: 10 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
                        <input
                          className="profile-select"
                          style={{ flex: '0 1 260px' }}
                          value={promptName}
                          readOnly={!isAdmin}
                          maxLength={50}
                          placeholder="模板名称"
                          onChange={e => setPromptName(e.target.value)}
                        />
                        <button
                          className="btn-primary btn-small"
                          disabled={promptSaving || promptActiveId === promptSelectedId}
                          onClick={async () => {
                            setPromptSaving(true);
                            setPromptError('');
                            setPromptMsg('');
                            try {
                              const d = await activatePromptTemplate(token, promptSelectedId);
                              setPromptActiveId(d.active_id);
                              setPromptMsg('已切换，新的问答将使用该模板（全局生效）。');
                            } catch (err) {
                              setPromptError(err instanceof Error ? err.message : '切换失败');
                            } finally {
                              setPromptSaving(false);
                            }
                          }}
                        >{promptActiveId === promptSelectedId ? '当前启用' : '启用此模板'}</button>
                        {isAdmin && (
                          <button
                            className="btn-small"
                            disabled={promptSaving || !promptName.trim() || !promptContent.trim()}
                            onClick={async () => {
                              setPromptSaving(true);
                              setPromptError('');
                              setPromptMsg('');
                              try {
                                const t = await updatePromptTemplate(token, promptSelectedId, promptName.trim(), promptContent);
                                await loadPromptTemplates(t.id);
                                setPromptMsg(`已保存「${t.name}」${promptActiveId === t.id ? '（当前启用，立即生效）' : ''}。`);
                              } catch (err) {
                                setPromptError(err instanceof Error ? err.message : '保存失败');
                              } finally {
                                setPromptSaving(false);
                              }
                            }}
                          >保存修改</button>
                        )}
                        {isAdmin && promptTemplates.find(t => t.id === promptSelectedId)?.builtin && (
                          <button
                            className="btn-small"
                            disabled={promptSaving}
                            onClick={async () => {
                              if (!confirm('确认将该内置模板恢复为默认内容？当前修改将被覆盖。')) return;
                              setPromptSaving(true);
                              setPromptError('');
                              setPromptMsg('');
                              try {
                                const t = await resetPromptTemplate(token, promptSelectedId);
                                await loadPromptTemplates(t.id);
                                setPromptMsg(`「${t.name}」已恢复默认内容。`);
                              } catch (err) {
                                setPromptError(err instanceof Error ? err.message : '恢复默认失败');
                              } finally {
                                setPromptSaving(false);
                              }
                            }}
                          >恢复默认</button>
                        )}
                        {isAdmin && (
                          <button
                            className="btn-small"
                            style={{ color: '#c62828' }}
                            disabled={promptSaving || promptTemplates.length <= 1}
                            onClick={async () => {
                              const t = promptTemplates.find(x => x.id === promptSelectedId);
                              if (!t) return;
                              if (!confirm(`确认删除模板「${t.name}」？删除后不可恢复。${promptActiveId === t.id ? '该模板当前启用中，删除后将自动切换到剩余首个模板。' : ''}`)) return;
                              setPromptSaving(true);
                              setPromptError('');
                              setPromptMsg('');
                              try {
                                const d = await deletePromptTemplate(token, promptSelectedId);
                                setPromptTemplates(d.templates ?? []);
                                setPromptActiveId(d.active_id ?? '');
                                const next = (d.templates ?? []).find(x => x.id === d.active_id) || (d.templates ?? [])[0];
                                if (next) {
                                  selectPromptTemplate(next);
                                } else {
                                  setPromptSelectedId('');
                                  setPromptName('');
                                  setPromptContent('');
                                }
                                setPromptMsg(`已删除「${t.name}」。`);
                              } catch (err) {
                                setPromptError(err instanceof Error ? err.message : '删除失败');
                              } finally {
                                setPromptSaving(false);
                              }
                            }}
                          >删除</button>
                        )}
                      </div>
                      <textarea
                        value={promptContent}
                        readOnly={!isAdmin}
                        onChange={e => setPromptContent(e.target.value)}
                        style={{ width: '100%', minHeight: 260, resize: 'vertical', fontFamily: 'monospace', fontSize: 12, lineHeight: 1.6, padding: '8px 10px', boxSizing: 'border-box' }}
                      />
                      <div style={{ marginTop: 6, fontSize: 11, color: '#999', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}>
                        <span>
                          {promptTemplates.find(t => t.id === promptSelectedId)?.builtin
                            ? '内置模板'
                            : `创建人：${promptTemplates.find(t => t.id === promptSelectedId)?.created_by || '—'}`}
                          {' · 更新于 '}{promptTemplates.find(t => t.id === promptSelectedId)?.updated_at || '—'}
                          {!isAdmin && ' · 当前账号仅可查看/切换/新建，编辑请联系管理员'}
                        </span>
                        <span>{promptContent.length} 字</span>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
            {/* 知识库 / Wiki 路由 / 页面图片 / 检索策略：仅管理员可见 */}
            {isAdmin && (<>
            <div className="settings-group">
              <div className="settings-group-head">
                <div className="settings-group-title">知识库</div>
                <div className="settings-group-sub">默认库与文档管理作用域</div>
              </div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">默认知识库</div>
                  <FoldDesc>
                    所有用户登录后回落的默认知识库，同时决定知识库页文档管理作用域与 GraphRAG 通道。用户可在问答输入栏的圆形按钮中临时切换当前知识库（会话内全站统一），退出重新登录后自动恢复为此默认值。切换默认库会同步 Embedding 模型并失效后端缓存，请谨慎操作。
                  </FoldDesc>
                  <div style={{ marginTop: 8, display: 'flex', alignItems: 'center', gap: 10 }}>
                    <select
                      className="model-selector-pill"
                      value={kbReg?.active ?? ''}
                      disabled={kbRegLoading || kbSwitching || !kbReg}
                      onChange={async (e) => {
                        const kbId = e.target.value;
                        if (!kbId || kbId === kbReg?.active) return;
                        setKbSwitching(true);
                        try {
                          await setActiveKb(token, kbId);
                          setKbReg(await listKbRegistry(token));
                        } catch (err) {
                          alert(err instanceof Error ? err.message : '切换默认知识库失败');
                        } finally {
                          setKbSwitching(false);
                        }
                      }}
                    >
                      {(kbReg?.kbs ?? []).map((kb) => (
                        <option key={kb.id} value={kb.id}>{kb.name}（{kb.embed_display}）</option>
                      ))}
                    </select>
                    {kbSwitching && <span className="settings-hint">切换中…</span>}
                  </div>
                </div>
              </div>

            </div>

            <div className="settings-group">
              <div className="settings-group-head">
                <div className="settings-group-title">推荐问题</div>
                <div className="settings-group-sub">问答页预设问题 · 按知识库配置</div>
              </div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">推荐问题列表（按知识库）</div>
                  <FoldDesc>
                    问答页空态与输入栏「推荐问题」展示此处配置的问题，每行一条（单条 ≤500 字，最多 20 条）。保存空列表则该知识库问答页不再展示推荐问题。此处选择知识库仅改变配置目标，不切换默认活跃库。
                  </FoldDesc>
                  <div style={{ marginTop: 8, display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                    <select
                      className="model-selector-pill"
                      value={presetKbId}
                      disabled={kbRegLoading || presetLoading || presetSaving || !kbReg}
                      onChange={(e) => setPresetKbId(e.target.value)}
                    >
                      {(kbReg?.kbs ?? []).map((kb) => (
                        <option key={kb.id} value={kb.id}>{kb.name}</option>
                      ))}
                    </select>
                    {presetLoading && <span className="settings-hint">加载中…</span>}
                  </div>
                  <textarea
                    value={presetText}
                    disabled={presetLoading || presetSaving || !presetKbId}
                    onChange={(e) => setPresetText(e.target.value)}
                    placeholder={'每行一条问题，例如：\n年假有多少天？\n如何申请加班调休？'}
                    style={{ marginTop: 8, width: '100%', minHeight: 120, resize: 'vertical', fontSize: 13, lineHeight: 1.7, padding: '8px 10px', boxSizing: 'border-box' }}
                  />
                  <div style={{ marginTop: 8, display: 'flex', alignItems: 'center', gap: 10 }}>
                    <button
                      className="btn-primary btn-small"
                      disabled={presetLoading || presetSaving || !presetKbId}
                      onClick={async () => {
                        if (!presetKbId) return;
                        setPresetSaving(true);
                        setPresetError('');
                        try {
                          const questions = presetText.split('\n').map(s => s.trim()).filter(Boolean);
                          const saved = await setAdminPresetQuestions(token, presetKbId, questions);
                          setPresetText((saved.questions ?? []).join('\n'));
                        } catch (err) {
                          setPresetError(err instanceof Error ? err.message : '保存推荐问题失败');
                        } finally {
                          setPresetSaving(false);
                        }
                      }}
                    >{presetSaving ? '保存中…' : '保存'}</button>
                    {!presetSaving && !presetLoading && !presetError && presetKbId && (
                      <span className="settings-hint">共 {presetText.split('\n').map(s => s.trim()).filter(Boolean).length} 条</span>
                    )}
                  </div>
                  {presetError && <div className="settings-warn" style={{ marginTop: 6 }}>{presetError}</div>}
                </div>
              </div>
            </div>

            <div className="settings-group settings-group--wiki">
              <div className="settings-group-head">
                <div className="settings-group-title">Wiki 路由</div>
                <div className="settings-group-sub">决策模型选档 · 双车道检索组成</div>
              </div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">Wiki＋决策模型路由（按知识库）</div>
                  <FoldDesc>
                    开启后该知识库使用“Wiki 文件候选 → 决策模型选档 → 白名单内受限检索”。问答请求默认跟随此开关：开启后所有账号默认走 Wiki，仅请求显式关闭（enable_wiki_routing=false）时退出；旧版显式开启参数仍兼容。UAT/PRO 共用 Wiki 内容，开关按环境/模型配置/知识库隔离；“构建 Wiki”不会自动开启此开关。此处选择知识库仅改变配置目标，不切换默认活跃库。
                  </FoldDesc>
                  <div style={{ marginTop: 8, display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                    <select
                      className="model-selector-pill"
                      value={wikiKbId}
                      disabled={kbRegLoading || wikiLoading || wikiSaving || !kbReg}
                      onChange={(e) => setWikiKbId(e.target.value)}
                    >
                      {(kbReg?.kbs ?? []).map((kb) => (
                        <option key={kb.id} value={kb.id}>{kb.name}（{kb.embed_display}）</option>
                      ))}
                    </select>
                    {wikiLoading && <span className="settings-hint">加载中…</span>}
                    {wikiSaving && <span className="settings-hint">保存中…</span>}
                    {wikiSettings && (
                      <span className="settings-hint">
                        决策模型：{wikiSettings.decision_model} · 问答默认跟随此开关：{wikiSettings.requires_explicit_opt_in ? '否（需请求显式启用）' : '是（显式关闭除外）'}
                      </span>
                    )}
                  </div>
                  {wikiError && <div className="settings-warn" style={{ marginTop: 6 }}>Wiki 设置：{wikiError}</div>}
                </div>
                <label className="settings-toggle">
                  <input
                    type="checkbox"
                    checked={wikiSettings?.enabled ?? false}
                    disabled={wikiLoading || wikiSaving || !wikiSettings || !wikiKbId}
                    onChange={async (e) => {
                      if (!wikiSettings || !wikiKbId) return;
                      const target = e.target.checked;
                      const kbId = wikiKbId;
                      setWikiSaving(true);
                      setWikiError('');
                      try {
                        const saved = await updateWikiSettings(token, kbId, target, wikiSettings.revision);
                        // 保存期间若已切库，不用旧库响应覆盖新库状态
                        setWikiSettings((prev) => (prev && prev.kb_id === kbId ? { ...prev, ...saved } : prev));
                      } catch (err) {
                        const message = err instanceof Error ? err.message : '保存 Wiki 设置失败';
                        setWikiError(message);
                        if (message.includes('wiki_settings_conflict')) loadWikiSettings(kbId);
                      } finally {
                        setWikiSaving(false);
                      }
                    }}
                  />
                  <span className="settings-toggle-slider"></span>
                </label>
              </div>

              <div className="settings-subdivider"></div>
              <div className="settings-row settings-row--stack">
                <div className="settings-info">
                  <div className="settings-label">路由检索组成</div>
                  <FoldDesc>
                    Wiki 路由将标准文件与品牌手册分双车道召回、并发评分，再按组成取数：默认 2 标准＋2 品牌手册（总 4）。Top K 上限 10；标准/品牌槽位独立可配，互补槽 = Top K − 标准 − 品牌，由两车道剩余高分补齐；某类候选不足时由另一类高分补满（纯标准类问题品牌无关被滤除时标准补满）。分块配比随本设置相应变换。
                  </FoldDesc>
                </div>
                <div className="settings-comp-controls">
                  <label className="settings-comp-label">Top K
                    <input className="settings-num" type="number" min={1} max={10} value={wikiComp.top_k}
                      onChange={(e) => setWikiComp((c) => { const tk = Math.max(1, Math.min(10, Number(e.target.value) || 1)); const std = Math.min(c.std_slots, tk); return { top_k: tk, std_slots: std, brand_slots: Math.min(c.brand_slots, tk - std) }; })} />
                  </label>
                  <label className="settings-comp-label">标准槽位
                    <input className="settings-num" type="number" min={0} max={wikiComp.top_k} value={wikiComp.std_slots}
                      onChange={(e) => setWikiComp((c) => { const std = Math.max(0, Math.min(c.top_k, Number(e.target.value) || 0)); return { ...c, std_slots: std, brand_slots: Math.min(c.brand_slots, c.top_k - std) }; })} />
                  </label>
                  <label className="settings-comp-label">品牌槽位
                    <input className="settings-num" type="number" min={0} max={wikiComp.top_k - wikiComp.std_slots} value={wikiComp.brand_slots}
                      onChange={(e) => setWikiComp((c) => ({ ...c, brand_slots: Math.max(0, Math.min(c.top_k - c.std_slots, Number(e.target.value) || 0)) }))} />
                  </label>
                  <span className="settings-comp-brand">互补 {wikiComp.top_k - wikiComp.std_slots - wikiComp.brand_slots}</span>
                  <button className="btn-primary" disabled={wikiCompLoading} onClick={async () => {
                    setWikiCompLoading(true);
                    try {
                      setWikiComp(await setWikiRouteComposition(token, wikiComp.top_k, wikiComp.std_slots, wikiComp.brand_slots));
                    } catch { /* ignore */ } finally {
                      setWikiCompLoading(false);
                    }
                  }}>保存</button>
                </div>
              </div>
            </div>

            <div className="settings-group">
              <div className="settings-group-head">
                <div className="settings-group-title">页面图片</div>
                <div className="settings-group-sub">溯源展示与渲染数据源</div>
              </div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">页面图片溯源</div>
                  <FoldDesc>
                    开启后，问答 API 支持通过 <code>include_page_images</code> 参数获取页面溯源图片。问答界面中每个检索分块旁会显示图片查看按钮。关闭时不影响主问答流程。
                    {imgEvidence && (
                      <span className="settings-warn">（已开启：问答时需前端传 <code>include_page_images=true</code> 才会返回图片）</span>
                    )}
                  </FoldDesc>
                </div>
                <label className="settings-toggle">
                  <input
                    type="checkbox"
                    checked={imgEvidence}
                    disabled={imgEvidenceLoading}
                    onChange={async (e) => {
                      setImgEvidenceLoading(true);
                      try {
                        const newVal = await setImageEvidenceSetting(token, e.target.checked);
                        setImgEvidence(newVal);
                        window.dispatchEvent(new CustomEvent('imageEvidenceChanged', { detail: { enabled: newVal } }));
                      } catch {
                        setImgEvidence(!e.target.checked);
                      } finally {
                        setImgEvidenceLoading(false);
                      }
                    }}
                  />
                  <span className="settings-toggle-slider"></span>
                </label>
              </div>

              <div className="settings-divider"></div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">页面图片数据源</div>
                  <FoldDesc>
                    选择页面溯源图片的默认数据源：<strong>OTS 快照</strong>为预生成的页面快照签名直链（读取快、不实时渲染，需配置 OTS）；<strong>截图渲染</strong>为按需截图渲染（首次命中页下载源 PDF 并行渲染，已存储图片直接签名、不重复截图）。截图默认存储在本机 <code>data/page_images/</code> 并经后端签名端点分发；配置 <code>PAGE_IMAGE_STORAGE=oss</code> 且 OSS 可用时上传 OSS 返回签名直链。请求显式传 <code>enable_oss_url=true</code> 时强制走截图渲染，忽略此处设置。
                  </FoldDesc>
                  <div style={{ marginTop: 8, display: 'flex', gap: 16 }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: imgSourceLoading ? 'not-allowed' : 'pointer' }}>
                      <input
                        type="radio"
                        name="page-image-source"
                        value="ots_snapshot"
                        checked={imgSource === 'ots_snapshot'}
                        disabled={imgSourceLoading}
                        onChange={async () => {
                          setImgSourceLoading(true);
                          const prev = imgSource;
                          setImgSource('ots_snapshot');
                          try {
                            const v = await setImageSourceSetting(token, 'ots_snapshot');
                            setImgSource(v);
                          } catch {
                            setImgSource(prev);
                          } finally {
                            setImgSourceLoading(false);
                          }
                        }}
                      />
                      <span>OTS 快照</span>
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: imgSourceLoading ? 'not-allowed' : 'pointer' }}>
                      <input
                        type="radio"
                        name="page-image-source"
                        value="oss_render"
                        checked={imgSource === 'oss_render'}
                        disabled={imgSourceLoading}
                        onChange={async () => {
                          setImgSourceLoading(true);
                          const prev = imgSource;
                          setImgSource('oss_render');
                          try {
                            const v = await setImageSourceSetting(token, 'oss_render');
                            setImgSource(v);
                          } catch {
                            setImgSource(prev);
                          } finally {
                            setImgSourceLoading(false);
                          }
                        }}
                      />
                      <span>截图渲染（本地存储 / 可选 OSS）</span>
                    </label>
                  </div>
                </div>
              </div>

            </div>

            <div className="settings-group">
              <div className="settings-group-head">
                <div className="settings-group-title">检索策略</div>
                <div className="settings-group-sub">召回与重排通道开关</div>
              </div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">A-RAG（智能二次召回）</div>
                  <FoldDesc>
                    开启后，当检索上下文不足以完整作答时，模型会沿标准章节层级（父/兄弟/子条款）并补充前言/附加说明类条款，发起小批量二次召回补充证据；回答气泡内会展示"A-RAG 检索过程"。关闭时不影响主问答流程。
                  </FoldDesc>
                </div>
                <label className="settings-toggle">
                  <input
                    type="checkbox"
                    checked={hierarchySearch}
                    disabled={hierarchySearchLoading}
                    onChange={async (e) => {
                      setHierarchySearchLoading(true);
                      try {
                        const newVal = await setHierarchySearchSetting(token, e.target.checked);
                        setHierarchySearch(newVal);
                      } catch {
                        setHierarchySearch(!e.target.checked);
                      } finally {
                        setHierarchySearchLoading(false);
                      }
                    }}
                  />
                  <span className="settings-toggle-slider"></span>
                </label>
              </div>

              {/* Rerank 开关 */}
              <div className="settings-divider"></div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">Rerank 重排</div>
                  <FoldDesc>
                    开启后，混合检索在最后环节对所有候选统一 rerank 重排，提升相关性精度。关闭后直接用向量+关键词分数排序，省去 rerank 模型调用开销，响应更快。默认开启。
                  </FoldDesc>
                </div>
                <label className="settings-toggle">
                  <input
                    type="checkbox"
                    checked={rerank}
                    disabled={rerankLoading}
                    onChange={async (e) => {
                      setRerankLoading(true);
                      try {
                        const newVal = await fetch(`${import.meta.env.VITE_API_URL || ''}/api/admin/settings/rerank`, {
                          method: 'POST',
                          headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
                          body: JSON.stringify({ enabled: e.target.checked }),
                        }).then(r => r.json());
                        setRerank(newVal.enabled);
                      } catch {
                        setRerank(!e.target.checked);
                      } finally {
                        setRerankLoading(false);
                      }
                    }}
                  />
                  <span className="settings-toggle-slider"></span>
                </label>
              </div>
              <div className="settings-divider"></div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">SimpleRAG 协作检索</div>
                  <FoldDesc>
                    开启后，检索会在多级索引（L1→L2）基础上混合 SimpleRAG 向量召回（按 2:1 比例协作）。关闭后检索仅使用多级索引，不再混合 SimpleRAG，可节省一次 SimpleRAG 向量检索开销。默认开启。
                  </FoldDesc>
                </div>
                <label className="settings-toggle">
                  <input
                    type="checkbox"
                    checked={simpleRag}
                    disabled={simpleRagLoading}
                    onChange={async (e) => {
                      setSimpleRagLoading(true);
                      try {
                        const newVal = await setSimpleRagSetting(token, e.target.checked);
                        setSimpleRag(newVal);
                      } catch {
                        setSimpleRag(!e.target.checked);
                      } finally {
                        setSimpleRagLoading(false);
                      }
                    }}
                  />
                  <span className="settings-toggle-slider"></span>
                </label>
              </div>
              {/* 关键词检索（BM25）开关 */}
              <div className="settings-divider"></div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">关键词检索（BM25）</div>
                  <FoldDesc>
                    开启后，混合检索在向量召回基础上叠加 BM25 关键词召回并做 RRF 融合，擅长精确匹配标准号、表格代码、型号等标识符。关闭后仅用向量语义召回，省去关键词检索开销。默认开启；向量库故障时的应急降级仍保留关键词兜底。
                  </FoldDesc>
                </div>
                <label className="settings-toggle">
                  <input
                    type="checkbox"
                    checked={keywordSearch}
                    disabled={keywordSearchLoading}
                    onChange={async (e) => {
                      setKeywordSearchLoading(true);
                      try {
                        const newVal = await setKeywordSearchSetting(token, e.target.checked);
                        setKeywordSearch(newVal);
                      } catch {
                        setKeywordSearch(!e.target.checked);
                      } finally {
                        setKeywordSearchLoading(false);
                      }
                    }}
                  />
                  <span className="settings-toggle-slider"></span>
                </label>
              </div>

            </div>
            </>)}

            {/* 模型配置 / 模型接入：仅管理员或经授权的模型配置用户可见 */}
            {canConfigModel && (<>
            {/* API 配置方案选择（UAT/PRO 环境固定，仅本地可切换） */}
            <div className="settings-group">
              <div className="settings-group-head">
                <div className="settings-group-title">模型配置</div>
                <div className="settings-group-sub">UAT / PRO 环境隔离</div>
              </div>
              <div className="settings-row">
                <div className="settings-info">
                  <div className="settings-label">API 配置方案</div>
                  <div className="settings-desc">
                    {apiProfile?.profile_locked
                      ? '当前环境配置方案已固定（UAT→uat / PRO→pro），不可切换；仅本地环境可自由选择。'
                      : '切换全局模型调用配置，影响问答、知识库解析、知识检索、测评等所有功能。'}
                    {apiProfile && (
                      <span className="settings-warn">
                        （环境: {apiProfile.environment?.toUpperCase() || '—'} · 当前方案: {apiProfile.profile.toUpperCase()} — {apiProfile.api_base}）
                      </span>
                    )}
                  </div>
                </div>
                <div className="profile-selector">
                  {apiProfile?.available_profiles?.map((p) => (
                    <button
                      key={p.profile}
                      className={`profile-btn ${apiProfile.profile === p.profile ? 'active' : ''}`}
                      disabled={profileLoading || apiProfile.profile === p.profile || !!apiProfile.profile_locked}
                      onClick={async () => {
                        if (!confirm(`确认切换到 ${p.profile.toUpperCase()} 配置方案？\n\nAPI: ${p.api_base}\nLLM: ${p.llm_model_display || p.llm_model}\nVLM: ${p.vlm_model_display || p.vlm_model}\n\n切换后所有模型调用将立即使用新配置。`)) return;
                        setProfileLoading(true);
                        try {
                          const info = await setApiProfileSetting(token, p.profile);
                          setApiProfile(info);
                          // 同步到 localStorage，供其他组件和标签页监听
                          localStorage.setItem(API_PROFILE_STORAGE_KEY, p.profile);
                          // 派发自定义事件，通知同标签页内的其他组件（如 Chat）
                          window.dispatchEvent(new CustomEvent('apiProfileChanged', {
                            detail: { profile: p.profile },
                          }));
                          // profile 切换后构建参数也随之切换（KV key 按 profile 隔离）
                          loadBuildConfig();
                          loadGraphBuildConfig();
                          loadEvalParams();
                        } catch {
                          alert('切换失败，请重试');
                        } finally {
                          setProfileLoading(false);
                        }
                      }}
                    >
                      {p.profile.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
              {/* 当前方案详情 — 可编辑下拉列表 */}
              {apiProfile && (
                <div className="profile-detail">
                  <table className="profile-table">
                    <tbody>
                      {/* API Base（按部署环境固定：UAT/PRO→内部容器、本地→外部域名，不可修改） */}
                      <tr>
                        <td>API Base</td>
                        <td>
                          <select
                            className="profile-select"
                            value={apiProfile.api_base}
                            disabled={paramUpdating === 'api_base' || !!apiProfile.api_base_locked}
                            title={apiProfile.api_base_locked ? 'API 地址已按部署环境固定，不可修改' : undefined}
                            onChange={async (e) => {
                              setParamUpdating('api_base');
                              try {
                                const info = await updateProfileParam(token, apiProfile.profile, 'api_base', e.target.value);
                                setApiProfile(info);
                              } catch { alert('更新 API Base 失败'); } finally { setParamUpdating(null); }
                            }}
                          >
                            {apiProfile.options?.api_base?.map((opt) => (
                              <option key={opt.value} value={opt.value}>{opt.label}</option>
                            ))}
                          </select>
                          {apiProfile.api_base_locked && (
                            <span className="settings-warn" style={{ marginLeft: 8 }}>
                              （已固定：{apiProfile.api_base_kind === 'internal' ? '内部容器' : '外部域名'}，不可修改）
                            </span>
                          )}
                        </td>
                      </tr>
                      {/* Embedding 模型（置顶高亮：决定后端向量知识库，切换会相应切换/触发重建） */}
                      <tr className="profile-row-highlight">
                        <td>
                          <span className="profile-label-strong">Embedding 模型</span>
                        </td>
                        <td>
                          <select
                            className="profile-select"
                            value={apiProfile.embed_model}
                            disabled={paramUpdating === 'embed_model'}
                            onChange={async (e) => {
                              if (!confirm('切换 Embedding 模型会相应切换后端向量知识库（不同模型的向量互不兼容）。\n\n若目标模型尚未构建过向量库，系统将在后台自动重建，重建完成前检索可能无结果或效果下降。\n\n确认切换？')) {
                                return;
                              }
                              setParamUpdating('embed_model');
                              try {
                                const info = await updateProfileParam(token, apiProfile.profile, 'embed_model', e.target.value);
                                setApiProfile(info);
                                localStorage.setItem(API_PROFILE_STORAGE_KEY, apiProfile.profile);
                                window.dispatchEvent(new CustomEvent('apiProfileChanged', { detail: { profile: apiProfile.profile } }));
                              } catch { alert('更新 Embedding 模型失败'); } finally { setParamUpdating(null); }
                            }}
                          >
                            {apiProfile.options?.embed_model?.map((opt) => (
                              <option key={opt.id} value={opt.id}>{opt.display}</option>
                            ))}
                          </select>
                          <span className="settings-warn" style={{ marginLeft: 8 }}>
                            （决定后端向量知识库，切换将相应切换/触发后台重建）
                          </span>
                        </td>
                      </tr>
                      {/* LLM 模型 */}
                      <tr>
                        <td>LLM 模型</td>
                        <td>
                          <select
                            className="profile-select"
                            value={apiProfile.llm_model}
                            disabled={paramUpdating === 'llm_model'}
                            onChange={async (e) => {
                              setParamUpdating('llm_model');
                              try {
                                const info = await updateProfileParam(token, apiProfile.profile, 'llm_model', e.target.value);
                                setApiProfile(info);
                                // 通知其他页面模型已变更，使其同步默认选中模型
                                localStorage.setItem(API_PROFILE_STORAGE_KEY, apiProfile.profile);
                                window.dispatchEvent(new CustomEvent('apiProfileChanged', { detail: { profile: apiProfile.profile } }));
                              } catch { alert('更新 LLM 模型失败'); } finally { setParamUpdating(null); }
                            }}
                          >
                            {apiProfile.options?.llm_model?.map((opt) => (
                              <option key={opt.id} value={opt.id}>{opt.display}</option>
                            ))}
                          </select>
                        </td>
                      </tr>
                      {/* Rerank 模型 */}
                      <tr>
                        <td>Rerank 模型</td>
                        <td>
                          <select
                            className="profile-select"
                            value={apiProfile.rerank_model}
                            disabled={paramUpdating === 'rerank_model'}
                            onChange={async (e) => {
                              setParamUpdating('rerank_model');
                              try {
                                const info = await updateProfileParam(token, apiProfile.profile, 'rerank_model', e.target.value);
                                setApiProfile(info);
                              } catch { alert('更新 Rerank 模型失败'); } finally { setParamUpdating(null); }
                            }}
                          >
                            {apiProfile.options?.rerank_model?.map((opt) => (
                              <option key={opt.id} value={opt.id}>{opt.display}</option>
                            ))}
                          </select>
                        </td>
                      </tr>
                      {/* VLM 模型 */}
                      <tr>
                        <td>VLM 模型</td>
                        <td>
                          <select
                            className="profile-select"
                            value={apiProfile.vlm_model}
                            disabled={paramUpdating === 'vlm_model'}
                            onChange={async (e) => {
                              setParamUpdating('vlm_model');
                              try {
                                const info = await updateProfileParam(token, apiProfile.profile, 'vlm_model', e.target.value);
                                setApiProfile(info);
                              } catch { alert('更新 VLM 模型失败'); } finally { setParamUpdating(null); }
                            }}
                          >
                            {apiProfile.options?.vlm_model?.map((opt) => (
                              <option key={opt.id} value={opt.id}>{opt.display}</option>
                            ))}
                          </select>
                        </td>
                      </tr>
                      {/* Query LLM 模型 */}
                      <tr>
                        <td>Query LLM 模型</td>
                        <td>
                          <select
                            className="profile-select"
                            value={apiProfile.query_llm_model}
                            disabled={paramUpdating === 'query_llm_model'}
                            onChange={async (e) => {
                              setParamUpdating('query_llm_model');
                              try {
                                const info = await updateProfileParam(token, apiProfile.profile, 'query_llm_model', e.target.value);
                                setApiProfile(info);
                              } catch { alert('更新 Query LLM 模型失败'); } finally { setParamUpdating(null); }
                            }}
                          >
                            {apiProfile.options?.query_llm_model?.map((opt) => (
                              <option key={opt.id} value={opt.id}>{opt.display}</option>
                            ))}
                          </select>
                        </td>
                      </tr>
                      <tr>
                        <td>评判模型</td>
                        <td>
                          <select
                            className="profile-select"
                            value={apiProfile.eval_model}
                            disabled={paramUpdating === 'eval_model'}
                            onChange={async (e) => {
                              setParamUpdating('eval_model');
                              try {
                                const info = await updateProfileParam(token, apiProfile.profile, 'eval_model', e.target.value);
                                setApiProfile(info);
                              } catch { alert('更新评判模型失败'); } finally { setParamUpdating(null); }
                            }}
                          >
                            {apiProfile.options?.eval_model?.map((opt) => (
                              <option key={opt.id} value={opt.id}>{opt.display}</option>
                            ))}
                          </select>
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

            </div>

            {/* ── 模型接入（外部平台）：供应商注册 + 按类别绑定（模型配置权限可见） ── */}
            <div className="settings-group settings-group--providers">
              <div className="settings-group-head">
                <div className="settings-group-title">模型接入（外部平台）</div>
                <div className="settings-group-sub">OpenAI / DeepSeek / 百炼 / 自定义兼容端点 · 按模型类别绑定</div>
              </div>

              <div className="settings-row" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
                <div className="provider-head-row">
                  <div>
                    <div className="settings-label">外部供应商</div>
                    <FoldDesc>
                      注册 OpenAI 兼容端点与 API Key，再在下方按类别绑定后生效；未绑定的类别继续使用平台默认模型服务。API Key 保存在服务端，界面仅展示掩码。
                    </FoldDesc>
                  </div>
                  <button className="btn-primary" onClick={() => openProviderForm()}>+ 添加供应商</button>
                </div>

                {providerMsg && (
                  <div className={`perm-msg ${/失败|必须|请填写/.test(providerMsg) ? 'err' : 'ok'}`}>{providerMsg}</div>
                )}

                {showProviderForm && (
                  <form className="provider-form" onSubmit={handleSaveProvider}>
                    <input
                      placeholder="供应商名称（如：DeepSeek 官方）"
                      value={providerForm.name}
                      onChange={(e) => setProviderForm((f) => ({ ...f, name: e.target.value }))}
                      required
                    />
                    <select
                      value={providerForm.type}
                      onChange={(e) => {
                        const t = e.target.value;
                        const preset = providersView?.presets.find((p) => p.type === t);
                        setProviderForm((f) => ({ ...f, type: t, api_base: preset?.api_base || f.api_base }));
                      }}
                    >
                      {(providersView?.presets ?? []).map((p) => (
                        <option key={p.type} value={p.type}>{p.label}</option>
                      ))}
                    </select>
                    <input
                      placeholder="API Base（外部/局域网地址，留空使用类型默认地址）"
                      value={providerForm.api_base}
                      onChange={(e) => setProviderForm((f) => ({ ...f, api_base: e.target.value }))}
                    />
                    <input
                      placeholder="容器内地址（可选，UAT/PRO 部署优先使用；留空则全部用上方地址）"
                      value={providerForm.api_base_internal}
                      onChange={(e) => setProviderForm((f) => ({ ...f, api_base_internal: e.target.value }))}
                    />
                    <input
                      type="password"
                      placeholder={providerForm.id ? 'API Key（留空保持不变）' : 'API Key（必填）'}
                      value={providerForm.api_key}
                      onChange={(e) => setProviderForm((f) => ({ ...f, api_key: e.target.value }))}
                      autoComplete="new-password"
                    />
                    <div className="provider-form-actions">
                      <button type="submit" className="btn-primary" disabled={providerSaving}>
                        {providerSaving ? '保存中…' : '保存'}
                      </button>
                      <button type="button" className="btn-small" onClick={() => setShowProviderForm(false)}>取消</button>
                    </div>
                  </form>
                )}

                {providersLoading && <div className="settings-hint" style={{ padding: '8px 0' }}>加载中…</div>}
                {providersView && providersView.providers.length > 0 ? (
                  <table className="admin-table provider-table" style={darkModeTextStyle}>
                    <thead>
                      <tr><th>名称</th><th>类型</th><th>API Base</th><th>API Key</th><th>操作</th></tr>
                    </thead>
                    <tbody>
                      {providersView.providers.map((p) => (
                        <tr key={p.id}>
                          <td>{p.name}</td>
                          <td><span className="provider-type-badge">{p.type_label}</span></td>
                          <td className="provider-base-cell" title={p.api_base}>
                            {p.api_base}
                            {p.api_base_internal && (
                              <div className="provider-base-internal" title={`容器内地址（UAT/PRO 部署优先使用）：${p.api_base_internal}`}>
                                容器内: {p.api_base_internal}
                              </div>
                            )}
                          </td>
                          <td>{p.has_key ? <code className="provider-key-masked">{p.api_key_masked}</code> : <span className="perm-badge err">未配置</span>}</td>
                          <td className="action-cell">
                            <button className="btn-small" onClick={() => openProviderForm(p)}>编辑</button>
                            <button className="btn-small btn-danger" onClick={() => handleDeleteProvider(p.id, p.name)}>删除</button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  !providersLoading && <div className="perm-empty">尚未注册外部供应商，所有类别当前使用平台默认模型服务</div>
                )}
              </div>

              <div className="settings-divider"></div>

              <div className="settings-row" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
                <div className="settings-label">模型类别绑定</div>
                <FoldDesc>
                  为每个模型类别指定供应商与模型 code（接入点 ID，即实际请求 API 的 model 参数），可选配置展示名用于界面友好展示；保存后立即生效（请求按类别路由到对应外部端点）。切换 Embedding 绑定时不同模型向量互不兼容，需重建向量索引后方可正常检索。
                </FoldDesc>
                {providersView && (
                  <table className="admin-table binding-table" style={darkModeTextStyle}>
                    <thead>
                      <tr><th>模型类别</th><th>当前生效</th><th>供应商</th><th>模型 code（接入点）/ 展示名</th><th>操作</th></tr>
                    </thead>
                    <tbody>
                      {providersView.bindings.map((b) => {
                        const draft = bindingDraft[b.category] ?? { provider: b.provider, model: b.is_external ? b.model : '', display: b.is_external ? (b.display || '') : '' };
                        const dirty = draft.provider !== b.provider
                          || (draft.provider !== 'internal' && (draft.model !== (b.is_external ? b.model : '') || draft.display !== (b.is_external ? (b.display || '') : '')));
                        const tr = testResults[b.category];
                        return (
                          <tr key={b.category}>
                            <td>
                              <div className="binding-cat-name">{b.label}</div>
                              <div className="binding-cat-param">{b.param}</div>
                            </td>
                            <td>
                              {b.is_external
                                ? <span className="perm-badge pending">外部 · {b.provider_name}</span>
                                : <span className="perm-badge ok">默认服务</span>}
                              <div className="binding-current-model" title={b.is_external ? `code: ${b.model}` : b.internal_model}>
                                {b.is_external ? (b.model_display || b.model) : (b.internal_model_display || b.internal_model || '-')}
                              </div>
                            </td>
                            <td>
                              <select
                                className="profile-select"
                                value={draft.provider}
                                onChange={(e) => setBindingDraft((prev) => ({
                                  ...prev,
                                  [b.category]: { provider: e.target.value, model: e.target.value === 'internal' ? '' : draft.model, display: e.target.value === 'internal' ? '' : draft.display },
                                }))}
                              >
                                <option value="internal">平台默认模型服务</option>
                                {providersView.providers.map((p) => (
                                  <option key={p.id} value={p.id}>{p.name}（{p.type_label}）</option>
                                ))}
                              </select>
                            </td>
                            <td>
                              <input
                                className="profile-select binding-model-input"
                                value={draft.model}
                                disabled={draft.provider === 'internal'}
                                placeholder={draft.provider === 'internal' ? '跟随内部配置' : '模型 code（接入点），如 gpt-4o / deepseek-chat / ep_xxx'}
                                onChange={(e) => setBindingDraft((prev) => ({
                                  ...prev,
                                  [b.category]: { provider: draft.provider, model: e.target.value, display: draft.display },
                                }))}
                              />
                              <input
                                className="profile-select binding-model-input"
                                style={{ marginTop: 4 }}
                                value={draft.display}
                                disabled={draft.provider === 'internal'}
                                placeholder={draft.provider === 'internal' ? '' : '展示名（可选，留空显示 code）'}
                                onChange={(e) => setBindingDraft((prev) => ({
                                  ...prev,
                                  [b.category]: { provider: draft.provider, model: draft.model, display: e.target.value },
                                }))}
                              />
                            </td>
                            <td className="action-cell binding-actions">
                              <button
                                className="btn-small"
                                disabled={!dirty || bindingSaving === b.category}
                                onClick={() => handleSaveBinding(b.category)}
                              >
                                {bindingSaving === b.category ? '保存中…' : '保存'}
                              </button>
                              <button
                                className="btn-small"
                                disabled={testingCat === b.category || (draft.provider !== 'internal' && !draft.model.trim())}
                                onClick={() => handleTestBinding(b.category)}
                              >
                                {testingCat === b.category ? '测试中…' : '测试'}
                              </button>
                              {tr && (
                                <span className={`provider-test-result ${tr.ok ? 'ok' : 'err'}`} title={tr.detail}>
                                  {tr.ok ? `✓ 连通 ${tr.latency_ms}ms` : '✗ 失败'}
                                </span>
                              )}
                              {tr && testUnsaved[b.category] && (
                                <span
                                  className="provider-test-result err"
                                  title="本次测试的是输入框中未保存的草稿；构建/问答仍使用左侧「当前绑定」的已保存模型。请点击「保存」使新模型生效。"
                                >
                                  ⚠ 未保存，构建仍用旧绑定
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            </div>

            </>)}

            {/* ── 评测参数（全局限速，按 UAT/PRO 环境隔离）：仅管理员可见 ── */}
            {isAdmin && (
            <div className="settings-group settings-group--perf">
              <div className="settings-group-head">
                <div className="settings-group-title">性能参数</div>
                <div className="settings-group-sub">按方案持久化 · 修改即生效</div>
              </div>
              <div className="settings-row" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <div>
                    <div className="settings-label">评测参数（全局限速）</div>
                    <div className="settings-desc" style={{ marginTop: 2 }}>
                      主模块与图谱模块统一受同组并发上限约束（回答模型相同），按当前方案（UAT/PRO）独立保存互不影响。
                      {evalParams && (
                        <span className="settings-warn">
                          （方案: {evalParams.profile.toUpperCase()} · 云端持久化）
                        </span>
                      )}
                    </div>
                  </div>
                </div>
                {evalParamsLoading && <div style={{ color: '#888', padding: '8px 0' }}>加载中…</div>}
                {evalParams && (
                  <table className="profile-table" style={{ marginTop: 4 }}>
                    <tbody>
                      {EVAL_PARAM_FIELDS.map((f) => (
                        <tr key={f.key}>
                          <td style={{ width: '38%' }}>
                            <span className="profile-label-strong">{f.label}</span>
                            {f.hint && (
                              <div style={{ fontSize: 11, color: '#999', marginTop: 2 }}>{f.hint}</div>
                            )}
                          </td>
                          <td>
                            <input
                              type="number"
                              min={1}
                              className="profile-select"
                              style={{ width: 120 }}
                              value={evalParamInputs[f.key] ?? String(evalParams.params[f.key])}
                              onChange={(e) =>
                                setEvalParamInputs((prev) => ({ ...prev, [f.key]: e.target.value }))
                              }
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                <div style={{ marginTop: 10, display: 'flex', alignItems: 'center', gap: 12 }}>
                  <button
                    className="btn-small"
                    disabled={evalParamsSaving || !evalParams || evalParamsLoading}
                    onClick={async () => {
                      if (!evalParams) return;
                      const params: Record<string, number> = {};
                      for (const f of EVAL_PARAM_FIELDS) {
                        const raw = evalParamInputs[f.key];
                        const n = parseInt(raw, 10);
                        if (Number.isNaN(n)) {
                          alert(`「${f.label}」必须为整数`);
                          return;
                        }
                        params[f.key] = n;
                      }
                      setEvalParamsSaving(true);
                      try {
                        const info = await updateEvalParams(token, evalParams.profile, params);
                        setEvalParams(info);
                        const next: Record<string, string> = {};
                        for (const [k, v] of Object.entries(info.params)) next[k] = String(v);
                        setEvalParamInputs(next);
                        alert('评测参数已保存（下次评测启动时生效）');
                      } catch (e) {
                        alert((e as Error).message || '保存失败');
                      } finally {
                        setEvalParamsSaving(false);
                      }
                    }}
                  >
                    {evalParamsSaving ? '保存中…' : '保存评测参数'}
                  </button>
                  <span style={{ fontSize: 11, color: '#999' }}>
                    修改后立即生效：下次评测启动时按当前方案读取全局限速参数。
                  </span>
                </div>
              </div>

              {/* ── 知识库构建参数配置（PolarDB KV 持久化，与 API 配置方案同策略） ── */}
              <div className="settings-divider"></div>
              <div className="settings-row" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <div>
                    <div className="settings-label">知识库构建参数</div>
                    <div className="settings-desc" style={{ marginTop: 2 }}>
                      调整知识库构建时的并发、批量等性能参数，修改后立即生效，下次构建时使用新参数。
                      {buildConfig && (
                        <span className="settings-warn">
                          （方案: {buildConfig.profile.toUpperCase()} · 环境: {buildConfig.environment.toUpperCase()} · 持久化至 PolarDB）
                        </span>
                      )}
                    </div>
                  </div>
                  {buildConfig && (
                    <button
                      className="btn-small"
                      disabled={buildConfigLoading}
                      style={{ marginLeft: 12, whiteSpace: 'nowrap' }}
                      onClick={async () => {
                        if (!confirm(`确认将 ${buildConfig.profile.toUpperCase()} 方案的所有构建参数重置为默认值？`)) return;
                        try {
                          const cfg = await resetBuildConfig(token);
                          setBuildConfig(cfg);
                          setPendingValues({});
                        } catch { alert('重置失败'); }
                      }}
                    >
                      重置为默认值
                    </button>
                  )}
                </div>
                {buildConfigLoading && <div style={{ color: '#888', padding: '8px 0' }}>加载中…</div>}
                {buildConfig && (
                  <table className="profile-table" style={{ marginTop: 4 }}>
                    <thead>
                      <tr>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>参数</th>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>当前值</th>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>默认值</th>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>说明</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(buildConfig.param_meta).map(([key, meta]) => {
                        const currentVal = buildConfig.values[key];
                        const defaultVal = buildConfig.defaults[key];
                        const isModified = currentVal !== defaultVal;
                        const step = meta.type === 'float' ? 0.01 : 1;
                        // 有缓冲值时显示缓冲值，否则显示当前值
                        const displayVal = pendingValues[key] ?? String(currentVal ?? '');
                        const hasPending = key in pendingValues;
                        return (
                          <tr key={key}>
                            <td>{meta.label}</td>
                            <td style={{ fontFamily: 'monospace' }}>
                              {meta.type === 'bool' ? (
                                <input type="checkbox" role="switch" aria-label={meta.label}
                                  checked={currentVal === true} disabled={buildParamSaving !== null}
                                  onChange={async (event) => {
                                    setBuildParamSaving(key);
                                    try {
                                      setBuildConfig(await updateBuildParam(token, key, event.target.checked));
                                    } catch (error) {
                                      alert(error instanceof Error ? error.message : '保存失败');
                                    } finally {
                                      setBuildParamSaving(null);
                                    }
                                  }} />
                              ) : <input
                                type="number"
                                className="profile-select"
                                style={{
                                  width: 90, textAlign: 'right',
                                  borderColor: hasPending ? '#667eea' : undefined,
                                }}
                                value={displayVal}
                                step={step}
                                disabled={buildParamSaving === key}
                                onChange={(e) => {
                                  setPendingValues((prev) => ({ ...prev, [key]: e.target.value }));
                                }}
                                onKeyDown={(e) => {
                                  if (e.key === 'Enter') {
                                    e.preventDefault();
                                    commitBuildParam(key, displayVal);
                                  }
                                }}
                                onBlur={() => {
                                  if (hasPending) commitBuildParam(key, displayVal);
                                }}
                              />}
                              {isModified && !hasPending && (
                                <span className="settings-warn" style={{ marginLeft: 6 }}>已修改</span>
                              )}
                              {hasPending && (
                                <span style={{ marginLeft: 6, color: '#667eea', fontSize: 11 }}>Enter 确认</span>
                              )}
                            </td>
                            <td style={{ color: '#888', fontSize: 12, fontFamily: 'monospace' }}>{typeof defaultVal === 'boolean' ? (defaultVal ? '开启' : '关闭') : defaultVal}</td>
                            <td style={{ fontFamily: 'inherit', fontSize: 12, color: '#666' }}>{meta.description}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>

              {/* ── 知识图谱构建参数配置 ── */}
              <div className="settings-divider"></div>
              <div className="settings-row" style={{ flexDirection: 'column', alignItems: 'stretch' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <div>
                    <div className="settings-label">知识图谱构建参数</div>
                    <div className="settings-desc" style={{ marginTop: 2 }}>
                      调整知识图谱构建时的遍历深度、实体数量等参数，修改后立即生效。
                      {graphBuildConfig && (
                        <span className="settings-warn">
                          （方案: {graphBuildConfig.profile.toUpperCase()} · 环境: {graphBuildConfig.environment.toUpperCase()} · 持久化至 PolarDB）
                        </span>
                      )}
                    </div>
                  </div>
                  {graphBuildConfig && (
                    <button
                      className="btn-small"
                      disabled={graphBuildConfigLoading}
                      style={{ marginLeft: 12, whiteSpace: 'nowrap' }}
                      onClick={async () => {
                        if (!confirm(`确认将 ${graphBuildConfig.profile.toUpperCase()} 方案的所有图谱构建参数重置为默认值？`)) return;
                        try {
                          const cfg = await resetAdminGraphBuildConfig(token);
                          setGraphBuildConfig(cfg);
                          setGraphPendingValues({});
                        } catch { alert('重置失败'); }
                      }}
                    >
                      重置为默认值
                    </button>
                  )}
                </div>
                {graphBuildConfigLoading && <div style={{ color: '#888', padding: '8px 0' }}>加载中…</div>}
                {graphBuildConfig && (
                  <table className="profile-table" style={{ marginTop: 4 }}>
                    <thead>
                      <tr>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>参数</th>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>当前值</th>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>默认值</th>
                        <th style={{ textAlign: 'left', padding: '4px 8px', fontSize: 12, color: '#888', fontWeight: 500 }}>说明</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(graphBuildConfig.param_meta).map(([key, meta]) => {
                        const currentVal = graphBuildConfig.values[key];
                        const defaultVal = graphBuildConfig.defaults[key];
                        const isModified = currentVal !== defaultVal;
                        const step = meta.type === 'float' ? 0.01 : 1;
                        const displayVal = graphPendingValues[key] ?? String(currentVal ?? '');
                        const hasPending = key in graphPendingValues;
                        return (
                          <tr key={key}>
                            <td>{meta.label}</td>
                            <td style={{ fontFamily: 'monospace' }}>
                              {meta.type === 'string' && meta.options ? (
                                <select
                                  className="profile-select"
                                  style={{
                                    width: 220,
                                    borderColor: hasPending ? '#667eea' : undefined,
                                  }}
                                  value={displayVal}
                                  disabled={graphParamSaving === key}
                                  onChange={(e) => {
                                    setGraphPendingValues((prev) => ({ ...prev, [key]: e.target.value }));
                                    // Auto-save on select change
                                    commitGraphParam(key, e.target.value);
                                  }}
                                >
                                  {meta.options.map((opt: { value: string; label: string }) => (
                                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                                  ))}
                                </select>
                              ) : (
                                <input
                                  type="number"
                                  className="profile-select"
                                  style={{
                                    width: 90, textAlign: 'right',
                                    borderColor: hasPending ? '#667eea' : undefined,
                                  }}
                                  value={displayVal}
                                  min={meta.min}
                                  max={meta.max}
                                  step={step}
                                  disabled={graphParamSaving === key}
                                  onChange={(e) => {
                                    setGraphPendingValues((prev) => ({ ...prev, [key]: e.target.value }));
                                  }}
                                  onKeyDown={(e) => {
                                    if (e.key === 'Enter') {
                                      e.preventDefault();
                                      commitGraphParam(key, displayVal);
                                    }
                                  }}
                                  onBlur={() => {
                                    if (hasPending) commitGraphParam(key, displayVal);
                                  }}
                                />
                              )}
                              {isModified && !hasPending && (
                                <span className="settings-warn" style={{ marginLeft: 6 }}>已修改</span>
                              )}
                              {hasPending && (
                                <span style={{ marginLeft: 6, color: '#667eea', fontSize: 11 }}>Enter 确认</span>
                              )}
                            </td>
                            <td style={{ color: '#888', fontSize: 12, fontFamily: 'monospace' }}>{defaultVal}</td>
                            <td style={{ fontFamily: 'inherit', fontSize: 12, color: '#666' }}>{meta.description}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}