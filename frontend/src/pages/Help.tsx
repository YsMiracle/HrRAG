import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useTheme } from '../hooks/useTheme';
import {
  IconDoc, IconChat, IconBook, IconChart, IconGear, IconGraph,
  IconSun, IconMoon, IconChevronLeft, IconClose,
} from '../components/icons';

interface FlowStep { icon: string; title: string; desc: string; tag?: string; stepImg?: string; }
interface Section { id: string; title: string; intro: string; color: string; steps: FlowStep[]; tips: string[]; }

const SECTIONS: Section[] = [
  {
    id: 'chat', title: '智能问答',
    intro: '基于标准文件知识库的多轮对话问答，支持多模型切换、答案溯源到原文段落。',
    color: '#667eea',
    steps: [
      { icon: '🔐', title: '登录系统', desc: '输入用户名和密码，点击"登录"进入系统。', stepImg: '/manual/step-login.png' },
      { icon: '💬', title: '新建对话', desc: '点击左侧面板的"+ 新建对话"，或从历史对话中选择继续提问。', stepImg: '/manual/step-new-chat.png' },
      { icon: '🤖', title: '选择模型', desc: '在底部输入框左侧下拉菜单中选择 LLM 模型（DeepSeek、Doubao、GLM、Kimi 等）。', stepImg: '/manual/step-model.png' },
      { icon: '✍️', title: '输入问题', desc: '在输入框中输入关于标准文件的问题，点击发送。', stepImg: '/manual/step-input.png' },
      { icon: '📄', title: '获取答案', desc: 'AI 通过多级索引召回相关片段后生成回答，带来源标注，支持 Markdown 格式展示。', stepImg: '/manual/step-answer.png' },
      { icon: '🔍', title: '查看溯源', desc: '点击 AI 回答消息，右侧面板展开溯源信息，显示检索到的原文段落和章节位置。', stepImg: '/manual/step-source.png' },
    ],
    tips: [
      '问题中可以带上标准号（如"GB/T 10002.1"）来精确定位对应标准',
      '可以多轮追问，AI 会记住当前对话的上下文',
      '点击左侧对话标题可以重命名，右侧"×"可以删除对话',
    ],
  },
  {
    id: 'kb', title: '知识库管理',
    intro: '上传标准文件、执行解析与向量化，管理知识库内容，验证检索质量。',
    color: '#11998e',
    steps: [
      { icon: '📚', title: '进入知识库', desc: '点击顶部导航栏的"知识库"按钮，进入知识库管理页面。', stepImg: '/manual/kb-step-enter.png' },
      { icon: '📤', title: '上传文件', desc: '点击"上传文件"，支持单个 PDF 文件或包含多个 PDF 的 ZIP 压缩包批量上传。', tag: '支持 ZIP', stepImg: '/manual/kb-step-upload.png' },
      { icon: '⚙️', title: '选择切片方式', desc: '每个文档可单独选择解析模式：Epistis（结构化多级分块）或 SimpleRAG（快速向量切片）。', stepImg: '/manual/kb-step-split.png' },
      { icon: '🔨', title: '执行解析', desc: '点击文档行右侧"重新解析"按钮，系统自动提取文档内容、分块并写入向量数据库。', stepImg: '/manual/kb-step-parse.png' },
      { icon: '✅', title: '验证分块', desc: '解析完成后查看"分块数"列是否正常（>0）。点击"查看分块"可预览具体内容。', stepImg: '/manual/kb-step-verify.png' },
      { icon: '🔍', title: '知识检索', desc: '切换到"知识检索"标签，输入问题测试召回效果，验证文档已被正确索引。', stepImg: '/manual/kb-step-search.png' },
    ],
    tips: [
      'ZIP 包内文件名含中文时，系统会自动处理 GBK 编码问题',
      '同名文件已存在时会自动跳过，不会重复上传',
      '可勾选多个文档后点击"删除所选"批量删除',
      '解析完成后如果分块数为 0，请检查 PDF 是否为扫描件或加密文件',
    ],
  },
  {
    id: 'eval', title: '评测中心',
    intro: '对知识库问答质量进行自动化评测，支持多模型横向对比，输出正确率、遗漏率等评测指标。',
    color: '#7c3aed',
    steps: [
      { icon: '📋', title: '准备测试用例', desc: '按 JSON 格式准备测试用例，每条包含 question（问题）和 golden_answer（标准答案）字段。' },
      { icon: '📊', title: '进入评测中心', desc: '点击顶部导航栏的"评测"按钮，进入评测中心页面。', stepImg: '/manual/eval-step-enter.png' },
      { icon: '🤖', title: '配置评测参数', desc: '选择评测使用的 LLM 模型，粘贴或上传测试用例 JSON。', stepImg: '/manual/eval-step-config.png' },
      { icon: '▶️', title: '开始评测', desc: '点击"开始评测"，系统逐条向 RAG 系统提问，自动获取回答并用 LLM 评判结果。', stepImg: '/manual/eval-step-start.png' },
      { icon: '📈', title: '实时查看进度', desc: '评测过程中实时显示每条结果（正确/遗漏/错误/幻觉），支持随时点击"停止"中断。', stepImg: '/manual/eval-step-progress.png' },
      { icon: '📝', title: '分析报告', desc: '评测完成后自动统计各指标占比，可横向对比不同模型或不同版本知识库的质量。', stepImg: '/manual/eval-step-report.png' },
    ],
    tips: [
      '评测过程中可以点击"停止"随时中断，已完成的结果不会丢失',
      '评测结果保存在当前页面状态中，刷新页面会重置',
      '建议先用少量用例（5-10 条）验证流程，再大批量运行',
    ],
  },
  {
    id: 'admin', title: '管理后台',
    intro: '系统级管理功能，包括用户管理、使用统计、LLM 日志监控和系统设置。仅管理员可访问。',
    color: '#f7971e',
    steps: [
      { icon: '🔐', title: '管理员登录', desc: '使用 admin 角色账号登录，系统会自动跳转到管理后台入口。', tag: '仅 Admin', stepImg: '/manual/admin-step-login.png' },
      { icon: '📊', title: '查看统计概览', desc: '查看系统总查询量、活跃用户数、今日使用量等统计数据，了解平台使用情况。', stepImg: '/manual/admin-step-stats.png' },
      { icon: '👥', title: '用户管理', desc: '新增用户、删除用户、重置密码；可设置用户角色为普通用户或管理员。', stepImg: '/manual/admin-step-users.png' },
      { icon: '📜', title: '查看 LLM 日志', desc: '查看所有 LLM 调用记录，包含请求内容、模型输出和调用时间，用于排查异常。', stepImg: '/manual/admin-step-llm.png' },
      { icon: '⚙️', title: '系统设置', desc: '开启或关闭"图片证据"等功能开关，控制系统行为。', stepImg: '/manual/admin-step-settings.png' },
      { icon: '⚡', title: '全量重构', desc: '在知识库页面点击"全量重构"，重新处理所有标准文件并重建完整索引。', tag: '耗时操作', stepImg: '/manual/admin-step-rebuild.png' },
    ],
    tips: [
      '全量重构会重新处理所有标准文件，时间较长，建议在空闲时段执行',
      '新建用户后，请告知对方初始密码并提醒及时修改',
      'LLM 日志保存在当前进程内存中，后端重启后会清空',
    ],
  },
];

const NAV_ITEMS = [
  { id: 'overview', label: '快速开始',   Icon: IconDoc },
  { id: 'chat',     label: '智能问答',   Icon: IconChat },
  { id: 'kb',       label: '知识库管理', Icon: IconBook },
  { id: 'eval',     label: '评测中心',   Icon: IconChart },
  { id: 'admin',    label: '管理后台',   Icon: IconGear },
];

/* ── 各章节截图 ── */
const SECTION_IMAGES: Record<string, { src: string; caption: string }[]> = {
  chat: [],
  kb: [
    { src: '/manual/kb-doc-1.png', caption: '文档管理 — 标准文件列表（含分块数、切片方法、解析状态）' },
    { src: '/manual/kb-doc-2.png', caption: '文档管理 — 导入文档与操作按钮（重新解析 / 查看分块 / 删除）' },
    { src: '/manual/kb-search.png', caption: '知识检索 — 召回结果验证（Epistis 多级索引 + 属性路由规则）' },
    { src: '/manual/kb-access-1.png', caption: '接入管理（一）' },
    { src: '/manual/kb-access-2.png', caption: '接入管理（二）' },
  ],
  eval: [
    { src: '/manual/eval-run-1.png', caption: '本次评测 — 左侧配置区 + 右侧逐条评判结果' },
    { src: '/manual/eval-run-2.png', caption: '本次评测 — 召回率 / 忠实度 / 准确率统计指标' },
    { src: '/manual/eval-history-1.png', caption: '历史记录（一）' },
    { src: '/manual/eval-history-2.png', caption: '历史记录（二）' },
    { src: '/manual/eval-history-3.png', caption: '历史记录（三）' },
  ],
  admin: [
    { src: '/manual/admin-stats.png', caption: '统计概览 — 注册用户 / 对话数 / 消息数 / LLM 调用数 / 平均延迟' },
    { src: '/manual/admin-llm-log.png', caption: 'LLM 日志 — 所有模型调用记录' },
    { src: '/manual/admin-settings.png', caption: '系统设置 — 功能开关控制' },
  ],
};

function FlowChart({
  steps, color, onStepClick,
}: {
  steps: FlowStep[];
  color: string;
  onStepClick?: (src: string) => void;
}) {
  const rows: FlowStep[][] = [];
  for (let i = 0; i < steps.length; i += 3) rows.push(steps.slice(i, i + 3));
  return (
    <div className="help-doc-flow">
      {rows.map((row, ri) => (
        <div key={ri} className="help-doc-row">
          {row.map((step, si) => {
            const idx = ri * 3 + si;
            const clickable = !!step.stepImg;
            return (
              <div key={si} className="help-doc-step-wrap">
                <div
                  className={`help-doc-step${clickable ? ' help-doc-step-clickable' : ''}`}
                  style={{ borderTopColor: color }}
                  onClick={() => clickable && step.stepImg && onStepClick?.(step.stepImg)}
                  title={clickable ? '点击查看操作截图' : undefined}
                >
                  <div className="help-doc-step-num" style={{ background: color }}>{idx + 1}</div>
                  <div className="help-doc-step-icon">{step.icon}</div>
                  {step.tag && (
                    <span className="help-doc-step-tag" style={{ background: `${color}18`, color }}>
                      {step.tag}
                    </span>
                  )}
                  <div className="help-doc-step-title">{step.title}</div>
                  <div className="help-doc-step-desc">{step.desc}</div>
                  {clickable && <div className="help-doc-step-hint">点击查看截图</div>}
                </div>
                {si < row.length - 1 && (
                  <div className="help-doc-arrow" style={{ color }}>›</div>
                )}
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

export default function Help() {
  const navigate = useNavigate();
  const [activeNav, setActiveNav] = useState('overview');
  const [theme, toggleTheme] = useTheme();
  const [lightbox, setLightbox]   = useState<string | null>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const sectionRefs = useRef<Record<string, HTMLElement | null>>({});

  useEffect(() => {
    const el = contentRef.current;
    if (!el) return;
    const onScroll = () => {
      const top = el.scrollTop + 120;
      let cur = 'overview';
      for (const { id } of NAV_ITEMS) {
        const ref = sectionRefs.current[id];
        if (ref && ref.offsetTop <= top) cur = id;
      }
      setActiveNav(cur);
    };
    el.addEventListener('scroll', onScroll);
    return () => el.removeEventListener('scroll', onScroll);
  }, []);

  const scrollTo = (id: string) => {
    const ref = sectionRefs.current[id];
    if (ref && contentRef.current) {
      contentRef.current.scrollTo({ top: ref.offsetTop - 80, behavior: 'smooth' });
    }
  };

  return (
    <div className="help-page">
      {/* Lightbox */}
      {lightbox && (
        <div className="help-lightbox" onClick={() => setLightbox(null)}>
          <button className="help-lightbox-close" onClick={() => setLightbox(null)} aria-label="关闭"><IconClose size={20} /></button>
          <img src={lightbox} alt="放大图" className="help-lightbox-img" onClick={e => e.stopPropagation()} />
        </div>
      )}
      <header className="help-page-header">
        <div className="help-page-breadcrumb">
          <button className="help-back-link" onClick={() => navigate(-1)}><IconChevronLeft size={15} />返回</button>
          <span className="help-bread-sep">/</span>
          <span>Epistis</span>
          <span className="help-bread-sep">/</span>
          <span className="help-bread-cur">使用手册</span>
        </div>
        <div className="help-page-header-right">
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
          <span className="help-page-title-tag">PVC-U 国标知识问答系统</span>
        </div>
      </header>

      <div className="help-page-body">
        <aside className="help-sidebar">
          <div className="help-sidebar-title">目录</div>
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              className={`help-nav-item ${activeNav === item.id ? 'active' : ''}`}
              onClick={() => scrollTo(item.id)}
            >
              <item.Icon size={16} />
              <span>{item.label}</span>
            </button>
          ))}
          <div className="help-sidebar-divider" />
          <button
            className="help-nav-item help-nav-api-doc"
            onClick={() => window.open('/docs', '_blank')}
            title="在新标签页打开 Swagger API 文档"
          >
            <IconGraph size={16} />
            <span>API 文档</span>
          </button>
        </aside>

        <main className="help-main" ref={contentRef}>
          <section
            id="overview"
            ref={(el) => { sectionRefs.current['overview'] = el; }}
            className="help-section"
          >
            <h1 className="help-h1">Epistis 使用手册</h1>
            <p className="help-intro-text">
              Epistis 是一套面向非结构化工业用品文档的知识库问答系统，集成了层次化检索、知识库管理、
              自动化评测等功能。本手册介绍平台各功能模块的使用流程。
            </p>

            {/* 系统主界面预览已移除 */}

            <div className="help-module-cards">
              {SECTIONS.map((s) => (
                <div
                  key={s.id}
                  className="help-module-card"
                  style={{ borderLeftColor: s.color }}
                  onClick={() => scrollTo(s.id)}
                >
                  <div className="help-module-card-title" style={{ color: s.color }}>{s.title}</div>
                  <div className="help-module-card-desc">{s.intro}</div>
                </div>
              ))}
            </div>

            <div className="help-quickstart">
              <h2 className="help-h2">快速开始</h2>
              <div className="help-qs-steps">
                <div className="help-qs-step">
                  <div className="help-qs-num">1</div>
                  <div><strong>登录系统</strong>：使用管理员提供的账号密码登录平台</div>
                </div>
                <div className="help-qs-arrow">↓</div>
                <div className="help-qs-step">
                  <div className="help-qs-num">2</div>
                  <div><strong>进入知识库</strong>：上传标准 PDF 文件并执行解析，等待分块完成</div>
                </div>
                <div className="help-qs-arrow">↓</div>
                <div className="help-qs-step">
                  <div className="help-qs-num">3</div>
                  <div><strong>开始问答</strong>：进入智能问答页，输入问题，获取基于标准文件的回答</div>
                </div>
              </div>
            </div>

            {/* 界面预览 */}
            <h2 className="help-h2">界面预览</h2>
            <figure className="help-img-figure">
              <img
                src="/manual/chat-demo.png"
                alt="界面预览"
                className="help-screenshot"
                title="双击放大查看"
                onDoubleClick={() => setLightbox('/manual/chat-demo.png')}
              />
              <figcaption>智能问答界面演示 — 输入标准文件相关问题，AI 基于知识库检索语义段落并生成答案</figcaption>
            </figure>
          </section>

          {SECTIONS.map((sec) => (
            <section
              key={sec.id}
              id={sec.id}
              ref={(el) => { sectionRefs.current[sec.id] = el; }}
              className="help-section"
            >
              <div className="help-section-tag" style={{ background: sec.color }}>{sec.title}</div>
              <h2 className="help-h2" style={{ color: sec.color }}>{sec.title}</h2>
              <p className="help-section-intro">{sec.intro}</p>

              <h3 className="help-h3">使用流程</h3>
              <FlowChart steps={sec.steps} color={sec.color} onStepClick={setLightbox} />

              <h3 className="help-h3" style={{ marginTop: 28 }}>注意事项</h3>
              <ul className="help-tips-ul">
                {sec.tips.map((tip, i) => <li key={i}>{tip}</li>)}
              </ul>

              {/* 界面截图 */}
              {(SECTION_IMAGES[sec.id] ?? []).length > 0 && (
                <>

                </>
              )}
            </section>
          ))}

          <div style={{ height: 80 }} />
        </main>
      </div>
    </div>
  );
}
