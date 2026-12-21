import { lazy, Suspense } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { getToken } from './auth';
import { IconLogo } from './components/icons';
// 登录页为首屏入口，保持直载；其余页面路由级懒加载，
// 拆分重组件（GraphRAG 引入 ECharts、Eval、Admin、KnowledgeBase 等），降低首屏 JS 体积。
import Login from './pages/Login';
const Chat = lazy(() => import('./pages/Chat'));
const Admin = lazy(() => import('./pages/Admin'));
const KnowledgeBase = lazy(() => import('./pages/KnowledgeBase'));
const Eval = lazy(() => import('./pages/Eval'));
const EvalCompare = lazy(() => import('./pages/EvalCompare'));
const Help = lazy(() => import('./pages/Help'));
const GraphRAG = lazy(() => import('./pages/GraphRAG'));

// 懒加载页面切换时的兜底 loading：品牌 logo + 页面正中旋转环（样式见 index.css .page-loading）
function PageFallback() {
  return (
    <div className="page-loading" role="status" aria-live="polite">
      <div className="page-loading-brand">
        <span className="page-loading-mark"><IconLogo size={26} /></span>
        <span className="page-loading-name">Epistis</span>
      </div>
      <svg className="page-loading-spinner" viewBox="0 0 44 44" aria-hidden="true">
        <circle className="page-loading-track" cx="22" cy="22" r="19" fill="none" strokeWidth="3" />
        <circle className="page-loading-arc" cx="22" cy="22" r="19" fill="none" strokeWidth="3" strokeLinecap="round" />
      </svg>
      <p className="page-loading-caption">正在加载页面</p>
    </div>
  );
}

function RequireAuth({ children }: { children: React.ReactNode }) {
  // 未登录 → /login 显示账号密码表单（本地账号登录）
  if (!getToken()) return <Navigate to="/login" replace />;
  return <>{children}</>;
}

export default function App() {
  return (
    <Suspense fallback={<PageFallback />}>
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route
        path="/chat"
        element={
          <RequireAuth>
            <Chat />
          </RequireAuth>
        }
      />
      <Route
        path="/admin"
        element={
          <RequireAuth>
            <Admin />
          </RequireAuth>
        }
      />
      <Route
        path="/kb"
        element={
          <RequireAuth>
            <KnowledgeBase />
          </RequireAuth>
        }
      />
      <Route
        path="/eval"
        element={
          <RequireAuth>
            <Eval />
          </RequireAuth>
        }
      />
      <Route
        path="/eval/compare"
        element={
          <RequireAuth>
            <EvalCompare />
          </RequireAuth>
        }
      />
      <Route
        path="/graph"
        element={
          <RequireAuth>
            <GraphRAG />
          </RequireAuth>
        }
      />
      <Route path="/help" element={<Help />} />
      <Route path="*" element={<Navigate to="/chat" replace />} />
    </Routes>
    </Suspense>
  );
}