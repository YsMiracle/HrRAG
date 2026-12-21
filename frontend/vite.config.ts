import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  build: {
    // 拆分 vendor chunk：将体积较大的 echarts 与 react 运行时独立打包，
    // 配合路由级懒加载，降低首屏 JS 体积并形成稳定长效缓存。
    rollupOptions: {
      output: {
        manualChunks: {
          echarts: ['echarts', 'echarts-for-react'],
          react: ['react', 'react-dom', 'react-router-dom'],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
      // Swagger 在线文档（本地开发时转发到后端，与接入管理页 /docs 链接对应）
      '/docs': 'http://localhost:8000',
      '/openapi.json': 'http://localhost:8000',
    },
  },
});
