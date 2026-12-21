# Stage 1: 构建 React 应用
FROM node:20-alpine AS builder
WORKDIR /app
COPY package.json package-lock.json* .npmrc ./
# 可选 npm 镜像（构建加速）：--build-arg NPM_REGISTRY=https://registry.npmmirror.com
ARG NPM_REGISTRY=https://registry.npmjs.org
RUN npm ci --registry=${NPM_REGISTRY}
COPY . .
RUN npm run build

# Stage 2: nginx 托管静态文件 + 反代后端 API
FROM nginx:alpine
# 后端服务地址（docker-compose 内默认服务名 backend；可被环境变量覆盖）
ENV BACKEND_SERVICE=backend
COPY --from=builder /app/dist /usr/share/nginx/html
# nginx 镜像 entrypoint 自动用环境变量渲染 templates 下的 conf 模板
COPY nginx.conf /etc/nginx/templates/default.conf.template
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]