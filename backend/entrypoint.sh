#!/bin/bash
set -e

# 如果 /app/data 为空（容器挂载了空卷覆盖镜像数据），从镜像备份恢复种子数据
if [ -d /app/data-seed ] && [ -z "$(ls -A /app/data 2>/dev/null)" ]; then
  echo "[entrypoint] /app/data 为空，从 data-seed 恢复数据..."
  cp -r /app/data-seed/* /app/data/ 2>/dev/null || echo "[entrypoint] data-seed 为空或拷贝失败，跳过"
  echo "[entrypoint] 数据恢复完成"
fi

exec "$@"