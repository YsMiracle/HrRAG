FROM python:3.11-slim

# 系统依赖：tzdata（时区）、libglib2.0-0（opencv-python-headless 运行时依赖）
RUN apt-get update && \
    apt-get install -y --no-install-recommends tzdata libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# 时区（可按需修改）
ENV TZ=Asia/Shanghai
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

WORKDIR /app

# 说明：图片溯源高亮的本地 OCR 依赖 opencv。容器内使用
# opencv-python-headless（无 libGL 依赖，requirements.txt 按平台 marker 自动选择），
# rapidocr-onnxruntime 以 --no-deps 安装，避免其拉入需要 libGL 的 opencv-python；
# 其真实依赖已在 requirements.txt 显式补齐。

# 可选 pip 镜像（构建加速）：docker build --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG PIP_INDEX_URL=https://pypi.org/simple/

COPY requirements.txt .
RUN pip install --no-cache-dir --progress-bar off -i ${PIP_INDEX_URL} -r requirements.txt && \
    pip install --no-cache-dir --progress-bar off -i ${PIP_INDEX_URL} --no-deps "rapidocr-onnxruntime>=1.3.0"

# 复制后端代码
COPY . .

# data 目录备份为 data-seed：容器挂载空卷覆盖 /app/data 时，
# entrypoint.sh 自动从 data-seed 恢复内置种子数据（知识库分片等）
RUN if [ -d /app/data ]; then mv /app/data /app/data-seed && mkdir -p /app/data && chmod 777 /app/data; fi
RUN chmod +x /app/entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]