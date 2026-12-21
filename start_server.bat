@echo off
chcp 65001 >nul
cd /d "%~dp0backend"
set PYTHONIOENCODING=utf-8
echo ========================================
echo   HrRAG 后端服务
echo   API:  http://localhost:8000
echo   文档: http://localhost:8000/docs
echo ========================================
echo.

if not exist ".env" (
    echo [提示] 未找到 backend\.env
    echo        请复制 .env.example 为 .env 并填入 LLM_API_KEY（百炼 API Key）
    echo        否则模型调用将失败。
    echo.
)

python -c "import fastapi, chromadb" >nul 2>&1
if errorlevel 1 (
    echo [首次运行] 正在安装 Python 依赖...
    pip install -r requirements.txt
)

python server.py --host 0.0.0.0 --port 8000
pause