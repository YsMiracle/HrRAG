@echo off
chcp 65001 >nul
cd /d "%~dp0frontend"
echo ========================================
echo   HrRAG 前端开发服务器
echo   http://localhost:5173
echo   （需先启动后端：start_server.bat）
echo ========================================
echo.
if not exist "node_modules" (
    echo [首次运行] 正在安装前端依赖...
    npm install
)
echo 正在启动开发服务器...
npm run dev
pause