@echo off
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
    echo 尚未建立虛擬環境，請先在 PowerShell 執行 .\setup.ps1
    pause
    exit /b 1
)
echo 正在啟動 AI 代肝輔助控制台...
echo 緊急停止快捷鍵: F12 ^| 暫停/繼續: F11
echo 請在瀏覽器開啟: http://127.0.0.1:8765
.venv\Scripts\python.exe main.py
pause
