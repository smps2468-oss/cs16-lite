$ErrorActionPreference = "Stop"
Write-Host "=== 打包 AI 代肝輔助為獨立 EXE ===" -ForegroundColor Cyan

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "請先執行 .\setup.ps1 建立虛擬環境。" -ForegroundColor Red
    exit 1
}

.\.venv\Scripts\pip.exe install pyinstaller
.\.venv\Scripts\pyinstaller.exe --noconfirm --onefile --name "AI-Grind-Assistant" `
    --add-data "ui\index.html;ui" `
    --add-data "config.json;." `
    main.py

Write-Host "`n打包完成！獨立執行檔位於：dist\AI-Grind-Assistant.exe" -ForegroundColor Green
