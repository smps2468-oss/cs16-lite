$ErrorActionPreference = "Stop"
Write-Host "=== AI 代肝輔助系統 一鍵環境安裝 ===" -ForegroundColor Cyan

# 1. Check Python
$pythonCmd = $null
foreach ($cmd in @("python", "py")) {
    try {
        $ver = & $cmd --version 2>&1
        if ($LASTEXITCODE -eq 0 -and $ver -match "Python 3\.") {
            $pythonCmd = $cmd
            Write-Host "偵測到 $ver" -ForegroundColor Green
            break
        }
    } catch {}
}

if (-not $pythonCmd) {
    Write-Host "尚未安裝 Python 3，正在透過 winget 安裝 Python 3.11..." -ForegroundColor Yellow
    winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
    Write-Host "Python 安裝完成！請重新開啟終端機並再次執行 .\setup.ps1" -ForegroundColor Green
    exit 0
}

# 2. Create venv
if (-not (Test-Path ".\.venv")) {
    Write-Host "正在建立虛擬環境 (.venv)..." -ForegroundColor Cyan
    & $pythonCmd -m venv .venv
}

# 3. Install dependencies
Write-Host "正在安裝依賴套件..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt

Write-Host "`n安裝完成！請編輯 config.json 填入您的 API Key，或直接執行 .\run.bat 啟動控制台。" -ForegroundColor Green
