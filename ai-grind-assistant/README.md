# AI 代肝輔助系統 (AI Grind Assistant)

這是一套支援 **桌面遊戲、模擬器與網頁遊戲** 的通用型 AI 代肝與電腦操作輔助系統，具備 **高速視覺辨識、自我學習記憶庫、雙向使用者溝通、以及全域緊急停止安全機制**。

## 核心特色

1. **高速視覺辨識與電腦控制 (`core/vision.py`, `core/controller.py`)**
   - 使用 `mss` 進行高速螢幕擷取，搭配 OpenCV 計算畫面特徵向量與畫面變化率。
   - 支援歸一化座標點擊、雙擊、右鍵、按鍵、組合鍵、輸入文字與滾輪操作，並內建微幅隨機偏移。
2. **自我學習記憶庫 (`core/memory.py`)**
   - AI 成功推進畫面，或使用者在控制台畫面直接點擊教學後，系統會將「畫面特徵 → 動作」存入 `memory/experience_db.json`。
   - 下次遇到相似畫面時，**直接由本地記憶庫毫秒級觸發操作**，大幅減少等待 AI 的延遲與 API 消耗；若規則連續失敗會自動降權並避開。
3. **多模型 AI 決策大腦 (`core/brain.py`)**
   - 支援 **Google Gemini** (`gemini-2.5-flash`)、**OpenAI 相容 API**、以及 **本機 Ollama**（例如 `qwen2.5vl:7b`）。
4. **雙向溝通控制台與安全機制 (`ui/server.py`, `ui/index.html`)**
   - 遇到未知彈窗、驗證碼或連續卡關時，AI 會自動暫停並在網頁控制台主動詢問您。
   - 您可以直接打字下達修正指令，或**直接在即時預覽畫面上點擊目標位置**教會 AI。
   - 全域快捷鍵：**`F12` 緊急停止**、**`F11` 暫停/繼續**。

## 快速安裝與啟動

1. 在 PowerShell 進入 `ai-grind-assistant` 目錄並執行一鍵安裝腳本：
   ```powershell
   cd c:\Users\joe52\Desktop\game\ai-grind-assistant
   .\setup.ps1
   ```
   *(若電腦尚未安裝 Python，`setup.ps1` 會自動透過 `winget` 安裝 Python 3.11；安裝完成後請重開終端機再執行一次 `.\setup.ps1` 建立虛擬環境與安裝套件。)*

2. 編輯 `config.json` 填入您的 API Key（或將 `ai_provider` 改為 `"ollama"` 使用本機模型）：
   ```json
   "ai_provider": "gemini",
   "gemini": {
     "api_key": "YOUR_GEMINI_API_KEY",
     "model": "gemini-2.5-flash"
   }
   ```

3. 雙擊 `run.bat`（或執行 `.venv\Scripts\python.exe main.py`），接著在瀏覽器開啟：
   `http://127.0.0.1:8765`

## 執行單元測試

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
