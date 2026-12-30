"""Multimodal AI decision brain supporting Gemini, OpenAI-compatible, and Ollama."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import requests

SYSTEM_PROMPT = """你是一個「AI 代肝與電腦操作輔助代理」。你的任務是根據目前的螢幕截圖、使用者的目標、以及最近的對話與操作紀錄，決定下一個最精準的電腦操作。

你必須只輸出一個合法的 JSON 物件（不要有額外說明文字），格式如下：
{
  "action": "click" | "double_click" | "right_click" | "move" | "key_press" | "hotkey" | "type_text" | "scroll" | "wait" | "ask_user",
  "x": 0.5,
  "y": 0.5,
  "key": "enter",
  "keys": ["ctrl", "c"],
  "text": "",
  "amount": -300,
  "duration_ms": 500,
  "learn_label": "簡短描述這個畫面與動作（例如：點擊開始戰鬥）",
  "reason": "用繁體中文簡短說明你的判斷依據",
  "question": "只有當 action 為 ask_user 時填寫，用繁體中文詢問使用者該如何處理"
}

規則：
1. x 與 y 必須是歸一化座標（0.0 到 1.0 之間），代表畫面左至右、上至下的比例位置。
2. 如果畫面出現驗證碼、登入要求、未知彈窗、或你連續嘗試仍無法推進任務，請將 action 設為 "ask_user" 並在 question 中清楚向使用者求助。
3. 只需要填入與該 action 相關的欄位，其餘可省略。"""


def parse_ai_json(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from an LLM response."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("AI output is not a JSON object.")
    return data


class AIBrain:
    """Calls a configured Vision-Language Model to decide the next action."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config

    def update_config(self, config: Dict[str, Any]) -> None:
        self.config = config

    def decide(
        self,
        screenshot_b64: str,
        goal: str,
        recent_history: List[str],
        user_hint: str = "",
    ) -> Dict[str, Any]:
        """Send screenshot and context to the configured VLM and return an action dict."""
        provider = str(self.config.get("ai_provider", "gemini")).lower()
        user_prompt = self._build_user_prompt(goal, recent_history, user_hint)

        if provider == "gemini":
            raw = self._call_gemini(screenshot_b64, user_prompt)
        elif provider == "openai_compatible":
            raw = self._call_openai_compatible(screenshot_b64, user_prompt)
        elif provider == "ollama":
            raw = self._call_ollama(screenshot_b64, user_prompt)
        else:
            raise ValueError(f"不支援的 AI 供應商: {provider}")

        return parse_ai_json(raw)

    @staticmethod
    def _build_user_prompt(goal: str, recent_history: List[str], user_hint: str) -> str:
        history_txt = "\n".join(f"- {h}" for h in recent_history[-6:]) or "（尚無紀錄）"
        hint_txt = f"\n使用者最新指示：{user_hint}" if user_hint else ""
        return (
            f"目前任務目標：{goal or '未指定，請協助推進當前畫面任務'}\n"
            f"最近操作紀錄：\n{history_txt}"
            f"{hint_txt}\n"
            "請根據附上的螢幕截圖決定下一步 JSON 動作。"
        )

    def _call_gemini(self, screenshot_b64: str, user_prompt: str) -> str:
        cfg = self.config.get("gemini", {})
        api_key = cfg.get("api_key", "").strip()
        if not api_key:
            raise RuntimeError("尚未設定 Gemini API Key，請先至控制台設定或編輯 config.json。")
        model = cfg.get("model", "gemini-2.5-flash")
        base_url = cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base_url}/models/{model}:generateContent?key={api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": user_prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": screenshot_b64}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai_compatible(self, screenshot_b64: str, user_prompt: str) -> str:
        cfg = self.config.get("openai_compatible", {})
        api_key = cfg.get("api_key", "").strip()
        if not api_key:
            raise RuntimeError("尚未設定 OpenAI 相容 API Key。")
        model = cfg.get("model", "gpt-4o-mini")
        base_url = cfg.get("base_url", "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{screenshot_b64}"},
                        },
                    ],
                },
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _call_ollama(self, screenshot_b64: str, user_prompt: str) -> str:
        cfg = self.config.get("ollama", {})
        model = cfg.get("model", "qwen2.5vl:7b")
        base_url = cfg.get("base_url", "http://localhost:11434").rstrip("/")
        url = f"{base_url}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt, "images": [screenshot_b64]},
            ],
        }
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"]
