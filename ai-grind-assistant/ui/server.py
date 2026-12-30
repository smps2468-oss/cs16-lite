"""FastAPI + WebSocket server for the AI Grind Assistant UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from core.agent import GrindAgent

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"
UI_HTML_PATH = Path(__file__).resolve().parent / "index.html"


class GoalRequest(BaseModel):
    goal: str = ""


class ChatRequest(BaseModel):
    text: str


class TeachClickRequest(BaseModel):
    nx: float
    ny: float
    label: str = "使用者點擊教學"


def load_config() -> Dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def create_app() -> FastAPI:
    config = load_config()
    agent = GrindAgent(config)
    app = FastAPI(title="AI 代肝輔助控制台")

    clients: Set[WebSocket] = set()
    loop_ref: Dict[str, asyncio.AbstractEventLoop] = {}

    def on_agent_event(event: Dict[str, Any]) -> None:
        loop = loop_ref.get("loop")
        if loop is None or not clients:
            return
        msg = json.dumps(event, ensure_ascii=False)
        for ws in list(clients):
            asyncio.run_coroutine_threadsafe(_safe_send(ws, msg), loop)

    async def _safe_send(ws: WebSocket, msg: str) -> None:
        try:
            await ws.send_text(msg)
        except Exception:
            clients.discard(ws)

    agent.set_event_callback(on_agent_event)

    @app.on_event("startup")
    async def _startup() -> None:
        loop_ref["loop"] = asyncio.get_running_loop()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return UI_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/api/state")
    async def get_state() -> Dict[str, Any]:
        return {
            "state": agent.state,
            "goal": agent.goal,
            "rules": agent.memory.list_rules(),
            "ai_provider": agent.config.get("ai_provider", "gemini"),
        }

    @app.get("/api/preview")
    async def get_preview() -> Dict[str, str]:
        return {"image": agent.capture_preview()}

    @app.post("/api/start")
    async def start_agent(req: GoalRequest) -> Dict[str, str]:
        agent.start(req.goal)
        return {"status": agent.state}

    @app.post("/api/pause")
    async def pause_agent() -> Dict[str, str]:
        agent.pause()
        return {"status": agent.state}

    @app.post("/api/resume")
    async def resume_agent() -> Dict[str, str]:
        agent.resume()
        return {"status": agent.state}

    @app.post("/api/stop")
    async def stop_agent() -> Dict[str, str]:
        agent.emergency_stop()
        return {"status": agent.state}

    @app.post("/api/chat")
    async def send_chat(req: ChatRequest) -> Dict[str, bool]:
        agent.handle_user_message(req.text)
        return {"ok": True}

    @app.post("/api/teach_click")
    async def teach_click(req: TeachClickRequest) -> Dict[str, bool]:
        agent.teach_click(req.nx, req.ny, req.label)
        return {"ok": True}

    @app.delete("/api/rules/{rule_id}")
    async def delete_rule(rule_id: str) -> Dict[str, bool]:
        ok = agent.memory.delete_rule(rule_id)
        if ok:
            agent.memory.save()
        return {"ok": ok}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            clients.discard(ws)

    return app
