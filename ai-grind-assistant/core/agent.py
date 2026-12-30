"""Main self-learning AI grind agent loop."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional

import numpy as np

from core.brain import AIBrain
from core.controller import InputController
from core.memory import ExperienceMemory
from core.vision import ScreenFrame, VisionEngine


class GrindAgent:
    """Coordinates vision, self-learning memory, AI brain, input control, and user chat."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        v_cfg = config.get("vision", {})
        c_cfg = config.get("control", {})
        l_cfg = config.get("learning", {})

        self.vision = VisionEngine(
            monitor_index=int(v_cfg.get("monitor_index", 1)),
            resize_max_width=int(v_cfg.get("resize_max_width", 1280)),
            jpeg_quality=int(v_cfg.get("jpeg_quality", 75)),
        )
        self.memory = ExperienceMemory(
            similarity_threshold=float(l_cfg.get("memory_similarity_threshold", 0.92))
        )
        self.brain = AIBrain(config)
        self.controller = InputController(
            emergency_stop_key=str(c_cfg.get("emergency_stop_key", "f12")),
            pause_toggle_key=str(c_cfg.get("pause_toggle_key", "f11")),
            action_delay_ms=int(c_cfg.get("action_delay_ms", 400)),
            humanize_jitter_px=int(c_cfg.get("humanize_jitter_px", 3)),
            on_emergency_stop=self._handle_emergency_stop,
            on_pause_toggle=self._handle_pause_toggle,
        )

        self.stuck_repeat_threshold = int(l_cfg.get("stuck_repeat_threshold", 3))
        self.auto_save_interval_sec = int(l_cfg.get("auto_save_interval_sec", 30))

        self.state: str = "idle"  # idle | running | paused | waiting_user | stopped
        self.goal: str = ""
        self._user_hint: str = ""
        self._history: Deque[str] = deque(maxlen=20)
        self._stuck_count: int = 0
        self._last_frame: Optional[ScreenFrame] = None
        self._last_sig: Optional[np.ndarray] = None
        self._last_preview_b64: str = ""
        self._last_save_time: float = time.time()

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._event_cb: Optional[Callable[[Dict[str, Any]], None]] = None

        self.controller.start_hotkey_listener()

    def set_event_callback(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        self._event_cb = cb

    def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self._event_cb:
            try:
                self._event_cb({"type": event_type, **payload})
            except Exception:
                pass

    def _log_chat(self, sender: str, text: str) -> None:
        self._emit("chat", {"sender": sender, "text": text, "ts": time.time()})

    def _emit_status(self) -> None:
        self._emit(
            "status",
            {
                "state": self.state,
                "goal": self.goal,
                "rules_count": len(self.memory.list_rules()),
            },
        )

    def _handle_emergency_stop(self) -> None:
        self.state = "stopped"
        self._stop_event.set()
        self.memory.save()
        self._log_chat("system", "⚠️ 已觸發緊急停止 (F12)，所有自動操作已立即中止並儲存記憶。")
        self._emit_status()

    def _handle_pause_toggle(self) -> None:
        if self.state == "running":
            self.state = "paused"
            self._log_chat("system", "⏸️ 已透過快捷鍵 (F11) 暫停。")
        elif self.state == "paused":
            self.state = "running"
            self._log_chat("system", "▶️ 已透過快捷鍵 (F11) 恢復執行。")
        self._emit_status()

    def start(self, goal: str = "") -> None:
        with self._lock:
            if goal:
                self.goal = goal
            self.controller.emergency_stopped = False
            self._stop_event.clear()
            self._stuck_count = 0
            self.state = "running"
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run_loop, daemon=True)
                self._thread.start()
        self._log_chat("system", f"🚀 開始執行任務：{self.goal or '一般輔助'}")
        self._emit_status()

    def pause(self) -> None:
        if self.state == "running":
            self.state = "paused"
            self._log_chat("system", "⏸️ 已暫停。")
            self._emit_status()

    def resume(self) -> None:
        if self.state in {"paused", "waiting_user"}:
            self.state = "running"
            self._stuck_count = 0
            self._log_chat("system", "▶️ 繼續執行。")
            self._emit_status()

    def emergency_stop(self) -> None:
        self.controller.emergency_stopped = True
        self._handle_emergency_stop()

    def handle_user_message(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._log_chat("user", text)
        self._user_hint = text
        if not self.goal:
            self.goal = text
        if self.state in {"paused", "waiting_user"}:
            self.resume()
        elif self.state == "idle":
            self.start(goal=text)

    def teach_click(self, nx: float, ny: float, label: str = "使用者點擊教學") -> None:
        """Execute a user-demonstrated click from the UI preview and learn it."""
        frame = self._last_frame or self.vision.capture()
        sig = self._last_sig if self._last_sig is not None else self.vision.compute_signature(frame.image_bgr)
        action = {"action": "click", "x": float(nx), "y": float(ny)}
        summary = self.controller.execute_action(
            action, frame.width, frame.height, frame.monitor_left, frame.monitor_top
        )
        rule = self.memory.learn(sig, action, label=label, source="user_taught")
        self.memory.save()
        self._history.append(f"[教學] {summary}")
        self._log_chat("ai", f"🧠 已學會新操作「{rule.label}」({summary})。")
        self._emit("rules_updated", {"rules": self.memory.list_rules()})
        if self.state == "waiting_user":
            self.resume()

    def capture_preview(self) -> str:
        """Capture a fresh preview frame for the UI even when idle."""
        frame = self.vision.capture()
        self._last_frame = frame
        self._last_sig = self.vision.compute_signature(frame.image_bgr)
        self._last_preview_b64 = self.vision.encode_jpeg_base64(frame.image_bgr)
        return self._last_preview_b64

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self.state != "running":
                time.sleep(0.25)
                continue

            try:
                frame = self.vision.capture()
                sig = self.vision.compute_signature(frame.image_bgr)
                self._last_frame = frame
                self._last_sig = sig
                preview_b64 = self.vision.encode_jpeg_base64(frame.image_bgr)
                self._last_preview_b64 = preview_b64
                self._emit("frame", {"image": preview_b64})

                hint = self._user_hint
                self._user_hint = ""

                matched = None if hint else self.memory.match(sig)
                if matched is not None:
                    rule, sim = matched
                    summary = self.controller.execute_action(
                        rule.action,
                        frame.width,
                        frame.height,
                        frame.monitor_left,
                        frame.monitor_top,
                    )
                    post_frame = self.vision.capture()
                    diff = self.vision.frame_diff_ratio(frame.image_bgr, post_frame.image_bgr)
                    changed = diff > 0.005 or rule.action.get("action") == "wait"
                    self.memory.record_outcome(rule.rule_id, changed)
                    self._history.append(f"[記憶 {sim:.2f}] {rule.label}: {summary}")
                    self._log_chat("ai", f"⚡ 快速記憶命中「{rule.label}」(相似度 {sim:.0%}) → {summary}")

                    if not changed:
                        self._stuck_count += 1
                    else:
                        self._stuck_count = 0
                else:
                    decision = self.brain.decide(
                        screenshot_b64=preview_b64,
                        goal=self.goal,
                        recent_history=list(self._history),
                        user_hint=hint,
                    )
                    act_type = str(decision.get("action", "wait")).lower()
                    reason = str(decision.get("reason", ""))

                    if act_type == "ask_user":
                        question = str(decision.get("question", "目前畫面不確定下一步，請指示我該怎麼做？"))
                        self.state = "waiting_user"
                        self._log_chat("ai", f"❓ 需要您協助：{question}")
                        self._emit_status()
                        continue

                    summary = self.controller.execute_action(
                        decision,
                        frame.width,
                        frame.height,
                        frame.monitor_left,
                        frame.monitor_top,
                    )
                    post_frame = self.vision.capture()
                    diff = self.vision.frame_diff_ratio(frame.image_bgr, post_frame.image_bgr)
                    label = str(decision.get("learn_label", summary))
                    self._history.append(f"[AI] {summary} ({reason})")
                    self._log_chat("ai", f"🤖 {summary}｜原因：{reason}")

                    if diff > 0.005 and act_type != "wait":
                        self.memory.learn(sig, decision, label=label, source="ai")
                        self._emit("rules_updated", {"rules": self.memory.list_rules()})
                        self._stuck_count = 0
                    else:
                        self._stuck_count += 1

                if self._stuck_count >= self.stuck_repeat_threshold:
                    self.state = "waiting_user"
                    self._log_chat(
                        "ai",
                        "🆘 偵測到畫面連續多次沒有變化（可能卡關了），請在右側畫面點擊目標位置教學，或打字告訴我下一步！",
                    )
                    self._emit_status()

                if time.time() - self._last_save_time >= self.auto_save_interval_sec:
                    self.memory.save()
                    self._last_save_time = time.time()

            except Exception as exc:
                self.state = "paused"
                self._log_chat("system", f"❌ 執行發生錯誤已自動暫停：{exc}")
                self._emit_status()
                time.sleep(1.0)
