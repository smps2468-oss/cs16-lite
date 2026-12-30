"""Mouse, keyboard, and global safety hotkey controller."""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Dict, Optional

import pyautogui
from pynput import keyboard

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


class InputController:
    """Executes mouse/keyboard actions and listens for global emergency stop hotkeys."""

    def __init__(
        self,
        emergency_stop_key: str = "f12",
        pause_toggle_key: str = "f11",
        action_delay_ms: int = 400,
        humanize_jitter_px: int = 3,
        on_emergency_stop: Optional[Callable[[], None]] = None,
        on_pause_toggle: Optional[Callable[[], None]] = None,
    ) -> None:
        self.emergency_stop_key = emergency_stop_key.lower()
        self.pause_toggle_key = pause_toggle_key.lower()
        self.action_delay_ms = action_delay_ms
        self.humanize_jitter_px = humanize_jitter_px
        self.on_emergency_stop = on_emergency_stop
        self.on_pause_toggle = on_pause_toggle
        self._listener: Optional[keyboard.Listener] = None
        self.emergency_stopped = False

    def start_hotkey_listener(self) -> None:
        """Start background global hotkey listener."""
        if self._listener is not None:
            return

        def _key_name(key: Any) -> str:
            if hasattr(key, "name") and key.name:
                return str(key.name).lower()
            if hasattr(key, "char") and key.char:
                return str(key.char).lower()
            return ""

        def on_press(key: Any) -> None:
            name = _key_name(key)
            if name == self.emergency_stop_key:
                self.emergency_stopped = True
                if self.on_emergency_stop:
                    self.on_emergency_stop()
            elif name == self.pause_toggle_key:
                if self.on_pause_toggle:
                    self.on_pause_toggle()

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()

    def stop_hotkey_listener(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def _to_pixel(
        self,
        nx: float,
        ny: float,
        screen_width: int,
        screen_height: int,
        monitor_left: int = 0,
        monitor_top: int = 0,
    ) -> tuple[int, int]:
        """Convert normalized [0..1] coordinates (or pixel coords if >1) to screen pixels."""
        if nx <= 1.0 and ny <= 1.0:
            px = monitor_left + int(nx * screen_width)
            py = monitor_top + int(ny * screen_height)
        else:
            px = monitor_left + int(nx)
            py = monitor_top + int(ny)

        if self.humanize_jitter_px > 0:
            px += random.randint(-self.humanize_jitter_px, self.humanize_jitter_px)
            py += random.randint(-self.humanize_jitter_px, self.humanize_jitter_px)

        px = max(monitor_left + 1, min(monitor_left + screen_width - 2, px))
        py = max(monitor_top + 1, min(monitor_top + screen_height - 2, py))
        return px, py

    def execute_action(
        self,
        action: Dict[str, Any],
        screen_width: int,
        screen_height: int,
        monitor_left: int = 0,
        monitor_top: int = 0,
    ) -> str:
        """Execute a structured action dict and return a human-readable summary."""
        if self.emergency_stopped:
            return "已觸發緊急停止，略過操作"

        kind = str(action.get("action", "wait")).lower()
        x = float(action.get("x", 0.5))
        y = float(action.get("y", 0.5))

        if kind in {"click", "double_click", "right_click", "move"}:
            px, py = self._to_pixel(x, y, screen_width, screen_height, monitor_left, monitor_top)
            pyautogui.moveTo(px, py, duration=random.uniform(0.08, 0.18))
            if kind == "click":
                pyautogui.click(px, py)
                summary = f"點擊 ({x:.3f}, {y:.3f})"
            elif kind == "double_click":
                pyautogui.doubleClick(px, py)
                summary = f"雙擊 ({x:.3f}, {y:.3f})"
            elif kind == "right_click":
                pyautogui.rightClick(px, py)
                summary = f"右鍵點擊 ({x:.3f}, {y:.3f})"
            else:
                summary = f"移動滑鼠至 ({x:.3f}, {y:.3f})"
        elif kind == "key_press":
            key = str(action.get("key", "")).strip()
            if not key:
                return "略過空的按鍵指令"
            pyautogui.press(key)
            summary = f"按下按鍵 {key}"
        elif kind == "hotkey":
            keys = action.get("keys", [])
            if isinstance(keys, list) and keys:
                pyautogui.hotkey(*[str(k) for k in keys])
                summary = f"組合鍵 {'+'.join(str(k) for k in keys)}"
            else:
                return "略過空的組合鍵指令"
        elif kind == "type_text":
            text = str(action.get("text", ""))
            pyautogui.write(text, interval=0.03)
            summary = f"輸入文字 ({len(text)} 字元)"
        elif kind == "scroll":
            amount = int(action.get("amount", -300))
            pyautogui.scroll(amount)
            summary = f"滾動滾輪 {amount}"
        elif kind == "wait":
            ms = int(action.get("duration_ms", self.action_delay_ms))
            time.sleep(max(0.05, ms / 1000.0))
            return f"等待 {ms} ms"
        else:
            return f"未知動作類型: {kind}"

        time.sleep(max(0.05, self.action_delay_ms / 1000.0))
        return summary
