"""Entry point for the AI Grind Assistant."""

from __future__ import annotations

import json
from pathlib import Path

import uvicorn

from ui.server import create_app


def main() -> None:
    config_path = Path(__file__).resolve().parent / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    srv_cfg = config.get("server", {})
    host = srv_cfg.get("host", "127.0.0.1")
    port = int(srv_cfg.get("port", 8765))

    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
