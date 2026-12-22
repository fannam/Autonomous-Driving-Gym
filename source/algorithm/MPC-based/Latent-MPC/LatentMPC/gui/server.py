"""A small local web server for the GUI (standard library only)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .session import MAX_IMAGINED_STEPS, WorldSession

PAGE = Path(__file__).with_name("index.html")
MAX_DEPTH = 5


def _integer(body: dict[str, Any], key: str, low: int, high: int, default: int | None = None) -> int:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{key} must be a whole number from {low} to {high}.")
    return value


def handle(session: WorldSession, route: str, body: dict[str, Any]) -> dict[str, Any]:
    n_actions = session.model.n_actions
    depth = _integer(body, "depth", 0, MAX_DEPTH, session.agent.config.planner.eval_horizon)
    if route == "/api/reset":
        session.reset(_integer(body, "seed", 0, 2**31 - 1))
        return session.scene(0, depth)
    if route not in ("/api/scene", "/api/step", "/api/imagine"):
        raise KeyError(route)
    t = _integer(body, "t", 0, 10_000)
    if route == "/api/scene":
        return session.scene(t, depth)
    if route == "/api/step":
        action = body.get("action")
        if action is not None:
            action = _integer(body, "action", 0, n_actions - 1)
        return session.scene(session.step(t, action, depth), depth)
    actions = body.get("actions")
    if actions is not None:
        if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_IMAGINED_STEPS:
            raise ValueError(f"actions must list 1 to {MAX_IMAGINED_STEPS} actions.")
        actions = [_integer({"action": a}, "action", 0, n_actions - 1) for a in actions]
    length = len(actions) if actions else _integer(body, "length", 1, MAX_IMAGINED_STEPS, 3)
    return session.imagine(t, length=length, depth=depth, actions=actions)


def build_server(session: WorldSession, port: int) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, value: dict[str, Any]) -> None:
            self._send(status, "application/json", json.dumps(value).encode())

        def do_GET(self) -> None:
            if self.path.split("?")[0] == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            else:
                self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            # Browsers cannot send this type across sites without asking first.
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"error": "Send JSON."})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(size) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("Send a JSON object.")
                with lock:
                    result = handle(session, self.path, body)
            except KeyError:
                self._send_json(404, {"error": "Not found."})
            except ValueError as error:
                self._send_json(400, {"error": str(error)})
            else:
                self._send_json(200, result)

        def log_message(self, *args: Any) -> None:
            pass

    # Loopback only: there is no login.
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
