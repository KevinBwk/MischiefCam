"""Request guard for the local tool servers (demo, label tool, ROI editor).

They bind to 127.0.0.1 and have no login, which keeps other machines out but not other web pages:
any site open in the browser can send a "simple" cross-site POST (text/plain, no preflight), and a
DNS-rebinding page can even read responses. Each handler calls `rejected()` first:
- the Host header must name this server (127.0.0.1 or localhost on its port), which defeats rebinding;
- a POST must carry `Content-Type: application/json` (cross-site, that forces a CORS preflight we
  never answer) and, when the browser sends an Origin, it must be this server's own origin.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler


def _own_hosts(handler: BaseHTTPRequestHandler) -> set[str]:
    port = handler.server.server_address[1]
    return {f"127.0.0.1:{port}", f"localhost:{port}"}


def check(handler: BaseHTTPRequestHandler, post: bool) -> str | None:
    """Why this request must be refused, or None if it comes from our own page (or a local CLI)."""
    hosts = _own_hosts(handler)
    if (handler.headers.get("Host") or "").lower() not in hosts:
        return "unexpected Host"
    if post:
        if (handler.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() != "application/json":
            return "POST needs Content-Type: application/json"
        origin = handler.headers.get("Origin")
        if origin is not None and origin.lower() not in {f"http://{h}" for h in hosts}:
            return "cross-origin POST"
    return None


def rejected(handler: BaseHTTPRequestHandler, post: bool = False) -> bool:
    """Send 403 and return True when `check` refuses the request; the caller then returns."""
    reason = check(handler, post)
    if reason is None:
        return False
    body = reason.encode()
    handler.send_response(HTTPStatus.FORBIDDEN)
    handler.send_header("Content-Type", "text/plain; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)
    return True
