"""Run the pHR LiveKit voice worker on a platform that requires an HTTP port.

Render Web Services must bind 0.0.0.0:$PORT and answer an HTTP health check.
The LiveKit worker only opens outbound connections, so this supervisor serves
GET /health and runs the real worker as a child process.

Run from backend/:
    python scripts/voice_worker_web.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


class _HealthHandler(BaseHTTPRequestHandler):
    server_version = "phr-voice-health"
    sys_version = ""

    def _respond(self, *, send_body: bool) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/", "/health"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.dumps({"status": "ok"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._respond(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._respond(send_body=False)

    def log_message(self, format: str, *args: object) -> None:
        return


def _port() -> int:
    raw = os.getenv("PORT", "8000").strip()
    try:
        port = int(raw)
    except ValueError:
        raise SystemExit(f"PORT must be an integer, got {raw!r}") from None
    if not 1 <= port <= 65535:
        raise SystemExit(f"PORT must be between 1 and 65535, got {port}")
    return port


def main() -> int:
    port = _port()
    try:
        httpd = ThreadingHTTPServer(("0.0.0.0", port), _HealthHandler)
    except OSError as exc:
        print(
            f"Voice worker health server could not bind port {port}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    http_thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.25},
        name="voice-health",
        daemon=True,
    )
    http_thread.start()
    print(f"Voice worker health server listening on 0.0.0.0:{port}", flush=True)

    worker = subprocess.Popen(
        [sys.executable, "-m", "app.voice.worker", "start"],
        cwd=str(BACKEND_DIR),
        env=os.environ.copy(),
    )
    stopping = False

    def _forward_signal(signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True
        if worker.poll() is None:
            print(
                f"Voice worker supervisor received signal {signum}; forwarding",
                flush=True,
            )
            try:
                worker.send_signal(signum)
            except OSError:
                pass

    signal.signal(signal.SIGTERM, _forward_signal)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _forward_signal)

    try:
        returncode = worker.wait()
    except KeyboardInterrupt:
        stopping = True
        if worker.poll() is None:
            worker.terminate()
        returncode = worker.wait()
    finally:
        httpd.shutdown()
        httpd.server_close()
        http_thread.join(timeout=5)

    if stopping:
        print(f"Voice worker stopped (exit code {returncode})", flush=True)
        return 0 if returncode == 0 else returncode

    print(
        f"Voice worker exited unexpectedly with code {returncode}; "
        "exiting so the platform restarts the service",
        file=sys.stderr,
        flush=True,
    )
    return returncode if returncode > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
