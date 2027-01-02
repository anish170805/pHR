"""Supervise the pHR LiveKit voice worker on Render Web Services.

Render Web Services must bind 0.0.0.0:$PORT and answer an HTTP health check.
The LiveKit AgentServer serves its own health endpoint there: GET / returns
503 until the worker is registered with LiveKit, then 200 OK. Point Render's
Health Check Path at /.

This script runs the worker as a child process from backend/, forwards
shutdown signals, and exits with the child so Render restarts the service if
the worker crashes.

Run from backend/:
    python scripts/voice_worker_web.py
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


def main() -> int:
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
