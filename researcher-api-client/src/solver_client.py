"""Client for the ovb3-solver service (Rust, wraps postflop-solver)."""

import json
import subprocess
import threading
from pathlib import Path

SOLVER_EXE = Path(__file__).resolve().parents[2] / "solver" / "target" / "release" / "ovb3-solver.exe"


class SolverError(RuntimeError):
    pass


class SolverClient:
    """One long-lived solver process; requests are serialised with a lock."""

    def __init__(self, exe: Path = SOLVER_EXE):
        self._exe = exe
        self._lock = threading.Lock()
        self._proc = None
        self._next_id = 0

    @property
    def available(self) -> bool:
        return self._exe.exists()

    def _start(self):
        self._proc = subprocess.Popen(
            [str(self._exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1
        )

    def request(self, payload: dict) -> dict:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            self._next_id += 1
            payload = {**payload, "id": self._next_id}
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
            except OSError as e:
                self._proc = None
                raise SolverError(f"solver process failed: {e}") from e
            if not line:
                self._proc = None
                raise SolverError("solver process exited")
            reply = json.loads(line)
            if not reply.get("ok"):
                raise SolverError(reply.get("error") or "solver error")
            return reply

    def close(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.stdin.close()
                self._proc.wait(timeout=10)
            self._proc = None
