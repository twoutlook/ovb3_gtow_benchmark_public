"""Client for the ovb3-solver service (Rust, wraps postflop-solver)."""

import json
import os
import subprocess
import threading
from pathlib import Path

SOLVER_EXE = Path(__file__).resolve().parents[2] / "solver" / "target" / "release" / "ovb3-solver.exe"
# GTOpen (Apache-2.0) GPU flop solver behind the same protocol: external/GTOpen/crates/solver/examples/gto_serve.rs
GTO_EXE = Path(__file__).resolve().parents[2] / "external" / "GTOpen" / "target-msvc" / "release" / "examples" / "gto_serve.exe"
CUDA_BIN = os.environ.get("CUDA_BIN", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin")


class SolverError(RuntimeError):
    pass


class SolverClient:
    """One long-lived solver process; requests are serialised with a lock."""

    def __init__(self, exe: Path = SOLVER_EXE, env: dict | None = None):
        self._exe = exe
        self._env = env
        self._lock = threading.Lock()
        self._proc = None
        self._next_id = 0

    @property
    def available(self) -> bool:
        return self._exe.exists()

    def _start(self):
        self._proc = subprocess.Popen(
            [str(self._exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1, env=self._env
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
                while True:  # skip anything that is not the reply to this request (GTOpen prints progress lines)
                    line = self._proc.stdout.readline()
                    if not line:
                        break
                    try:
                        reply = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(reply, dict) and reply.get("id") == self._next_id:
                        break
            except OSError as e:
                self._proc = None
                raise SolverError(f"solver process failed: {e}") from e
            if not line:
                self._proc = None
                raise SolverError("solver process exited")
            if not reply.get("ok"):
                raise SolverError(reply.get("error") or "solver error")
            return reply

    def close(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.stdin.close()
                self._proc.wait(timeout=10)
            self._proc = None


def gto_client() -> SolverClient:
    """A GTOpen GPU solver process (flop spots only). Needs the CUDA runtime on the PATH."""
    path = os.path.normpath(CUDA_BIN) + os.pathsep + os.environ.get("PATH", "")
    return SolverClient(GTO_EXE, env={**os.environ, "PATH": path})
