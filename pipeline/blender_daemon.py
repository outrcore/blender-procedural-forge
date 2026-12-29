"""Persistent localhost TCP JSON-line worker daemon for Blender 5.x.

Keeps a single headless Blender process alive so batch asset generation skips
cold startup overhead on every command.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import socket
import threading
import time
import traceback
from pathlib import Path
from typing import Any


def find_blender_binary() -> str | None:
    """Locate Blender via ``$BLENDER_BIN``, ``PATH``, or standard OS install locations."""
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    on_path = shutil.which("blender") or shutil.which("Blender")
    if on_path:
        return on_path
    candidates = (
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender",
        "/usr/local/bin/blender",
        "/snap/bin/blender",
        r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
    )
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    return None


def _json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    return repr(val)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class BlenderDaemonServer:
    """Single-process localhost TCP JSON-line worker serving Blender RPC commands."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        port_file: str | Path | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.port_file = Path(port_file) if port_file is not None else None
        self.bound_port: int = 0
        self._stop_event = threading.Event()
        self._sock: socket.socket | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def handle_command(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", "")).strip()
        t0 = time.perf_counter()
        elapsed_ms = lambda: round((time.perf_counter() - t0) * 1000.0, 3)  # noqa: E731
        try:
            if cmd == "ping":
                try:
                    import bpy  # type: ignore

                    bver = ".".join(str(x) for x in bpy.app.version)
                except ImportError:
                    bver = "no-bpy"
                return {"ok": True, "pid": os.getpid(), "blender_version": bver, "elapsed_ms": elapsed_ms()}
            if cmd == "shutdown":
                self._stop_event.set()
                return {"ok": True, "status": "shutting_down", "pid": os.getpid()}
            if cmd == "exec_snippet":
                code = str(req.get("code", ""))
                ns: dict[str, Any] = {
                    "__name__": "__daemon_snippet__",
                    "params": req.get("params") or {},
                    "result": None,
                }
                try:
                    import bmesh  # type: ignore
                    import bpy  # type: ignore

                    if req.get("reset_scene", False):
                        bpy.ops.wm.read_factory_settings(use_empty=True)
                    ns.update({"bpy": bpy, "bmesh": bmesh})
                except ImportError:
                    pass
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(code, "<daemon_snippet>", "exec"), ns)
                return {
                    "ok": True,
                    "result": _json_safe(ns.get("result")),
                    "stdout": buf.getvalue()[-2000:],
                    "elapsed_ms": elapsed_ms(),
                }
            return {"ok": False, "error": f"Unknown command: {cmd!r}", "elapsed_ms": elapsed_ms()}
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
                "elapsed_ms": elapsed_ms(),
            }

    def serve_forever(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(8)
        sock.settimeout(0.25)
        self._sock = sock
        self.bound_port = int(sock.getsockname()[1])
        if self.port_file is not None:
            _atomic_write_json(self.port_file, {"host": self.host, "port": self.bound_port, "pid": os.getpid()})
        try:
            while not self._stop_event.is_set():
                try:
                    conn, _ = sock.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(120.0)
                    rfile = conn.makefile("r", encoding="utf-8")
                    for line in rfile:
                        raw = line.strip()
                        if not raw:
                            continue
                        try:
                            req = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            resp = {"ok": False, "error": f"Invalid JSON: {exc}"}
                        else:
                            resp = self.handle_command(req)
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                        if self._stop_event.is_set():
                            break
        finally:
            sock.close()
            self._sock = None


class BlenderDaemonClient:
    """Lightweight JSON-line TCP client for ``BlenderDaemonServer``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, timeout_s: float = 120.0) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as sock:
            sock.settimeout(self.timeout_s)
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            chunks: list[bytes] = []
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
                if b"\n" in data:
                    break
        raw = b"".join(chunks).decode("utf-8").strip()
        return json.loads(raw) if raw else {"ok": False, "error": "Empty daemon response"}

    def ping(self) -> dict[str, Any]:
        return self.send({"cmd": "ping"})

    def exec_snippet(self, code: str, params: dict[str, Any] | None = None, *, reset_scene: bool = False) -> dict[str, Any]:
        return self.send({"cmd": "exec_snippet", "code": code, "params": params or {}, "reset_scene": reset_scene})

    def shutdown(self) -> dict[str, Any]:
        return self.send({"cmd": "shutdown"})


def main(argv: list[str] | None = None) -> int:
    # Ignore Blender args before "--"
    if argv is None:
        import sys

        raw = sys.argv[1:]
        argv = raw[raw.index("--") + 1 :] if "--" in raw else raw
    ap = argparse.ArgumentParser(description="Start localhost TCP Blender worker daemon.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--port-file", type=Path, default=None)
    args = ap.parse_args(argv)
    server = BlenderDaemonServer(host=args.host, port=args.port, port_file=args.port_file)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
