#!/usr/bin/env python3
"""Raspberry Pi Remote Command Bridge Daemon.

Runs on the Pi (autostarted via systemd), connects to mavlink-router on
udpin:127.0.0.1:14553 as component 192, and listens for MAVLink 2 TUNNEL
commands from the Ground Station over the Pixhawk <-> DroneBridge ESP32 link.

Supports starting/stopping:
  1. geotag_vid_detection/pi_scout_runner.py
  2. pi_scripts/saketh.py

Streams stdout/stderr lines and process status back to the Ground Station.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import queue
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import zlib
from typing import Any, Callable, Dict, Optional, Tuple

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import remote_cmd_codec as rc  # noqa: E402

DIALECT = "ardupilotmega"

STALE_FLIGHT_SCRIPTS = (
    "saketh.py",
    "saketh2.py",
    "saketh_detect_land.py",
    "saketh_servo.py",
    "saketh_person_servo.py",
    "scout_sweep.py",
    "payload_delivery.py",
    "yaw_takeoff.py",
    "guided.py",
)
_EXIT_CODE_RE = re.compile(r"\[.+? exited with code (-?\d+)\]")


def _is_udp_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if a UDP socket is already bound to (host, port)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((host, port))
        return False
    except OSError as exc:
        in_use_errnos = {errno.EADDRINUSE}
        if hasattr(errno, "WSAEADDRINUSE"):
            in_use_errnos.add(errno.WSAEADDRINUSE)
        return exc.errno in in_use_errnos or getattr(exc, "winerror", None) == 10048
    finally:
        sock.close()


def _extract_udp_port(cmd: list[str], default_port: int = 14552) -> Optional[int]:
    """Extract local UDP bind port from a command's --conn udpin:host:port argument."""
    conn = ""
    if "--conn" in cmd:
        idx = cmd.index("--conn")
        if idx + 1 < len(cmd):
            conn = cmd[idx + 1].strip()
    if not conn:
        return default_port
    if conn.startswith(("udpin:", "udp:")):
        tail = conn.rsplit(":", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return None


def _proc_children_map() -> Dict[int, list[int]]:
    """Build {ppid: [pid, ...]} map from Linux /proc."""
    children: Dict[int, list[int]] = {}
    if os.name != "posix" or not os.path.isdir("/proc"):
        return children
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
                stat_txt = f.read()
            rparen = stat_txt.rfind(")")
            if rparen == -1:
                continue
            fields = stat_txt[rparen + 2 :].split()
            if len(fields) < 2:
                continue
            ppid = int(fields[1])
            children.setdefault(ppid, []).append(pid)
        except Exception:
            continue
    return children


def _descendant_pids(root_pid: int, include_root: bool = False) -> list[int]:
    """Return descendant PIDs in bottom-up order (leaves first)."""
    if root_pid <= 0 or os.name != "posix":
        return []
    cmap = _proc_children_map()
    levels: list[int] = []
    queue_pids = [root_pid]
    seen = {root_pid}
    while queue_pids:
        cur = queue_pids.pop(0)
        for child in cmap.get(cur, ()):
            if child not in seen:
                seen.add(child)
                levels.append(child)
                queue_pids.append(child)
    levels.reverse()
    if include_root:
        levels.append(root_pid)
    return levels


def _read_cmdline(pid: int) -> list[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
        if not raw:
            return []
        return [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]
    except Exception:
        return []


def _find_stale_flight_pids() -> list[int]:
    """Find orphaned python flight scripts that may still hold UDP 14552."""
    if os.name != "posix" or not os.path.isdir("/proc"):
        return []
    self_pid = os.getpid()
    found: list[int] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == self_pid:
            continue
        argv = _read_cmdline(pid)
        if not argv:
            continue
        exe_base = os.path.basename(argv[0]).lower()
        if not exe_base.startswith("python"):
            continue
        for arg in argv[1:]:
            base = os.path.basename(arg)
            if base in STALE_FLIGHT_SCRIPTS or arg.endswith("autonomy/main.py"):
                found.append(pid)
                break
    return found


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_pids(
    pids: list[int], sigint_wait: float = 2.0, sigterm_wait: float = 1.5
) -> None:
    """Escalate SIGINT -> SIGTERM -> SIGKILL across a list of POSIX PIDs."""
    if os.name != "posix" or not pids:
        return
    live = [p for p in dict.fromkeys(pids) if p > 0 and p != os.getpid() and _pid_alive(p)]
    if not live:
        return

    for sig, wait_s in (
        (signal.SIGINT, sigint_wait),
        (signal.SIGTERM, sigterm_wait),
        (signal.SIGKILL, 0.5),
    ):
        for pid in live:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.time() + wait_s
        while time.time() < deadline:
            live = [p for p in live if _pid_alive(p)]
            if not live:
                return
            time.sleep(0.1)
        live = [p for p in live if _pid_alive(p)]
        if not live:
            return


class ManagedProcess:
    """Manages a single subprocess and forwards its stdout/stderr lines."""

    def __init__(
        self,
        name: str,
        target_id: int,
        cmd: list[str],
        cwd: str,
        log_queue: "queue.Queue[Tuple[int, str]]",
        on_exit_cb,
        use_tmux: bool = False,
        tmux_session: str = "",
        pre_stop_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self.name = name
        self.target_id = target_id
        self.cmd = cmd
        self.cwd = cwd
        self._log_queue = log_queue
        self._on_exit_cb = on_exit_cb
        self.use_tmux = use_tmux
        self.tmux_session = tmux_session or name
        self._pre_stop_fn = pre_stop_fn
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._active_cmd: list[str] = list(cmd)
        self._stopping = False
        self._stop_done = threading.Event()
        self._stop_done.set()
        self._tmux_pane_pid: Optional[int] = None
        self.last_exit_code: Optional[int] = None

    def _tmux_exists(self) -> bool:
        res = subprocess.run(
            ["tmux", "list-panes", "-t", self.tmux_session, "-F", "#{pane_dead} #{pane_pid}"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            self._tmux_pane_pid = None
            return False
        alive_pid: Optional[int] = None
        for line in res.stdout.splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "0":
                alive_pid = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
                break
        if alive_pid is None:
            # Clean up dead session if user's ~/.tmux.conf sets remain-on-exit on
            subprocess.run(
                ["tmux", "kill-session", "-t", self.tmux_session],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._tmux_pane_pid = None
            return False
        if alive_pid > 0:
            self._tmux_pane_pid = alive_pid
        return True

    def is_running(self) -> bool:
        if self.use_tmux:
            return self._tmux_exists()
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def is_stopping(self) -> bool:
        with self._lock:
            return self._stopping

    def wait_stopped(self, timeout: float = 5.0) -> bool:
        return self._stop_done.wait(timeout=timeout)

    @staticmethod
    def _gui_env_overrides(run_cmd: list[str], base_env: Dict[str, str]) -> Dict[str, str]:
        """Populate X11/Wayland display vars when --gui is requested under systemd."""
        overrides: Dict[str, str] = {}
        if "--gui" not in run_cmd or os.name != "posix":
            return overrides

        if not base_env.get("DISPLAY") and os.path.exists("/tmp/.X11-unix/X0"):
            overrides["DISPLAY"] = ":0"

        if not base_env.get("XAUTHORITY"):
            xauth = os.path.expanduser("~/.Xauthority")
            if os.path.isfile(xauth):
                overrides["XAUTHORITY"] = xauth

        runtime_dir = base_env.get("XDG_RUNTIME_DIR")
        if not runtime_dir and hasattr(os, "getuid"):
            candidate = f"/run/user/{os.getuid()}"
            if os.path.isdir(candidate):
                runtime_dir = candidate
                overrides["XDG_RUNTIME_DIR"] = candidate

        if runtime_dir and not base_env.get("WAYLAND_DISPLAY"):
            for sock_name in ("wayland-0", "wayland-1"):
                if os.path.exists(os.path.join(runtime_dir, sock_name)):
                    overrides["WAYLAND_DISPLAY"] = sock_name
                    break

        return overrides

    def start(self, cmd_override: Optional[list[str]] = None) -> Tuple[bool, str]:
        run_cmd = cmd_override if cmd_override is not None else self.cmd
        with self._lock:
            if self.use_tmux:
                if self._tmux_exists():
                    return False, f"{self.name} already running in tmux '{self.tmux_session}'"
            elif self._proc is not None and self._proc.poll() is None:
                return False, f"{self.name} already running (pid={self._proc.pid})"
            if not os.path.isdir(self.cwd):
                return False, f"Missing directory: {self.cwd}"
            if not os.path.isfile(run_cmd[0]):
                return False, f"Missing python executable: {run_cmd[0]}"

            self._active_cmd = list(run_cmd)
            gui_env = self._gui_env_overrides(run_cmd, os.environ)
            if self.use_tmux:
                log_path = os.path.join("/tmp", f"sarx_{self.tmux_session}.log")
                try:
                    with open(log_path, "w", encoding="utf-8"):
                        pass
                except Exception:
                    pass
                env_prefix = " ".join(
                    f"{k}={shlex.quote(v)}"
                    for k, v in [("PYTHONUNBUFFERED", "1"), *gui_env.items()]
                )
                quoted = " ".join(shlex.quote(a) for a in run_cmd)
                # Use `tee -i` so tmux C-c doesn't kill tee and cause BrokenPipeError
                # while the script is printing shutdown messages and closing MP4s.
                inner_cmd = (
                    f"cd {shlex.quote(self.cwd)} && "
                    f"{env_prefix} {quoted} 2>&1 | tee -i {shlex.quote(log_path)}; "
                    f"echo \"[{self.name} exited with code ${{PIPESTATUS[0]}}]\" | tee -a {shlex.quote(log_path)}"
                )
                shell_cmd = f"bash -lc {shlex.quote(inner_cmd)}"
                res = subprocess.run(
                    ["tmux", "new-session", "-d", "-s", self.tmux_session, shell_cmd],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    return False, f"tmux failed: {res.stderr.strip() or res.returncode}"
                subprocess.run(
                    ["tmux", "set-option", "-t", self.tmux_session, "remain-on-exit", "off"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._tmux_exists()
                self.last_exit_code = None
                threading.Thread(
                    target=self._tmux_tail_loop, args=(log_path,), daemon=True
                ).start()
                return True, f"Started {self.name} in tmux '{self.tmux_session}'"

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env.update(gui_env)
            try:
                popen_kwargs: Dict[str, Any] = {
                    "cwd": self.cwd,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                    "bufsize": 1,
                    "env": env,
                }
                if os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                self._proc = subprocess.Popen(run_cmd, **popen_kwargs)
                self.last_exit_code = None
            except Exception as exc:
                self._proc = None
                return False, f"Failed to start {self.name}: {exc}"

            proc = self._proc
            threading.Thread(
                target=self._reader_loop, args=(proc,), daemon=True
            ).start()
            return True, f"Started {self.name} (pid={proc.pid})"

    def stop(self, graceful_timeout: float = 15.0) -> Tuple[bool, str]:
        with self._lock:
            if self._stopping:
                return True, f"{self.name} is already stopping"
            if self.use_tmux:
                if not self._tmux_exists():
                    return False, f"{self.name} is not running"
                proc = None
                pane_pid = self._tmux_pane_pid
            else:
                proc = self._proc
                if proc is None or proc.poll() is not None:
                    return False, f"{self.name} is not running"
                pane_pid = None
            self._stopping = True
            self._stop_done.clear()

        try:
            if self._pre_stop_fn is not None:
                try:
                    self._pre_stop_fn()
                except Exception as exc:
                    self._enqueue_log(f"[bridge] pre-stop hook error for {self.name}: {exc}")

            if self.use_tmux:
                # Cancel tmux copy-mode if active so C-c reaches the foreground script
                subprocess.run(
                    ["tmux", "send-keys", "-t", self.tmux_session, "-X", "cancel"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    ["tmux", "send-keys", "-t", self.tmux_session, "C-c"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if pane_pid:
                    for cpid in _descendant_pids(pane_pid):
                        argv = _read_cmdline(cpid)
                        if argv and os.path.basename(argv[0]).lower().startswith("python"):
                            try:
                                os.kill(cpid, signal.SIGINT)
                            except (ProcessLookupError, PermissionError):
                                pass
                deadline = time.time() + graceful_timeout
                while time.time() < deadline:
                    if not self._tmux_exists():
                        return True, f"Stopped {self.name} (tmux '{self.tmux_session}')"
                    time.sleep(0.2)
                # Terminate pane descendants before killing tmux session so no orphan keeps UDP ports open
                if pane_pid:
                    _terminate_pids(
                        _descendant_pids(pane_pid, include_root=True),
                        sigint_wait=0.5,
                        sigterm_wait=1.5,
                    )
                subprocess.run(
                    ["tmux", "kill-session", "-t", self.tmux_session],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._tmux_pane_pid = None
                return True, f"Killed tmux '{self.tmux_session}' after timeout"

            assert proc is not None
            # Send SIGINT first so saketh.py / pi_scout_runner.py clean up safely
            # (flush VideoWriter, stop camera/MAVLink) without corrupting MP4s.
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except (ProcessLookupError, PermissionError):
                    proc.send_signal(signal.SIGINT)
            else:
                proc.send_signal(signal.CTRL_C_EVENT)
            try:
                proc.wait(timeout=graceful_timeout)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError):
                        proc.terminate()
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            proc.kill()
                    else:
                        proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
        except Exception as exc:
            return False, f"Error stopping {self.name}: {exc}"
        finally:
            with self._lock:
                self._stopping = False
            self._stop_done.set()

        return True, f"Stopped {self.name}"

    def stop_async(
        self,
        graceful_timeout: float = 15.0,
        post_stop_fn: Optional[Callable[[], None]] = None,
    ) -> Tuple[bool, str]:
        """Trigger graceful stop in a background thread so TUNNEL ACK returns immediately."""
        if not self.is_running():
            return False, f"{self.name} is not running"
        with self._lock:
            if self._stopping:
                return True, f"{self.name} is already stopping..."

        def _runner() -> None:
            self.stop(graceful_timeout)
            if post_stop_fn is not None:
                try:
                    post_stop_fn()
                except Exception as exc:
                    self._enqueue_log(f"[bridge] post-stop cleanup error: {exc}")

        threading.Thread(target=_runner, daemon=True).start()
        return True, f"Stopping {self.name}..."

    def _enqueue_log(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        # Drop oldest if queue is full so memory stays bounded
        if self._log_queue.full():
            try:
                self._log_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._log_queue.put_nowait((self.target_id, text))
        except queue.Full:
            pass

    def _tmux_tail_loop(self, log_path: str) -> None:
        """Tail a tmux session's tee log file and forward lines to _log_queue."""
        offset = 0
        while True:
            alive = self._tmux_exists()
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(offset)
                    chunk = f.read()
                    offset = f.tell()
                if chunk:
                    for line in chunk.splitlines():
                        m = _EXIT_CODE_RE.search(line)
                        if m:
                            try:
                                self.last_exit_code = int(m.group(1))
                            except ValueError:
                                pass
                        self._enqueue_log(line)
            except FileNotFoundError:
                pass
            except Exception as exc:
                self._enqueue_log(f"[tmux tail error] {exc}")
                break
            if not alive:
                # Brief grace to capture final flushed lines after pane exit
                time.sleep(0.1)
                try:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                        f.seek(offset)
                        tail = f.read()
                    if tail:
                        for line in tail.splitlines():
                            m = _EXIT_CODE_RE.search(line)
                            if m:
                                try:
                                    self.last_exit_code = int(m.group(1))
                                except ValueError:
                                    pass
                            self._enqueue_log(line)
                except Exception:
                    pass
                break
            time.sleep(0.1)
        self._on_exit_cb()

    def _reader_loop(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._enqueue_log(line)
        except Exception as exc:
            self._enqueue_log(f"[reader error] {exc}")
        finally:
            code = proc.wait()
            with self._lock:
                self.last_exit_code = code
            self._enqueue_log(f"[{self.name} exited with code {code}]")
            self._on_exit_cb()


def _reassemble_zlib_chunks(chunks: Dict[int, bytes], total: int, expected_crc: int) -> Tuple[Optional[bytes], str]:
    """Decompress and CRC-verify a completed chunked upload."""
    compressed = b"".join(chunks[i] for i in range(total))
    try:
        raw = zlib.decompress(compressed)
    except Exception as exc:
        return None, f"Decompress failed: {exc}"
    if (zlib.crc32(raw) & 0xFFFFFFFF) != expected_crc:
        return None, "CRC mismatch"
    return raw, ""


class KmlReceiver:
    """Reassembles zlib-compressed KML chunks into base_dir (overwriting same name)."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir
        self._filename: Optional[str] = None
        self._total: int = 0
        self._crc: int = 0
        self._chunks: Dict[int, bytes] = {}

    def on_meta(self, meta: dict) -> Tuple[bool, str]:
        name = os.path.basename(meta["filename"]).strip()
        if not name or not name.lower().endswith(".kml"):
            return False, f"Invalid KML filename: {meta['filename']}"
        self._filename = name
        self._total = int(meta["total_chunks"])
        self._crc = int(meta["crc32"])
        self._chunks = {}
        return True, f"Ready for {name} ({self._total} chunks)"

    def on_chunk(self, chunk: dict) -> Tuple[bool, bool, str]:
        """Returns (done, ok, note)."""
        if self._filename is None or self._total <= 0:
            return False, False, "No active KML upload"
        idx = int(chunk["chunk_idx"])
        if idx < 0 or idx >= self._total:
            return False, False, f"Chunk index {idx} out of range"
        self._chunks[idx] = chunk["data"]
        if len(self._chunks) < self._total:
            return False, True, f"Chunk {idx + 1}/{self._total}"

        raw, err = _reassemble_zlib_chunks(self._chunks, self._total, self._crc)
        if raw is None:
            self._filename = None
            return True, False, f"KML {err}"

        os.makedirs(self.base_dir, exist_ok=True)
        dest = os.path.join(self.base_dir, self._filename)
        tmp = dest + ".tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, dest)
        saved_name = self._filename
        self._filename = None
        return True, True, f"Saved {saved_name} ({len(raw)} bytes)"


class TargetsReceiver:
    """Reassembles zlib-compressed survivor targets JSON into pi_scripts/staged_targets.json."""

    def __init__(self, base_dir: str, filename: str = "staged_targets.json") -> None:
        self.base_dir = base_dir
        self.filename = filename
        self._total: int = 0
        self._crc: int = 0
        self._chunks: Dict[int, bytes] = {}

    def on_meta(self, meta: dict) -> Tuple[bool, str]:
        self._total = int(meta["total_chunks"])
        self._crc = int(meta["crc32"])
        self._chunks = {}
        if self._total <= 0:
            return False, "Invalid targets chunk count"
        return True, f"Ready for targets ({self._total} chunks)"

    def on_chunk(self, chunk: dict) -> Tuple[bool, bool, str]:
        if self._total <= 0:
            return False, False, "No active targets upload"
        idx = int(chunk["chunk_idx"])
        if idx < 0 or idx >= self._total:
            return False, False, f"Targets chunk {idx} out of range"
        self._chunks[idx] = chunk["data"]
        if len(self._chunks) < self._total:
            return False, True, f"Targets chunk {idx + 1}/{self._total}"

        raw, err = _reassemble_zlib_chunks(self._chunks, self._total, self._crc)
        self._total = 0
        if raw is None:
            return True, False, f"Targets {err}"
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return True, False, f"Targets JSON invalid: {exc}"

        os.makedirs(self.base_dir, exist_ok=True)
        dest = os.path.join(self.base_dir, self.filename)
        tmp = dest + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, dest)
        count = len(obj.get("targets", obj)) if isinstance(obj, (dict, list)) else 0
        return True, True, f"Staged {count} target(s) -> {self.filename}"


class ArgsReceiver:
    """Reassembles zlib-compressed JSON CLI args for CMD_START_SCOUT / CMD_START_MISSION."""

    def __init__(self) -> None:
        self._target_cmd: Optional[int] = None
        self._total: int = 0
        self._crc: int = 0
        self._chunks: Dict[int, bytes] = {}
        self.staged: Dict[int, dict] = {}

    def on_meta(self, meta: dict) -> Tuple[bool, str]:
        self._target_cmd = int(meta["target_cmd"])
        self._total = int(meta["total_chunks"])
        self._crc = int(meta["crc32"])
        self._chunks = {}
        if self._total <= 0:
            return False, "Invalid args chunk count"
        return True, f"Ready for args ({self._total} chunks)"

    def on_chunk(self, chunk: dict) -> Tuple[bool, bool, str]:
        """Returns (done, ok, note)."""
        if self._target_cmd is None or self._total <= 0:
            return False, False, "No active args upload"
        idx = int(chunk["chunk_idx"])
        if idx < 0 or idx >= self._total:
            return False, False, f"Args chunk {idx} out of range"
        self._chunks[idx] = chunk["data"]
        if len(self._chunks) < self._total:
            return False, True, f"Args chunk {idx + 1}/{self._total}"

        compressed = b"".join(self._chunks[i] for i in range(self._total))
        try:
            raw = zlib.decompress(compressed)
        except Exception as exc:
            self._target_cmd = None
            return True, False, f"Args decompress failed: {exc}"
        if (zlib.crc32(raw) & 0xFFFFFFFF) != self._crc:
            self._target_cmd = None
            return True, False, "Args CRC mismatch"
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._target_cmd = None
            return True, False, f"Args JSON invalid: {exc}"
        if not isinstance(obj, dict):
            self._target_cmd = None
            return True, False, "Args JSON must be object"

        self.staged[self._target_cmd] = obj
        tcmd = self._target_cmd
        self._target_cmd = None
        return True, True, f"Staged args for {rc.CMD_NAMES.get(tcmd, tcmd)}"

    def pop_staged(self, cmd_id: int) -> Optional[dict]:
        return self.staged.pop(cmd_id, None)


class PiCommandBridge:
    def __init__(
        self,
        conn_str: str,
        base_dir: str,
        use_tmux: bool = False,
        sysid: Optional[int] = None,
    ) -> None:
        self.conn_str = conn_str
        self.base_dir = os.path.abspath(os.path.expanduser(base_dir))
        self.use_tmux = use_tmux
        self._fixed_sysid = sysid
        self.sysid = int(sysid) if sysid is not None else 1
        self.kml_rx = KmlReceiver(os.path.join(self.base_dir, "pi_scripts"))
        self.targets_rx = TargetsReceiver(os.path.join(self.base_dir, "pi_scripts"))
        self.args_rx = ArgsReceiver()
        self.master = mavutil.mavlink_connection(
            conn_str,
            source_system=self.sysid,
            source_component=rc.COMP_PI_BRIDGE,
            dialect=DIALECT,
        )
        self._tx_lock = threading.Lock()
        self._running = True
        self._log_queue: "queue.Queue[Tuple[int, str]]" = queue.Queue(maxsize=200)
        self._recent_cmds: Dict[Tuple[int, int], float] = {}
        self._seq_out = 0
        self._survivor_lock = threading.Lock()
        self._survivors_by_id: Dict[int, Dict[str, Any]] = {}
        self._acked_survivors: set[int] = set()
        self._last_survivor_tx: Dict[int, float] = {}

        venv_py = os.path.join(self.base_dir, ".venv", "bin", "python")
        venv_py3 = os.path.join(self.base_dir, ".venv", "bin", "python3")
        py_scout = venv_py if os.path.isfile(venv_py) else sys.executable
        py_mission = venv_py3 if os.path.isfile(venv_py3) else py_scout

        self._scout_base = [
            py_scout,
            "-u",
            "pi_scout_runner.py",
            "--port",
            "udpin:127.0.0.1:14551",
            "--ctrl-port",
            "14560",
        ]
        self._mission_base = [
            py_mission,
            "-u",
            "saketh.py",
            "--conn",
            "udpin:127.0.0.1:14552",
        ]

        self.scout = ManagedProcess(
            name="pi_scout_runner",
            target_id=rc.TARGET_SCOUT,
            cmd=[
                py_scout,
                "-u",
                "pi_scout_runner.py",
                "--port",
                "udpin:127.0.0.1:14551",
                "--ctrl-port",
                "14560",
                "--model",
                "models/visdrone_yolo11n_640_ncnn_model",
                "--fps",
                "6",
            ],
            cwd=os.path.join(self.base_dir, "geotag_vid_detection"),
            log_queue=self._log_queue,
            on_exit_cb=self.send_status,
            use_tmux=self.use_tmux,
            tmux_session="video",
            pre_stop_fn=self._stop_scout_via_udp,
        )
        self.mission = ManagedProcess(
            name="saketh",
            target_id=rc.TARGET_MISSION,
            cmd=[
                py_mission,
                "-u",
                "saketh.py",
                "--kml",
                "cricket_ground.kml",
                "--conn",
                "udpin:127.0.0.1:14552",
                "--vision-port",
                "14560",
                "--alt",
                "10",
            ],
            cwd=os.path.join(self.base_dir, "pi_scripts"),
            log_queue=self._log_queue,
            on_exit_cb=self.send_status,
            use_tmux=self.use_tmux,
            tmux_session="flight",
        )

    def _stop_scout_via_udp(self) -> None:
        """Ask pi_scout_runner to finalize its VideoWriter over local UDP before SIGINT."""
        ctrl_port = 14560
        cmd = self.scout._active_cmd
        if "--ctrl-port" in cmd:
            idx = cmd.index("--ctrl-port")
            if idx + 1 < len(cmd):
                try:
                    ctrl_port = int(cmd[idx + 1])
                except ValueError:
                    pass
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(1.5)
        try:
            sock.sendto(json.dumps({"cmd": "stop"}).encode("utf-8"), ("127.0.0.1", ctrl_port))
            sock.recvfrom(1024)
        except Exception:
            pass
        finally:
            sock.close()

    def _next_seq(self) -> int:
        self._seq_out = (self._seq_out + 1) & 0xFF
        return self._seq_out

    def send_tunnel(self, payload: bytes) -> None:
        padded = list(payload[: rc.TUNNEL_MAX_PAYLOAD])
        if len(padded) < rc.TUNNEL_MAX_PAYLOAD:
            padded.extend([0] * (rc.TUNNEL_MAX_PAYLOAD - len(padded)))
        with self._tx_lock:
            self.master.mav.tunnel_send(
                0,
                0,
                rc.TUNNEL_PAYLOAD_TYPE,
                len(payload),
                padded,
            )

    def send_status(self) -> None:
        with self._survivor_lock:
            sv_count = len(self._survivors_by_id)
        payload = rc.make_status(
            scout_running=self.scout.is_running(),
            scout_code=self.scout.last_exit_code,
            mission_running=self.mission.is_running(),
            mission_code=self.mission.last_exit_code,
            seq=self._next_seq(),
            survivor_count=sv_count,
        )
        self.send_tunnel(payload)

    def _resolve_kml_path(self, kml_name: str) -> str:
        clean = os.path.basename(kml_name.strip())
        in_base = os.path.join(self.base_dir, clean)
        if os.path.isfile(in_base):
            return in_base
        in_pi_scripts = os.path.join(self.base_dir, "pi_scripts", clean)
        if os.path.isfile(in_pi_scripts):
            return in_pi_scripts
        return clean

    def _resolve_mission_file(self, filename: str) -> str:
        return self._resolve_kml_path(filename)

    def _handle_tunnel(self, payload: bytes) -> None:
        frame = rc.unpack_frame(payload)
        if not frame:
            return
        ftype = frame["type"]
        seq = frame["seq"]

        if ftype == rc.MSG_KML_META:
            meta = rc.parse_kml_meta(frame["body"])
            if not meta:
                self.send_tunnel(rc.make_ack(rc.CMD_KML_UPLOAD, seq, False, "Bad KML meta"))
                return
            ok, note = self.kml_rx.on_meta(meta)
            print(f"[bridge] KML_META -> ok={ok}: {note}")
            self.send_tunnel(rc.make_ack(rc.CMD_KML_UPLOAD, seq, ok, note))
            return

        if ftype == rc.MSG_KML_CHUNK:
            chunk = rc.parse_kml_chunk(frame)
            if not chunk:
                return
            done, ok, note = self.kml_rx.on_chunk(chunk)
            if done or not ok:
                print(f"[bridge] KML_CHUNK -> done={done} ok={ok}: {note}")
            self.send_tunnel(rc.make_ack(rc.CMD_KML_UPLOAD, seq, ok, note))
            return

        if ftype == rc.MSG_TARGETS_META:
            meta = rc.parse_targets_meta(frame["body"])
            if not meta:
                self.send_tunnel(rc.make_ack(rc.CMD_TARGETS_UPLOAD, seq, False, "Bad targets meta"))
                return
            ok, note = self.targets_rx.on_meta(meta)
            print(f"[bridge] TARGETS_META -> ok={ok}: {note}")
            self.send_tunnel(rc.make_ack(rc.CMD_TARGETS_UPLOAD, seq, ok, note))
            return

        if ftype == rc.MSG_TARGETS_CHUNK:
            chunk = rc.parse_targets_chunk(frame)
            if not chunk:
                return
            done, ok, note = self.targets_rx.on_chunk(chunk)
            if done or not ok:
                print(f"[bridge] TARGETS_CHUNK -> done={done} ok={ok}: {note}")
            self.send_tunnel(rc.make_ack(rc.CMD_TARGETS_UPLOAD, seq, ok, note))
            return

        if ftype == rc.MSG_SURVIVOR_ACK:
            sid = rc.parse_survivor_ack(frame["body"])
            if sid is not None:
                with self._survivor_lock:
                    self._acked_survivors.add(sid)
            return

        if ftype == rc.MSG_ARGS_META:
            meta = rc.parse_args_meta(frame["body"])
            if not meta:
                self.send_tunnel(rc.make_ack(rc.CMD_ARGS_UPLOAD, seq, False, "Bad args meta"))
                return
            ok, note = self.args_rx.on_meta(meta)
            print(f"[bridge] ARGS_META -> ok={ok}: {note}")
            self.send_tunnel(rc.make_ack(rc.CMD_ARGS_UPLOAD, seq, ok, note))
            return

        if ftype == rc.MSG_ARGS_CHUNK:
            chunk = rc.parse_args_chunk(frame)
            if not chunk:
                return
            done, ok, note = self.args_rx.on_chunk(chunk)
            if done or not ok:
                print(f"[bridge] ARGS_CHUNK -> done={done} ok={ok}: {note}")
            self.send_tunnel(rc.make_ack(rc.CMD_ARGS_UPLOAD, seq, ok, note))
            return

        if ftype != rc.MSG_CMD:
            return
        parsed = rc.parse_cmd_ex(frame["body"])
        if parsed is None:
            return
        cmd_id = parsed["cmd_id"]
        arg = parsed["arg"]
        flags = frame["flags"]

        # Deduplicate retransmitted commands within 3 seconds
        now = time.time()
        key = (cmd_id, seq)
        if cmd_id != rc.CMD_GET_STATUS and now - self._recent_cmds.get(key, 0.0) < 3.0:
            return
        self._recent_cmds[key] = now
        # Prune old keys
        self._recent_cmds = {k: t for k, t in self._recent_cmds.items() if now - t < 10.0}

        print(f"[bridge] Received {rc.CMD_NAMES.get(cmd_id, cmd_id)} (seq={seq}, flags={flags}, arg={arg!r})")

        if cmd_id == rc.CMD_START_SCOUT:
            try:
                cmd = self._build_start_cmd(
                    cmd_id,
                    flags,
                    arg,
                    self._scout_base,
                    rc.SCOUT_FLAG_SPEC,
                    self.scout.cmd,
                    allowed_scripts=rc.SCOUT_SCRIPTS,
                    script_dir=self.scout.cwd,
                    spec_resolver=rc.get_scout_flag_spec,
                )
            except ValueError as exc:
                ok, note = False, str(exc)
            else:
                if flags & rc.FLAG_SCOUT_STANDBY and "--standby" not in cmd:
                    cmd.append("--standby")
                with self._survivor_lock:
                    self._survivors_by_id.clear()
                    self._acked_survivors.clear()
                    self._last_survivor_tx.clear()
                print(f"[bridge] Scout cmd: {' '.join(cmd)}")
                ok, note = self.scout.start(cmd_override=cmd)
        elif cmd_id == rc.CMD_STOP_SCOUT:
            ok, note = self.scout.stop_async(graceful_timeout=15.0)
        elif cmd_id == rc.CMD_START_MISSION:
            try:
                cmd = self._build_start_cmd(
                    cmd_id,
                    flags,
                    arg,
                    self._mission_base,
                    rc.MISSION_FLAG_SPEC,
                    self.mission.cmd,
                    legacy_arg_key="--kml",
                    allowed_scripts=rc.MISSION_SCRIPTS,
                    script_dir=self.mission.cwd,
                    spec_resolver=rc.get_mission_flag_spec,
                )
            except ValueError as exc:
                ok, note = False, str(exc)
            else:
                if self.mission.is_stopping():
                    self.mission.wait_stopped(timeout=5.0)
                if self.mission.is_running():
                    ok, note = False, "saketh already running"
                else:
                    target_port = _extract_udp_port(cmd, default_port=14552)
                    port_ok, port_note = self._ensure_mission_port_free(target_port)
                    if not port_ok:
                        ok, note = False, port_note
                    else:
                        print(f"[bridge] Mission cmd: {' '.join(cmd)}")
                        ok, note = self.mission.start(cmd_override=cmd)
        elif cmd_id == rc.CMD_STOP_MISSION:
            if self.mission.is_running():
                target_port = _extract_udp_port(self.mission._active_cmd, default_port=14552)
                ok, note = self.mission.stop_async(
                    graceful_timeout=15.0,
                    post_stop_fn=lambda p=target_port: self._cleanup_stale_mission(p),
                )
            elif self.mission.is_stopping():
                ok, note = True, "saketh is already stopping..."
            else:
                cleaned, clean_note = self._cleanup_stale_mission(14552)
                if cleaned:
                    ok, note = True, clean_note
                else:
                    ok, note = False, clean_note or "saketh is not running"
        elif cmd_id == rc.CMD_GET_STATUS:
            ok, note = True, "Status"
        elif cmd_id == rc.CMD_SYNC_SURVIVORS:
            try:
                since_id = int(arg) if arg.strip() else 0
            except ValueError:
                since_id = 0
            with self._survivor_lock:
                for sid in list(self._survivors_by_id):
                    if sid > since_id:
                        self._acked_survivors.discard(sid)
                        self._last_survivor_tx.pop(sid, None)
                total = len(self._survivors_by_id)
            ok, note = True, f"Syncing survivors > {since_id} (total={total})"
        else:
            ok, note = False, f"Unknown cmd {cmd_id}"

        print(f"[bridge] -> ok={ok}: {note}")
        self.send_tunnel(rc.make_ack(cmd_id, seq, ok, note))
        self.send_status()

    def _cleanup_stale_mission(self, port: Optional[int] = 14552) -> Tuple[bool, str]:
        """Clean up orphaned flight tmux session / scripts holding UDP port (e.g. 14552)."""
        if os.name != "posix":
            return False, ""
        had_work = False

        # 1. Kill any leftover 'flight' tmux session and its pane descendants
        res = subprocess.run(
            ["tmux", "list-panes", "-t", "flight", "-F", "#{pane_pid}"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            had_work = True
            for line in res.stdout.splitlines():
                tok = line.strip()
                if tok.isdigit():
                    _terminate_pids(
                        _descendant_pids(int(tok), include_root=True),
                        sigint_wait=1.0,
                        sigterm_wait=1.0,
                    )
            subprocess.run(
                ["tmux", "kill-session", "-t", "flight"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        # 2. Terminate orphaned python flight scripts if present or port is busy
        port_busy = port is not None and _is_udp_port_in_use(port)
        stale_pids = _find_stale_flight_pids()
        if stale_pids:
            had_work = True
            _terminate_pids(stale_pids, sigint_wait=2.0, sigterm_wait=1.5)

        if port is not None:
            deadline = time.time() + 1.0
            while time.time() < deadline and _is_udp_port_in_use(port):
                time.sleep(0.1)
            if _is_udp_port_in_use(port):
                return False, f"UDP port {port} busy (stop autonomy.service)"

        if had_work or port_busy:
            return True, f"Cleaned stale flight process (port {port or 'free'} free)"
        return False, ""

    def _ensure_mission_port_free(self, port: Optional[int]) -> Tuple[bool, str]:
        """Verify mission UDP port is free before launch, cleaning orphans if needed."""
        if port is None:
            return True, ""
        if not _is_udp_port_in_use(port):
            return True, ""
        print(f"[bridge] UDP port {port} is busy; attempting stale flight cleanup...")
        _, note = self._cleanup_stale_mission(port)
        if _is_udp_port_in_use(port):
            return False, note or f"UDP port {port} busy (stop autonomy.service)"
        return True, ""

    def _build_start_cmd(
        self,
        cmd_id: int,
        flags: int,
        arg: str,
        base_cmd: list[str],
        spec: list,
        fallback_cmd: list[str],
        legacy_arg_key: Optional[str] = None,
        allowed_scripts: Optional[Tuple[str, ...]] = None,
        script_dir: Optional[str] = None,
        spec_resolver: Optional[Callable[[str], list]] = None,
    ) -> list[str]:
        """Resolve dynamic CLI flags from staged/inline JSON or fall back to defaults."""
        args_dict: Optional[dict] = None
        if flags & rc.FLAG_USE_STAGED_ARGS:
            args_dict = self.args_rx.pop_staged(cmd_id)
        elif arg.startswith("{"):
            try:
                loaded = json.loads(arg)
                if isinstance(loaded, dict):
                    args_dict = loaded
            except Exception:
                args_dict = None

        if args_dict is not None:
            resolved_base = list(base_cmd)
            active_spec = spec
            if allowed_scripts and "script" in args_dict:
                script_name = str(args_dict["script"]).strip()
                if script_name not in allowed_scripts:
                    raise ValueError(f"Unsupported mission script: {script_name!r}")
                if script_dir and not os.path.isfile(os.path.join(script_dir, script_name)):
                    raise ValueError(f"Missing {script_name} in {script_dir}")
                for i, token in enumerate(resolved_base):
                    if token in allowed_scripts:
                        resolved_base[i] = script_name
                        break
                if spec_resolver is not None:
                    active_spec = spec_resolver(script_name)
            return resolved_base + rc.build_flag_args(
                active_spec, args_dict, path_resolver=self._resolve_mission_file
            )

        cmd = list(fallback_cmd)
        if arg and legacy_arg_key and legacy_arg_key in cmd:
            idx = cmd.index(legacy_arg_key)
            cmd[idx + 1] = self._resolve_kml_path(arg)
        return cmd

    def _heartbeat_and_status_loop(self) -> None:
        while self._running:
            with self._tx_lock:
                self.master.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0,
                    0,
                    0,
                )
            self.send_status()
            time.sleep(1.0)

    def _log_sender_loop(self) -> None:
        while self._running:
            try:
                target_id, line = self._log_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            payload = rc.make_log(target_id, line, seq=self._next_seq())
            self.send_tunnel(payload)
            # Rate limit to ~12 log lines/sec so we don't saturate ESP-NOW
            time.sleep(0.08)

    def _poll_local_survivors(self) -> None:
        """Query pi_scout_runner UDP control server for newly confirmed survivors."""
        ctrl_port = 14560
        cmd = self.scout._active_cmd
        if "--ctrl-port" in cmd:
            idx = cmd.index("--ctrl-port")
            if idx + 1 < len(cmd):
                try:
                    ctrl_port = int(cmd[idx + 1])
                except ValueError:
                    pass
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.25)
        try:
            sock.sendto(json.dumps({"cmd": "status"}).encode("utf-8"), ("127.0.0.1", ctrl_port))
            data, _ = sock.recvfrom(16384)
            reply = json.loads(data.decode("utf-8"))
        except Exception:
            return
        finally:
            sock.close()

        raw_all = reply.get("all_survivors")
        if not isinstance(raw_all, list):
            return
        with self._survivor_lock:
            for item in raw_all:
                if not isinstance(item, dict):
                    continue
                try:
                    sid = int(item["id"])
                    lat = float(item["lat"])
                    lon = float(item["lon"])
                    conf = float(item.get("conf", 0.0))
                except (KeyError, TypeError, ValueError):
                    continue
                self._survivors_by_id[sid] = {
                    "id": sid,
                    "lat": lat,
                    "lon": lon,
                    "conf": conf,
                }

    def _survivor_relay_loop(self) -> None:
        """Reliably stream confirmed survivors to Ground Station until ACKed."""
        while self._running:
            if self.scout.is_running():
                self._poll_local_survivors()

            now = time.monotonic()
            to_send: list[Dict[str, Any]] = []
            with self._survivor_lock:
                for sid in sorted(self._survivors_by_id):
                    if sid in self._acked_survivors:
                        continue
                    last_tx = self._last_survivor_tx.get(sid, 0.0)
                    if now - last_tx >= 1.0:
                        to_send.append(dict(self._survivors_by_id[sid]))
                        self._last_survivor_tx[sid] = now
                    if len(to_send) >= 4:
                        break

            for item in to_send:
                payload = rc.make_survivor(
                    survivor_id=item["id"],
                    lat=item["lat"],
                    lon=item["lon"],
                    conf=item.get("conf", 0.0),
                    seq=self._next_seq(),
                )
                self.send_tunnel(payload)
                time.sleep(0.06)

            time.sleep(0.4)

    def run(self) -> None:
        def _handle_sigterm(_signum, _frame) -> None:
            self._running = False

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)

        print(f"[bridge] Listening on {self.conn_str} (base_dir={self.base_dir}, sysid={self.sysid})")
        threading.Thread(target=self._heartbeat_and_status_loop, daemon=True).start()
        threading.Thread(target=self._log_sender_loop, daemon=True).start()
        threading.Thread(target=self._survivor_relay_loop, daemon=True).start()

        try:
            while self._running:
                msg = self.master.recv_match(blocking=True, timeout=0.5)
                if msg is None:
                    continue
                mtype = msg.get_type()
                if mtype == "HEARTBEAT" and self._fixed_sysid is None:
                    if (
                        msg.get_srcComponent() == rc.COMP_AUTOPILOT
                        and getattr(msg, "type", None)
                        not in (
                            mavutil.mavlink.MAV_TYPE_GCS,
                            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                        )
                    ):
                        det_sys = int(msg.get_srcSystem() or 1)
                        if det_sys != self.sysid:
                            self.sysid = det_sys
                            self.master.mav.srcSystem = det_sys
                            self.master.source_system = det_sys
                            print(f"[bridge] Auto-detected Pixhawk SysID={self.sysid}")
                elif mtype == "TUNNEL" and msg.payload_type == rc.TUNNEL_PAYLOAD_TYPE:
                    tsys = int(getattr(msg, "target_system", 0))
                    tcomp = int(getattr(msg, "target_component", 0))
                    if tsys not in (0, self.sysid):
                        continue
                    if tcomp not in (0, rc.COMP_PI_BRIDGE):
                        continue
                    self._handle_tunnel(bytes(msg.payload[: msg.payload_length]))
        except KeyboardInterrupt:
            print("\n[bridge] Shutting down...")
        finally:
            self._running = False
            signal.signal(signal.SIGTERM, prev_sigterm)
            if self.mission.is_running():
                self.mission.stop()
            self._cleanup_stale_mission(14552)
            if self.scout.is_running():
                self.scout.stop()


def main() -> None:
    default_base = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    )
    parser = argparse.ArgumentParser(description="Pi Remote Command Bridge")
    parser.add_argument(
        "--conn",
        default="udpin:127.0.0.1:14553",
        help="pymavlink connection to mavlink-router (default udpin:127.0.0.1:14553)",
    )
    parser.add_argument(
        "--base-dir",
        default=default_base,
        help=f"Repo root on the Pi (default: {default_base})",
    )
    parser.add_argument(
        "--tmux",
        action="store_true",
        help="Launch scout ('video') and mission ('flight') inside tmux sessions",
    )
    parser.add_argument(
        "--sysid",
        default="auto",
        help="MAVLink System ID for this Pi Bridge ('auto' detects from local Pixhawk HEARTBEAT, or integer e.g. 1/2/3)",
    )
    args = parser.parse_args()
    fixed_sysid = None if str(args.sysid).strip().lower() == "auto" else int(args.sysid)
    PiCommandBridge(args.conn, args.base_dir, use_tmux=args.tmux, sysid=fixed_sysid).run()


if __name__ == "__main__":
    main()
