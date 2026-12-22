#!/usr/bin/env python3
"""Ground Station 2-Button Launcher & COM-to-UDP Splitter for Mission Planner.

Opens the Ground ESP32 (DroneBridge) USB COM port once, forwards all MAVLink
traffic to Mission Planner on UDP 127.0.0.1:14550, and provides a 2-button GUI
to start/stop pi_scout_runner.py and saketh.py on the Raspberry Pi while
streaming their live console output back over MAVLink 2 TUNNEL frames.
"""

from __future__ import annotations

import json
import math
import os
import queue
import socket
import sys
import threading
import time
import tkinter as tk
import zlib
from tkinter import filedialog, scrolledtext, ttk
from typing import Any, Callable, Dict, Optional, Tuple, Union

import serial
import serial.tools.list_ports
from pymavlink.dialects.v20 import ardupilotmega as mavlink2

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

try:
    from PIL import Image, ImageTk  # type: ignore
except ImportError:
    Image = None  # type: ignore
    ImageTk = None  # type: ignore

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import remote_cmd_codec as rc  # noqa: E402


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two lat/lon points."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _drain_mavlink_frames(buf: bytearray, force_flush: bool = False) -> list[bytes]:
    """Extract complete MAVLink v1/v2 packets from a serial byte buffer.

    Non-MAVLink leading bytes are flushed immediately. Incomplete frames wait
    for remaining bytes unless ``force_flush`` is True (stall timeout) or the
    buffer grows abnormally large.
    """
    frames: list[bytes] = []
    while buf:
        magic = buf[0]
        if magic not in (0xFD, 0xFE):
            idx_v2 = buf.find(0xFD)
            idx_v1 = buf.find(0xFE)
            candidates = [i for i in (idx_v2, idx_v1) if i != -1]
            if not candidates:
                frames.append(bytes(buf))
                buf.clear()
                break
            cut = min(candidates)
            frames.append(bytes(buf[:cut]))
            del buf[:cut]
            continue

        if magic == 0xFD:
            if len(buf) < 10:
                if force_flush:
                    frames.append(bytes(buf[:1]))
                    del buf[:1]
                    force_flush = False
                    continue
                break
            payload_len = buf[1]
            incompat = buf[2]
            sig_len = 13 if (incompat & 0x01) else 0
            frame_len = 12 + payload_len + sig_len
        else:
            if len(buf) < 6:
                if force_flush:
                    frames.append(bytes(buf[:1]))
                    del buf[:1]
                    force_flush = False
                    continue
                break
            payload_len = buf[1]
            frame_len = 8 + payload_len

        if len(buf) < frame_len:
            if force_flush or len(buf) > 1024:
                frames.append(bytes(buf[:1]))
                del buf[:1]
                force_flush = False
                continue
            break

        frames.append(bytes(buf[:frame_len]))
        del buf[:frame_len]
    return frames


class SerialMavlinkBridge:
    """Bridges Ground ESP32 COM port <-> Mission Planner UDP & TUNNEL codec."""

    UDP_MODE_PUSH = "udp_push"  # Launcher pushes to 127.0.0.1:<port> (MP uses UDP)
    UDP_MODE_HOST = "udp_host"  # Launcher binds 0.0.0.0:<port> (MP uses UDPCI)

    def __init__(
        self,
        port: str,
        baud: int,
        mp_udp_port: int,
        on_event: Callable[[Dict[str, Any]], None],
        udp_mode: str = UDP_MODE_PUSH,
    ) -> None:
        self.port = port
        self.baud = baud
        self.mp_udp_port = mp_udp_port
        self.udp_mode = udp_mode
        self._on_event = on_event

        self._ser: Optional[serial.Serial] = None
        self._udp: Optional[socket.socket] = None
        self._mp_target: Optional[Tuple[str, int]] = None
        self._tx_lock = threading.Lock()
        self._running = False

        self._mav_tx = mavlink2.MAVLink(None, srcSystem=255, srcComponent=190)
        self._mav_rx = mavlink2.MAVLink(None)
        self._pi_sysid: Optional[int] = None
        self._fc_sysid: Optional[int] = None
        self._seq = 0
        self._pending_acks: Dict[int, Dict[str, Any]] = {}
        self._rx_parse_queue: "queue.Queue[bytes]" = queue.Queue(maxsize=512)
        self._ser_rx_bytes = 0
        self._ser_tx_bytes = 0
        self._udp_rx_bytes = 0
        self._udp_tx_bytes = 0
        self._home_lat: Optional[float] = None
        self._home_lon: Optional[float] = None
        self._cur_lat: Optional[float] = None
        self._cur_lon: Optional[float] = None
        self._tlm: Dict[str, Optional[float]] = {
            "alt": None,
            "groundspeed": None,
            "dist_wp": None,
            "yaw": None,
            "vspeed": None,
            "dist_mav": None,
        }

    def start(self) -> None:
        if self.udp_mode == self.UDP_MODE_HOST and self.mp_udp_port <= 0:
            raise ValueError("MP UDP port must be > 0 in UDPCI Host mode")

        self._ser = serial.Serial(self.port, self.baud, timeout=0.01, write_timeout=1.0)
        try:
            self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            # Prevent Windows ICMP Port Unreachable (WSAECONNRESET / 10054) from
            # poisoning recvfrom() when Mission Planner connects after the launcher.
            if hasattr(socket, "SIO_UDP_CONNRESET"):
                try:
                    self._udp.ioctl(socket.SIO_UDP_CONNRESET, False)
                except Exception:
                    pass
            if self.udp_mode == self.UDP_MODE_HOST:
                self._udp.bind(("0.0.0.0", self.mp_udp_port))
                self._mp_target = None
            else:
                self._udp.bind(("127.0.0.1", 0))
                self._mp_target = (
                    ("127.0.0.1", self.mp_udp_port) if self.mp_udp_port > 0 else None
                )
            self._udp.settimeout(0.2)
        except Exception:
            if self._udp is not None:
                try:
                    self._udp.close()
                except Exception:
                    pass
                self._udp = None
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
            raise

        self._running = True

        threading.Thread(target=self._serial_rx_loop, daemon=True).start()
        threading.Thread(target=self._mav_parse_loop, daemon=True).start()
        threading.Thread(target=self._udp_rx_loop, daemon=True).start()
        threading.Thread(target=self._stats_loop, daemon=True).start()

    def stop(self) -> None:
        self._running = False
        if self._udp is not None:
            try:
                self._udp.close()
            except Exception:
                pass
            self._udp = None
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def _write_serial(self, data: bytes) -> None:
        if not self._ser or not self._running:
            return
        with self._tx_lock:
            try:
                self._ser.write(data)
                self._ser_tx_bytes += len(data)
            except Exception as exc:
                self._on_event({"kind": "error", "text": f"Serial write error: {exc}"})

    def _serial_rx_loop(self) -> None:
        assert self._ser is not None
        assert self._udp is not None
        rx_buf = bytearray()
        last_rx_ts = time.monotonic()

        while self._running:
            try:
                waiting = self._ser.in_waiting
                chunk = self._ser.read(min(waiting, 4096) if waiting > 0 else 1)
                if chunk and self._ser.in_waiting > 0:
                    chunk += self._ser.read(min(self._ser.in_waiting, 4096))
            except Exception as exc:
                if self._running:
                    self._on_event({"kind": "error", "text": f"Serial read error: {exc}"})
                break

            now = time.monotonic()
            if chunk:
                self._ser_rx_bytes += len(chunk)
                rx_buf.extend(chunk)
                last_rx_ts = now

                # Offload MAVLink parsing so UI telemetry never stalls Mission Planner
                if self._rx_parse_queue.full():
                    try:
                        self._rx_parse_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self._rx_parse_queue.put_nowait(chunk)
                except queue.Full:
                    pass

            if rx_buf:
                stalled = (now - last_rx_ts) >= 0.04
                frames = _drain_mavlink_frames(rx_buf, force_flush=stalled)
                if frames:
                    last_rx_ts = now
                    target = self._mp_target
                    if target is not None:
                        for pkt in frames:
                            try:
                                sent = self._udp.sendto(pkt, target)
                                self._udp_tx_bytes += sent
                            except OSError:
                                pass

    def _mav_parse_loop(self) -> None:
        while self._running:
            try:
                chunk = self._rx_parse_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                msgs = self._mav_rx.parse_buffer(chunk)
            except Exception:
                continue
            if not msgs:
                continue
            for msg in msgs:
                self._handle_mavlink_msg(msg)

    def _stats_loop(self) -> None:
        while self._running:
            self._on_event({
                "kind": "stats",
                "ser_rx": self._ser_rx_bytes,
                "ser_tx": self._ser_tx_bytes,
                "udp_rx": self._udp_rx_bytes,
                "udp_tx": self._udp_tx_bytes,
            })
            time.sleep(0.5)

    def _udp_rx_loop(self) -> None:
        assert self._udp is not None
        while self._running:
            try:
                data, addr = self._udp.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError as exc:
                if not self._running:
                    break
                # Ignore Windows ICMP Port Unreachable resets so MP can connect anytime
                if isinstance(exc, ConnectionResetError) or getattr(exc, "winerror", None) in (10052, 10053, 10054):
                    continue
                self._on_event({"kind": "error", "text": f"UDP rx error: {exc}"})
                break
            if data:
                if self.udp_mode == self.UDP_MODE_HOST and self._mp_target != addr:
                    self._mp_target = addr
                    self._on_event({
                        "kind": "info",
                        "text": f"Mission Planner UDPCI client connected from {addr[0]}:{addr[1]}",
                    })
                self._udp_rx_bytes += len(data)
                self._write_serial(data)

    def _handle_mavlink_msg(self, msg: Any) -> None:
        mtype = msg.get_type()
        if mtype == "HEARTBEAT":
            src_comp = msg.get_srcComponent()
            src_sys = int(msg.get_srcSystem() or 0)
            if src_comp == rc.COMP_PI_BRIDGE:
                if src_sys > 0:
                    self._pi_sysid = src_sys
                self._on_event({"kind": "pi_hb", "ts": time.time(), "sysid": src_sys})
            elif src_comp == rc.COMP_AUTOPILOT:
                if src_sys > 0:
                    self._fc_sysid = src_sys
                self._on_event({"kind": "fc_hb", "ts": time.time(), "sysid": src_sys})
            return

        if mtype == "GLOBAL_POSITION_INT":
            self._tlm["alt"] = msg.relative_alt / 1000.0
            self._cur_lat = msg.lat / 1e7
            self._cur_lon = msg.lon / 1e7
            if self._home_lat is not None and self._home_lon is not None:
                self._tlm["dist_mav"] = _haversine_m(
                    self._home_lat, self._home_lon, self._cur_lat, self._cur_lon
                )
            self._on_event({"kind": "tlm", "data": dict(self._tlm)})
            return

        if mtype == "HOME_POSITION":
            self._home_lat = msg.latitude / 1e7
            self._home_lon = msg.longitude / 1e7
            if self._cur_lat is not None and self._cur_lon is not None:
                self._tlm["dist_mav"] = _haversine_m(
                    self._home_lat, self._home_lon, self._cur_lat, self._cur_lon
                )
                self._on_event({"kind": "tlm", "data": dict(self._tlm)})
            return

        if mtype == "VFR_HUD":
            self._tlm["groundspeed"] = float(msg.groundspeed)
            self._tlm["vspeed"] = float(msg.climb)
            if self._tlm["alt"] is None:
                self._tlm["alt"] = float(msg.alt)
            if self._tlm["yaw"] is None:
                self._tlm["yaw"] = float(msg.heading) % 360.0
            self._on_event({"kind": "tlm", "data": dict(self._tlm)})
            return

        if mtype == "ATTITUDE":
            self._tlm["yaw"] = math.degrees(msg.yaw) % 360.0
            self._on_event({"kind": "tlm", "data": dict(self._tlm)})
            return

        if mtype == "NAV_CONTROLLER_OUTPUT":
            self._tlm["dist_wp"] = float(msg.wp_dist)
            self._on_event({"kind": "tlm", "data": dict(self._tlm)})
            return

        if mtype == "STATUSTEXT":
            raw_text = msg.text
            if isinstance(raw_text, bytes):
                raw_text = raw_text.decode("utf-8", errors="replace")
            clean_text = str(raw_text).rstrip("\x00").strip()
            if clean_text:
                ts_str = time.strftime("%d-%m-%Y %H:%M:%S")
                self._on_event({"kind": "statustext", "text": f"{ts_str} : {clean_text}"})
            return

        if mtype == "TUNNEL" and msg.payload_type == rc.TUNNEL_PAYLOAD_TYPE:
            payload = bytes(msg.payload[: msg.payload_length])
            frame = rc.unpack_frame(payload)
            if not frame:
                return
            ftype = frame["type"]
            body = frame["body"]

            if ftype == rc.MSG_STATUS:
                status = rc.parse_status(body)
                if status:
                    self._on_event({"kind": "status", "data": status})
            elif ftype == rc.MSG_LOG:
                log_entry = rc.parse_log(body)
                if log_entry:
                    self._on_event({"kind": "log", "data": log_entry})
            elif ftype == rc.MSG_ACK:
                ack = rc.parse_ack(body)
                if ack:
                    entry = self._pending_acks.get(frame["seq"])
                    if entry:
                        entry["ack"] = ack
                        entry["ev"].set()
                    self._on_event({"kind": "ack", "data": ack})

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFF
        return self._seq

    def _pack_tunnel(self, payload: bytes) -> bytes:
        padded = list(payload[: rc.TUNNEL_MAX_PAYLOAD])
        if len(padded) < rc.TUNNEL_MAX_PAYLOAD:
            padded.extend([0] * (rc.TUNNEL_MAX_PAYLOAD - len(padded)))
        target_sys = self._pi_sysid or self._fc_sysid or 1
        return self._mav_tx.tunnel_encode(
            target_sys,
            rc.COMP_PI_BRIDGE,
            rc.TUNNEL_PAYLOAD_TYPE,
            len(payload),
            padded,
        ).pack(self._mav_tx)

    def _send_tunnel_and_wait(
        self,
        payload: bytes,
        seq: int,
        label: str,
        retries: int = 3,
        timeout: float = 0.7,
    ) -> Tuple[bool, str]:
        pkt = self._pack_tunnel(payload)
        ev = threading.Event()
        entry: Dict[str, Any] = {"ev": ev, "ack": None}
        self._pending_acks[seq] = entry
        try:
            for attempt in range(retries):
                if not self._running:
                    return False, "Disconnected"
                self._write_serial(pkt)
                if ev.wait(timeout=timeout):
                    ack = entry.get("ack") or {}
                    return bool(ack.get("ok", False)), str(ack.get("note", ""))
                if attempt < retries - 1:
                    self._on_event({
                        "kind": "info",
                        "text": f"Retrying {label} ({attempt + 2}/{retries})...",
                    })
            return False, f"No ACK from Pi Bridge for {label}"
        finally:
            self._pending_acks.pop(seq, None)

    def send_command(
        self,
        cmd_id: int,
        args_dict: Optional[Dict[str, Any]] = None,
        flags: int = 0,
    ) -> None:
        """Send a TUNNEL command (with optional JSON CLI args) in the background."""

        def _worker() -> None:
            label = rc.CMD_NAMES.get(cmd_id, str(cmd_id))
            if args_dict is None:
                seq = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    rc.make_cmd_ex(cmd_id, seq, flags=flags), seq, label
                )
                if not ok:
                    self._on_event({"kind": "error", "text": note})
                return

            json_str = json.dumps(args_dict, separators=(",", ":"))
            json_bytes = json_str.encode("utf-8")
            if len(json_bytes) <= rc.MAX_BODY_SIZE - 1:
                seq = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    rc.make_cmd_ex(cmd_id, seq, flags=flags, arg_text=json_str),
                    seq,
                    label,
                )
                if not ok:
                    self._on_event({"kind": "error", "text": note})
                return

            # Multi-frame compressed args transfer when >123 bytes
            crc = zlib.crc32(json_bytes) & 0xFFFFFFFF
            compressed = zlib.compress(json_bytes, level=9)
            chunks = [
                compressed[i : i + rc.MAX_BODY_SIZE]
                for i in range(0, len(compressed), rc.MAX_BODY_SIZE)
            ]
            meta_seq = self._next_seq()
            ok, note = self._send_tunnel_and_wait(
                rc.make_args_meta(cmd_id, len(chunks), crc, seq=meta_seq),
                meta_seq,
                f"{label} ARGS_META",
            )
            if not ok:
                self._on_event({"kind": "error", "text": note})
                return

            for idx, chunk in enumerate(chunks):
                c_seq = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    rc.make_args_chunk(idx, chunk, seq=c_seq),
                    c_seq,
                    f"{label} ARGS {idx + 1}/{len(chunks)}",
                )
                if not ok:
                    self._on_event({"kind": "error", "text": note})
                    return

            seq = self._next_seq()
            ok, note = self._send_tunnel_and_wait(
                rc.make_cmd_ex(cmd_id, seq, flags=flags | rc.FLAG_USE_STAGED_ARGS),
                seq,
                label,
            )
            if not ok:
                self._on_event({"kind": "error", "text": note})

        threading.Thread(target=_worker, daemon=True).start()

    def upload_kml(self, file_path: str) -> None:
        """Compress and upload a .kml file to /home/sarx/Desktop/sgc/pi_scripts on the Pi."""

        def _worker() -> None:
            filename = os.path.basename(file_path)
            try:
                with open(file_path, "rb") as f:
                    raw = f.read()
            except Exception as exc:
                self._on_event({"kind": "kml_done", "ok": False, "note": f"Read failed: {exc}", "filename": filename})
                return

            crc = zlib.crc32(raw) & 0xFFFFFFFF
            compressed = zlib.compress(raw, level=9)
            chunks = [
                compressed[i : i + rc.MAX_BODY_SIZE]
                for i in range(0, len(compressed), rc.MAX_BODY_SIZE)
            ] or [b""]

            self._on_event({"kind": "info", "text": f"Uploading {filename} ({len(chunks)} chunks)..."})
            meta_seq = self._next_seq()
            ok, note = self._send_tunnel_and_wait(
                rc.make_kml_meta(filename, len(chunks), crc, seq=meta_seq),
                meta_seq,
                f"KML_META ({filename})",
                retries=4,
                timeout=0.9,
            )
            if not ok:
                self._on_event({"kind": "kml_done", "ok": False, "note": note, "filename": filename})
                return

            for idx, chunk in enumerate(chunks):
                c_seq = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    rc.make_kml_chunk(idx, chunk, seq=c_seq),
                    c_seq,
                    f"KML {idx + 1}/{len(chunks)}",
                    retries=4,
                    timeout=0.9,
                )
                if not ok:
                    self._on_event({"kind": "kml_done", "ok": False, "note": note, "filename": filename})
                    return
                self._on_event({
                    "kind": "info",
                    "text": f"Uploading {filename}: {idx + 1}/{len(chunks)} chunks",
                })

            self._on_event({"kind": "kml_done", "ok": True, "note": note, "filename": filename})

        threading.Thread(target=_worker, daemon=True).start()


class FlagEditorDialog(tk.Toplevel):
    """Scrollable modal dialog to edit CLI flags; Apply/Cancel stay pinned at bottom."""

    def __init__(
        self,
        parent: tk.Tk,
        title: str,
        spec: list,
        current_values: Dict[str, Any],
        on_apply: Callable[[Dict[str, Any]], None],
    ) -> None:
        super().__init__(parent)
        self.title(title)
        self.resizable(True, True)
        self.transient(parent)
        self.grab_set()
        self._spec = spec
        self._on_apply = on_apply
        self._rows: Dict[str, Tuple[tk.BooleanVar, tk.StringVar, str]] = {}

        outer = ttk.Frame(self, padding=10)
        outer.pack(fill="both", expand=True)

        ttk.Label(
            outer,
            text="Only checked flags with non-empty values are passed to the Pi script.",
            foreground="#555555",
        ).pack(anchor="w", pady=(0, 6))

        # Fixed bottom button bar (packed before canvas so it is never pushed off-screen)
        btns = ttk.Frame(outer)
        btns.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(btns, text="Apply", command=self._apply).pack(side="right")

        # Scrollable container for flag rows
        list_wrap = ttk.Frame(outer)
        list_wrap.pack(fill="both", expand=True)

        canvas = tk.Canvas(list_wrap, highlightthickness=0)
        vscroll = ttk.Scrollbar(list_wrap, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        body = ttk.Frame(canvas, padding=(0, 2, 8, 2))
        win_id = canvas.create_window((0, 0), window=body, anchor="nw")

        def _on_body_configure(_event: Any) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def _on_canvas_configure(event: Any) -> None:
            canvas.itemconfigure(win_id, width=max(event.width, body.winfo_reqwidth()))

        body.bind("<Configure>", _on_body_configure)
        canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event: Any) -> None:
            if not canvas.winfo_exists():
                return
            delta = -1 * int(event.delta / 120) if getattr(event, "delta", 0) else 0
            if delta == 0 and getattr(event, "num", None) in (4, 5):
                delta = -1 if event.num == 4 else 1
            if delta != 0:
                canvas.yview_scroll(delta, "units")

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))
        self.bind("<Destroy>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        for r_idx, (flag, kind, _def_en, def_val, help_txt) in enumerate(spec):
            is_set = flag in current_values and current_values[flag] is not None
            en_var = tk.BooleanVar(value=is_set)
            val_str = str(current_values[flag]) if is_set else str(def_val)
            val_var = tk.StringVar(value=val_str)

            chk = ttk.Checkbutton(body, text=flag, variable=en_var)
            chk.grid(row=r_idx, column=0, sticky="w", padx=(0, 8), pady=2)

            if kind == "bool":
                ttk.Label(body, text="(boolean flag)", foreground="#666666").grid(
                    row=r_idx, column=1, sticky="w", padx=(0, 8), pady=2
                )
            else:
                ent = ttk.Entry(body, textvariable=val_var, width=26)
                ent.grid(row=r_idx, column=1, sticky="w", padx=(0, 8), pady=2)

            ttk.Label(body, text=help_txt, foreground="#555555").grid(
                row=r_idx, column=2, sticky="w", pady=2
            )
            self._rows[flag] = (en_var, val_var, kind)

        self.update_idletasks()
        req_w = body.winfo_reqwidth() + vscroll.winfo_reqwidth() + 36
        req_h = body.winfo_reqheight() + 95
        max_w = int(self.winfo_screenwidth() * 0.90)
        max_h = int(self.winfo_screenheight() * 0.78)
        win_w = min(max(req_w, 580), max_w)
        win_h = min(max(req_h, 240), max_h)
        pos_x = max(20, (self.winfo_screenwidth() - win_w) // 2)
        pos_y = max(20, (self.winfo_screenheight() - win_h) // 2)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(520, 220)

    def _apply(self) -> None:
        out: Dict[str, Any] = {}
        for flag, (en_var, val_var, kind) in self._rows.items():
            if not en_var.get():
                continue
            if kind == "bool":
                out[flag] = True
                continue
            text = val_var.get().strip()
            if text == "":
                continue
            out[flag] = text
        self._on_apply(out)
        self.destroy()


def _video_deps_available() -> bool:
    return cv2 is not None and Image is not None and ImageTk is not None


def _parse_video_source(raw: str) -> Union[int, str]:
    text = raw.strip()
    if not text:
        return 0
    # Accept formatted scan entries such as "1 (720x480)"
    first_token = text.split()[0]
    if first_token.isdigit() and (len(text) == len(first_token) or text[len(first_token)] == " "):
        return int(first_token)
    if text.isdigit():
        return int(text)
    return text


def _open_cv_capture(source: Union[int, str], backend: str) -> Any:
    assert cv2 is not None
    if isinstance(source, int) and sys.platform == "win32" and backend == "dshow":
        return cv2.VideoCapture(source, cv2.CAP_DSHOW)
    return cv2.VideoCapture(source)


class VideoCaptureWorker:
    """Zero-lag background reader for USB FPV receivers (UVC/DirectShow) or streams."""

    def __init__(
        self,
        source: Union[int, str],
        backend: str = "dshow",
        width: int = 0,
        height: int = 0,
    ) -> None:
        self.source = source
        self.backend = backend
        self.req_width = width
        self.req_height = height

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_bgr: Any = None
        self._frame_seq = 0
        self._fps = 0.0
        self._res = (0, 0)
        self._status = "Opening video source..."
        self._status_color = "#9a6700"

    def start(self) -> None:
        if not _video_deps_available():
            raise RuntimeError("opencv-python and pillow are required for video preview")
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def get_snapshot(self, last_seq: int) -> Tuple[int, Any, float, Tuple[int, int], str, str]:
        with self._lock:
            frame = None
            if self._frame_seq != last_seq and self._latest_bgr is not None:
                frame = self._latest_bgr.copy()
            return (
                self._frame_seq,
                frame,
                self._fps,
                self._res,
                self._status,
                self._status_color,
            )

    def get_latest_bgr(self) -> Any:
        with self._lock:
            return None if self._latest_bgr is None else self._latest_bgr.copy()

    def _set_status(self, text: str, color: str) -> None:
        with self._lock:
            self._status = text
            self._status_color = color

    def _run(self) -> None:
        assert cv2 is not None
        cap = None
        try:
            cap = _open_cv_capture(self.source, self.backend)
            if not cap or not cap.isOpened():
                self._set_status(f"Cannot open source {self.source!r}", "#cf222e")
                return

            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if self.req_width > 0 and self.req_height > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.req_width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.req_height))

            self._set_status("Waiting for video signal...", "#9a6700")
            fail_count = 0
            fps_t0 = time.monotonic()
            fps_frames = 0
            fps_est = 0.0

            while self._running:
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    fail_count += 1
                    if fail_count >= 25:
                        self._set_status("No signal (check VTX / USB receiver)", "#9a6700")
                    time.sleep(0.03)
                    continue

                fail_count = 0
                fps_frames += 1
                now = time.monotonic()
                dt = now - fps_t0
                if dt >= 1.0:
                    fps_est = fps_frames / dt
                    fps_frames = 0
                    fps_t0 = now

                h, w = frame.shape[:2]
                with self._lock:
                    self._latest_bgr = frame
                    self._frame_seq += 1
                    self._res = (w, h)
                    if fps_est > 0.0:
                        self._fps = fps_est
                    fps_txt = f"{self._fps:.1f} fps" if self._fps > 0 else "receiving"
                    self._status = f"LIVE {w}x{h} @ {fps_txt}"
                    self._status_color = "#1a7f37"
        except Exception as exc:
            self._set_status(f"Video error: {exc}", "#cf222e")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if not self._running:
                self._set_status("Stopped", "#555555")


class GroundLauncherApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SARX Drone — Ground Station Launcher")
        self.root.geometry("1340x860")
        self.root.minsize(1020, 720)

        self.bridge: Optional[SerialMavlinkBridge] = None
        self.events: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._last_pi_hb = 0.0
        self._last_fc_hb = 0.0
        self._latest_tlm: Dict[str, Optional[float]] = {}

        self._video_worker: Optional[VideoCaptureWorker] = None
        self._video_last_seq = 0
        self._video_photo: Any = None
        self._video_popout: Optional[tk.Toplevel] = None
        self._video_popout_label: Optional[tk.Label] = None
        self._scanning_cams = False

        # Active flag dicts: only keys present here are emitted (unset flags are omitted)
        self._scout_flags: Dict[str, Any] = {
            flag: val for flag, _k, en, val, _h in rc.SCOUT_FLAG_SPEC if en and val != ""
        }
        self._mission_flags_by_script: Dict[str, Dict[str, Any]] = {
            script: {
                flag: val
                for flag, _k, en, val, _h in rc.get_mission_flag_spec(script)
                if en and val != ""
            }
            for script in rc.MISSION_SCRIPTS
        }
        self._mission_flags: Dict[str, Any] = self._mission_flags_by_script[
            rc.DEFAULT_MISSION_SCRIPT
        ]

        self._build_ui()
        self._refresh_ports()
        self._update_cmd_previews()
        self.root.after(100, self._poll_events)
        self.root.after(150, self._poll_video)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        # --- Connection bar ---
        conn_frame = ttk.LabelFrame(self.root, text="Ground ESP32 Connection (DroneBridge)")
        conn_frame.pack(fill="x", **pad)

        ttk.Label(conn_frame, text="COM Port:").grid(row=0, column=0, padx=5, pady=6)
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(conn_frame, textvariable=self.port_var, width=22, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=4, pady=6)

        ttk.Button(conn_frame, text="Refresh", command=self._refresh_ports).grid(row=0, column=2, padx=4, pady=6)

        ttk.Label(conn_frame, text="Baud:").grid(row=0, column=3, padx=(10, 4), pady=6)
        self.baud_var = tk.StringVar(value="115200")
        ttk.Entry(conn_frame, textvariable=self.baud_var, width=8).grid(row=0, column=4, padx=4, pady=6)

        ttk.Label(conn_frame, text="MP UDP Port:").grid(row=0, column=5, padx=(10, 4), pady=6)
        self.mp_port_var = tk.StringVar(value="14550")
        self.mp_port_var.trace_add("write", lambda *_: self._update_mp_hint())
        ttk.Entry(conn_frame, textvariable=self.mp_port_var, width=7).grid(row=0, column=6, padx=4, pady=6)

        ttk.Label(conn_frame, text="MP Mode:").grid(row=0, column=7, padx=(8, 4), pady=6)
        self.udp_mode_var = tk.StringVar(value="UDP (MP listens)")
        self.udp_mode_combo = ttk.Combobox(
            conn_frame,
            textvariable=self.udp_mode_var,
            values=["UDP (MP listens)", "UDPCI (Launcher hosts)"],
            width=21,
            state="readonly",
        )
        self.udp_mode_combo.grid(row=0, column=8, padx=4, pady=6)
        self.udp_mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_mp_hint())

        self.connect_btn = ttk.Button(conn_frame, text="Connect", command=self._toggle_connect)
        self.connect_btn.grid(row=0, column=9, padx=8, pady=6)

        # --- Link status bar ---
        link_frame = ttk.Frame(self.root)
        link_frame.pack(fill="x", padx=10, pady=(0, 4))

        self.fc_lbl = ttk.Label(link_frame, text="Pixhawk: Disconnected", foreground="gray")
        self.fc_lbl.pack(side="left", padx=(0, 16))

        self.pi_lbl = ttk.Label(link_frame, text="Pi Bridge (192): Offline", foreground="gray")
        self.pi_lbl.pack(side="left", padx=(0, 16))

        self.bridge_note_lbl = ttk.Label(link_frame, text="", foreground="#333333")
        self.bridge_note_lbl.pack(side="left", padx=(0, 16))

        self.io_stats_lbl = ttk.Label(link_frame, text="MP UDP: 0/0 B", foreground="#555555")
        self.io_stats_lbl.pack(side="right", padx=(12, 0))

        self.mp_hint_lbl = ttk.Label(
            link_frame,
            text="Mission Planner: UDP -> Port 14550",
            foreground="#555555",
        )
        self.mp_hint_lbl.pack(side="right")

        # --- Mission Planner Telemetry Strip ---
        tlm_frame = ttk.LabelFrame(self.root, text="Telemetry")
        tlm_frame.pack(fill="x", **pad)
        self._tlm_labels: Dict[str, ttk.Label] = {}
        tlm_specs = [
            ("alt", "Altitude (m)"),
            ("groundspeed", "GroundSpeed (m/s)"),
            ("dist_wp", "Dist to WP (m)"),
            ("yaw", "Yaw (deg)"),
            ("vspeed", "Vertical Speed (m/s)"),
            ("dist_mav", "DisttoMAV (m)"),
        ]
        for idx, (key, title) in enumerate(tlm_specs):
            tlm_frame.columnconfigure(idx, weight=1)
            cell = ttk.Frame(tlm_frame)
            cell.grid(row=0, column=idx, sticky="nsew", padx=6, pady=4)
            ttk.Label(cell, text=title, font=("Segoe UI", 8), foreground="#555555").pack()
            val_lbl = ttk.Label(cell, text="--", font=("Segoe UI", 13, "bold"))
            val_lbl.pack()
            self._tlm_labels[key] = val_lbl

        # --- Two script control cards ---
        ctrl_frame = ttk.Frame(self.root)
        ctrl_frame.pack(fill="x", **pad)
        ctrl_frame.columnconfigure(0, weight=1)
        ctrl_frame.columnconfigure(1, weight=1)

        # Card 1: Vision (pi_scout_runner.py)
        scout_card = ttk.LabelFrame(ctrl_frame, text="1. Vision Detection (pi_scout_runner.py)")
        scout_card.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        scout_top = ttk.Frame(scout_card)
        scout_top.pack(fill="x", padx=10, pady=(4, 2))
        self.scout_status_lbl = ttk.Label(scout_top, text="Status: UNKNOWN", font=("Segoe UI", 10, "bold"))
        self.scout_status_lbl.pack(side="left")
        ttk.Button(
            scout_top, text="Edit Flags...", command=self._edit_scout_flags
        ).pack(side="right")

        self.scout_preview_lbl = ttk.Label(
            scout_card, text="", font=("Consolas", 8), foreground="#555555", wraplength=500
        )
        self.scout_preview_lbl.pack(anchor="w", padx=10, pady=(0, 4))

        scout_btns = ttk.Frame(scout_card)
        scout_btns.pack(fill="x", padx=10, pady=(0, 6))
        self.start_scout_btn = ttk.Button(
            scout_btns, text="Start Vision", command=self._start_scout
        )
        self.start_scout_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.stop_scout_btn = ttk.Button(
            scout_btns, text="Stop Vision", command=lambda: self._send_cmd(rc.CMD_STOP_SCOUT)
        )
        self.stop_scout_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        # Card 2: Mission (saketh*.py)
        mission_card = ttk.LabelFrame(
            ctrl_frame,
            text="2. Mission (saketh.py / saketh2.py / saketh_detect_land.py / saketh_servo.py / saketh_person_servo.py)",
        )
        mission_card.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        mission_top = ttk.Frame(mission_card)
        mission_top.pack(fill="x", padx=10, pady=(4, 2))
        self.mission_status_lbl = ttk.Label(mission_top, text="Status: UNKNOWN", font=("Segoe UI", 10, "bold"))
        self.mission_status_lbl.pack(side="left")
        ttk.Button(
            mission_top, text="Edit All Flags...", command=self._edit_mission_flags
        ).pack(side="right")

        script_frame = ttk.Frame(mission_top)
        script_frame.pack(side="right", padx=(0, 8))
        ttk.Label(script_frame, text="Script:").pack(side="left", padx=(0, 4))
        self.mission_script_var = tk.StringVar(value=rc.DEFAULT_MISSION_SCRIPT)
        self.mission_script_combo = ttk.Combobox(
            script_frame,
            textvariable=self.mission_script_var,
            values=list(rc.MISSION_SCRIPTS),
            width=23,
            state="readonly",
        )
        self.mission_script_combo.pack(side="left")
        self.mission_script_combo.bind(
            "<<ComboboxSelected>>", lambda _e: self._on_mission_script_changed()
        )

        # Quick Mission Controls: --kml, Upload KML, --delay, --dry-run
        mission_opts = ttk.Frame(mission_card)
        mission_opts.pack(fill="x", padx=10, pady=(2, 4))

        ttk.Label(mission_opts, text="KML:").pack(side="left")
        self.kml_var = tk.StringVar(value=str(self._mission_flags.get("--kml", "")))
        self.kml_var.trace_add("write", lambda *_: self._on_quick_mission_change())
        ttk.Entry(mission_opts, textvariable=self.kml_var, width=20).pack(side="left", padx=(3, 4))

        self.upload_kml_btn = ttk.Button(
            mission_opts, text="Upload KML...", command=self._browse_and_upload_kml
        )
        self.upload_kml_btn.pack(side="left", padx=(0, 8))

        ttk.Label(mission_opts, text="Delay (s):").pack(side="left")
        self.delay_var = tk.StringVar(value=str(self._mission_flags.get("--delay", "")))
        self.delay_var.trace_add("write", lambda *_: self._on_quick_mission_change())
        ttk.Entry(mission_opts, textvariable=self.delay_var, width=5).pack(side="left", padx=(3, 8))

        self.dry_run_var = tk.BooleanVar(value=bool(self._mission_flags.get("--dry-run", False)))
        ttk.Checkbutton(
            mission_opts,
            text="Dry Run (--dry-run)",
            variable=self.dry_run_var,
            command=self._on_quick_mission_change,
        ).pack(side="left")

        self.mission_preview_lbl = ttk.Label(
            mission_card, text="", font=("Consolas", 8), foreground="#555555", wraplength=500
        )
        self.mission_preview_lbl.pack(anchor="w", padx=10, pady=(0, 4))

        mission_btns = ttk.Frame(mission_card)
        mission_btns.pack(fill="x", padx=10, pady=(0, 6))
        self.start_mission_btn = ttk.Button(
            mission_btns, text="Start Mission", command=self._start_mission
        )
        self.start_mission_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.stop_mission_btn = ttk.Button(
            mission_btns, text="Stop Mission", command=lambda: self._send_cmd(rc.CMD_STOP_MISSION)
        )
        self.stop_mission_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))

        # --- Main body: Logs + Messages (left) | Live Video Preview (right) ---
        main_pane = ttk.PanedWindow(self.root, orient="horizontal")
        main_pane.pack(fill="both", expand=True, **pad)

        left_pane = ttk.Frame(main_pane)
        right_pane = ttk.Frame(main_pane)
        main_pane.add(left_pane, weight=3)
        main_pane.add(right_pane, weight=2)

        # --- Two separate terminal outputs (side by side) ---
        terms_frame = ttk.Frame(left_pane)
        terms_frame.pack(fill="both", expand=True, pady=(0, 4))
        terms_frame.columnconfigure(0, weight=1)
        terms_frame.columnconfigure(1, weight=1)
        terms_frame.rowconfigure(0, weight=1)

        scout_log_frame = ttk.LabelFrame(terms_frame, text="Vision Detection Output (pi_scout_runner.py)")
        scout_log_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.scout_log_text = scrolledtext.ScrolledText(
            scout_log_frame, wrap="word", font=("Consolas", 9), height=12,
            state="disabled", bg="#111418", fg="#e6edf3",
        )
        self.scout_log_text.pack(fill="both", expand=True, padx=6, pady=(6, 4))
        ttk.Button(
            scout_log_frame, text="Clear Vision",
            command=lambda: self._clear_widget(self.scout_log_text),
        ).pack(anchor="e", padx=6, pady=(0, 4))

        mission_log_frame = ttk.LabelFrame(
            terms_frame,
            text="Mission Output (saketh.py / saketh2.py / saketh_detect_land.py / saketh_servo.py / saketh_person_servo.py)",
        )
        mission_log_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        self.mission_log_text = scrolledtext.ScrolledText(
            mission_log_frame, wrap="word", font=("Consolas", 9), height=12,
            state="disabled", bg="#111418", fg="#e6edf3",
        )
        self.mission_log_text.pack(fill="both", expand=True, padx=6, pady=(6, 4))
        mission_log_bar = ttk.Frame(mission_log_frame)
        mission_log_bar.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Button(
            mission_log_bar, text="Clear Mission",
            command=lambda: self._clear_widget(self.mission_log_text),
        ).pack(side="right")
        ttk.Button(
            mission_log_bar, text="Refresh Status",
            command=lambda: self._send_cmd(rc.CMD_GET_STATUS),
        ).pack(side="right", padx=(0, 6))

        # --- Mission Planner Messages panel (STATUSTEXT) ---
        msg_frame = ttk.LabelFrame(left_pane, text="Messages (Pixhawk STATUSTEXT)")
        msg_frame.pack(fill="both", expand=False, pady=(4, 0))
        self.msg_text = scrolledtext.ScrolledText(
            msg_frame, wrap="word", font=("Consolas", 9), height=6,
            state="disabled", bg="#161b22", fg="#f0f6fc",
        )
        self.msg_text.pack(fill="both", expand=True, padx=6, pady=(6, 4))
        ttk.Button(
            msg_frame, text="Clear Messages",
            command=lambda: self._clear_widget(self.msg_text),
        ).pack(anchor="e", padx=6, pady=(0, 4))

        # --- Live Video Preview panel (5.8 GHz FPV / USB Capture) ---
        video_frame = ttk.LabelFrame(right_pane, text="Live Video Telemetry (5.8 GHz FPV / USB Capture)")
        video_frame.pack(fill="both", expand=True, padx=(6, 0))

        v_row1 = ttk.Frame(video_frame)
        v_row1.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(v_row1, text="Source:").pack(side="left")
        self.video_src_var = tk.StringVar(value="1" if sys.platform == "win32" else "0")
        self.video_src_combo = ttk.Combobox(
            v_row1, textvariable=self.video_src_var, values=["0", "1", "2"], width=15
        )
        self.video_src_combo.pack(side="left", padx=(4, 4))
        self.scan_cam_btn = ttk.Button(v_row1, text="Scan", width=6, command=self._scan_video_sources)
        self.scan_cam_btn.pack(side="left", padx=(0, 6))

        ttk.Label(v_row1, text="Backend:").pack(side="left")
        self.video_backend_var = tk.StringVar(
            value="DirectShow (USB)" if sys.platform == "win32" else "Auto"
        )
        self.video_backend_combo = ttk.Combobox(
            v_row1,
            textvariable=self.video_backend_var,
            values=["DirectShow (USB)", "Auto"] if sys.platform == "win32" else ["Auto"],
            width=16,
            state="readonly",
        )
        self.video_backend_combo.pack(side="left", padx=(4, 6))

        ttk.Label(v_row1, text="Res:").pack(side="left")
        self.video_res_var = tk.StringVar(value="Auto")
        self.video_res_combo = ttk.Combobox(
            v_row1,
            textvariable=self.video_res_var,
            values=["Auto", "640x480 (NTSC)", "720x480 (NTSC)", "720x576 (PAL)", "1280x720"],
            width=15,
            state="readonly",
        )
        self.video_res_combo.pack(side="left", padx=(4, 0))

        v_row2 = ttk.Frame(video_frame)
        v_row2.pack(fill="x", padx=6, pady=(2, 4))
        self.video_start_btn = ttk.Button(v_row2, text="Start Video", command=self._start_video)
        self.video_start_btn.pack(side="left", padx=(0, 4))
        self.video_stop_btn = ttk.Button(
            v_row2, text="Stop Video", command=self._stop_video, state="disabled"
        )
        self.video_stop_btn.pack(side="left", padx=(0, 4))
        self.video_popout_btn = ttk.Button(v_row2, text="Pop Out", command=self._toggle_video_popout)
        self.video_popout_btn.pack(side="left", padx=(0, 4))
        self.video_snap_btn = ttk.Button(
            v_row2, text="Snapshot", command=self._save_video_snapshot, state="disabled"
        )
        self.video_snap_btn.pack(side="left", padx=(0, 6))
        self.video_hud_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(v_row2, text="HUD", variable=self.video_hud_var).pack(side="left")
        self.video_status_lbl = ttk.Label(v_row2, text="Stopped", foreground="#555555")
        self.video_status_lbl.pack(side="right")

        self.video_stage = tk.Frame(video_frame, bg="#0d1117", bd=1, relief="sunken")
        self.video_stage.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        self.video_stage.pack_propagate(False)

        deps_ok = _video_deps_available()
        placeholder = (
            "Select USB FPV Receiver source (usually 1 on laptops) and click Start Video"
            if deps_ok
            else "Missing video packages: install opencv-python and pillow\n"
                 "Run: pip install opencv-python pillow"
        )
        self.video_label = tk.Label(
            self.video_stage,
            text=placeholder,
            bg="#0d1117",
            fg="#8b949e" if deps_ok else "#f85149",
            font=("Segoe UI", 10),
            justify="center",
            wraplength=420,
        )
        self.video_label.pack(fill="both", expand=True)
        if not deps_ok:
            self.video_start_btn.configure(state="disabled")
            self.scan_cam_btn.configure(state="disabled")
            self.video_popout_btn.configure(state="disabled")

        self._set_controls_enabled(False)

    def _refresh_ports(self) -> None:
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set(ports[0])

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for btn in (
            self.start_scout_btn,
            self.stop_scout_btn,
            self.start_mission_btn,
            self.stop_mission_btn,
            self.upload_kml_btn,
        ):
            btn.configure(state=state)

    def _edit_scout_flags(self) -> None:
        def _apply(new_flags: Dict[str, Any]) -> None:
            self._scout_flags = new_flags
            self._update_cmd_previews()

        FlagEditorDialog(
            self.root,
            "Vision Detection Flags (pi_scout_runner.py)",
            rc.SCOUT_FLAG_SPEC,
            self._scout_flags,
            _apply,
        )

    def _current_mission_script(self) -> str:
        return self.mission_script_var.get().strip() or rc.DEFAULT_MISSION_SCRIPT

    def _on_mission_script_changed(self) -> None:
        script_name = self._current_mission_script()
        target_flags = self._mission_flags_by_script.setdefault(
            script_name,
            {
                flag: val
                for flag, _k, en, val, _h in rc.get_mission_flag_spec(script_name)
                if en and val != ""
            },
        )
        # Preserve quick-control selections across script switches
        kml = self.kml_var.get().strip()
        if kml:
            target_flags["--kml"] = kml
        else:
            target_flags.pop("--kml", None)

        delay = self.delay_var.get().strip()
        if delay:
            target_flags["--delay"] = delay
        else:
            target_flags.pop("--delay", None)

        if self.dry_run_var.get():
            target_flags["--dry-run"] = True
        else:
            target_flags.pop("--dry-run", None)

        self._mission_flags = target_flags
        self._update_cmd_previews()

    def _edit_mission_flags(self) -> None:
        script_name = self._current_mission_script()
        spec = rc.get_mission_flag_spec(script_name)

        def _apply(new_flags: Dict[str, Any]) -> None:
            self._mission_flags_by_script[script_name] = new_flags
            self._mission_flags = new_flags
            self.kml_var.set(str(new_flags.get("--kml", "")))
            self.delay_var.set(str(new_flags.get("--delay", "")))
            self.dry_run_var.set(bool(new_flags.get("--dry-run", False)))
            self._update_cmd_previews()

        FlagEditorDialog(
            self.root,
            f"Mission Flags ({script_name})",
            spec,
            self._mission_flags,
            _apply,
        )

    def _on_quick_mission_change(self) -> None:
        if not hasattr(self, "mission_preview_lbl"):
            return
        kml = self.kml_var.get().strip()
        if kml:
            self._mission_flags["--kml"] = kml
        else:
            self._mission_flags.pop("--kml", None)

        delay = self.delay_var.get().strip()
        if delay:
            self._mission_flags["--delay"] = delay
        else:
            self._mission_flags.pop("--delay", None)

        if self.dry_run_var.get():
            self._mission_flags["--dry-run"] = True
        else:
            self._mission_flags.pop("--dry-run", None)

        self._update_cmd_previews()

    def _update_cmd_previews(self) -> None:
        script_name = self._current_mission_script()
        mission_spec = rc.get_mission_flag_spec(script_name)
        try:
            scout_args = rc.build_flag_args(rc.SCOUT_FLAG_SPEC, self._scout_flags)
        except Exception as exc:
            scout_args = [f"<invalid: {exc}>"]
        try:
            mission_args = rc.build_flag_args(mission_spec, self._mission_flags)
        except Exception as exc:
            mission_args = [f"<invalid: {exc}>"]
        self.scout_preview_lbl.configure(
            text="Cmd: pi_scout_runner.py " + " ".join(scout_args)
        )
        self.mission_preview_lbl.configure(
            text=f"Cmd: {script_name} " + " ".join(mission_args)
        )

    def _browse_and_upload_kml(self) -> None:
        if not self.bridge:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select KML file to upload to Pi (/home/sarx/Desktop/sgc/pi_scripts)",
            filetypes=[("KML files", "*.kml"), ("All files", "*.*")],
        )
        if not path:
            return
        self.upload_kml_btn.configure(state="disabled")
        self.bridge.upload_kml(path)

    def _start_scout(self) -> None:
        if not self.bridge:
            return
        try:
            rc.build_flag_args(rc.SCOUT_FLAG_SPEC, self._scout_flags)
        except ValueError as exc:
            self._set_note(f"[Vision] Invalid flag value: {exc}")
            return
        self._set_note("Sending START_SCOUT...")
        self.bridge.send_command(rc.CMD_START_SCOUT, args_dict=dict(self._scout_flags))

    def _start_mission(self) -> None:
        if not self.bridge:
            return
        script_name = self._current_mission_script()
        mission_spec = rc.get_mission_flag_spec(script_name)
        try:
            rc.build_flag_args(mission_spec, self._mission_flags)
        except ValueError as exc:
            self._set_note(f"[Mission] Invalid flag value: {exc}")
            return
        if "--kml" not in self._mission_flags:
            self._set_note("[Mission] --kml is required before starting mission.")
            return
        payload_args = dict(self._mission_flags)
        payload_args["script"] = script_name
        self._set_note(f"Sending START_MISSION ({script_name})...")
        self.bridge.send_command(rc.CMD_START_MISSION, args_dict=payload_args)

    def _selected_udp_mode(self) -> str:
        if self.udp_mode_var.get().startswith("UDPCI"):
            return SerialMavlinkBridge.UDP_MODE_HOST
        return SerialMavlinkBridge.UDP_MODE_PUSH

    def _update_mp_hint(self) -> None:
        if not hasattr(self, "mp_hint_lbl"):
            return
        port_txt = self.mp_port_var.get().strip() or "14550"
        if self._selected_udp_mode() == SerialMavlinkBridge.UDP_MODE_HOST:
            self.mp_hint_lbl.configure(text=f"Mission Planner: UDPCI -> 127.0.0.1:{port_txt}")
        else:
            self.mp_hint_lbl.configure(text=f"Mission Planner: UDP -> Port {port_txt}")

    def _toggle_connect(self) -> None:
        if self.bridge is not None:
            self.bridge.stop()
            self.bridge = None
            self.connect_btn.configure(text="Connect")
            self._set_controls_enabled(False)
            self._append_log("[GROUND] Disconnected")
            return

        port = self.port_var.get().strip()
        if not port:
            self._append_log("[GROUND] Select a COM port first.")
            return
        try:
            baud = int(self.baud_var.get().strip())
            mp_port = int(self.mp_port_var.get().strip() or "0")
        except ValueError:
            self._append_log("[GROUND] Invalid baud or UDP port.")
            return

        udp_mode = self._selected_udp_mode()
        bridge = SerialMavlinkBridge(
            port=port,
            baud=baud,
            mp_udp_port=mp_port,
            on_event=self.events.put,
            udp_mode=udp_mode,
        )
        try:
            bridge.start()
        except Exception as exc:
            self._append_log(f"[GROUND] Failed to open {port}: {exc}")
            return

        self.bridge = bridge
        self.connect_btn.configure(text="Disconnect")
        self._set_controls_enabled(True)
        if udp_mode == SerialMavlinkBridge.UDP_MODE_HOST:
            self._append_log(
                f"[GROUND] Connected {port} @ {baud} | Hosting UDP :{mp_port} (MP -> UDPCI 127.0.0.1:{mp_port})"
            )
        else:
            self._append_log(
                f"[GROUND] Connected {port} @ {baud} (forwarding to UDP 127.0.0.1:{mp_port})"
            )

    def _send_cmd(self, cmd_id: int) -> None:
        if not self.bridge:
            return
        self._set_note(f"Sending {rc.CMD_NAMES.get(cmd_id, cmd_id)}...")
        self.bridge.send_command(cmd_id)

    def _set_note(self, text: str) -> None:
        self.bridge_note_lbl.configure(text=text)

    @staticmethod
    def _append_widget(widget: scrolledtext.ScrolledText, line: str, top: bool = False) -> None:
        widget.configure(state="normal")
        if top:
            widget.insert("1.0", line + "\n")
            widget.see("1.0")
        else:
            widget.insert("end", line + "\n")
            widget.see("end")
        widget.configure(state="disabled")

    @staticmethod
    def _clear_widget(widget: scrolledtext.ScrolledText) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.configure(state="disabled")

    def _append_log(self, line: str) -> None:
        self._set_note(line)

    def _poll_events(self) -> None:
        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break

            kind = ev.get("kind")
            if kind == "pi_hb":
                self._last_pi_hb = ev["ts"]
            elif kind == "fc_hb":
                self._last_fc_hb = ev["ts"]
            elif kind == "tlm":
                tlm = ev["data"]
                self._latest_tlm = dict(tlm)
                for key, fmt in (
                    ("alt", "{:.1f}"),
                    ("groundspeed", "{:.1f}"),
                    ("dist_wp", "{:.1f}"),
                    ("yaw", "{:.0f}"),
                    ("vspeed", "{:+.1f}"),
                    ("dist_mav", "{:.1f}"),
                ):
                    val = tlm.get(key)
                    self._tlm_labels[key].configure(
                        text="--" if val is None else fmt.format(val)
                    )
            elif kind == "statustext":
                self._append_widget(self.msg_text, ev["text"], top=True)
            elif kind == "status":
                st = ev["data"]
                s_txt = "RUNNING" if st["scout_running"] else (
                    f"STOPPED (exit {st['scout_code']})" if st["scout_code"] is not None else "STOPPED"
                )
                m_txt = "RUNNING" if st["mission_running"] else (
                    f"STOPPED (exit {st['mission_code']})" if st["mission_code"] is not None else "STOPPED"
                )
                self.scout_status_lbl.configure(
                    text=f"Status: {s_txt}",
                    foreground="#1a7f37" if st["scout_running"] else "#cf222e",
                )
                self.mission_status_lbl.configure(
                    text=f"Status: {m_txt}",
                    foreground="#1a7f37" if st["mission_running"] else "#cf222e",
                )
            elif kind == "log":
                d = ev["data"]
                target_widget = (
                    self.scout_log_text
                    if d["target"] == rc.TARGET_SCOUT
                    else self.mission_log_text
                )
                self._append_widget(target_widget, d["line"])
            elif kind == "ack":
                d = ev["data"]
                tag = "OK" if d["ok"] else "ERR"
                msg_line = f"[Bridge {tag}] {d['note']}"
                self._set_note(msg_line)
                if not d["ok"] and d["note"]:
                    cid = d.get("cmd_id")
                    if cid in (rc.CMD_START_SCOUT, rc.CMD_STOP_SCOUT):
                        self._append_widget(self.scout_log_text, msg_line)
                    elif cid in (rc.CMD_START_MISSION, rc.CMD_STOP_MISSION):
                        self._append_widget(self.mission_log_text, msg_line)
            elif kind == "stats":
                self.io_stats_lbl.configure(
                    text=f"MP UDP RX/TX: {ev['udp_rx']}/{ev['udp_tx']} B | Ser: {ev['ser_rx']}/{ev['ser_tx']} B"
                )
            elif kind == "kml_done":
                self.upload_kml_btn.configure(state="normal" if self.bridge else "disabled")
                if ev["ok"]:
                    self.kml_var.set(ev["filename"])
                    self._set_note(f"[KML OK] {ev['note']}")
                else:
                    self._set_note(f"[KML ERR] {ev['note']}")
            elif kind == "video_scan":
                self._scanning_cams = False
                self.scan_cam_btn.configure(state="normal")
                found = ev.get("sources", [])
                if found:
                    self.video_src_combo["values"] = found
                    if self.video_src_var.get().strip() not in found:
                        self.video_src_var.set(found[-1] if len(found) > 1 else found[0])
                    self.video_status_lbl.configure(
                        text=f"Found {len(found)} camera(s)", foreground="#1a7f37"
                    )
                else:
                    self.video_status_lbl.configure(text="No USB cameras found", foreground="#cf222e")
            elif kind in ("error", "info"):
                self._set_note(ev["text"])

        now = time.time()
        if self.bridge is None:
            self.fc_lbl.configure(text="Pixhawk: Disconnected", foreground="gray")
            self.pi_lbl.configure(text="Pi Bridge (192): Offline", foreground="gray")
        else:
            fc_ok = (now - self._last_fc_hb) < 3.5
            pi_ok = (now - self._last_pi_hb) < 3.5
            self.fc_lbl.configure(
                text="Pixhawk: Online" if fc_ok else "Pixhawk: Waiting...",
                foreground="#1a7f37" if fc_ok else "#9a6700",
            )
            self.pi_lbl.configure(
                text="Pi Bridge (192): Online" if pi_ok else "Pi Bridge (192): Offline",
                foreground="#1a7f37" if pi_ok else "#cf222e",
            )

        self.root.after(100, self._poll_events)

    def _scan_video_sources(self) -> None:
        if not _video_deps_available() or self._scanning_cams:
            return
        self._scanning_cams = True
        self.scan_cam_btn.configure(state="disabled")
        self.video_status_lbl.configure(text="Scanning cameras...", foreground="#9a6700")
        backend = "dshow" if self.video_backend_var.get().startswith("DirectShow") else "auto"

        def _worker() -> None:
            assert cv2 is not None
            found: list[str] = []
            for idx in range(6):
                cap = None
                try:
                    cap = _open_cv_capture(idx, backend)
                    if cap and cap.isOpened():
                        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                        found.append(f"{idx} ({w}x{h})" if (w > 0 and h > 0) else str(idx))
                except Exception:
                    pass
                finally:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
            self.events.put({"kind": "video_scan", "sources": found})

        threading.Thread(target=_worker, daemon=True).start()

    @staticmethod
    def _parse_video_res(label: str) -> Tuple[int, int]:
        token = label.strip().split()[0]
        if "x" in token:
            w_s, h_s = token.split("x", 1)
            try:
                return int(w_s), int(h_s)
            except ValueError:
                return 0, 0
        return 0, 0

    def _start_video(self) -> None:
        if not _video_deps_available():
            return
        self._stop_video()
        source = _parse_video_source(self.video_src_var.get())
        backend = "dshow" if self.video_backend_var.get().startswith("DirectShow") else "auto"
        req_w, req_h = self._parse_video_res(self.video_res_var.get())
        worker = VideoCaptureWorker(source=source, backend=backend, width=req_w, height=req_h)
        worker.start()
        self._video_worker = worker
        self._video_last_seq = 0
        self.video_start_btn.configure(state="disabled")
        self.video_stop_btn.configure(state="normal")
        self.video_snap_btn.configure(state="normal")
        self.video_label.configure(text=f"Connecting to {source}...", fg="#8b949e")

    def _stop_video(self) -> None:
        if self._video_worker is not None:
            self._video_worker.stop()
            self._video_worker = None
        self._video_photo = None
        self.video_label.configure(
            image="",
            text="Video stopped. Select USB FPV Receiver source and click Start Video",
            fg="#8b949e",
        )
        if self._video_popout_label is not None:
            self._video_popout_label.configure(image="", text="Video stopped")
        if _video_deps_available():
            self.video_start_btn.configure(state="normal")
        self.video_stop_btn.configure(state="disabled")
        self.video_snap_btn.configure(state="disabled")
        self.video_status_lbl.configure(text="Stopped", foreground="#555555")

    def _toggle_video_popout(self) -> None:
        if self._video_popout is not None and self._video_popout.winfo_exists():
            self._close_video_popout()
            return
        win = tk.Toplevel(self.root)
        win.title("SARX Live FPV Video")
        win.geometry("960x600")
        win.configure(bg="#0d1117")
        lbl = tk.Label(win, bg="#0d1117", fg="#8b949e", text="Waiting for video...", font=("Segoe UI", 11))
        lbl.pack(fill="both", expand=True)
        win.protocol("WM_DELETE_WINDOW", self._close_video_popout)
        self._video_popout = win
        self._video_popout_label = lbl
        self.video_popout_btn.configure(text="Dock Video")
        self.video_label.configure(image="", text="Video popped out in separate window", fg="#8b949e")
        self._video_last_seq = -1  # Force immediate redraw into pop-out

    def _close_video_popout(self) -> None:
        if self._video_popout is not None:
            try:
                self._video_popout.destroy()
            except Exception:
                pass
        self._video_popout = None
        self._video_popout_label = None
        self.video_popout_btn.configure(text="Pop Out")
        self._video_last_seq = -1

    def _save_video_snapshot(self) -> None:
        if self._video_worker is None or cv2 is None:
            return
        frame = self._video_worker.get_latest_bgr()
        if frame is None:
            self._set_note("[Video] No frame available yet for snapshot.")
            return
        snap_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        fname = time.strftime("fpv_%Y-%m-%d_%H-%M-%S.png")
        out_path = os.path.join(snap_dir, fname)
        if cv2.imwrite(out_path, frame):
            self._set_note(f"[Video] Saved snapshot -> {out_path}")
        else:
            self._set_note("[Video] Failed to save snapshot.")

    def _draw_telemetry_hud(self, frame: Any) -> None:
        assert cv2 is not None
        h, w = frame.shape[:2]
        tlm = self._latest_tlm
        alt = "--" if tlm.get("alt") is None else f"{tlm['alt']:.1f}m"
        gs = "--" if tlm.get("groundspeed") is None else f"{tlm['groundspeed']:.1f}m/s"
        yaw = "--" if tlm.get("yaw") is None else f"{tlm['yaw']:.0f}deg"
        dist = "--" if tlm.get("dist_mav") is None else f"{tlm['dist_mav']:.0f}m"
        hud = f"ALT {alt} | GS {gs} | YAW {yaw} | DIST {dist}"
        cv2.rectangle(frame, (0, 0), (w, 26), (16, 20, 26), -1)
        cv2.putText(frame, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 235, 255), 1, cv2.LINE_AA)

    def _poll_video(self) -> None:
        if self._video_worker is None:
            self.root.after(150, self._poll_video)
            return

        seq, bgr, _fps, _res, status_txt, status_col = self._video_worker.get_snapshot(
            self._video_last_seq
        )
        self.video_status_lbl.configure(text=status_txt, foreground=status_col)

        if bgr is not None and cv2 is not None and Image is not None and ImageTk is not None:
            self._video_last_seq = seq
            pop_active = self._video_popout is not None and self._video_popout.winfo_exists()
            target_lbl = self._video_popout_label if pop_active else self.video_label
            container = self._video_popout if pop_active else self.video_stage

            if target_lbl is not None and container is not None:
                if self.video_hud_var.get():
                    self._draw_telemetry_hud(bgr)
                cw = max(240, container.winfo_width() - 4)
                ch = max(180, container.winfo_height() - 4)
                fh, fw = bgr.shape[:2]
                scale = min(cw / fw, ch / fh)
                nw = max(1, int(fw * scale))
                nh = max(1, int(fh * scale))
                resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
                self._video_photo = photo
                target_lbl.configure(image=photo, text="")

        self.root.after(33, self._poll_video)

    def _on_close(self) -> None:
        self._stop_video()
        self._close_video_popout()
        if self.bridge is not None:
            self.bridge.stop()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    GroundLauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
