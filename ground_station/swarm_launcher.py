#!/usr/bin/env python3
"""SARX Multi-Drone Swarm Launcher (1 Scout + 2 Payload Delivery Drones).

Connects to a single Ground ESP32 (DroneBridge point-to-multipoint) COM port,
forwards raw MAVLink to Mission Planner over UDP, and routes TUNNEL commands,
logs, KMLs, survivor coordinates, and target lists by MAVLink System ID:
  - Scout Drone      (default SysID 1): pi_scout_pixhawk_direct.py (or pi_scout_runner.py) + scout_sweep.py
  - Payload Drone 1  (default SysID 2): pi_scout_runner.py + payload_delivery.py
  - Payload Drone 2  (default SysID 3): pi_scout_runner.py + payload_delivery.py

Survivor coordinates detected by the Scout are streamed immediately via
MSG_SURVIVOR with MSG_SURVIVOR_ACK + gap-sync recovery to guarantee zero loss.
"""

from __future__ import annotations

import csv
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
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk
from typing import Any, Callable, Dict, List, Optional, Tuple

import serial
import serial.tools.list_ports
from pymavlink.dialects.v20 import ardupilotmega as mavlink2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
COMMON_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "common"))
if COMMON_DIR not in sys.path:
    sys.path.insert(0, COMMON_DIR)

import remote_cmd_codec as rc  # noqa: E402
from ground_launcher import (  # noqa: E402
    FlagEditorDialog,
    VideoCaptureWorker,
    _drain_mavlink_frames,
    _haversine_m,
    _open_cv_capture,
    _parse_video_source,
    _video_deps_available,
    cv2,
    Image,
    ImageTk,
)


class SwarmMavlinkBridge:
    """Point-to-multipoint Ground ESP32 COM <-> Mission Planner UDP & per-SysID TUNNEL bridge."""

    UDP_MODE_PUSH = "udp_push"
    UDP_MODE_HOST = "udp_host"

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
        self._seq = 0
        # Pending ACKs keyed by (target_sys, seq)
        self._pending_acks: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._rx_parse_queue: "queue.Queue[bytes]" = queue.Queue(maxsize=512)
        self._ser_rx_bytes = 0
        self._ser_tx_bytes = 0
        self._udp_rx_bytes = 0
        self._udp_tx_bytes = 0

        # Per-SysID telemetry tracking
        self._home_by_sys: Dict[int, Tuple[float, float]] = {}
        self._pos_by_sys: Dict[int, Tuple[float, float]] = {}
        self._tlm_by_sys: Dict[int, Dict[str, Optional[float]]] = {}

    def start(self) -> None:
        if self.udp_mode == self.UDP_MODE_HOST and self.mp_udp_port <= 0:
            raise ValueError("MP UDP port must be > 0 in UDPCI Host mode")

        self._ser = serial.Serial(self.port, self.baud, timeout=0.01, write_timeout=1.0)
        try:
            self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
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
                self._mp_target = ("127.0.0.1", self.mp_udp_port) if self.mp_udp_port > 0 else None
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
                                self._udp_tx_bytes += self._udp.sendto(pkt, target)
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
                if isinstance(exc, ConnectionResetError) or getattr(exc, "winerror", None) in (10052, 10053, 10054):
                    continue
                self._on_event({"kind": "error", "text": f"UDP rx error: {exc}"})
                break
            if data:
                if self.udp_mode == self.UDP_MODE_HOST and self._mp_target != addr:
                    self._mp_target = addr
                    self._on_event({
                        "kind": "info",
                        "text": f"Mission Planner UDPCI connected from {addr[0]}:{addr[1]}",
                    })
                self._udp_rx_bytes += len(data)
                self._write_serial(data)

    def _get_tlm(self, sysid: int) -> Dict[str, Optional[float]]:
        if sysid not in self._tlm_by_sys:
            self._tlm_by_sys[sysid] = {
                "alt": None,
                "groundspeed": None,
                "dist_wp": None,
                "yaw": None,
                "vspeed": None,
                "dist_mav": None,
            }
        return self._tlm_by_sys[sysid]

    def _handle_mavlink_msg(self, msg: Any) -> None:
        mtype = msg.get_type()
        src_sys = int(msg.get_srcSystem() or 0)
        src_comp = int(msg.get_srcComponent() or 0)

        if mtype == "HEARTBEAT":
            if src_comp == rc.COMP_PI_BRIDGE:
                self._on_event({"kind": "pi_hb", "sysid": src_sys, "ts": time.time()})
            elif src_comp == rc.COMP_AUTOPILOT:
                self._on_event({"kind": "fc_hb", "sysid": src_sys, "ts": time.time()})
            return

        if mtype == "GLOBAL_POSITION_INT":
            tlm = self._get_tlm(src_sys)
            tlm["alt"] = msg.relative_alt / 1000.0
            lat = msg.lat / 1e7
            lon = msg.lon / 1e7
            self._pos_by_sys[src_sys] = (lat, lon)
            home = self._home_by_sys.get(src_sys)
            if home is not None:
                tlm["dist_mav"] = _haversine_m(home[0], home[1], lat, lon)
            self._on_event({"kind": "tlm", "sysid": src_sys, "data": dict(tlm)})
            return

        if mtype == "HOME_POSITION":
            home = (msg.latitude / 1e7, msg.longitude / 1e7)
            self._home_by_sys[src_sys] = home
            pos = self._pos_by_sys.get(src_sys)
            if pos is not None:
                tlm = self._get_tlm(src_sys)
                tlm["dist_mav"] = _haversine_m(home[0], home[1], pos[0], pos[1])
                self._on_event({"kind": "tlm", "sysid": src_sys, "data": dict(tlm)})
            return

        if mtype == "VFR_HUD":
            tlm = self._get_tlm(src_sys)
            tlm["groundspeed"] = float(msg.groundspeed)
            tlm["vspeed"] = float(msg.climb)
            if tlm["alt"] is None:
                tlm["alt"] = float(msg.alt)
            if tlm["yaw"] is None:
                tlm["yaw"] = float(msg.heading) % 360.0
            self._on_event({"kind": "tlm", "sysid": src_sys, "data": dict(tlm)})
            return

        if mtype == "ATTITUDE":
            tlm = self._get_tlm(src_sys)
            tlm["yaw"] = math.degrees(msg.yaw) % 360.0
            self._on_event({"kind": "tlm", "sysid": src_sys, "data": dict(tlm)})
            return

        if mtype == "NAV_CONTROLLER_OUTPUT":
            tlm = self._get_tlm(src_sys)
            tlm["dist_wp"] = float(msg.wp_dist)
            self._on_event({"kind": "tlm", "sysid": src_sys, "data": dict(tlm)})
            return

        if mtype == "STATUSTEXT":
            raw_text = msg.text
            if isinstance(raw_text, bytes):
                raw_text = raw_text.decode("utf-8", errors="replace")
            clean_text = str(raw_text).rstrip("\x00").strip()
            if clean_text:
                ts_str = time.strftime("%d-%m-%Y %H:%M:%S")
                self._on_event({"kind": "statustext", "sysid": src_sys, "text": f"{ts_str} [Sys{src_sys}] : {clean_text}"})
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
                    self._on_event({"kind": "status", "sysid": src_sys, "data": status})
            elif ftype == rc.MSG_LOG:
                log_entry = rc.parse_log(body)
                if log_entry:
                    self._on_event({"kind": "log", "sysid": src_sys, "data": log_entry})
            elif ftype == rc.MSG_SURVIVOR:
                surv = rc.parse_survivor(body, flags=frame["flags"])
                if surv:
                    # Immediately ACK back to the sending drone's Pi Bridge
                    ack_pkt = self._pack_tunnel(src_sys, rc.make_survivor_ack(surv["id"], seq=self._next_seq()))
                    self._write_serial(ack_pkt)
                    self._on_event({"kind": "survivor", "sysid": src_sys, "data": surv})
            elif ftype == rc.MSG_ACK:
                ack = rc.parse_ack(body)
                if ack:
                    entry = self._pending_acks.get((src_sys, frame["seq"]))
                    if entry:
                        entry["ack"] = ack
                        entry["ev"].set()
                    self._on_event({"kind": "ack", "sysid": src_sys, "data": ack})

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFF
        return self._seq

    def _pack_tunnel(self, target_sys: int, payload: bytes) -> bytes:
        padded = list(payload[: rc.TUNNEL_MAX_PAYLOAD])
        if len(padded) < rc.TUNNEL_MAX_PAYLOAD:
            padded.extend([0] * (rc.TUNNEL_MAX_PAYLOAD - len(padded)))
        return self._mav_tx.tunnel_encode(
            int(target_sys),
            rc.COMP_PI_BRIDGE,
            rc.TUNNEL_PAYLOAD_TYPE,
            len(payload),
            padded,
        ).pack(self._mav_tx)

    def _send_tunnel_and_wait(
        self,
        target_sys: int,
        payload: bytes,
        seq: int,
        label: str,
        retries: int = 3,
        timeout: float = 0.7,
    ) -> Tuple[bool, str]:
        pkt = self._pack_tunnel(target_sys, payload)
        ev = threading.Event()
        entry: Dict[str, Any] = {"ev": ev, "ack": None}
        key = (int(target_sys), seq)
        self._pending_acks[key] = entry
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
                        "text": f"[Sys{target_sys}] Retrying {label} ({attempt + 2}/{retries})...",
                    })
            return False, f"[Sys{target_sys}] No ACK for {label}"
        finally:
            self._pending_acks.pop(key, None)

    def send_command(
        self,
        target_sys: int,
        cmd_id: int,
        args_dict: Optional[Dict[str, Any]] = None,
        flags: int = 0,
        arg_text: str = "",
    ) -> None:
        def _worker() -> None:
            label = rc.CMD_NAMES.get(cmd_id, str(cmd_id))
            if args_dict is None:
                seq = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    target_sys,
                    rc.make_cmd_ex(cmd_id, seq, flags=flags, arg_text=arg_text),
                    seq,
                    label,
                )
                if not ok:
                    self._on_event({"kind": "error", "text": note})
                return

            json_bytes = json.dumps(args_dict, separators=(",", ":")).encode("utf-8")
            compressed = zlib.compress(json_bytes, level=6)
            crc = zlib.crc32(json_bytes) & 0xFFFFFFFF
            chunks = [
                compressed[i : i + rc.MAX_BODY_SIZE]
                for i in range(0, len(compressed), rc.MAX_BODY_SIZE)
            ] or [b""]

            seq_meta = self._next_seq()
            ok, note = self._send_tunnel_and_wait(
                target_sys,
                rc.make_args_meta(cmd_id, len(chunks), crc, seq=seq_meta),
                seq_meta,
                f"ARGS_META ({label})",
            )
            if not ok:
                self._on_event({"kind": "error", "text": note})
                return

            for idx, chunk in enumerate(chunks):
                seq_c = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    target_sys,
                    rc.make_args_chunk(idx, chunk, seq=seq_c),
                    seq_c,
                    f"ARGS {idx + 1}/{len(chunks)}",
                )
                if not ok:
                    self._on_event({"kind": "error", "text": note})
                    return

            seq_cmd = self._next_seq()
            ok, note = self._send_tunnel_and_wait(
                target_sys,
                rc.make_cmd_ex(cmd_id, seq_cmd, flags=flags | rc.FLAG_USE_STAGED_ARGS),
                seq_cmd,
                label,
            )
            if not ok:
                self._on_event({"kind": "error", "text": note})

        threading.Thread(target=_worker, daemon=True).start()

    def upload_kml(self, target_sys: int, filepath: str) -> None:
        def _worker() -> None:
            filename = os.path.basename(filepath)
            try:
                with open(filepath, "rb") as f:
                    raw = f.read()
            except Exception as exc:
                self._on_event({"kind": "kml_done", "sysid": target_sys, "ok": False, "filename": filename, "note": str(exc)})
                return
            compressed = zlib.compress(raw, level=6)
            crc = zlib.crc32(raw) & 0xFFFFFFFF
            chunks = [
                compressed[i : i + rc.MAX_BODY_SIZE]
                for i in range(0, len(compressed), rc.MAX_BODY_SIZE)
            ] or [b""]

            seq = self._next_seq()
            ok, note = self._send_tunnel_and_wait(
                target_sys,
                rc.make_kml_meta(filename, len(chunks), crc, seq=seq),
                seq,
                f"KML_META ({filename})",
            )
            if not ok:
                self._on_event({"kind": "kml_done", "sysid": target_sys, "ok": False, "filename": filename, "note": note})
                return

            for idx, chunk in enumerate(chunks):
                seq = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    target_sys,
                    rc.make_kml_chunk(idx, chunk, seq=seq),
                    seq,
                    f"KML {idx + 1}/{len(chunks)}",
                )
                if not ok:
                    self._on_event({"kind": "kml_done", "sysid": target_sys, "ok": False, "filename": filename, "note": note})
                    return

            self._on_event({"kind": "kml_done", "sysid": target_sys, "ok": True, "filename": filename, "note": note})

        threading.Thread(target=_worker, daemon=True).start()

    def upload_targets(self, target_sys: int, targets: List[Dict[str, Any]]) -> None:
        def _worker() -> None:
            raw = json.dumps({"targets": targets}, separators=(",", ":")).encode("utf-8")
            compressed = zlib.compress(raw, level=6)
            crc = zlib.crc32(raw) & 0xFFFFFFFF
            chunks = [
                compressed[i : i + rc.MAX_BODY_SIZE]
                for i in range(0, len(compressed), rc.MAX_BODY_SIZE)
            ] or [b""]

            seq = self._next_seq()
            ok, note = self._send_tunnel_and_wait(
                target_sys,
                rc.make_targets_meta(len(chunks), crc, seq=seq),
                seq,
                f"TARGETS_META ({len(targets)})",
            )
            if not ok:
                self._on_event({"kind": "targets_done", "sysid": target_sys, "ok": False, "note": note})
                return

            for idx, chunk in enumerate(chunks):
                seq = self._next_seq()
                ok, note = self._send_tunnel_and_wait(
                    target_sys,
                    rc.make_targets_chunk(idx, chunk, seq=seq),
                    seq,
                    f"TARGETS {idx + 1}/{len(chunks)}",
                )
                if not ok:
                    self._on_event({"kind": "targets_done", "sysid": target_sys, "ok": False, "note": note})
                    return

            self._on_event({"kind": "targets_done", "sysid": target_sys, "ok": True, "count": len(targets), "note": note})

        threading.Thread(target=_worker, daemon=True).start()


class SwarmLauncherApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SARX Swarm Ground Station — Scout + 2 Payload Drones")
        self.root.geometry("1460x920")
        self.root.minsize(1160, 760)

        self.bridge: Optional[SwarmMavlinkBridge] = None
        self.events: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._fc_hb_by_sys: Dict[int, float] = {}
        self._pi_hb_by_sys: Dict[int, float] = {}
        self._tlm_by_sys: Dict[int, Dict[str, Optional[float]]] = {}
        self._status_by_sys: Dict[int, Dict[str, Any]] = {}
        self._last_sync_req: float = 0.0

        # Survivor registry keyed by survivor ID
        self._survivors: Dict[int, Dict[str, Any]] = {}

        # Video state
        self._video_worker: Optional[VideoCaptureWorker] = None
        self._video_last_seq = 0
        self._video_photo: Any = None
        self._video_popout: Optional[tk.Toplevel] = None
        self._video_popout_label: Optional[tk.Label] = None
        self._scanning_cams = False

        # Flags for Scout & Payload
        self._scout_vision_script: str = "pi_scout_pixhawk_direct.py"
        self._scout_vision_flags_by_script: Dict[str, Dict[str, Any]] = {
            "pi_scout_pixhawk_direct.py": {
                flag: val for flag, _k, en, val, _h in rc.SCOUT_DIRECT_FLAG_SPEC if en and val != ""
            },
            "pi_scout_runner.py": {
                flag: val for flag, _k, en, val, _h in rc.SCOUT_FLAG_SPEC if en and val != ""
            },
        }
        self._scout_vision_flags_by_script["pi_scout_runner.py"]["--tilt"] = "-90.0"
        self._scout_vision_flags_by_script["pi_scout_runner.py"]["--hfov"] = "94.4"
        self._scout_vision_flags_by_script["pi_scout_runner.py"]["--center-circle-ratio"] = "0.35"

        self._scout_sweep_flags: Dict[str, Any] = {
            flag: val for flag, _k, en, val, _h in rc.SCOUT_SWEEP_FLAG_SPEC if en and val != ""
        }

        self._payload_vision_flags: Dict[str, Any] = {
            flag: val for flag, _k, en, val, _h in rc.SCOUT_FLAG_SPEC if en and val != ""
        }
        self._payload_vision_flags["--tilt"] = "-90.0"
        self._payload_vision_flags["--hfov"] = "94.4"
        self._payload_vision_flags["--center-circle-ratio"] = "0.35"

        self._payload_delivery_flags: Dict[str, Any] = {
            flag: val for flag, _k, en, val, _h in rc.PAYLOAD_DELIVERY_FLAG_SPEC if en and val != ""
        }

        self._build_ui()
        self._refresh_ports()
        self._update_previews()
        self.root.after(100, self._poll_events)
        self.root.after(150, self._poll_video)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # SysID helpers
    # ------------------------------------------------------------------
    def _scout_sysid(self) -> int:
        try:
            return int(self.scout_sys_var.get().strip() or "1")
        except ValueError:
            return 1

    def _payload1_sysid(self) -> int:
        try:
            return int(self.p1_sys_var.get().strip() or "2")
        except ValueError:
            return 2

    def _payload2_sysid(self) -> int:
        try:
            return int(self.p2_sys_var.get().strip() or "3")
        except ValueError:
            return 3

    def _active_payload_label(self) -> str:
        return self.active_payload_var.get().strip() or "Payload 1"

    def _active_payload_sysid(self) -> int:
        if "2" in self._active_payload_label():
            return self._payload2_sysid()
        return self._payload1_sysid()

    def _focus_tlm_sysid(self) -> int:
        choice = self.tlm_focus_var.get().strip()
        if "Payload 1" in choice:
            return self._payload1_sysid()
        if "Payload 2" in choice:
            return self._payload2_sysid()
        return self._scout_sysid()

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        # --- Connection & Multipoint SysID bar ---
        conn_frame = ttk.LabelFrame(self.root, text="Ground ESP32 Point-to-Multipoint Link")
        conn_frame.pack(fill="x", **pad)

        ttk.Label(conn_frame, text="COM:").grid(row=0, column=0, padx=4, pady=5)
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(conn_frame, textvariable=self.port_var, width=16, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=3, pady=5)
        ttk.Button(conn_frame, text="Refresh", command=self._refresh_ports).grid(row=0, column=2, padx=3, pady=5)

        ttk.Label(conn_frame, text="Baud:").grid(row=0, column=3, padx=(8, 3), pady=5)
        self.baud_var = tk.StringVar(value="115200")
        ttk.Entry(conn_frame, textvariable=self.baud_var, width=8).grid(row=0, column=4, padx=3, pady=5)

        ttk.Label(conn_frame, text="MP UDP:").grid(row=0, column=5, padx=(8, 3), pady=5)
        self.mp_port_var = tk.StringVar(value="14550")
        ttk.Entry(conn_frame, textvariable=self.mp_port_var, width=7).grid(row=0, column=6, padx=3, pady=5)

        self.udp_mode_var = tk.StringVar(value="UDP (MP listens)")
        ttk.Combobox(
            conn_frame,
            textvariable=self.udp_mode_var,
            values=["UDP (MP listens)", "UDPCI (Launcher hosts)"],
            width=20,
            state="readonly",
        ).grid(row=0, column=7, padx=4, pady=5)

        self.connect_btn = ttk.Button(conn_frame, text="Connect", command=self._toggle_connect)
        self.connect_btn.grid(row=0, column=8, padx=6, pady=5)

        ttk.Label(conn_frame, text="SysIDs — Scout:").grid(row=0, column=9, padx=(10, 2), pady=5)
        self.scout_sys_var = tk.StringVar(value="1")
        ttk.Entry(conn_frame, textvariable=self.scout_sys_var, width=3).grid(row=0, column=10, padx=2, pady=5)
        ttk.Label(conn_frame, text="P1:").grid(row=0, column=11, padx=(6, 2), pady=5)
        self.p1_sys_var = tk.StringVar(value="2")
        ttk.Entry(conn_frame, textvariable=self.p1_sys_var, width=3).grid(row=0, column=12, padx=2, pady=5)
        ttk.Label(conn_frame, text="P2:").grid(row=0, column=13, padx=(6, 2), pady=5)
        self.p2_sys_var = tk.StringVar(value="3")
        ttk.Entry(conn_frame, textvariable=self.p2_sys_var, width=3).grid(row=0, column=14, padx=2, pady=5)

        # --- Link status bar ---
        link_frame = ttk.Frame(self.root)
        link_frame.pack(fill="x", padx=10, pady=(0, 3))

        self.scout_link_lbl = ttk.Label(link_frame, text="Scout: Offline", foreground="gray")
        self.scout_link_lbl.pack(side="left", padx=(0, 14))
        self.p1_link_lbl = ttk.Label(link_frame, text="Payload 1: Offline", foreground="gray")
        self.p1_link_lbl.pack(side="left", padx=(0, 14))
        self.p2_link_lbl = ttk.Label(link_frame, text="Payload 2: Offline", foreground="gray")
        self.p2_link_lbl.pack(side="left", padx=(0, 14))
        self.bridge_note_lbl = ttk.Label(link_frame, text="", foreground="#333333")
        self.bridge_note_lbl.pack(side="left", padx=(0, 12))
        self.io_stats_lbl = ttk.Label(link_frame, text="Ser: 0/0 B", foreground="#555555")
        self.io_stats_lbl.pack(side="right")

        # --- Telemetry strip ---
        tlm_frame = ttk.LabelFrame(self.root, text="Live Telemetry")
        tlm_frame.pack(fill="x", **pad)
        tlm_sel = ttk.Frame(tlm_frame)
        tlm_sel.grid(row=0, column=0, padx=6, pady=4, sticky="w")
        ttk.Label(tlm_sel, text="Vehicle:").pack(side="left")
        self.tlm_focus_var = tk.StringVar(value="Scout")
        tlm_cb = ttk.Combobox(
            tlm_sel,
            textvariable=self.tlm_focus_var,
            values=["Scout", "Payload 1", "Payload 2"],
            width=11,
            state="readonly",
        )
        tlm_cb.pack(side="left", padx=(4, 6))
        tlm_cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_tlm_strip())

        self._tlm_labels: Dict[str, ttk.Label] = {}
        tlm_specs = [
            ("alt", "Altitude (m)"),
            ("groundspeed", "GroundSpeed (m/s)"),
            ("dist_wp", "Dist to WP (m)"),
            ("yaw", "Yaw (deg)"),
            ("vspeed", "Vertical Speed (m/s)"),
            ("dist_mav", "Dist to Home (m)"),
        ]
        for idx, (key, title) in enumerate(tlm_specs, start=1):
            tlm_frame.columnconfigure(idx, weight=1)
            cell = ttk.Frame(tlm_frame)
            cell.grid(row=0, column=idx, sticky="nsew", padx=6, pady=3)
            ttk.Label(cell, text=title, font=("Segoe UI", 8), foreground="#555555").pack()
            lbl = ttk.Label(cell, text="--", font=("Segoe UI", 12, "bold"))
            lbl.pack()
            self._tlm_labels[key] = lbl

        # --- Two Sequence Cards: Scout (left) & Payload Delivery (right) ---
        cards = ttk.Frame(self.root)
        cards.pack(fill="x", **pad)
        cards.columnconfigure(0, weight=1)
        cards.columnconfigure(1, weight=1)

        # Card 1: Scout Drone
        sc_card = ttk.LabelFrame(cards, text="Sequence 1: Scout Drone (Coverage / Waypoint Sweep)")
        sc_card.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        sc_row1 = ttk.Frame(sc_card)
        sc_row1.pack(fill="x", padx=8, pady=(4, 2))
        self.sc_vis_lbl = ttk.Label(sc_row1, text="Vision: --", font=("Segoe UI", 9, "bold"))
        self.sc_vis_lbl.pack(side="left")
        self.sc_mis_lbl = ttk.Label(sc_row1, text="Sweep: --", font=("Segoe UI", 9, "bold"))
        self.sc_mis_lbl.pack(side="left", padx=(10, 0))
        ttk.Button(sc_row1, text="Sweep Flags...", command=self._edit_scout_sweep_flags).pack(side="right")
        ttk.Button(sc_row1, text="Vision Flags...", command=self._edit_scout_vision_flags).pack(side="right", padx=(0, 4))
        self.sc_vis_script_var = tk.StringVar(value=self._scout_vision_script)
        sc_vis_cb = ttk.Combobox(
            sc_row1,
            textvariable=self.sc_vis_script_var,
            values=list(rc.SCOUT_SCRIPTS),
            width=25,
            state="readonly",
        )
        sc_vis_cb.pack(side="right", padx=(0, 4))
        sc_vis_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_scout_vision_script_changed())

        sc_row2 = ttk.Frame(sc_card)
        sc_row2.pack(fill="x", padx=8, pady=2)
        ttk.Label(sc_row2, text="KML:").pack(side="left")
        self.sc_kml_var = tk.StringVar(value=str(self._scout_sweep_flags.get("--kml", "cricket_ground.kml")))
        self.sc_kml_var.trace_add("write", lambda *_: self._sync_quick_scout_flags())
        ttk.Entry(sc_row2, textvariable=self.sc_kml_var, width=16).pack(side="left", padx=(3, 4))
        self.sc_upload_kml_btn = ttk.Button(sc_row2, text="Upload KML...", command=self._upload_scout_kml)
        self.sc_upload_kml_btn.pack(side="left", padx=(0, 6))

        ttk.Label(sc_row2, text="Alt:").pack(side="left")
        self.sc_alt_var = tk.StringVar(value=str(self._scout_sweep_flags.get("--alt", "20.0")))
        self.sc_alt_var.trace_add("write", lambda *_: self._sync_quick_scout_flags())
        ttk.Entry(sc_row2, textvariable=self.sc_alt_var, width=4).pack(side="left", padx=(2, 5))

        ttk.Label(sc_row2, text="Speed:").pack(side="left")
        self.sc_speed_var = tk.StringVar(value=str(self._scout_sweep_flags.get("--speed", "")))
        self.sc_speed_var.trace_add("write", lambda *_: self._sync_quick_scout_flags())
        ttk.Entry(sc_row2, textvariable=self.sc_speed_var, width=4).pack(side="left", padx=(2, 5))

        ttk.Label(sc_row2, text="Corner(s):").pack(side="left")
        self.sc_corner_delay_var = tk.StringVar(value=str(self._scout_sweep_flags.get("--corner-delay", "")))
        self.sc_corner_delay_var.trace_add("write", lambda *_: self._sync_quick_scout_flags())
        ttk.Entry(sc_row2, textvariable=self.sc_corner_delay_var, width=4).pack(side="left", padx=(2, 5))

        ttk.Label(sc_row2, text="Delay:").pack(side="left")
        self.sc_delay_var = tk.StringVar(value=str(self._scout_sweep_flags.get("--delay", "10")))
        self.sc_delay_var.trace_add("write", lambda *_: self._sync_quick_scout_flags())
        ttk.Entry(sc_row2, textvariable=self.sc_delay_var, width=3).pack(side="left", padx=(2, 5))

        self.sc_plan_grid_var = tk.BooleanVar(value=bool(self._scout_sweep_flags.get("--plan-grid", False)))
        ttk.Checkbutton(sc_row2, text="Plan Grid", variable=self.sc_plan_grid_var, command=self._sync_quick_scout_flags).pack(side="left", padx=(0, 4))

        self.sc_dry_var = tk.BooleanVar(value=bool(self._scout_sweep_flags.get("--dry-run", False)))
        ttk.Checkbutton(sc_row2, text="Dry Run", variable=self.sc_dry_var, command=self._sync_quick_scout_flags).pack(side="left")

        self.sc_vis_preview_lbl = ttk.Label(sc_card, text="", font=("Consolas", 8), foreground="#555555", wraplength=600)
        self.sc_vis_preview_lbl.pack(anchor="w", padx=8, pady=(0, 1))
        self.sc_preview_lbl = ttk.Label(sc_card, text="", font=("Consolas", 8), foreground="#555555", wraplength=600)
        self.sc_preview_lbl.pack(anchor="w", padx=8, pady=(0, 2))

        sc_btns = ttk.Frame(sc_card)
        sc_btns.pack(fill="x", padx=8, pady=(2, 6))
        self.sc_start_vis_btn = ttk.Button(sc_btns, text="Start Vision", command=self._start_scout_vision)
        self.sc_start_vis_btn.pack(side="left", expand=True, fill="x", padx=(0, 3))
        self.sc_stop_vis_btn = ttk.Button(
            sc_btns, text="Stop Vision", command=lambda: self._send_cmd(self._scout_sysid(), rc.CMD_STOP_SCOUT)
        )
        self.sc_stop_vis_btn.pack(side="left", expand=True, fill="x", padx=3)
        self.sc_start_mis_btn = ttk.Button(sc_btns, text="Start Scout Sweep", command=self._start_scout_sweep)
        self.sc_start_mis_btn.pack(side="left", expand=True, fill="x", padx=3)
        self.sc_stop_mis_btn = ttk.Button(
            sc_btns, text="Stop Sweep", command=lambda: self._send_cmd(self._scout_sysid(), rc.CMD_STOP_MISSION)
        )
        self.sc_stop_mis_btn.pack(side="left", expand=True, fill="x", padx=(3, 0))

        # Card 2: Payload Delivery Drone
        pl_card = ttk.LabelFrame(cards, text="Sequence 2: Payload Delivery Drone (Head-Centering + Servo Drop)")
        pl_card.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        pl_row1 = ttk.Frame(pl_card)
        pl_row1.pack(fill="x", padx=8, pady=(4, 2))
        ttk.Label(pl_row1, text="Target Drone:").pack(side="left")
        self.active_payload_var = tk.StringVar(value="Payload 1")
        pl_sel = ttk.Combobox(
            pl_row1,
            textvariable=self.active_payload_var,
            values=["Payload 1", "Payload 2"],
            width=11,
            state="readonly",
        )
        pl_sel.pack(side="left", padx=(4, 8))
        pl_sel.bind("<<ComboboxSelected>>", lambda _e: self._refresh_payload_status_labels())

        self.pl_vis_lbl = ttk.Label(pl_row1, text="Vision: --", font=("Segoe UI", 9, "bold"))
        self.pl_vis_lbl.pack(side="left")
        self.pl_mis_lbl = ttk.Label(pl_row1, text="Delivery: --", font=("Segoe UI", 9, "bold"))
        self.pl_mis_lbl.pack(side="left", padx=(10, 0))
        ttk.Button(pl_row1, text="Delivery Flags...", command=self._edit_payload_delivery_flags).pack(side="right")
        ttk.Button(pl_row1, text="Vision Flags...", command=self._edit_payload_vision_flags).pack(side="right", padx=(0, 4))

        pl_row2 = ttk.Frame(pl_card)
        pl_row2.pack(fill="x", padx=8, pady=2)
        ttk.Label(pl_row2, text="Servos:").pack(side="left")
        self.pl_servos_var = tk.StringVar(value=str(self._payload_delivery_flags.get("--servo-channels", "9,10,11,12,13")))
        self.pl_servos_var.trace_add("write", lambda *_: self._sync_quick_payload_flags())
        ttk.Entry(pl_row2, textvariable=self.pl_servos_var, width=13).pack(side="left", padx=(2, 6))

        ttk.Label(pl_row2, text="Cruise:").pack(side="left")
        self.pl_alt_var = tk.StringVar(value=str(self._payload_delivery_flags.get("--alt", "12.0")))
        self.pl_alt_var.trace_add("write", lambda *_: self._sync_quick_payload_flags())
        ttk.Entry(pl_row2, textvariable=self.pl_alt_var, width=4).pack(side="left", padx=(2, 6))

        ttk.Label(pl_row2, text="DropAlt:").pack(side="left")
        self.pl_drop_alt_var = tk.StringVar(value=str(self._payload_delivery_flags.get("--drop-alt", "6.0")))
        self.pl_drop_alt_var.trace_add("write", lambda *_: self._sync_quick_payload_flags())
        ttk.Entry(pl_row2, textvariable=self.pl_drop_alt_var, width=4).pack(side="left", padx=(2, 6))

        ttk.Label(pl_row2, text="Delay:").pack(side="left")
        self.pl_delay_var = tk.StringVar(value=str(self._payload_delivery_flags.get("--delay", "10")))
        self.pl_delay_var.trace_add("write", lambda *_: self._sync_quick_payload_flags())
        ttk.Entry(pl_row2, textvariable=self.pl_delay_var, width=4).pack(side="left", padx=(2, 6))

        self.pl_dry_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(pl_row2, text="Dry Run", variable=self.pl_dry_var, command=self._sync_quick_payload_flags).pack(side="left")

        self.pl_preview_lbl = ttk.Label(pl_card, text="", font=("Consolas", 8), foreground="#555555", wraplength=600)
        self.pl_preview_lbl.pack(anchor="w", padx=8, pady=(0, 2))

        pl_btns = ttk.Frame(pl_card)
        pl_btns.pack(fill="x", padx=8, pady=(2, 6))
        self.pl_start_vis_btn = ttk.Button(pl_btns, text="Start Vision", command=self._start_payload_vision)
        self.pl_start_vis_btn.pack(side="left", expand=True, fill="x", padx=(0, 3))
        self.pl_stop_vis_btn = ttk.Button(
            pl_btns, text="Stop Vision", command=lambda: self._send_cmd(self._active_payload_sysid(), rc.CMD_STOP_SCOUT)
        )
        self.pl_stop_vis_btn.pack(side="left", expand=True, fill="x", padx=3)
        self.pl_upload_tgts_btn = ttk.Button(pl_btns, text="Send Assigned Targets", command=self._upload_assigned_targets)
        self.pl_upload_tgts_btn.pack(side="left", expand=True, fill="x", padx=3)
        self.pl_start_mis_btn = ttk.Button(pl_btns, text="Start Delivery", command=self._start_payload_delivery)
        self.pl_start_mis_btn.pack(side="left", expand=True, fill="x", padx=3)
        self.pl_stop_mis_btn = ttk.Button(
            pl_btns, text="Stop Delivery", command=lambda: self._send_cmd(self._active_payload_sysid(), rc.CMD_STOP_MISSION)
        )
        self.pl_stop_mis_btn.pack(side="left", expand=True, fill="x", padx=(3, 0))

        # --- Middle/Bottom Main Paned Area ---
        main_pane = ttk.PanedWindow(self.root, orient="horizontal")
        main_pane.pack(fill="both", expand=True, **pad)

        left_pane = ttk.Frame(main_pane)
        right_pane = ttk.Frame(main_pane)
        main_pane.add(left_pane, weight=3)
        main_pane.add(right_pane, weight=2)

        # --- Survivor Table (Left-Top) ---
        surv_frame = ttk.LabelFrame(left_pane, text="Detected Survivors Table (Zero-Loss Synced from Scout)")
        surv_frame.pack(fill="both", expand=False, pady=(0, 5))

        cols = ("id", "lat", "lon", "conf", "time", "assigned", "status")
        self.surv_tree = ttk.Treeview(surv_frame, columns=cols, show="headings", height=6, selectmode="extended")
        headings = {
            "id": ("ID", 45),
            "lat": ("Latitude", 120),
            "lon": ("Longitude", 120),
            "conf": ("Conf", 60),
            "time": ("Detected At", 90),
            "assigned": ("Assigned To", 95),
            "status": ("Delivery Status", 110),
        }
        for c, (txt, w) in headings.items():
            self.surv_tree.heading(c, text=txt)
            self.surv_tree.column(c, width=w, anchor="center")
        self.surv_tree.pack(fill="x", padx=6, pady=(4, 2))

        surv_bar = ttk.Frame(surv_frame)
        surv_bar.pack(fill="x", padx=6, pady=(2, 5))
        ttk.Button(surv_bar, text="Assign -> Payload 1", command=lambda: self._assign_selected("Payload 1")).pack(side="left", padx=(0, 4))
        ttk.Button(surv_bar, text="Assign -> Payload 2", command=lambda: self._assign_selected("Payload 2")).pack(side="left", padx=(0, 4))
        ttk.Button(surv_bar, text="Assign All -> Active", command=self._assign_all_to_active).pack(side="left", padx=(0, 8))
        ttk.Button(surv_bar, text="+ Add Coord", command=self._add_manual_survivor).pack(side="left", padx=(0, 4))
        ttk.Button(surv_bar, text="Remove", command=self._remove_selected_survivors).pack(side="left", padx=(0, 4))
        ttk.Button(surv_bar, text="Clear", command=self._clear_survivors).pack(side="left", padx=(0, 8))
        self.sync_surv_btn = ttk.Button(surv_bar, text="Sync from Scout", command=self._sync_from_scout)
        self.sync_surv_btn.pack(side="right", padx=(4, 0))
        ttk.Button(surv_bar, text="Export CSV", command=self._export_survivors_csv).pack(side="right", padx=(4, 0))
        ttk.Button(surv_bar, text="Import CSV/JSON", command=self._import_survivors_file).pack(side="right")

        # --- Tabbed Consoles + Messages (Left-Bottom) ---
        nb = ttk.Notebook(left_pane)
        nb.pack(fill="both", expand=True)

        self.sc_vis_log = self._make_console_tab(nb, "Scout Vision")
        self.sc_mis_log = self._make_console_tab(nb, "Scout Sweep")
        self.pl_vis_log = self._make_console_tab(nb, "Payload Vision")
        self.pl_mis_log = self._make_console_tab(nb, "Payload Delivery")
        self.msg_text = self._make_console_tab(nb, "Pixhawk Messages")

        # --- Live Video Preview Panel (Right) ---
        video_frame = ttk.LabelFrame(right_pane, text="Live Video Telemetry (5.8 GHz FPV / USB Capture)")
        video_frame.pack(fill="both", expand=True, padx=(6, 0))

        v_row1 = ttk.Frame(video_frame)
        v_row1.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(v_row1, text="Source:").pack(side="left")
        self.video_src_var = tk.StringVar(value="1" if sys.platform == "win32" else "0")
        self.video_src_combo = ttk.Combobox(v_row1, textvariable=self.video_src_var, values=["0", "1", "2"], width=14)
        self.video_src_combo.pack(side="left", padx=(4, 4))
        self.scan_cam_btn = ttk.Button(v_row1, text="Scan", width=6, command=self._scan_video_sources)
        self.scan_cam_btn.pack(side="left", padx=(0, 6))

        self.video_backend_var = tk.StringVar(value="DirectShow (USB)" if sys.platform == "win32" else "Auto")
        ttk.Combobox(
            v_row1,
            textvariable=self.video_backend_var,
            values=["DirectShow (USB)", "Auto"] if sys.platform == "win32" else ["Auto"],
            width=15,
            state="readonly",
        ).pack(side="left", padx=(0, 6))

        self.video_res_var = tk.StringVar(value="Auto")
        ttk.Combobox(
            v_row1,
            textvariable=self.video_res_var,
            values=["Auto", "640x480 (NTSC)", "720x480 (NTSC)", "720x576 (PAL)", "1280x720"],
            width=14,
            state="readonly",
        ).pack(side="left")

        v_row2 = ttk.Frame(video_frame)
        v_row2.pack(fill="x", padx=6, pady=(2, 4))
        self.video_start_btn = ttk.Button(v_row2, text="Start Video", command=self._start_video)
        self.video_start_btn.pack(side="left", padx=(0, 4))
        self.video_stop_btn = ttk.Button(v_row2, text="Stop Video", command=self._stop_video, state="disabled")
        self.video_stop_btn.pack(side="left", padx=(0, 4))
        self.video_popout_btn = ttk.Button(v_row2, text="Pop Out", command=self._toggle_video_popout)
        self.video_popout_btn.pack(side="left", padx=(0, 4))
        self.video_snap_btn = ttk.Button(v_row2, text="Snapshot", command=self._save_video_snapshot, state="disabled")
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
            "Select USB FPV Receiver source and click Start Video"
            if deps_ok
            else "Missing video packages: pip install opencv-python pillow"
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

    def _make_console_tab(self, nb: ttk.Notebook, title: str) -> scrolledtext.ScrolledText:
        tab = ttk.Frame(nb)
        nb.add(tab, text=title)
        txt = scrolledtext.ScrolledText(
            tab, wrap="word", font=("Consolas", 9), height=11, state="disabled", bg="#111418", fg="#e6edf3"
        )
        txt.pack(fill="both", expand=True, padx=4, pady=(4, 2))
        ttk.Button(tab, text=f"Clear {title}", command=lambda w=txt: self._clear_widget(w)).pack(
            anchor="e", padx=4, pady=(0, 4)
        )
        return txt

    # ------------------------------------------------------------------
    # Controls & Flag Management
    # ------------------------------------------------------------------
    def _refresh_ports(self) -> None:
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set(ports[0])

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for btn in (
            self.sc_start_vis_btn,
            self.sc_stop_vis_btn,
            self.sc_start_mis_btn,
            self.sc_stop_mis_btn,
            self.sc_upload_kml_btn,
            self.pl_start_vis_btn,
            self.pl_stop_vis_btn,
            self.pl_upload_tgts_btn,
            self.pl_start_mis_btn,
            self.pl_stop_mis_btn,
            self.sync_surv_btn,
        ):
            btn.configure(state=state)

    def _current_scout_vision_flags(self) -> Dict[str, Any]:
        return self._scout_vision_flags_by_script.setdefault(self._scout_vision_script, {})

    def _on_scout_vision_script_changed(self) -> None:
        selected = self.sc_vis_script_var.get().strip()
        if selected in rc.SCOUT_SCRIPTS:
            self._scout_vision_script = selected
        self._update_previews()

    def _sync_quick_scout_flags(self) -> None:
        if not hasattr(self, "sc_preview_lbl"):
            return
        for flag, var in (
            ("--kml", self.sc_kml_var),
            ("--alt", self.sc_alt_var),
            ("--speed", self.sc_speed_var),
            ("--corner-delay", self.sc_corner_delay_var),
            ("--delay", self.sc_delay_var),
        ):
            v = var.get().strip()
            if v:
                self._scout_sweep_flags[flag] = v
            else:
                self._scout_sweep_flags.pop(flag, None)
        if self.sc_plan_grid_var.get():
            self._scout_sweep_flags["--plan-grid"] = True
            self._scout_sweep_flags.pop("--raw-waypoints", None)
        else:
            self._scout_sweep_flags.pop("--plan-grid", None)
        if self.sc_dry_var.get():
            self._scout_sweep_flags["--dry-run"] = True
        else:
            self._scout_sweep_flags.pop("--dry-run", None)
        self._update_previews()

    def _sync_quick_payload_flags(self) -> None:
        if not hasattr(self, "pl_preview_lbl"):
            return
        for flag, var in (
            ("--servo-channels", self.pl_servos_var),
            ("--alt", self.pl_alt_var),
            ("--drop-alt", self.pl_drop_alt_var),
            ("--delay", self.pl_delay_var),
        ):
            v = var.get().strip()
            if v:
                self._payload_delivery_flags[flag] = v
            else:
                self._payload_delivery_flags.pop(flag, None)
        if self.pl_dry_var.get():
            self._payload_delivery_flags["--dry-run"] = True
        else:
            self._payload_delivery_flags.pop("--dry-run", None)
        self._update_previews()

    def _update_previews(self) -> None:
        script = self._scout_vision_script
        vis_spec = rc.get_scout_flag_spec(script)
        try:
            vis_args = rc.build_flag_args(vis_spec, self._current_scout_vision_flags())
        except Exception as exc:
            vis_args = [f"<invalid: {exc}>"]
        self.sc_vis_preview_lbl.configure(text=f"Vision: {script} " + " ".join(vis_args))

        try:
            sc_args = rc.build_flag_args(rc.SCOUT_SWEEP_FLAG_SPEC, self._scout_sweep_flags)
        except Exception as exc:
            sc_args = [f"<invalid: {exc}>"]
        self.sc_preview_lbl.configure(text="Sweep: scout_sweep.py " + " ".join(sc_args))

        try:
            pl_args = rc.build_flag_args(rc.PAYLOAD_DELIVERY_FLAG_SPEC, self._payload_delivery_flags)
        except Exception as exc:
            pl_args = [f"<invalid: {exc}>"]
        self.pl_preview_lbl.configure(text="Delivery: payload_delivery.py " + " ".join(pl_args))

    def _edit_scout_vision_flags(self) -> None:
        script = self._scout_vision_script
        spec = rc.get_scout_flag_spec(script)

        def _apply(new_flags: Dict[str, Any]) -> None:
            self._scout_vision_flags_by_script[script] = new_flags
            self._update_previews()

        FlagEditorDialog(
            self.root,
            f"Scout Vision Flags ({script})",
            spec,
            self._current_scout_vision_flags(),
            _apply,
        )

    def _edit_scout_sweep_flags(self) -> None:
        def _apply(new_flags: Dict[str, Any]) -> None:
            self._scout_sweep_flags = new_flags
            self.sc_kml_var.set(str(new_flags.get("--kml", "")))
            self.sc_alt_var.set(str(new_flags.get("--alt", "")))
            self.sc_speed_var.set(str(new_flags.get("--speed", "")))
            self.sc_corner_delay_var.set(str(new_flags.get("--corner-delay", "")))
            self.sc_delay_var.set(str(new_flags.get("--delay", "")))
            self.sc_plan_grid_var.set(bool(new_flags.get("--plan-grid", False)))
            self.sc_dry_var.set(bool(new_flags.get("--dry-run", False)))
            self._update_previews()

        FlagEditorDialog(
            self.root,
            "Scout Sweep Flags (scout_sweep.py)",
            rc.SCOUT_SWEEP_FLAG_SPEC,
            self._scout_sweep_flags,
            _apply,
        )

    def _edit_payload_vision_flags(self) -> None:
        def _apply(new_flags: Dict[str, Any]) -> None:
            self._payload_vision_flags = new_flags

        FlagEditorDialog(
            self.root,
            "Payload Vision Flags (pi_scout_runner.py)",
            rc.SCOUT_FLAG_SPEC,
            self._payload_vision_flags,
            _apply,
        )

    def _edit_payload_delivery_flags(self) -> None:
        def _apply(new_flags: Dict[str, Any]) -> None:
            self._payload_delivery_flags = new_flags
            self.pl_servos_var.set(str(new_flags.get("--servo-channels", "")))
            self.pl_alt_var.set(str(new_flags.get("--alt", "")))
            self.pl_drop_alt_var.set(str(new_flags.get("--drop-alt", "")))
            self.pl_delay_var.set(str(new_flags.get("--delay", "")))
            self.pl_dry_var.set(bool(new_flags.get("--dry-run", False)))
            self._update_previews()

        FlagEditorDialog(
            self.root,
            "Payload Delivery Flags (payload_delivery.py)",
            rc.PAYLOAD_DELIVERY_FLAG_SPEC,
            self._payload_delivery_flags,
            _apply,
        )

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def _toggle_connect(self) -> None:
        if self.bridge is not None:
            self.bridge.stop()
            self.bridge = None
            self.connect_btn.configure(text="Connect")
            self._set_controls_enabled(False)
            self._set_note("Disconnected")
            return

        port = self.port_var.get().strip()
        if not port:
            self._set_note("Select a COM port first.")
            return
        try:
            baud = int(self.baud_var.get().strip())
            mp_port = int(self.mp_port_var.get().strip() or "0")
        except ValueError:
            self._set_note("Invalid baud or UDP port.")
            return

        udp_mode = (
            SwarmMavlinkBridge.UDP_MODE_HOST
            if self.udp_mode_var.get().startswith("UDPCI")
            else SwarmMavlinkBridge.UDP_MODE_PUSH
        )
        bridge = SwarmMavlinkBridge(
            port=port,
            baud=baud,
            mp_udp_port=mp_port,
            on_event=self.events.put,
            udp_mode=udp_mode,
        )
        try:
            bridge.start()
        except Exception as exc:
            self._set_note(f"Failed to open {port}: {exc}")
            return

        self.bridge = bridge
        self.connect_btn.configure(text="Disconnect")
        self._set_controls_enabled(True)
        self._set_note(f"Connected {port} @ {baud} (multipoint)")

    def _send_cmd(self, target_sys: int, cmd_id: int, arg_text: str = "") -> None:
        if not self.bridge:
            return
        self._set_note(f"[Sys{target_sys}] Sending {rc.CMD_NAMES.get(cmd_id, cmd_id)}...")
        self.bridge.send_command(target_sys, cmd_id, arg_text=arg_text)

    def _upload_scout_kml(self) -> None:
        if not self.bridge:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select Ordered Waypoint or Boundary KML to upload to Scout Pi",
            filetypes=[("KML files", "*.kml"), ("All files", "*.*")],
        )
        if not path:
            return
        self.sc_upload_kml_btn.configure(state="disabled")
        self.bridge.upload_kml(self._scout_sysid(), path)

    def _start_scout_vision(self) -> None:
        if not self.bridge:
            return
        script = self._scout_vision_script
        spec = rc.get_scout_flag_spec(script)
        flags = self._current_scout_vision_flags()
        try:
            rc.build_flag_args(spec, flags)
        except ValueError as exc:
            self._set_note(f"[Scout Vision] Invalid flag: {exc}")
            return
        payload = dict(flags)
        payload["script"] = script
        sysid = self._scout_sysid()
        self._set_note(f"[Sys{sysid}] Starting Scout Vision ({script})...")
        self.bridge.send_command(sysid, rc.CMD_START_SCOUT, args_dict=payload)

    def _start_scout_sweep(self) -> None:
        if not self.bridge:
            return
        try:
            rc.build_flag_args(rc.SCOUT_SWEEP_FLAG_SPEC, self._scout_sweep_flags)
        except ValueError as exc:
            self._set_note(f"[Scout Sweep] Invalid flag: {exc}")
            return
        if "--kml" not in self._scout_sweep_flags:
            self._set_note("[Scout Sweep] --kml is required.")
            return
        payload = dict(self._scout_sweep_flags)
        payload["script"] = "scout_sweep.py"
        sysid = self._scout_sysid()
        self._set_note(f"[Sys{sysid}] Starting Scout Sweep...")
        self.bridge.send_command(sysid, rc.CMD_START_MISSION, args_dict=payload)

    def _start_payload_vision(self) -> None:
        if not self.bridge:
            return
        try:
            rc.build_flag_args(rc.SCOUT_FLAG_SPEC, self._payload_vision_flags)
        except ValueError as exc:
            self._set_note(f"[Payload Vision] Invalid flag: {exc}")
            return
        sysid = self._active_payload_sysid()
        self._set_note(f"[Sys{sysid}] Starting Payload Vision...")
        self.bridge.send_command(sysid, rc.CMD_START_SCOUT, args_dict=dict(self._payload_vision_flags))

    def _upload_assigned_targets(self) -> None:
        if not self.bridge:
            return
        label = self._active_payload_label()
        sysid = self._active_payload_sysid()
        targets = [
            {"id": sid, "lat": s["lat"], "lon": s["lon"]}
            for sid, s in sorted(self._survivors.items())
            if s.get("assigned") == label
        ]
        if not targets:
            messagebox.showinfo(
                "No Assigned Targets",
                f"No survivors in the table are assigned to {label}.\n"
                "Select rows and click 'Assign -> Payload 1/2' (or 'Assign All -> Active') first.",
            )
            return
        self.pl_upload_tgts_btn.configure(state="disabled")
        self._set_note(f"[Sys{sysid}] Uploading {len(targets)} target(s) to {label}...")
        self.bridge.upload_targets(sysid, targets)

    def _start_payload_delivery(self) -> None:
        if not self.bridge:
            return
        try:
            rc.build_flag_args(rc.PAYLOAD_DELIVERY_FLAG_SPEC, self._payload_delivery_flags)
        except ValueError as exc:
            self._set_note(f"[Payload Delivery] Invalid flag: {exc}")
            return
        payload = dict(self._payload_delivery_flags)
        payload["script"] = "payload_delivery.py"
        sysid = self._active_payload_sysid()
        self._set_note(f"[Sys{sysid}] Starting Payload Delivery...")
        self.bridge.send_command(sysid, rc.CMD_START_MISSION, args_dict=payload)

    def _sync_from_scout(self) -> None:
        if not self.bridge:
            return
        max_id = max(self._survivors.keys(), default=0)
        self._send_cmd(self._scout_sysid(), rc.CMD_SYNC_SURVIVORS, arg_text=str(max_id))

    # ------------------------------------------------------------------
    # Survivor Table Management
    # ------------------------------------------------------------------
    def _upsert_survivor(self, sid: int, lat: float, lon: float, conf: float = 0.0, ts_str: str = "") -> None:
        existing = self._survivors.get(sid)
        if existing is None:
            self._survivors[sid] = {
                "id": sid,
                "lat": lat,
                "lon": lon,
                "conf": conf,
                "time": ts_str or time.strftime("%H:%M:%S"),
                "assigned": "Unassigned",
                "status": "Marked",
            }
        else:
            existing["lat"] = lat
            existing["lon"] = lon
            existing["conf"] = max(existing.get("conf", 0.0), conf)
        self._refresh_survivor_tree()

    def _refresh_survivor_tree(self) -> None:
        selected_ids = set(self.surv_tree.selection())
        self.surv_tree.delete(*self.surv_tree.get_children())
        for sid in sorted(self._survivors):
            s = self._survivors[sid]
            iid = str(sid)
            self.surv_tree.insert(
                "",
                "end",
                iid=iid,
                values=(
                    sid,
                    f"{s['lat']:.7f}",
                    f"{s['lon']:.7f}",
                    f"{s.get('conf', 0.0):.2f}",
                    s.get("time", ""),
                    s.get("assigned", "Unassigned"),
                    s.get("status", "Marked"),
                ),
            )
            if iid in selected_ids:
                self.surv_tree.selection_add(iid)

    def _assign_selected(self, label: str) -> None:
        sel = self.surv_tree.selection()
        if not sel:
            self._set_note("Select one or more rows in the Survivor Table first.")
            return
        for iid in sel:
            sid = int(iid)
            if sid in self._survivors:
                self._survivors[sid]["assigned"] = label
        self._refresh_survivor_tree()

    def _assign_all_to_active(self) -> None:
        label = self._active_payload_label()
        for s in self._survivors.values():
            s["assigned"] = label
        self._refresh_survivor_tree()

    def _add_manual_survivor(self) -> None:
        raw = simpledialog.askstring(
            "Add Survivor Coordinate",
            "Enter coordinate as 'lat,lon' (e.g. 17.519526,78.366561):",
            parent=self.root,
        )
        if not raw:
            return
        try:
            parts = [p.strip() for p in raw.split(",")]
            lat = float(parts[0])
            lon = float(parts[1])
        except Exception:
            messagebox.showerror("Invalid Coordinate", "Format must be: lat,lon")
            return
        next_id = max(self._survivors.keys(), default=0) + 1
        self._upsert_survivor(next_id, lat, lon, conf=1.0)

    def _remove_selected_survivors(self) -> None:
        for iid in self.surv_tree.selection():
            self._survivors.pop(int(iid), None)
        self._refresh_survivor_tree()

    def _clear_survivors(self) -> None:
        self._survivors.clear()
        self._refresh_survivor_tree()

    def _export_survivors_csv(self) -> None:
        if not self._survivors:
            self._set_note("No survivors to export.")
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=time.strftime("survivors_%Y%m%d_%H%M%S.csv"),
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "lat", "lon", "conf", "time", "assigned", "status"])
            for sid in sorted(self._survivors):
                s = self._survivors[sid]
                w.writerow([sid, f"{s['lat']:.7f}", f"{s['lon']:.7f}", s["conf"], s["time"], s["assigned"], s["status"]])
        self._set_note(f"Exported {len(self._survivors)} survivors -> {os.path.basename(path)}")

    def _import_survivors_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[("CSV / JSON files", "*.csv *.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            if path.lower().endswith(".json"):
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                items = raw.get("survivors", raw.get("targets", raw)) if isinstance(raw, dict) else raw
                for idx, it in enumerate(items, 1):
                    sid = int(it.get("id", it.get("survivor_id", idx)))
                    lat = float(it.get("lat", it.get("latitude")))
                    lon = float(it.get("lon", it.get("longitude")))
                    conf = float(it.get("conf", it.get("confidence", 1.0)))
                    self._upsert_survivor(sid, lat, lon, conf)
            else:
                with open(path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for idx, row in enumerate(reader, 1):
                        sid = int(row.get("id", idx))
                        lat = float(row.get("lat", row.get("latitude")))
                        lon = float(row.get("lon", row.get("longitude")))
                        conf = float(row.get("conf", row.get("confidence", 1.0)))
                        self._upsert_survivor(sid, lat, lon, conf)
            self._set_note(f"Imported survivors from {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror("Import Error", str(exc))

    # ------------------------------------------------------------------
    # Event Loop & Telemetry / Status Rendering
    # ------------------------------------------------------------------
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

    def _refresh_tlm_strip(self) -> None:
        tlm = self._tlm_by_sys.get(self._focus_tlm_sysid(), {})
        for key, fmt in (
            ("alt", "{:.1f}"),
            ("groundspeed", "{:.1f}"),
            ("dist_wp", "{:.1f}"),
            ("yaw", "{:.0f}"),
            ("vspeed", "{:+.1f}"),
            ("dist_mav", "{:.1f}"),
        ):
            val = tlm.get(key)
            self._tlm_labels[key].configure(text="--" if val is None else fmt.format(val))

    def _refresh_payload_status_labels(self) -> None:
        st = self._status_by_sys.get(self._active_payload_sysid())
        if not st:
            self.pl_vis_lbl.configure(text="Vision: --", foreground="#555555")
            self.pl_mis_lbl.configure(text="Delivery: --", foreground="#555555")
            return
        self.pl_vis_lbl.configure(
            text="Vision: RUNNING" if st["scout_running"] else "Vision: STOPPED",
            foreground="#1a7f37" if st["scout_running"] else "#cf222e",
        )
        self.pl_mis_lbl.configure(
            text="Delivery: RUNNING" if st["mission_running"] else "Delivery: STOPPED",
            foreground="#1a7f37" if st["mission_running"] else "#cf222e",
        )

    def _poll_events(self) -> None:
        sc_sys = self._scout_sysid()
        p1_sys = self._payload1_sysid()
        p2_sys = self._payload2_sysid()

        while True:
            try:
                ev = self.events.get_nowait()
            except queue.Empty:
                break

            kind = ev.get("kind")
            sysid = int(ev.get("sysid", 0))

            if kind == "pi_hb":
                self._pi_hb_by_sys[sysid] = ev["ts"]
            elif kind == "fc_hb":
                self._fc_hb_by_sys[sysid] = ev["ts"]
            elif kind == "tlm":
                self._tlm_by_sys[sysid] = dict(ev["data"])
                if sysid == self._focus_tlm_sysid():
                    self._refresh_tlm_strip()
            elif kind == "statustext":
                self._append_widget(self.msg_text, ev["text"], top=True)
            elif kind == "status":
                st = ev["data"]
                self._status_by_sys[sysid] = st
                if sysid == sc_sys:
                    self.sc_vis_lbl.configure(
                        text="Vision: RUNNING" if st["scout_running"] else "Vision: STOPPED",
                        foreground="#1a7f37" if st["scout_running"] else "#cf222e",
                    )
                    self.sc_mis_lbl.configure(
                        text="Sweep: RUNNING" if st["mission_running"] else "Sweep: STOPPED",
                        foreground="#1a7f37" if st["mission_running"] else "#cf222e",
                    )
                    # Gap-recovery sync if Scout has more survivors than Ground table
                    remote_sv = int(st.get("survivor_count", 0))
                    if remote_sv > len(self._survivors) and (time.time() - self._last_sync_req) > 2.5 and self.bridge:
                        self._last_sync_req = time.time()
                        max_id = max(self._survivors.keys(), default=0)
                        self.bridge.send_command(sc_sys, rc.CMD_SYNC_SURVIVORS, arg_text=str(max_id))
                if sysid == self._active_payload_sysid():
                    self._refresh_payload_status_labels()
            elif kind == "survivor":
                d = ev["data"]
                self._upsert_survivor(d["id"], d["lat"], d["lon"], d.get("conf", 0.0))
                self._set_note(f"[Scout] Received Survivor #{d['id']} ({d['lat']:.6f}, {d['lon']:.6f})")
            elif kind == "log":
                d = ev["data"]
                line = f"[Sys{sysid}] {d['line']}"
                if sysid == sc_sys:
                    w = self.sc_vis_log if d["target"] == rc.TARGET_SCOUT else self.sc_mis_log
                else:
                    w = self.pl_vis_log if d["target"] == rc.TARGET_SCOUT else self.pl_mis_log
                self._append_widget(w, line)
            elif kind == "ack":
                d = ev["data"]
                tag = "OK" if d["ok"] else "ERR"
                self._set_note(f"[Sys{sysid} {tag}] {d['note']}")
            elif kind == "stats":
                self.io_stats_lbl.configure(
                    text=f"MP UDP: {ev['udp_rx']}/{ev['udp_tx']} B | Ser: {ev['ser_rx']}/{ev['ser_tx']} B"
                )
            elif kind == "kml_done":
                self.sc_upload_kml_btn.configure(state="normal" if self.bridge else "disabled")
                if ev["ok"]:
                    self.sc_kml_var.set(ev["filename"])
                    self._set_note(f"[KML OK] {ev['note']}")
                else:
                    self._set_note(f"[KML ERR] {ev['note']}")
            elif kind == "targets_done":
                self.pl_upload_tgts_btn.configure(state="normal" if self.bridge else "disabled")
                if ev["ok"]:
                    label = "Payload 1" if sysid == p1_sys else "Payload 2"
                    for s in self._survivors.values():
                        if s.get("assigned") == label:
                            s["status"] = "Uploaded"
                    self._refresh_survivor_tree()
                    self._set_note(f"[Sys{sysid} Targets OK] {ev['note']}")
                else:
                    self._set_note(f"[Sys{sysid} Targets ERR] {ev['note']}")
            elif kind == "video_scan":
                self._scanning_cams = False
                self.scan_cam_btn.configure(state="normal")
                found = ev.get("sources", [])
                if found:
                    self.video_src_combo["values"] = found
                    if self.video_src_var.get().strip() not in found:
                        self.video_src_var.set(found[-1] if len(found) > 1 else found[0])
                    self.video_status_lbl.configure(text=f"Found {len(found)} camera(s)", foreground="#1a7f37")
                else:
                    self.video_status_lbl.configure(text="No USB cameras found", foreground="#cf222e")
            elif kind in ("error", "info"):
                self._set_note(ev["text"])

        now = time.time()
        for lbl, name, sid in (
            (self.scout_link_lbl, "Scout", sc_sys),
            (self.p1_link_lbl, "Payload 1", p1_sys),
            (self.p2_link_lbl, "Payload 2", p2_sys),
        ):
            if self.bridge is None:
                lbl.configure(text=f"{name} (Sys{sid}): Disconnected", foreground="gray")
            else:
                fc_ok = (now - self._fc_hb_by_sys.get(sid, 0.0)) < 3.5
                pi_ok = (now - self._pi_hb_by_sys.get(sid, 0.0)) < 3.5
                fc_t = "FC:OK" if fc_ok else "FC:--"
                pi_t = "Pi:OK" if pi_ok else "Pi:--"
                color = "#1a7f37" if (fc_ok and pi_ok) else ("#9a6700" if (fc_ok or pi_ok) else "#cf222e")
                lbl.configure(text=f"{name} (Sys{sid}): {fc_t} | {pi_t}", foreground=color)

        self.root.after(100, self._poll_events)

    # ------------------------------------------------------------------
    # Live Video Preview (5.8 GHz FPV / USB Capture)
    # ------------------------------------------------------------------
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
        self.video_label.configure(image="", text="Video stopped.", fg="#8b949e")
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
        win.title("SARX Swarm Live FPV Video")
        win.geometry("960x600")
        win.configure(bg="#0d1117")
        lbl = tk.Label(win, bg="#0d1117", fg="#8b949e", text="Waiting for video...", font=("Segoe UI", 11))
        lbl.pack(fill="both", expand=True)
        win.protocol("WM_DELETE_WINDOW", self._close_video_popout)
        self._video_popout = win
        self._video_popout_label = lbl
        self.video_popout_btn.configure(text="Dock Video")
        self._video_last_seq = -1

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
            return
        snap_dir = os.path.join(SCRIPT_DIR, "snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        out_path = os.path.join(snap_dir, time.strftime("fpv_%Y-%m-%d_%H-%M-%S.png"))
        if cv2.imwrite(out_path, frame):
            self._set_note(f"[Video] Saved snapshot -> {out_path}")

    def _draw_telemetry_hud(self, frame: Any) -> None:
        assert cv2 is not None
        h, w = frame.shape[:2]
        tlm = self._tlm_by_sys.get(self._focus_tlm_sysid(), {})
        alt = "--" if tlm.get("alt") is None else f"{tlm['alt']:.1f}m"
        gs = "--" if tlm.get("groundspeed") is None else f"{tlm['groundspeed']:.1f}m/s"
        yaw = "--" if tlm.get("yaw") is None else f"{tlm['yaw']:.0f}deg"
        dist = "--" if tlm.get("dist_mav") is None else f"{tlm['dist_mav']:.0f}m"
        hud = f"[{self.tlm_focus_var.get()}] ALT {alt} | GS {gs} | YAW {yaw} | DIST {dist}"
        cv2.rectangle(frame, (0, 0), (w, 26), (16, 20, 26), -1)
        cv2.putText(frame, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 235, 255), 1, cv2.LINE_AA)

    def _poll_video(self) -> None:
        if self._video_worker is None:
            self.root.after(150, self._poll_video)
            return

        seq, bgr, _fps, _res, status_txt, status_col = self._video_worker.get_snapshot(self._video_last_seq)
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
    SwarmLauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
