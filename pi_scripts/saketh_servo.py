#!/usr/bin/env python3
"""Standalone Raspberry Pi Waypoint Servo-Drop Mission Script.

Based on pi_scripts/saketh.py, without vision diversion. Runs directly on the
Pi (or via pi_cmd_bridge.py), loads waypoints from a local .kml file, and
triggers one servo channel per waypoint in sequence:

  1. Pre-arm checks (GPS 3D fix, satellites, HDOP, battery) -> store takeoff GPS
  2. Set active servos to CLOSED (default 900 us) -> GUIDED -> ARM -> Takeoff
  3. Navigate through all KML waypoints in order, toggling active servos
     sequentially (default 9,10,11,12,13 minus any --ignore-servos, wrapping
     around round-robin if there are more waypoints than active servos):
       - Start at 900 us (closed) -> switch to 1600 us (open) on first pass
       - Toggle 900 <-> 1600 on subsequent passes if wrapped around
  4. Return to the stored takeoff (launch) coordinate (or --land if given) and LAND

Dry-run mode (--dry-run):
  - Parses KML and prints the Waypoint -> Servo Channel plan
  - Connects to Pixhawk over MAVLink and checks GPS/battery/mode/armed state
  - Queries SERVO<ch>_FUNCTION, SERVO<ch>_MIN, SERVO<ch>_MAX, SERVO<ch>_TRIM
  - Refuses to actuate if armed; otherwise cycle-tests each servo channel
    (close -> open -> close) and verifies COMMAND_ACK + SERVO_OUTPUT_RAW

Safety:
  - Pilot RC mode switch always wins: leaving GUIDED immediately aborts
    setpoint streaming and exits cleanly.
  - Ctrl+C during countdown aborts before arming; Ctrl+C in flight stops
    setpoint streaming (leaving vehicle hovering in GUIDED).
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil


DIALECT = "ardupilotmega"


@dataclass
class Waypoint:
    lat: float
    lon: float
    alt: float  # relative altitude in meters


@dataclass
class Telemetry:
    connected: bool = False
    lat: float = 0.0
    lon: float = 0.0
    rel_alt: float = 0.0
    vx_ms: float = 0.0
    vy_ms: float = 0.0
    groundspeed_ms: float = 0.0
    hdg_deg: Optional[float] = None
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: Optional[float] = None
    rollspeed_dps: float = 0.0
    pitchspeed_dps: float = 0.0
    yawspeed_dps: float = 0.0
    attitude_seen: bool = False
    attitude_ts: float = 0.0
    global_pos_ts: float = 0.0
    rangefinder_m: Optional[float] = None
    rangefinder_ts: float = 0.0
    armed: bool = False
    mode: str = ""
    fix_type: int = 0
    satellites: int = 0
    hdop: float = 99.9
    voltage_v: float = 0.0
    battery_remaining: int = -1
    last_heartbeat: float = 0.0
    last_arm_ack_result: Optional[int] = None
    last_takeoff_ack_result: Optional[int] = None
    last_servo_ack_result: Optional[int] = None
    last_servo_ack_ts: float = 0.0
    gps_seen: bool = False
    global_pos_seen: bool = False
    rx_count: int = 0
    servo_raw: Dict[int, int] = field(default_factory=dict)
    servo_raw_ts: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def parse_lat_lon(text: str) -> Tuple[float, float]:
    """Parse 'lat,lon' string into (lat, lon) floats."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'lat,lon', got: {text!r}")
    lat = float(parts[0])
    lon = float(parts[1])
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"Coordinates out of range: lat={lat}, lon={lon}")
    return lat, lon


def parse_servo_channels(text: str, allow_empty: bool = False) -> List[int]:
    """Parse comma-separated servo channel numbers like '9,10,11,12,13'."""
    channels: List[int] = []
    for raw in text.split(","):
        tok = raw.strip()
        if not tok:
            continue
        ch = int(tok)
        if not (1 <= ch <= 16):
            raise ValueError(f"Servo channel {ch} out of valid MAVLink range [1..16]")
        channels.append(ch)
    if not channels and not allow_empty:
        raise ValueError("At least one servo channel must be specified in --servo-channels")
    return channels


def resolve_active_servos(channels: List[int], ignore_channels: List[int]) -> List[int]:
    """Return ordered servo channels excluding any channels in ignore_channels."""
    ignore_set = set(ignore_channels)
    return [ch for ch in channels if ch not in ignore_set]


def parse_kml(kml_path: str, default_alt_m: float, use_kml_alt: bool = False) -> List[Waypoint]:
    """Parse a KML file into an ordered list of Waypoints.

    KML stores coordinates as 'lon,lat[,alt]'. By default, KML altitudes are
    ignored (Google Earth exports AMSL ground elevation) and all waypoints use
    default_alt_m. Set use_kml_alt=True to honor positive KML altitudes.
    Consecutive duplicate points are removed.
    """
    tree = ET.parse(kml_path)
    root = tree.getroot()

    raw_wps: List[Waypoint] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] != "coordinates":
            continue
        text = (elem.text or "").strip()
        if not text:
            continue
        for token in text.split():
            parts = token.split(",")
            if len(parts) < 2:
                continue
            try:
                lon = float(parts[0])
                lat = float(parts[1])
                alt = float(parts[2]) if len(parts) >= 3 else 0.0
            except ValueError:
                continue
            if not (math.isfinite(lat) and math.isfinite(lon)):
                continue
            wp_alt = alt if (use_kml_alt and math.isfinite(alt) and alt > 0.0) else default_alt_m
            raw_wps.append(Waypoint(lat=lat, lon=lon, alt=wp_alt))

    deduped: List[Waypoint] = []
    for wp in raw_wps:
        if deduped:
            prev = deduped[-1]
            if abs(prev.lat - wp.lat) < 1e-9 and abs(prev.lon - wp.lon) < 1e-9:
                continue
        deduped.append(wp)
    return deduped


def mav_result_name(result: Optional[int]) -> str:
    """Human-readable MAV_RESULT string."""
    names = {
        0: "ACCEPTED",
        1: "TEMPORARILY_REJECTED",
        2: "DENIED",
        3: "UNSUPPORTED",
        4: "FAILED",
        5: "IN_PROGRESS",
        6: "CANCELLED",
    }
    if result is None:
        return "TIMEOUT/NONE"
    return names.get(result, f"CODE_{result}")


class MavClient:
    """Minimal pymavlink wrapper for GUIDED flight & servo control on the Pi."""

    def __init__(self, conn_str: str, baud: int = 115200):
        self.conn_str = conn_str
        self.master = mavutil.mavlink_connection(
            conn_str, baud=baud, source_system=1, source_component=191, dialect=DIALECT
        )
        self.tlm = Telemetry()
        self._running = True
        self._target_sys = 1
        self._target_comp = 1
        self._gps1_seen = False
        self._mav_lock = threading.Lock()
        self._pump_thread: Optional[threading.Thread] = None
        self._last_pump_err_log = 0.0
        self._params: Dict[str, float] = {}
        self._param_event = threading.Event()
        # Timestamped attitude ring buffer: (monotonic_ts, roll_deg, pitch_deg, yaw_deg)
        self._att_history: "deque[Tuple[float, float, float, float]]" = deque(maxlen=200)
        self._att_lock = threading.Lock()

    def set_message_interval(self, msg_id: int, rate_hz: float) -> None:
        """Request a specific MAVLink message at rate_hz (0 to disable)."""
        interval_us = int(1e6 / rate_hz) if rate_hz > 0 else -1
        with self._mav_lock:
            self.master.mav.command_long_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                0,
                msg_id,
                interval_us,
                0, 0, 0, 0, 0,
            )

    def request_streams(self) -> None:
        """Request attitude, GPS, global position, rangefinder, battery, and servo output streams."""
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 25.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, 2.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GPS2_RAW, 2.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_DISTANCE_SENSOR, 10.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_VFR_HUD, 5.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, 2.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_SERVO_OUTPUT_RAW, 5.0)
        with self._mav_lock:
            self.master.mav.request_data_stream_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS,
                2,
                1,
            )
            self.master.mav.request_data_stream_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_DATA_STREAM_POSITION,
                5,
                1,
            )
            self.master.mav.request_data_stream_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_DATA_STREAM_RC_CHANNELS,
                5,
                1,
            )

    def wait_heartbeat(self, timeout: float = 30.0) -> bool:
        print(f"[mav] Waiting for flight controller heartbeat on {self.conn_str} ...")
        deadline = time.time() + timeout
        seen_other = set()
        while time.time() < deadline:
            hb = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is None or hb.get_type() != "HEARTBEAT":
                continue
            src_sys = hb.get_srcSystem()
            src_comp = hb.get_srcComponent()
            hb_type = getattr(hb, "type", None)
            hb_ap = getattr(hb, "autopilot", mavutil.mavlink.MAV_AUTOPILOT_INVALID)
            is_autopilot = (
                src_comp == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
                and hb_ap != mavutil.mavlink.MAV_AUTOPILOT_INVALID
                and hb_type
                not in (
                    mavutil.mavlink.MAV_TYPE_GCS,
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                )
            )
            if is_autopilot:
                self._target_sys = src_sys or 1
                self._target_comp = src_comp or 1
                self.master.target_system = self._target_sys
                self.master.target_component = self._target_comp
                with self.tlm._lock:
                    self.tlm.connected = True
                    self.tlm.armed = bool(
                        hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                    )
                    self.tlm.mode = mavutil.mode_string_v10(hb)
                    self.tlm.last_heartbeat = time.time()
                    self.tlm.rx_count += 1
                print(
                    f"[mav] Connected (sys={self._target_sys}, comp={self._target_comp}, "
                    f"mode={self.tlm.mode}, armed={self.tlm.armed})"
                )
                self.request_streams()
                return True
            if (src_sys, src_comp) not in seen_other:
                seen_other.add((src_sys, src_comp))
                print(
                    f"[mav] Ignoring non-autopilot heartbeat (sys={src_sys}, comp={src_comp}, "
                    f"type={hb_type}); still waiting for Pixhawk (comp=1)..."
                )
        return False

    def start(self) -> None:
        self._pump_thread = threading.Thread(target=self._pump, daemon=True)
        self._pump_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._pump_thread and self._pump_thread.is_alive():
            self._pump_thread.join(timeout=1.0)
        with self._mav_lock:
            try:
                self.master.close()
            except Exception:
                pass

    def _pump(self) -> None:
        while self._running:
            drained = 0
            try:
                while self._running and drained < 64:
                    with self._mav_lock:
                        msg = self.master.recv_match(blocking=False)
                    if msg is None:
                        break
                    drained += 1
                    if msg.get_type() == "BAD_DATA":
                        continue
                    src_sys = msg.get_srcSystem()
                    src_comp = msg.get_srcComponent()
                    is_vehicle = (
                        src_sys == self._target_sys
                        and (src_comp == self._target_comp or src_comp == 1)
                        and getattr(msg, "type", None) != mavutil.mavlink.MAV_TYPE_GCS
                    )
                    if not is_vehicle:
                        continue

                    t = msg.get_type()
                    if t == "STATUSTEXT":
                        raw = msg.text
                        text = (
                            raw.decode("utf-8", errors="replace")
                            if isinstance(raw, bytes)
                            else str(raw)
                        )
                        print(f"[fc] {text.rstrip(chr(0))}")
                        continue

                    if t == "PARAM_VALUE":
                        raw_id = msg.param_id
                        pid = (
                            raw_id.decode("utf-8", errors="replace")
                            if isinstance(raw_id, bytes)
                            else str(raw_id)
                        ).rstrip("\x00")
                        with self.tlm._lock:
                            self.tlm.rx_count += 1
                            self._params[pid] = float(msg.param_value)
                        self._param_event.set()
                        continue

                    with self.tlm._lock:
                        self.tlm.rx_count += 1
                        if t == "HEARTBEAT":
                            self.tlm.armed = bool(
                                msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                            )
                            self.tlm.mode = mavutil.mode_string_v10(msg)
                            self.tlm.last_heartbeat = time.time()
                        elif t == "ATTITUDE":
                            if (
                                math.isfinite(msg.roll)
                                and math.isfinite(msg.pitch)
                                and math.isfinite(msg.yaw)
                            ):
                                roll_d = math.degrees(msg.roll)
                                pitch_d = math.degrees(msg.pitch)
                                yaw_d = math.degrees(msg.yaw) % 360.0
                                now_mono = time.monotonic()
                                self.tlm.roll_deg = roll_d
                                self.tlm.pitch_deg = pitch_d
                                self.tlm.yaw_deg = yaw_d
                                rs = getattr(msg, "rollspeed", 0.0)
                                ps = getattr(msg, "pitchspeed", 0.0)
                                ys = getattr(msg, "yawspeed", 0.0)
                                if math.isfinite(rs):
                                    self.tlm.rollspeed_dps = math.degrees(rs)
                                if math.isfinite(ps):
                                    self.tlm.pitchspeed_dps = math.degrees(ps)
                                if math.isfinite(ys):
                                    self.tlm.yawspeed_dps = math.degrees(ys)
                                self.tlm.attitude_seen = True
                                self.tlm.attitude_ts = now_mono
                                with self._att_lock:
                                    self._att_history.append((now_mono, roll_d, pitch_d, yaw_d))
                        elif t == "GLOBAL_POSITION_INT":
                            self.tlm.global_pos_seen = True
                            self.tlm.global_pos_ts = time.monotonic()
                            self.tlm.lat = msg.lat / 1e7
                            self.tlm.lon = msg.lon / 1e7
                            self.tlm.rel_alt = msg.relative_alt / 1000.0
                            self.tlm.vx_ms = msg.vx / 100.0
                            self.tlm.vy_ms = msg.vy / 100.0
                            self.tlm.groundspeed_ms = math.hypot(
                                self.tlm.vx_ms, self.tlm.vy_ms
                            )
                            hdg = getattr(msg, "hdg", 65535)
                            if 0 <= hdg < 36000:
                                self.tlm.hdg_deg = hdg / 100.0
                        elif t == "DISTANCE_SENSOR":
                            orient = getattr(msg, "orientation", 25)
                            downward_code = getattr(
                                mavutil.mavlink, "MAV_SENSOR_ROTATION_PITCH_270", 25
                            )
                            if orient == downward_code:
                                dist_cm = int(getattr(msg, "current_distance", 0))
                                min_cm = int(getattr(msg, "min_distance", 0))
                                max_cm = int(getattr(msg, "max_distance", 65535))
                                upper_cm = max_cm if max_cm > 0 else 65535
                                if 0 < dist_cm < 65535 and dist_cm > min_cm and dist_cm < upper_cm:
                                    self.tlm.rangefinder_m = dist_cm / 100.0
                                    self.tlm.rangefinder_ts = time.monotonic()
                        elif t == "VFR_HUD":
                            if not self.tlm.global_pos_seen:
                                self.tlm.groundspeed_ms = float(
                                    getattr(msg, "groundspeed", self.tlm.groundspeed_ms)
                                )
                            if self.tlm.hdg_deg is None:
                                h = getattr(msg, "heading", -1)
                                if 0 <= h < 360:
                                    self.tlm.hdg_deg = float(h)
                        elif t in ("GPS_RAW_INT", "GPS2_RAW"):
                            if t == "GPS_RAW_INT":
                                self._gps1_seen = True
                            if t == "GPS_RAW_INT" or not self._gps1_seen or self.tlm.fix_type < 3:
                                self.tlm.gps_seen = True
                                self.tlm.fix_type = msg.fix_type
                                self.tlm.satellites = (
                                    msg.satellites_visible if msg.satellites_visible != 255 else 0
                                )
                                self.tlm.hdop = msg.eph / 100.0 if msg.eph != 65535 else 99.9
                        elif t == "SYS_STATUS":
                            self.tlm.voltage_v = (
                                msg.voltage_battery / 1000.0 if msg.voltage_battery != 65535 else 0.0
                            )
                            self.tlm.battery_remaining = msg.battery_remaining
                        elif t == "SERVO_OUTPUT_RAW":
                            for ch in range(1, 17):
                                val = getattr(msg, f"servo{ch}_raw", None)
                                if val is not None:
                                    self.tlm.servo_raw[ch] = int(val)
                            self.tlm.servo_raw_ts = time.time()
                        elif t == "COMMAND_ACK":
                            if msg.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM:
                                self.tlm.last_arm_ack_result = msg.result
                            elif msg.command == mavutil.mavlink.MAV_CMD_NAV_TAKEOFF:
                                self.tlm.last_takeoff_ack_result = msg.result
                            elif msg.command == mavutil.mavlink.MAV_CMD_DO_SET_SERVO:
                                self.tlm.last_servo_ack_result = msg.result
                                self.tlm.last_servo_ack_ts = time.time()
            except Exception as exc:
                if self._running:
                    now = time.time()
                    if now - self._last_pump_err_log >= 2.0:
                        self._last_pump_err_log = now
                        print(f"[mav-err] Telemetry pump error: {type(exc).__name__}: {exc}")
                time.sleep(0.05)
                continue

            if drained == 0:
                time.sleep(0.01)

    def snapshot(self) -> Telemetry:
        with self.tlm._lock:
            data = {k: v for k, v in self.tlm.__dict__.items() if k not in ("_lock", "servo_raw")}
            data["servo_raw"] = dict(self.tlm.servo_raw)
            return Telemetry(**data)

    def get_attitude_at(
        self, target_mono_ts: float, max_gap_s: float = 0.6
    ) -> Optional[Tuple[float, float, float]]:
        """Return (roll_deg, pitch_deg, yaw_deg) interpolated at target_mono_ts.

        Uses shortest-arc interpolation for yaw and falls back to the nearest
        buffered sample when target_mono_ts lies slightly outside the buffer.
        Returns None if no attitude sample is within max_gap_s.
        """
        with self._att_lock:
            if not self._att_history:
                return None
            samples = list(self._att_history)

        if target_mono_ts <= samples[0][0]:
            if abs(samples[0][0] - target_mono_ts) > max_gap_s:
                return None
            _, r, p, y = samples[0]
            return r, p, y

        if target_mono_ts >= samples[-1][0]:
            if abs(target_mono_ts - samples[-1][0]) > max_gap_s:
                return None
            _, r, p, y = samples[-1]
            return r, p, y

        for i in range(len(samples) - 1, 0, -1):
            t0, r0, p0, y0 = samples[i - 1]
            t1, r1, p1, y1 = samples[i]
            if t0 <= target_mono_ts <= t1:
                if (t1 - t0) > max_gap_s:
                    pick = samples[i] if (t1 - target_mono_ts) < (target_mono_ts - t0) else samples[i - 1]
                    if abs(pick[0] - target_mono_ts) > max_gap_s:
                        return None
                    return pick[1], pick[2], pick[3]
                alpha = (target_mono_ts - t0) / max(1e-6, t1 - t0)
                r = r0 + alpha * (r1 - r0)
                p = p0 + alpha * (p1 - p0)
                dy = ((y1 - y0 + 180.0) % 360.0) - 180.0
                y = (y0 + alpha * dy) % 360.0
                return r, p, y

        return None

    def get_param(self, name: str, timeout: float = 2.0) -> Optional[float]:
        """Read a single ArduPilot parameter by exact name."""
        with self.tlm._lock:
            self._params.pop(name, None)
        for _attempt in range(2):
            self._param_event.clear()
            with self._mav_lock:
                self.master.mav.param_request_read_send(
                    self._target_sys,
                    self._target_comp,
                    name.encode("ascii"),
                    -1,
                )
            deadline = time.time() + (timeout / 2.0)
            while time.time() < deadline:
                self._param_event.wait(timeout=0.1)
                self._param_event.clear()
                with self.tlm._lock:
                    if name in self._params:
                        return self._params[name]
        return None

    def set_mode(self, mode_name: str) -> None:
        with self._mav_lock:
            mode_id = self.master.mode_mapping()[mode_name]
            self.master.mav.set_mode_send(
                self._target_sys, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode_id
            )

    def arm(self) -> None:
        with self.tlm._lock:
            self.tlm.last_arm_ack_result = None
        with self._mav_lock:
            self.master.mav.command_long_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                1, 0, 0, 0, 0, 0, 0,
            )

    def takeoff(self, alt_m: float) -> None:
        with self.tlm._lock:
            self.tlm.last_takeoff_ack_result = None
        with self._mav_lock:
            self.master.mav.command_long_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                0,
                0, 0, 0, 0, 0, 0, alt_m,
            )

    def goto(self, lat: float, lon: float, alt_m: float) -> None:
        """Stream one GUIDED position target (position-only type_mask)."""
        with self._mav_lock:
            self.master.mav.set_position_target_global_int_send(
                0,
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                0b0000110111111000,
                int(lat * 1e7),
                int(lon * 1e7),
                alt_m,
                0, 0, 0, 0, 0, 0, 0, 0,
            )

    def goto_with_yaw(self, lat: float, lon: float, alt_m: float, yaw_deg: float) -> None:
        """Stream one GUIDED position+yaw target (0=North, 90=East clockwise)."""
        yaw_rad = math.radians(yaw_deg % 360.0)
        with self._mav_lock:
            self.master.mav.set_position_target_global_int_send(
                0,
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                0b0000100111111000,
                int(lat * 1e7),
                int(lon * 1e7),
                alt_m,
                0, 0, 0, 0, 0, 0, yaw_rad, 0,
            )

    def set_speed(self, speed_mps: float) -> None:
        """Set target groundspeed (m/s) via MAV_CMD_DO_CHANGE_SPEED."""
        with self._mav_lock:
            self.master.mav.command_long_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED,
                0,
                1,  # 1 = groundspeed
                float(speed_mps),
                -1,  # throttle unchanged
                0, 0, 0, 0,
            )

    def set_servo(
        self, servo_number: int, pwm: int, wait_ack: bool = True, timeout: float = 1.5
    ) -> Tuple[bool, Optional[int]]:
        """Send MAV_CMD_DO_SET_SERVO and optionally wait for COMMAND_ACK."""
        with self.tlm._lock:
            self.tlm.last_servo_ack_result = None
            self.tlm.last_servo_ack_ts = 0.0

        with self._mav_lock:
            self.master.mav.command_long_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                0,
                float(servo_number),
                float(pwm),
                0, 0, 0, 0, 0,
            )
        if not wait_ack:
            return True, None

        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.tlm._lock:
                res = self.tlm.last_servo_ack_result
            if res is not None:
                ok = res in (
                    mavutil.mavlink.MAV_RESULT_ACCEPTED,
                    mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
                )
                return ok, res
            time.sleep(0.05)
        return False, None

    def land(self) -> None:
        with self._mav_lock:
            self.master.mav.command_long_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_CMD_NAV_LAND,
                0,
                0, 0, 0, 0, 0, 0, 0,
            )
        try:
            self.set_mode("LAND")
        except Exception:
            pass


def get_effective_agl_m(
    tlm: Telemetry,
    fallback_alt_m: float,
    use_rangefinder: bool = True,
    max_age_s: float = 0.5,
    min_valid_m: float = 0.3,
    max_valid_m: float = 30.0,
    now_mono: Optional[float] = None,
) -> Tuple[float, str]:
    """Return (agl_m, source) using tilt-corrected downward rangefinder when fresh/valid.

    Falls back cleanly to GLOBAL_POSITION_INT.relative_alt ('EKF') or fallback_alt_m ('FALLBACK').
    """
    now = time.monotonic() if now_mono is None else float(now_mono)
    if (
        use_rangefinder
        and tlm.rangefinder_m is not None
        and tlm.rangefinder_ts > 0.0
        and (now - tlm.rangefinder_ts) <= max_age_s
        and min_valid_m <= tlm.rangefinder_m <= max_valid_m
    ):
        cos_tilt = math.cos(math.radians(tlm.roll_deg)) * math.cos(math.radians(tlm.pitch_deg))
        if cos_tilt > 0.2:
            return tlm.rangefinder_m * cos_tilt, "RF"
    if tlm.rel_alt > 0.5:
        return tlm.rel_alt, "EKF"
    return fallback_alt_m, "FALLBACK"


def check_guided_and_armed(tlm: Telemetry, guided_lost_count: int) -> Tuple[bool, int]:
    """Return (ok_to_continue, updated_guided_lost_count)."""
    if tlm.last_heartbeat > 0 and (time.time() - tlm.last_heartbeat) > 5.0:
        print("[abort] FC heartbeat lost (>5s) -> stopping autonomy.")
        return False, guided_lost_count
    if not tlm.armed:
        print("[abort] Vehicle disarmed -> stopping autonomy.")
        return False, guided_lost_count
    if tlm.mode.upper() != "GUIDED":
        guided_lost_count += 1
        if guided_lost_count >= 8:
            print(f"[abort] Mode changed to {tlm.mode} (pilot override) -> stopping autonomy.")
            return False, guided_lost_count
    else:
        guided_lost_count = 0
    return True, guided_lost_count


def audit_servo_params(
    mav: MavClient,
    channels: List[int],
    open_pwm: int,
    close_pwm: int,
) -> Tuple[bool, List[str]]:
    """Query SERVO<ch>_FUNCTION/MIN/MAX/TRIM and return (all_ok, warning_lines)."""
    all_ok = True
    warnings: List[str] = []
    print("\n[dry-run] Checking ArduPilot SERVO parameters...")

    for ch in channels:
        fn = mav.get_param(f"SERVO{ch}_FUNCTION")
        smin = mav.get_param(f"SERVO{ch}_MIN")
        smax = mav.get_param(f"SERVO{ch}_MAX")
        trim = mav.get_param(f"SERVO{ch}_TRIM")

        fn_str = f"{int(fn)}" if fn is not None else "?"
        min_str = f"{int(smin)}" if smin is not None else "?"
        max_str = f"{int(smax)}" if smax is not None else "?"
        trim_str = f"{int(trim)}" if trim is not None else "?"

        status_notes: List[str] = []
        if fn is None:
            all_ok = False
            status_notes.append("UNREADABLE")
        elif int(round(fn)) != 0:
            all_ok = False
            status_notes.append(f"FUNCTION={int(round(fn))} (MUST be 0 / Disabled!)")
            warnings.append(
                f"Set SERVO{ch}_FUNCTION = 0 in Mission Planner so DO_SET_SERVO can control ch {ch}."
            )

        if smin is not None and (open_pwm < smin or close_pwm < smin):
            all_ok = False
            low_val = min(open_pwm, close_pwm)
            status_notes.append(f"MIN={int(smin)} clamps {low_val}us!")
            warnings.append(
                f"Set SERVO{ch}_MIN <= {low_val} (currently {int(smin)}) or {low_val}us will be clamped."
            )

        if smax is not None and (open_pwm > smax or close_pwm > smax):
            all_ok = False
            high_val = max(open_pwm, close_pwm)
            status_notes.append(f"MAX={int(smax)} clamps {high_val}us!")
            warnings.append(
                f"Set SERVO{ch}_MAX >= {high_val} (currently {int(smax)}) or {high_val}us will be clamped."
            )

        tag = "OK" if not status_notes else "WARN: " + "; ".join(status_notes)
        print(
            f"  ch {ch:2d} (AUX{ch - 8 if ch >= 9 else ch}): "
            f"FUNC={fn_str}, MIN={min_str}, MAX={max_str}, TRIM={trim_str} -> {tag}"
        )

    return all_ok, warnings


def run_servo_dry_run(mav: MavClient, args: argparse.Namespace, channels: List[int]) -> int:
    """Run parameter audit and safe bench cycle-test (close -> open -> close) on all servos."""
    tlm = mav.snapshot()
    if tlm.armed:
        print("[error] Vehicle is ARMED! Disarm (and remove props) before running servo --dry-run.")
        return 1

    if any(ch < 9 for ch in channels):
        print(
            "[warn] One or more channels < 9 (MAIN1-8). On multirotors, channels 1-8 are usually motors!"
        )

    params_ok, param_warnings = audit_servo_params(
        mav, channels, args.servo_open_pwm, args.servo_close_pwm
    )

    print(
        f"\n[dry-run] Cycling {len(channels)} servo channel(s) "
        f"(CLOSE={args.servo_close_pwm}us -> OPEN={args.servo_open_pwm}us -> CLOSE={args.servo_close_pwm}us, "
        f"dwell={args.dry_run_dwell:.1f}s)..."
    )
    print("[dry-run] Watch each servo physically to confirm direction & endpoints.")

    cycle_ok = True
    steps = [
        ("CLOSE", args.servo_close_pwm),
        ("OPEN", args.servo_open_pwm),
        ("CLOSE", args.servo_close_pwm),
    ]

    for ch in channels:
        print(f"\n  [servo ch {ch}] Testing AUX{ch - 8 if ch >= 9 else ch}:")
        for label, pwm in steps:
            ack_ok, ack_res = mav.set_servo(ch, pwm, wait_ack=True, timeout=1.5)
            time.sleep(0.2)
            snap = mav.snapshot()
            raw = snap.servo_raw.get(ch)
            raw_txt = f"{raw}us" if raw is not None else "n/a"
            clamp_warn = ""
            if raw is not None and abs(raw - pwm) > 15:
                clamp_warn = f" [MISMATCH/CLAMPED: expected {pwm}us]"
                cycle_ok = False
            if not ack_ok:
                cycle_ok = False
            print(
                f"    -> {label:5s} ({pwm:4d}us) | ACK={mav_result_name(ack_res)} | "
                f"SERVO_OUTPUT_RAW={raw_txt}{clamp_warn}"
            )
            time.sleep(max(0.1, args.dry_run_dwell))

    print("\n" + "=" * 60)
    if params_ok and cycle_ok:
        print("[dry-run] ALL SERVO CHECKS PASSED. Ready for flight.")
        return 0

    print("[dry-run] COMPLETED WITH WARNINGS / ISSUES:")
    for w in param_warnings:
        print(f"  - {w}")
    if not cycle_ok:
        print("  - One or more DO_SET_SERVO commands failed ACK or SERVO_OUTPUT_RAW did not match.")
        print("  - Check external 5V-6V BEC power on AUX rail, safety switch, and SERVO*_FUNCTION=0.")
    print("=" * 60)
    return 1


def hover_and_toggle_servo(
    mav: MavClient,
    wp: Waypoint,
    wp_num: int,
    ch: int,
    current_pwm: int,
    open_pwm: int,
    close_pwm: int,
    hold_s: float,
    reclose: bool,
    guided_lost: int,
) -> Tuple[bool, int, int]:
    """Toggle servo channel `ch` while holding position at `wp` for `hold_s` seconds.

    Returns (ok, updated_guided_lost, resulting_pwm).
    """
    target_pwm = open_pwm if current_pwm == close_pwm else close_pwm
    action_label = "OPEN" if target_pwm == open_pwm else "CLOSE"
    print(f"[servo] WP {wp_num}: toggling ch {ch} ({current_pwm} -> {target_pwm} us, {action_label})...")
    ack_ok, ack_res = mav.set_servo(ch, target_pwm, wait_ack=True, timeout=1.0)
    if ack_ok:
        print(f"[servo] WP {wp_num}: ch {ch} ACK={mav_result_name(ack_res)}")
    else:
        print(f"[servo][warn] WP {wp_num}: ch {ch} ACK={mav_result_name(ack_res)}")

    # Hold position over waypoint while payload releases
    hold_end = time.time() + max(0.0, hold_s)
    while time.time() < hold_end:
        tlm = mav.snapshot()
        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
        if not ok:
            return False, guided_lost, target_pwm
        mav.goto(wp.lat, wp.lon, wp.alt)
        time.sleep(0.1)

    snap = mav.snapshot()
    raw = snap.servo_raw.get(ch)
    if raw is not None:
        print(f"[servo] WP {wp_num}: ch {ch} SERVO_OUTPUT_RAW={raw} us")

    final_pwm = target_pwm
    if reclose and target_pwm != close_pwm:
        print(f"[servo] WP {wp_num}: re-closing ch {ch} -> CLOSE ({close_pwm} us)")
        mav.set_servo(ch, close_pwm, wait_ack=True, timeout=1.0)
        final_pwm = close_pwm
        reclose_end = time.time() + 0.4
        while time.time() < reclose_end:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return False, guided_lost, final_pwm
            mav.goto(wp.lat, wp.lon, wp.alt)
            time.sleep(0.1)

    return True, guided_lost, final_pwm


def run_mission(args: argparse.Namespace) -> int:
    # 1. Parse KML waypoints and servo channel mapping
    if not os.path.exists(args.kml):
        print(f"[error] KML file not found: {args.kml}")
        return 1

    try:
        all_channels = parse_servo_channels(args.servo_channels, allow_empty=False)
    except ValueError as exc:
        print(f"[error] Invalid --servo-channels: {exc}")
        return 1

    try:
        ignore_channels = parse_servo_channels(args.ignore_servos, allow_empty=True)
    except ValueError as exc:
        print(f"[error] Invalid --ignore-servos: {exc}")
        return 1

    servo_channels = resolve_active_servos(all_channels, ignore_channels)
    if not servo_channels:
        print(
            f"[error] No active servo channels left after ignoring {ignore_channels} "
            f"from {all_channels}."
        )
        return 1

    for name, pwm in (("--servo-open-pwm", args.servo_open_pwm), ("--servo-close-pwm", args.servo_close_pwm)):
        if not (500 <= pwm <= 2500):
            print(f"[error] {name}={pwm} out of safe PWM range [500..2500] us")
            return 1

    waypoints = parse_kml(args.kml, args.alt, use_kml_alt=args.use_kml_alt)
    if not waypoints:
        print(f"[error] No valid waypoints found in {args.kml}")
        return 1

    launch_pt: Optional[Tuple[float, float]] = (
        parse_lat_lon(args.launch) if args.launch else None
    )
    land_pt: Optional[Tuple[float, float]] = (
        parse_lat_lon(args.land) if args.land else None
    )

    if args.land_at_launch and land_pt is None:
        if launch_pt is None:
            print("[error] --land-at-launch requires --launch LAT,LON")
            return 1
        land_pt = launch_pt

    explore_wps = list(waypoints)
    init_close = not args.no_servo_init_close

    # Print mission summary (previewing round-robin toggle sequence)
    print("=" * 60)
    print("  STANDALONE SERVO-DROP WAYPOINT MISSION")
    print("=" * 60)
    print(f"  KML file       : {args.kml}")
    print(f"  Cruise alt     : {args.alt:.1f} m")
    print(f"  Accept radius  : {args.accept_radius:.1f} m")
    print(f"  Launch coord   : {launch_pt if launch_pt else 'Current GPS position (captured at takeoff)'}")
    print(f"  All servos     : {all_channels}")
    print(f"  Ignored servos : {ignore_channels if ignore_channels else 'None'}")
    print(f"  Active servos  : {servo_channels}")
    print(f"  Servo Close PWM: {args.servo_close_pwm} us | Open PWM : {args.servo_open_pwm} us")
    print(f"  Servo Hold     : {args.servo_hold:.1f} s | InitClose={init_close} | Reclose={args.servo_reclose}")
    print(f"  Explore WPs    : {len(explore_wps)}")
    preview_state = {ch: args.servo_close_pwm for ch in servo_channels}
    for i, wp in enumerate(explore_wps):
        ch = servo_channels[i % len(servo_channels)]
        cur = preview_state[ch]
        nxt = args.servo_open_pwm if cur == args.servo_close_pwm else args.servo_close_pwm
        preview_state[ch] = args.servo_close_pwm if args.servo_reclose else nxt
        wrap_note = " (wrap)" if i >= len(servo_channels) else ""
        print(
            f"    WP {i + 1:2d}: lat={wp.lat:.7f}, lon={wp.lon:.7f}, alt={wp.alt:.1f}m "
            f"-> ch {ch} ({cur}->{nxt}us){wrap_note}"
        )
    if land_pt is not None:
        print(f"  Land coord     : lat={land_pt[0]:.7f}, lon={land_pt[1]:.7f} (--land)")
    else:
        print("  Land coord     : Return to stored takeoff/launch coordinate")
    print("=" * 60)

    # 2. Connect to flight controller
    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    mav = MavClient(args.conn, baud=args.baud)
    try:
        if not mav.wait_heartbeat(timeout=30.0):
            print("[error] No MAVLink heartbeat received. Check connection and try again.")
            return 1
        mav.start()

        time.sleep(1.0)
        tlm = mav.snapshot()
        print(
            f"[tlm] GPS fix={tlm.fix_type}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}, "
            f"batt={tlm.battery_remaining}%, mode={tlm.mode}, armed={tlm.armed}"
        )

        if args.dry_run:
            if ignore_channels:
                print(f"[dry-run] Ignoring servo channel(s): {ignore_channels}")
            rc_code = run_servo_dry_run(mav, args, servo_channels)
            return rc_code

        # 3. Pre-launch countdown (Ctrl+C aborts safely)
        if args.delay > 0:
            print(f"\n[countdown] Starting sequence in {args.delay} seconds (Ctrl+C to abort)...")
            try:
                for sec in range(args.delay, 0, -1):
                    print(f"  T-{sec:2d}s ...", flush=True)
                    time.sleep(1.0)
            except KeyboardInterrupt:
                print("\n[abort] Countdown cancelled by operator.")
                return 0

        print("\n[launch] LAUNCH SEQUENCE STARTED")

        # 4. Pre-arm checks
        print("[prearm] Waiting for valid GPS 3D fix...")
        last_stream_req = time.time()
        while True:
            tlm = mav.snapshot()
            if tlm.last_heartbeat > 0 and (time.time() - tlm.last_heartbeat) > 5.0:
                print("[error] FC heartbeat lost while waiting for GPS. Aborting.")
                return 1
            if (
                tlm.fix_type >= 3
                and tlm.satellites >= args.min_sats
                and tlm.hdop <= args.max_hdop
                and tlm.lat != 0.0
                and tlm.lon != 0.0
            ):
                break
            if (not tlm.gps_seen or not tlm.global_pos_seen) and time.time() - last_stream_req >= 4.0:
                last_stream_req = time.time()
                mav.request_streams()
            print(
                f"[prearm] Waiting GPS: fix={tlm.fix_type}, sats={tlm.satellites}/{args.min_sats}, "
                f"hdop={tlm.hdop:.2f}/{args.max_hdop:.2f} "
                f"(gps_msg={tlm.gps_seen}, global_pos={tlm.global_pos_seen}, "
                f"latlon_ok={tlm.lat != 0.0 and tlm.lon != 0.0}, rx={tlm.rx_count})"
            )
            time.sleep(1.0)

        if 0 <= tlm.battery_remaining <= 15:
            print(f"[error] Battery too low ({tlm.battery_remaining}%). Aborting.")
            return 1

        # Capture stationary takeoff GPS coordinate
        samples = []
        for _ in range(5):
            s = mav.snapshot()
            if s.lat != 0.0 and s.lon != 0.0:
                samples.append((s.lat, s.lon))
            time.sleep(0.2)
        if not samples:
            samples = [(tlm.lat, tlm.lon)]
        takeoff_lat = sum(p[0] for p in samples) / len(samples)
        takeoff_lon = sum(p[1] for p in samples) / len(samples)
        print(f"[takeoff] Stored takeoff coordinate: lat={takeoff_lat:.7f}, lon={takeoff_lon:.7f}")

        # Determine final landing waypoint: explicit --land, or --launch, or stored takeoff spot
        return_alt = max(args.alt, explore_wps[-1].alt)
        if land_pt is not None:
            land_wp = Waypoint(land_pt[0], land_pt[1], return_alt)
        elif launch_pt is not None:
            land_wp = Waypoint(launch_pt[0], launch_pt[1], return_alt)
        else:
            land_wp = Waypoint(takeoff_lat, takeoff_lon, return_alt)

        # Safety distance & altitude checks
        if args.alt <= 0.0 or args.alt > args.max_alt:
            print(f"[error] Takeoff/cruise alt {args.alt:.1f}m out of range (0, {args.max_alt:.1f}m]. Aborting.")
            return 1

        if launch_pt is not None:
            d_launch = haversine_m(takeoff_lat, takeoff_lon, launch_pt[0], launch_pt[1])
            if d_launch > args.max_wp_dist:
                print(f"[error] Launch coord is {d_launch:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting.")
                return 1

        for i, wp in enumerate(explore_wps + [land_wp], 1):
            if wp.alt <= 0.0 or wp.alt > args.max_alt:
                print(
                    f"[error] Waypoint {i} altitude {wp.alt:.1f}m exceeds safety cap "
                    f"(0, {args.max_alt:.1f}m]. Aborting."
                )
                return 1
            d = haversine_m(takeoff_lat, takeoff_lon, wp.lat, wp.lon)
            if d > args.max_wp_dist:
                print(f"[error] Waypoint {i} is {d:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting.")
                return 1

        # Pre-arm servo lock (active servos start at --servo-close-pwm, default 900us)
        if init_close:
            print(f"[servo] Closing active servo channels {servo_channels} to {args.servo_close_pwm} us...")
            for ch in servo_channels:
                ok, res = mav.set_servo(ch, args.servo_close_pwm, wait_ack=True, timeout=1.0)
                print(f"  ch {ch} -> {args.servo_close_pwm}us (ACK={mav_result_name(res)})")
                if not ok:
                    print(f"[error] Failed to close servo ch {ch} before flight. Aborting.")
                    return 1
                time.sleep(0.2)

        # 5. Switch to GUIDED and ARM
        if tlm.mode.upper() != "GUIDED":
            print("[prearm] Switching to GUIDED mode...")
            mav.set_mode("GUIDED")
            deadline = time.time() + 6.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.mode.upper() == "GUIDED":
                    break
                time.sleep(0.2)
            if tlm.mode.upper() != "GUIDED":
                print(f"[error] Failed to enter GUIDED mode (current={tlm.mode}). Aborting.")
                return 1

        if not tlm.armed:
            print("[prearm] Arming motors...")
            mav.arm()
            deadline = time.time() + 8.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.armed:
                    break
                if tlm.last_arm_ack_result not in (
                    None,
                    mavutil.mavlink.MAV_RESULT_ACCEPTED,
                    mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
                ):
                    time.sleep(0.3)
                    print(f"[error] Arm rejected (ACK result={tlm.last_arm_ack_result}). Aborting.")
                    return 1
                time.sleep(0.2)
            if not tlm.armed:
                print("[error] Arm timeout (check [fc] PreArm messages above). Aborting.")
                return 1

        # 6. Takeoff
        print(f"[takeoff] Commanding takeoff to {args.alt:.1f} m...")
        mav.takeoff(args.alt)
        takeoff_start = time.time()
        guided_lost = 0

        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
            if tlm.last_takeoff_ack_result not in (
                None,
                mavutil.mavlink.MAV_RESULT_ACCEPTED,
                mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
            ):
                time.sleep(0.3)
                print(f"[error] Takeoff rejected (ACK result={tlm.last_takeoff_ack_result}) -> commanding LAND.")
                mav.land()
                return 1
            if tlm.rel_alt >= 0.95 * args.alt:
                print(f"[takeoff] Reached {tlm.rel_alt:.1f} m.")
                break
            elapsed_takeoff = time.time() - takeoff_start
            if (elapsed_takeoff > 35.0 and tlm.rel_alt < 0.5 * args.alt) or elapsed_takeoff > 60.0:
                print("[error] Takeoff timeout without reaching target altitude -> commanding LAND.")
                mav.land()
                return 1
            time.sleep(0.1)

        # Optional: fly to explicit --launch coordinate
        if launch_pt is not None:
            tlm = mav.snapshot()
            d_launch = haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1])
            if d_launch > args.accept_radius:
                print(f"[launch-wp] Moving to specified launch coordinate ({d_launch:.1f}m)...")
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(launch_pt[0], launch_pt[1], args.alt)
                    if haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1]) <= args.accept_radius:
                        break
                    time.sleep(0.1)

        # 7. Navigate waypoints and toggle one active servo at each waypoint (round-robin)
        servo_state: Dict[int, int] = {ch: args.servo_close_pwm for ch in servo_channels}
        wp_idx = 0
        dwell_until = 0.0
        last_log = 0.0

        while wp_idx < len(explore_wps):
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1

            wp = explore_wps[wp_idx]
            mav.goto(wp.lat, wp.lon, wp.alt)
            d = haversine_m(tlm.lat, tlm.lon, wp.lat, wp.lon)
            alt_ok = abs(tlm.rel_alt - wp.alt) <= max(2.0, args.accept_radius)

            if time.time() - last_log >= 1.0:
                last_log = time.time()
                print(
                    f"[mission] WP {wp_idx + 1}/{len(explore_wps)} | "
                    f"d={d:.1f}m | alt={tlm.rel_alt:.1f}m"
                )

            reached = d <= args.accept_radius and alt_ok
            if reached:
                if dwell_until == 0.0 and args.dwell > 0:
                    dwell_until = time.time() + args.dwell
                    print(f"[mission] Reached WP {wp_idx + 1} -> stabilizing {args.dwell:.1f}s before drop")
                elif dwell_until == 0.0 or time.time() >= dwell_until:
                    dwell_until = 0.0
                    ch = servo_channels[wp_idx % len(servo_channels)]
                    ok, guided_lost, new_pwm = hover_and_toggle_servo(
                        mav=mav,
                        wp=wp,
                        wp_num=wp_idx + 1,
                        ch=ch,
                        current_pwm=servo_state[ch],
                        open_pwm=args.servo_open_pwm,
                        close_pwm=args.servo_close_pwm,
                        hold_s=args.servo_hold,
                        reclose=args.servo_reclose,
                        guided_lost=guided_lost,
                    )
                    servo_state[ch] = new_pwm
                    if not ok:
                        return 1
                    wp_idx += 1
            else:
                if dwell_until > 0.0 and d > args.accept_radius * 1.5:
                    dwell_until = 0.0

            time.sleep(0.1)

        # 8. Return to stored takeoff/launch coordinate (or --land) and LAND
        print(
            f"[rtl] All waypoints complete -> returning to launch/land point "
            f"({land_wp.lat:.7f}, {land_wp.lon:.7f}) at alt={land_wp.alt:.1f}m..."
        )
        settle_until = 0.0
        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
            mav.goto(land_wp.lat, land_wp.lon, land_wp.alt)
            d_land = haversine_m(tlm.lat, tlm.lon, land_wp.lat, land_wp.lon)
            if time.time() - last_log >= 1.0:
                last_log = time.time()
                print(f"[rtl] Distance to launch/land point: {d_land:.1f} m")
            if d_land <= args.accept_radius:
                if settle_until == 0.0:
                    settle_until = time.time() + 2.0
                    print("[rtl] Arrived over landing point -> stabilizing for 2.0s before LAND...")
                elif time.time() >= settle_until:
                    break
            else:
                if settle_until > 0.0 and d_land > args.accept_radius * 1.5:
                    settle_until = 0.0
            time.sleep(0.1)

        print("[land] Arrived at landing point -> commanding LAND")
        mav.land()
        saw_land = False
        land_start = time.time()
        land_timeout_s = max(90.0, land_wp.alt / 0.3 + 30.0)
        last_land_log = 0.0
        while True:
            tlm = mav.snapshot()
            now = time.time()
            mode_upper = tlm.mode.upper()
            if mode_upper == "LAND":
                saw_land = True
            elif saw_land and mode_upper:
                print(f"[land] Mode changed to {tlm.mode} (pilot override); exiting.")
                break
            elif mode_upper and mode_upper not in ("GUIDED", "LAND") and (now - land_start) >= 1.0:
                print(f"[land] Mode is {tlm.mode} (pilot override); exiting.")
                break
            if not tlm.armed:
                print("[land] Touchdown & disarmed! Mission complete.")
                break
            if tlm.last_heartbeat > 0 and (now - tlm.last_heartbeat) > 5.0:
                print("[land] FC heartbeat lost during landing; exiting cleanly.")
                break
            if (now - land_start) >= land_timeout_s:
                print(f"[land] Landing wait timeout ({land_timeout_s:.0f}s) reached; exiting cleanly.")
                break
            if now - last_land_log >= 2.0:
                last_land_log = now
                print(
                    f"[land] Landing: alt={tlm.rel_alt:.1f}m | "
                    f"mode={tlm.mode or '?'} | armed={tlm.armed}"
                )
            time.sleep(0.3)

        return 0

    except KeyboardInterrupt:
        print("\n[abort] Ctrl+C / stop received! Stopping setpoint streaming (vehicle stays in current mode).")
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        mav.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone Pi Waypoint Servo-Drop mission runner (KML + sequential DO_SET_SERVO)"
    )
    p.add_argument("--kml", required=True, help="Path to .kml waypoint file on the Pi")
    p.add_argument("--launch", default=None, help="Optional launch coordinate 'lat,lon'")
    p.add_argument("--land", default=None, help="Optional land coordinate 'lat,lon'")
    p.add_argument(
        "--land-at-launch",
        action="store_true",
        help="Land at --launch coordinate after completing waypoints",
    )
    p.add_argument("--alt", type=float, default=15.0, help="Takeoff/cruise alt in meters (default 15)")
    p.add_argument(
        "--use-kml-alt",
        action="store_true",
        help="Use altitude values from KML instead of --alt (only if KML altitudes are relative AGL)",
    )
    p.add_argument(
        "--conn",
        default="udpin:127.0.0.1:14552",
        help="MAVLink connection (e.g. udpin:127.0.0.1:14552 or /dev/ttyACM0)",
    )
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate if using USB/UART")
    p.add_argument("--delay", type=int, default=10, help="Countdown seconds before launch (default 10)")
    p.add_argument("--accept-radius", type=float, default=2.5, help="Waypoint acceptance radius in m")
    p.add_argument("--dwell", type=float, default=1.0, help="Stabilize dwell at WP before servo drop (s)")
    p.add_argument(
        "--servo-channels",
        default="9,10,11,12,13",
        help="Comma-separated servo output channels in drop order (default 9,10,11,12,13)",
    )
    p.add_argument(
        "--ignore-servos",
        default="",
        help="Comma-separated servo channels to ignore/skip (e.g. 12,13)",
    )
    p.add_argument(
        "--servo-open-pwm",
        type=int,
        default=1600,
        help="PWM in microseconds to OPEN/drop payload (default 1600)",
    )
    p.add_argument(
        "--servo-close-pwm",
        type=int,
        default=900,
        help="PWM in microseconds for CLOSED/locked position (default 900)",
    )
    p.add_argument(
        "--servo-hold",
        type=float,
        default=2.0,
        help="Seconds to hover at WP after toggling servo (default 2.0)",
    )
    p.add_argument(
        "--no-servo-init-close",
        action="store_true",
        help="Skip setting active servos to --servo-close-pwm (900us) before arming",
    )
    p.add_argument(
        "--servo-reclose",
        action="store_true",
        help="Return servo to --servo-close-pwm after --servo-hold at each WP",
    )
    p.add_argument(
        "--dry-run-dwell",
        type=float,
        default=1.5,
        help="Seconds per step (close/open/close) during --dry-run servo test (default 1.5)",
    )
    p.add_argument("--min-sats", type=int, default=8, help="Minimum GPS satellites for prearm")
    p.add_argument("--max-hdop", type=float, default=2.0, help="Maximum GPS HDOP for prearm")
    p.add_argument("--max-wp-dist", type=float, default=2000.0, help="Max waypoint distance (m)")
    p.add_argument("--max-alt", type=float, default=120.0, help="Max allowed altitude (m)")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check KML, links, SERVO params, and cycle-test servos without arming/flying",
    )
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_mission(parse_args()))
