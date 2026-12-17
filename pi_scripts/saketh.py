#!/usr/bin/env python3
"""Standalone Raspberry Pi Person-Detect Test Mission Script.
THIS IS AN UPDATED VERSION RA BETA
Runs directly on the Pi (via SSH) with NO GCS link, NO ground_router, and NO
MAVLink TUNNEL chunks. Loads waypoints from a local .kml file, accepts optional
--launch and --land coordinates, waits for a 10-second countdown, and executes
the Person-Detect Test sequence:

  1. Pre-arm checks (GPS 3D fix, satellites, HDOP, battery) -> store takeoff GPS
  2. Switch to GUIDED -> ARM -> Takeoff & start vision (pi_scout_runner.py)
  3. Navigate through all KML waypoints in order
  4. On each unique human detection:
       - Mark the detected GPS coordinate
       - Navigate to that coordinate at current waypoint altitude
       - Perform a 360-degree yaw rotation
       - Resume remaining waypoints (or divert to next detected human)
  5. Return to the stored takeoff (launch) coordinate (or --land if given) and LAND

Safety:
  - Pilot RC mode switch always wins: leaving GUIDED immediately aborts
    setpoint streaming and exits cleanly.
  - Ctrl+C during countdown aborts before arming; Ctrl+C in flight stops
    setpoint streaming (leaving vehicle hovering in GUIDED) and stops vision.

Usage example:
    python3 standalone_person_test.py \\
        --kml mission.kml \\
        --launch 17.385044,78.486671 \\
        --land 17.385100,78.486700 \\
        --alt 15 \\
        --delay 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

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
    gps_seen: bool = False
    global_pos_seen: bool = False
    rx_count: int = 0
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


def parse_kml(kml_path: str, default_alt_m: float, use_kml_alt: bool = False) -> List[Waypoint]:
    """Parse a KML file into an ordered list of Waypoints.

    KML stores coordinates as 'lon,lat[,alt]'. By default, KML altitudes are
    ignored (Google Earth exports AMSL ground elevation, e.g. ~640m) and all
    waypoints use default_alt_m. Set use_kml_alt=True to honor positive KML
    altitudes, falling back to default_alt_m if missing or <= 0.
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

    # Deduplicate consecutive identical points (common in closed KML paths)
    deduped: List[Waypoint] = []
    for wp in raw_wps:
        if deduped:
            prev = deduped[-1]
            if abs(prev.lat - wp.lat) < 1e-9 and abs(prev.lon - wp.lon) < 1e-9:
                continue
        deduped.append(wp)
    return deduped


class VisionClient:
    """Non-blocking localhost UDP client for pi_scout_runner.py control & survivor polling."""

    def __init__(self, port: int = 14560):
        self.addr = ("127.0.0.1", port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.1)
        self.active: Optional[bool] = None
        self.survivors: int = 0
        self.first_survivor: Optional[dict] = None
        self.all_survivors: List[dict] = []
        self._last_ok: float = 0.0
        self._last_poll: float = 0.0
        self._lock = threading.Lock()

    def send_cmd_sync(self, cmd: str) -> bool:
        with self._lock:
            try:
                self.sock.sendto(json.dumps({"cmd": cmd}).encode("utf-8"), self.addr)
                data, _ = self.sock.recvfrom(8192)
                reply = json.loads(data.decode("utf-8"))
                self.active = bool(reply.get("active", False))
                self.survivors = int(reply.get("survivors", 0))
                first_s = reply.get("first_survivor")
                raw_all = reply.get("all_survivors")
                self.first_survivor = dict(first_s) if isinstance(first_s, dict) else None
                if isinstance(raw_all, list):
                    self.all_survivors = [dict(s) for s in raw_all if isinstance(s, dict)]
                elif self.first_survivor is not None:
                    self.all_survivors = [self.first_survivor]
                else:
                    self.all_survivors = []
                self._last_ok = time.time()
                return True
            except Exception:
                if self._last_ok == 0.0 or (time.time() - self._last_ok) > 3.5:
                    self.active = None
                    self.first_survivor = None
                    self.all_survivors = []
                return False

    def get_confirmed_survivors(self) -> List[dict]:
        """Return a thread-safe snapshot of confirmed survivor dicts."""
        with self._lock:
            return [dict(s) for s in self.all_survivors]

    def start(self) -> None:
        with self._lock:
            self.first_survivor = None
            self.all_survivors = []
        threading.Thread(target=self.send_cmd_sync, args=("start",), daemon=True).start()

    def stop(self) -> None:
        self.send_cmd_sync("stop")

    def poll_if_due(self, interval_s: float = 0.5) -> None:
        now = time.time()
        if now - self._last_poll >= interval_s:
            self._last_poll = now
            threading.Thread(target=self.send_cmd_sync, args=("status",), daemon=True).start()


class MavClient:
    """Minimal pymavlink wrapper for direct GUIDED flight control on the Pi."""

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
        """Request GPS, global position, and battery streams from ArduPilot."""
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, 2.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GPS2_RAW, 2.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 5.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, 2.0)
        # Fallback for links/firmware relying on legacy stream rate requests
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

    def wait_heartbeat(self, timeout: float = 30.0) -> bool:
        print(f"[mav] Waiting for flight controller heartbeat on {self.conn_str} ...")
        deadline = time.time() + timeout
        while time.time() < deadline:
            hb = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is None or hb.get_type() != "HEARTBEAT":
                continue
            is_autopilot = (
                hb.get_srcComponent() == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
                and getattr(hb, "autopilot", mavutil.mavlink.MAV_AUTOPILOT_INVALID)
                != mavutil.mavlink.MAV_AUTOPILOT_INVALID
                and getattr(hb, "type", None)
                not in (
                    mavutil.mavlink.MAV_TYPE_GCS,
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                )
            )
            if is_autopilot:
                self._target_sys = hb.get_srcSystem() or 1
                self._target_comp = hb.get_srcComponent() or 1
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

                    with self.tlm._lock:
                        self.tlm.rx_count += 1
                        if t == "HEARTBEAT":
                            self.tlm.armed = bool(
                                msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                            )
                            self.tlm.mode = mavutil.mode_string_v10(msg)
                            self.tlm.last_heartbeat = time.time()
                        elif t == "GLOBAL_POSITION_INT":
                            self.tlm.global_pos_seen = True
                            self.tlm.lat = msg.lat / 1e7
                            self.tlm.lon = msg.lon / 1e7
                            self.tlm.rel_alt = msg.relative_alt / 1000.0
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
                        elif t == "COMMAND_ACK":
                            if msg.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM:
                                self.tlm.last_arm_ack_result = msg.result
                            elif msg.command == mavutil.mavlink.MAV_CMD_NAV_TAKEOFF:
                                self.tlm.last_takeoff_ack_result = msg.result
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
            return Telemetry(**{k: v for k, v in self.tlm.__dict__.items() if k != "_lock"})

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

    def goto_yaw_rate(
        self, lat: float, lon: float, alt_m: float, yaw_rate_deg_s: float = 45.0
    ) -> None:
        """Hold position at (lat, lon, alt_m) while rotating at yaw_rate_deg_s."""
        with self._mav_lock:
            self.master.mav.set_position_target_global_int_send(
                0,
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                0b0000010111111000,
                int(lat * 1e7),
                int(lon * 1e7),
                alt_m,
                0, 0, 0, 0, 0, 0, 0, math.radians(yaw_rate_deg_s),
            )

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


def run_mission(args: argparse.Namespace) -> int:
    # 1. Parse KML waypoints
    if not os.path.exists(args.kml):
        print(f"[error] KML file not found: {args.kml}")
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

    # Print mission summary
    print("=" * 60)
    print("  STANDALONE PERSON-DETECT TEST MISSION")
    print("=" * 60)
    print(f"  KML file       : {args.kml}")
    print(f"  Cruise alt     : {args.alt:.1f} m")
    print(f"  Accept radius  : {args.accept_radius:.1f} m")
    print(f"  Launch coord   : {launch_pt if launch_pt else 'Current GPS position (captured at takeoff)'}")
    print(f"  Explore WPs    : {len(explore_wps)}")
    for i, wp in enumerate(explore_wps, 1):
        print(f"    WP {i:2d}: lat={wp.lat:.7f}, lon={wp.lon:.7f}, alt={wp.alt:.1f}m")
    if land_pt is not None:
        print(f"  Land coord     : lat={land_pt[0]:.7f}, lon={land_pt[1]:.7f} (--land)")
    else:
        print("  Land coord     : Return to stored takeoff/launch coordinate")
    print("=" * 60)

    # 2. Connect to flight controller & check vision service
    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    mav = MavClient(args.conn, baud=args.baud)
    vision: Optional[VisionClient] = None
    try:
        if not mav.wait_heartbeat(timeout=30.0):
            print("[error] No MAVLink heartbeat received. Check connection and try again.")
            return 1
        mav.start()

        vision = VisionClient(args.vision_port)
        if vision.send_cmd_sync("status"):
            print(f"[vision] Connected to pi_scout_runner on UDP 127.0.0.1:{args.vision_port}")
        else:
            print(
                f"[warn] pi_scout_runner not responding on UDP 127.0.0.1:{args.vision_port}. "
                "Make sure pi_scout_runner.py is running if you want human detection!"
            )

        # Wait briefly for telemetry to populate
        time.sleep(1.0)
        tlm = mav.snapshot()
        print(
            f"[tlm] GPS fix={tlm.fix_type}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}, "
            f"batt={tlm.battery_remaining}%, mode={tlm.mode}, armed={tlm.armed}"
        )

        if args.dry_run:
            print("[dry-run] Checks complete. Exiting without arming or countdown.")
            return 0

        # 3. 10-second launch countdown (Ctrl+C aborts safely)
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

        # Capture stationary takeoff GPS coordinate (average 5 samples over ~0.8s)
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

        # Safety distance & altitude checks on all waypoints + launch/land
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
                    time.sleep(0.3)  # Allow any trailing STATUSTEXT PreArm reason to print
                    print(f"[error] Arm rejected (ACK result={tlm.last_arm_ack_result}). Aborting.")
                    return 1
                time.sleep(0.2)
            if not tlm.armed:
                print("[error] Arm timeout (check [fc] PreArm messages above). Aborting.")
                return 1

        # 6. Takeoff & Start Vision
        print(f"[takeoff] Commanding takeoff to {args.alt:.1f} m...")
        vision.start()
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

        # Optional: fly to explicit --launch coordinate if specified and > accept_radius away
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

        # 7. Navigate waypoints with multi-survivor Person-Detect diversion
        handled_survivor_ids: Set[int] = set()
        persons_handled = 0
        wp_idx = 0
        dwell_until = 0.0
        last_log = 0.0

        while wp_idx < len(explore_wps):
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1

            vision.poll_if_due(0.5)
            wp = explore_wps[wp_idx]

            # Check for next unhandled unique human detection
            next_person: Optional[Tuple[int, dict]] = None
            for idx_s, s in enumerate(vision.get_confirmed_survivors()):
                raw_id = s.get("id", idx_s + 1)
                try:
                    sid = int(raw_id)
                except (TypeError, ValueError):
                    sid = idx_s + 1
                if sid not in handled_survivor_ids:
                    next_person = (sid, s)
                    break

            if next_person is not None:
                p_id, fs = next_person
                try:
                    p_lat = float(fs["lat"])
                    p_lon = float(fs["lon"])
                except (KeyError, TypeError, ValueError):
                    handled_survivor_ids.add(p_id)
                    continue

                d_from_home = haversine_m(takeoff_lat, takeoff_lon, p_lat, p_lon)
                if d_from_home > args.max_wp_dist:
                    print(
                        f"[warn] Person #{p_id} coord ({p_lat:.7f}, {p_lon:.7f}) is "
                        f"{d_from_home:.0f}m from takeoff (> max {args.max_wp_dist:.0f}m); skipping."
                    )
                    handled_survivor_ids.add(p_id)
                    continue

                p_alt = wp.alt
                print(
                    f"\n[PERSON DETECTED] ID={p_id} marked at "
                    f"({p_lat:.7f}, {p_lon:.7f}) -> diverting at alt={p_alt:.1f}m!"
                )

                # Divert to detected person coordinate
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(p_lat, p_lon, p_alt)
                    d_person = haversine_m(tlm.lat, tlm.lon, p_lat, p_lon)
                    alt_ok = abs(tlm.rel_alt - p_alt) <= max(2.0, args.accept_radius)
                    if time.time() - last_log >= 1.0:
                        last_log = time.time()
                        print(f"[person-nav] Person #{p_id} distance: {d_person:.1f} m | alt={tlm.rel_alt:.1f}m")
                    if d_person <= args.accept_radius and alt_ok:
                        break
                    time.sleep(0.1)

                # Perform 360-degree yaw rotation
                yaw_duration = 360.0 / max(5.0, args.yaw_rate)
                print(
                    f"[yaw-360] Arrived at Person #{p_id} -> rotating 360 deg "
                    f"({args.yaw_rate:.0f} deg/s for {yaw_duration:.1f}s)..."
                )
                yaw_start = time.time()
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto_yaw_rate(p_lat, p_lon, p_alt, args.yaw_rate)
                    elapsed = time.time() - yaw_start
                    if elapsed >= yaw_duration:
                        break
                    time.sleep(0.1)

                handled_survivor_ids.add(p_id)
                persons_handled += 1
                print(
                    f"[yaw-360] 360-degree yaw rotation complete for Person #{p_id} "
                    f"(handled={persons_handled}) -> resuming waypoints!\n"
                )
                dwell_until = 0.0
                continue

            # Normal waypoint navigation
            mav.goto(wp.lat, wp.lon, wp.alt)
            d = haversine_m(tlm.lat, tlm.lon, wp.lat, wp.lon)
            alt_ok = abs(tlm.rel_alt - wp.alt) <= max(2.0, args.accept_radius)

            if time.time() - last_log >= 1.0:
                last_log = time.time()
                print(
                    f"[explore] WP {wp_idx + 1}/{len(explore_wps)} | "
                    f"d={d:.1f}m | alt={tlm.rel_alt:.1f}m | persons={persons_handled}"
                )

            if d <= args.accept_radius and alt_ok:
                if dwell_until == 0.0:
                    if args.dwell > 0:
                        dwell_until = time.time() + args.dwell
                        print(f"[explore] Reached WP {wp_idx + 1} -> dwelling {args.dwell:.1f}s")
                    else:
                        wp_idx += 1
                elif time.time() >= dwell_until:
                    dwell_until = 0.0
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
        if vision is not None:
            vision.stop()
        mav.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone Pi Person-Detect Test mission runner (KML + 10s SSH delay)"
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
    p.add_argument("--dwell", type=float, default=2.0, help="Waypoint dwell time in seconds")
    p.add_argument("--yaw-rate", type=float, default=45.0, help="360-deg yaw rate in deg/s (default 45)")
    p.add_argument("--vision-port", type=int, default=14560, help="pi_scout_runner UDP control port")
    p.add_argument("--min-sats", type=int, default=8, help="Minimum GPS satellites for prearm")
    p.add_argument("--max-hdop", type=float, default=2.0, help="Maximum GPS HDOP for prearm")
    p.add_argument("--max-wp-dist", type=float, default=2000.0, help="Max waypoint distance in m")
    p.add_argument("--max-alt", type=float, default=120.0, help="Max allowed altitude in m (default 120)")
    p.add_argument("--dry-run", action="store_true", help="Parse KML and check links without flying")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_mission(parse_args()))
