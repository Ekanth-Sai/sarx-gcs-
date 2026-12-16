"""
Real-time MAVLink Telemetry Reader for Raspberry Pi & Pixhawk / Cube Orange
Runs an asynchronous background thread polling MAVLink over USB (/dev/ttyACM0), UART (/dev/serial0), or UDP.
Maintains a thread-safe, zero-latency telemetry cache with GPS, Attitude, Altitude, and Ground Speed.
"""

import time
import math
import glob
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from ..core.types import Telemetry
from .base import BaseTelemetryReader


DEFAULT_STREAM_RATES_HZ = {
    "attitude": 20.0,
    "global_position_int": 10.0,
    "gps_raw_int": 5.0,
}


def find_available_serial_ports() -> List[str]:
    """Scans and returns available serial devices on Linux and Windows."""
    ports = []
    try:
        import serial.tools.list_ports
        for p in serial.tools.list_ports.comports():
            desc = f"{p.device} ({p.description})"
            ports.append(p.device)
    except Exception:
        # Fallback to filesystem globbing on Linux
        ports = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*") + glob.glob("/dev/serial*")
    return ports


class PixhawkMavlinkReader(BaseTelemetryReader):
    """
    Companion computer MAVLink reader for Pixhawk / Cube Orange flight controller.
    Runs a non-blocking background thread so inference never starves telemetry.
    Supports USB (/dev/ttyACM0), UART (/dev/serial0), FTDI (/dev/ttyUSB0), UDP, or Auto-detect.
    """

    def __init__(
        self,
        connection_string: str = "/dev/ttyACM0",
        baudrate: int = 115200,
        stream_rate_hz: int = 20,
        default_altitude_m: float = 20.0,
        default_speed_mps: float = 5.0,
        origin_lat: float = 17.385044,
        origin_lon: float = 78.486671,
        mock_if_missing: bool = True,
        timeout_s: float = 10.0,
        stale_timeout_s: float = 2.0,
        stream_rates_hz: Optional[Dict[str, float]] = None,
        min_satellites: int = 0,
        max_hdop: Optional[float] = None,
    ):
        self.connection_string = connection_string
        self.baudrate = baudrate
        self.stream_rate_hz = stream_rate_hz
        self.default_altitude_m = default_altitude_m
        self.default_speed_mps = default_speed_mps
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.mock_if_missing = mock_if_missing
        self.timeout_s = timeout_s
        self.stale_timeout_s = max(0.1, float(stale_timeout_s))
        self.min_satellites = max(0, int(min_satellites))
        self.max_hdop = float(max_hdop) if max_hdop is not None else None
        self.stream_rates_hz = dict(DEFAULT_STREAM_RATES_HZ)
        if stream_rates_hz:
            for k, v in stream_rates_hz.items():
                self.stream_rates_hz[k] = float(v)

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._master = None
        self.target_sys = 1
        self.target_comp = 1
        self.is_connected = False
        self.actual_port = None

        # Latest telemetry snapshot & short ring buffer for frame-timestamp matching
        self._latest_telemetry: Optional[Telemetry] = None
        self._telemetry_history: deque = deque(maxlen=100)

        # Internal state registers (dynamically updated from real sensors)
        self._lat: float = origin_lat
        self._lon: float = origin_lon
        self._relative_alt: float = default_altitude_m
        self._alt_agl: float = default_altitude_m
        self._roll_deg: float = 0.0
        self._pitch_deg: float = 0.0
        self._yaw_deg: float = 0.0
        self._ground_speed: float = default_speed_mps
        self._gps_fix_type: Optional[int] = None
        self._satellites: int = 0
        self._gps_hdop: Optional[float] = None
        self._last_msg_time: float = 0.0
        self._last_connect_attempt: float = 0.0

        # Per-stream freshness & provenance timestamps
        self._position_time: Optional[float] = None
        self._attitude_time: Optional[float] = None
        self._gps_fix_time: Optional[float] = None
        self._gps_utc_timestamp: Optional[str] = None
        self._attitude_utc_timestamp: Optional[str] = None
        self._defaulted_fields: set = set()

    def start(self):
        """Starts the background MAVLink receiver thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_receiver, daemon=True, name="MAVLink-Receiver")
        self._thread.start()

    def _close_master(self):
        """Flushes serial buffers, drops DTR/RTS, and closes the MAVLink connection."""
        master = self._master
        self._master = None
        self.is_connected = False
        if master is None:
            return
        port = getattr(master, "port", None)
        if port is not None and hasattr(port, "reset_input_buffer"):
            try:
                port.reset_input_buffer()
                port.reset_output_buffer()
            except Exception:
                pass
            try:
                port.dtr = False
                port.rts = False
            except Exception:
                pass
        try:
            master.close()
        except Exception:
            pass

    def stop(self):
        """Stops the receiver thread and cleanly closes the serial/MAVLink connection."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._close_master()

    def _attempt_connection_to_port(self, port_str: str) -> bool:
        if not self._running:
            return False
        try:
            from pymavlink import mavutil
            print(f"[MAVLink] Connecting to Flight Controller on: {port_str} (baud: {self.baudrate})...")
            self._master = mavutil.mavlink_connection(port_str, baud=self.baudrate)

            # Reset USB CDC DTR and flush any stale buffered bytes from a prior session
            port = getattr(self._master, "port", None)
            if port is not None and hasattr(port, "reset_input_buffer"):
                try:
                    port.dtr = False
                    time.sleep(0.05)
                    port.dtr = True
                    port.reset_input_buffer()
                    port.reset_output_buffer()
                except Exception:
                    pass

            # Wait for heartbeat in 1s slices so stop() / Ctrl+C aborts promptly
            print(f"[MAVLink] Waiting up to {self.timeout_s:.0f}s for Cube Orange heartbeat...")
            hb = None
            deadline = time.time() + self.timeout_s
            while self._running and time.time() < deadline:
                slice_timeout = min(1.0, max(0.1, deadline - time.time()))
                hb = self._master.wait_heartbeat(timeout=slice_timeout)
                if hb:
                    break
            if hb and self._running:
                self.is_connected = True
                self.actual_port = port_str
                # Read true source IDs from received heartbeat
                self.target_sys = hb.get_srcSystem()
                self.target_comp = hb.get_srcComponent()
                self._master.target_system = self.target_sys
                self._master.target_component = self.target_comp

                print(f"\033[92m[MAVLink] Heartbeat acquired on {port_str}! (System ID: {self.target_sys}, Component: {self.target_comp})\033[0m")
                
                # Request telemetry streams via modern MAV_CMD_SET_MESSAGE_INTERVAL (supported by ArduPilot 4.x / PX4)
                streams = {
                    mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE: self.stream_rates_hz.get("attitude", float(self.stream_rate_hz)),
                    mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT: self.stream_rates_hz.get("global_position_int", float(self.stream_rate_hz)),
                    mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT: self.stream_rates_hz.get("gps_raw_int", 5.0),
                }
                for msg_id, freq in streams.items():
                    if freq <= 0:
                        continue
                    interval_us = int(round(1_000_000.0 / freq))
                    self._master.mav.command_long_send(
                        self.target_sys,
                        self.target_comp,
                        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                        0,
                        msg_id,
                        interval_us,
                        0, 0, 0, 0, 0
                    )

                # Fallback request for older firmware streams
                try:
                    self._master.mav.request_data_stream_send(
                        self.target_sys, self.target_comp,
                        mavutil.mavlink.MAV_DATA_STREAM_ALL, self.stream_rate_hz, 1
                    )
                except Exception:
                    pass

                return True
            else:
                self._close_master()
                return False
        except Exception as e:
            print(f"[MAVLink] Connection error on {port_str}: {e}")
            self._close_master()
            return False

    def _connect(self) -> bool:
        candidate_ports = []
        detected = find_available_serial_ports()

        if self.connection_string.lower() == "auto":
            priority_order = ["/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyUSB0", "/dev/serial0", "/dev/ttyAMA0"]
            for p in priority_order:
                if p in detected:
                    candidate_ports.append(p)
            for d in detected:
                if d not in candidate_ports and "ttyAMA10" not in d:
                    candidate_ports.append(d)
            if not candidate_ports:
                candidate_ports = priority_order
        else:
            candidate_ports = [self.connection_string]
            # If user specified a ttyACM port and it's not the only one, test its twin if first fails!
            if "/dev/ttyACM0" in self.connection_string and "/dev/ttyACM1" in detected:
                candidate_ports.append("/dev/ttyACM1")
            elif "/dev/ttyACM1" in self.connection_string and "/dev/ttyACM0" in detected:
                candidate_ports.append("/dev/ttyACM0")

        old_timeout = self.timeout_s
        for p in candidate_ports:
            if not self._running:
                break
            # Give USB CDC ports (ttyACM*) the full configured timeout (e.g. 10s), shorter for unused UARTs
            self.timeout_s = old_timeout if "ttyACM" in p else min(old_timeout, 3.0)
            if self._attempt_connection_to_port(p):
                self.timeout_s = old_timeout
                return True

        self.timeout_s = old_timeout

        detected = find_available_serial_ports()
        print(f"[MAVLink] Notice: Could not connect on specified port '{self.connection_string}' at {self.baudrate} baud.")
        if detected:
            print(f"[MAVLink] Detected serial ports on your system: {detected}")
            print(f"          Tip: If connected via USB to Cube Orange, port is usually '/dev/ttyACM0'.")
            print(f"          Tip: If connected via UART pins, port is usually '/dev/serial0'.")
        else:
            print(f"[MAVLink] No physical serial ports currently enumerated.")
        return False

    def _is_fresh(self, received_at: Optional[float], now_mono: float) -> bool:
        return received_at is not None and (now_mono - received_at) <= self.stale_timeout_s

    def _build_snapshot(self, wall_ts: float, now_mono: Optional[float] = None) -> Telemetry:
        """Builds a freshness-gated Telemetry snapshot (caller holds self._lock)."""
        if now_mono is None:
            now_mono = time.monotonic()

        pos_fresh = self._is_fresh(self._position_time, now_mono)
        fix_fresh = self._is_fresh(self._gps_fix_time, now_mono)
        sats_ok = (self.min_satellites <= 0) or (self._satellites >= self.min_satellites)
        hdop_ok = (self.max_hdop is None) or (self._gps_hdop is not None and self._gps_hdop <= self.max_hdop)
        fix_valid = (
            fix_fresh
            and self._gps_fix_type is not None
            and self._gps_fix_type >= 3
            and sats_ok
            and hdop_ok
        )
        using_defaults = False

        if pos_fresh and fix_valid:
            lat, lon = self._lat, self._lon
            gps_ts = self._gps_utc_timestamp
            self._defaulted_fields.discard("gps")
        else:
            lat, lon = self.origin_lat, self.origin_lon
            gps_ts = None
            using_defaults = True
            if "gps" not in self._defaulted_fields:
                self._defaulted_fields.add("gps")

        if pos_fresh:
            agl_m = max(0.0, self._relative_alt)
            altitude_source = "relative_alt"
            self._defaulted_fields.discard("agl_m")
        else:
            agl_m = self.default_altitude_m
            altitude_source = "default"
            using_defaults = True

        if self._is_fresh(self._attitude_time, now_mono):
            roll_deg = self._roll_deg
            pitch_deg = self._pitch_deg
            yaw_deg = self._yaw_deg
            att_ts = self._attitude_utc_timestamp
            self._defaulted_fields.discard("attitude")
        else:
            roll_deg, pitch_deg, yaw_deg = 0.0, 0.0, 0.0
            att_ts = None
            using_defaults = True

        return Telemetry(
            timestamp=wall_ts,
            latitude=lat,
            longitude=lon,
            altitude_agl=agl_m,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            ground_speed=self._ground_speed if pos_fresh else self.default_speed_mps,
            using_defaults=using_defaults,
            altitude_source=altitude_source,
            gps_fix_type=self._gps_fix_type,
            gps_satellites=self._satellites if fix_fresh else None,
            gps_hdop=self._gps_hdop if fix_fresh else None,
            gps_timestamp_utc=gps_ts,
            attitude_timestamp_utc=att_ts,
        )

    def _run_receiver(self):
        self._last_connect_attempt = time.monotonic()
        connected = self._connect()
        if not connected and not self.mock_if_missing:
            print("[MAVLink] Exiting receiver: No connection and fallback disabled.")
            return

        if not connected:
            print("[MAVLink] Running in FALLBACK TELEMETRY mode for bench-testing without physical flight controller.")
            with self._lock:
                self._latest_telemetry = self._build_snapshot(time.time())

        while self._running:
            if not self.is_connected or self._master is None:
                now_mono = time.monotonic()
                if now_mono - self._last_connect_attempt >= 5.0:
                    self._last_connect_attempt = now_mono
                    self._connect()
                time.sleep(0.05)
                continue

            try:
                # Read incoming MAVLink messages (filter directly for desired telemetry)
                msg = self._master.recv_match(
                    type=['ATTITUDE', 'GLOBAL_POSITION_INT', 'GPS_RAW_INT'],
                    blocking=False
                )
                if msg is None:
                    time.sleep(0.005)
                    continue

                msg_type = msg.get_type()
                now = time.time()
                now_mono = time.monotonic()
                utc_now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                self._last_msg_time = now

                updated = False

                if msg_type == 'ATTITUDE':
                    # Roll, pitch, yaw are in radians from flight controller IMU
                    if not (math.isfinite(msg.roll) and math.isfinite(msg.pitch) and math.isfinite(msg.yaw)):
                        continue
                    with self._lock:
                        self._roll_deg = math.degrees(msg.roll)
                        self._pitch_deg = math.degrees(msg.pitch)
                        self._yaw_deg = math.degrees(msg.yaw) % 360.0
                        self._attitude_time = now_mono
                        self._attitude_utc_timestamp = utc_now
                        updated = True

                elif msg_type == 'GLOBAL_POSITION_INT':
                    # lat, lon are in 1e7 degrees, relative_alt in millimeters
                    lat_deg = msg.lat / 1e7
                    lon_deg = msg.lon / 1e7
                    rel_alt_m = msg.relative_alt / 1000.0
                    vx = msg.vx / 100.0
                    vy = msg.vy / 100.0
                    if not (
                        math.isfinite(lat_deg) and math.isfinite(lon_deg)
                        and math.isfinite(rel_alt_m) and math.isfinite(vx) and math.isfinite(vy)
                    ):
                        continue
                    with self._lock:
                        self._lat = lat_deg
                        self._lon = lon_deg
                        self._relative_alt = rel_alt_m
                        self._alt_agl = self._relative_alt
                        self._position_time = now_mono
                        self._gps_utc_timestamp = utc_now
                        self._ground_speed = math.sqrt(vx * vx + vy * vy)
                        # heading in centi-degrees
                        if msg.hdg != 65535:
                            self._yaw_deg = (msg.hdg / 100.0) % 360.0
                        updated = True

                elif msg_type == 'GPS_RAW_INT':
                    with self._lock:
                        self._gps_fix_type = int(msg.fix_type)
                        sats = getattr(msg, 'satellites_visible', 255)
                        self._satellites = int(sats) if sats not in (None, 255) else 0
                        eph = getattr(msg, 'eph', 65535)
                        self._gps_hdop = round(eph / 100.0, 2) if eph not in (None, 65535) else None
                        self._gps_fix_time = now_mono
                        if self._lat == self.origin_lat and msg.lat != 0:
                            self._lat = msg.lat / 1e7
                            self._lon = msg.lon / 1e7

                if updated:
                    with self._lock:
                        sample = self._build_snapshot(now, now_mono)
                        self._latest_telemetry = sample
                        self._telemetry_history.append(sample)

            except Exception:
                self._close_master()
                time.sleep(0.05)

    def get_latest_telemetry(self) -> Optional[Telemetry]:
        """Thread-safe retrieval of latest Pixhawk telemetry with freshness check."""
        with self._lock:
            if not self._telemetry_history and self._latest_telemetry is None:
                return None
            if self.is_connected or self._position_time is not None or self._attitude_time is not None:
                return self._build_snapshot(time.time())
            return self._latest_telemetry

    def get_telemetry_at(self, target_timestamp: float) -> Optional[Telemetry]:
        """Returns the telemetry sample closest in time to target_timestamp, or stale-gated default."""
        with self._lock:
            if not self._telemetry_history:
                if self.is_connected or self._position_time is not None or self._attitude_time is not None:
                    return self._build_snapshot(target_timestamp)
                return self._latest_telemetry
            closest = min(
                self._telemetry_history,
                key=lambda t: abs(t.timestamp - target_timestamp),
            )
            # If the closest buffered sample is older than stale_timeout_s, return a fresh-gated snapshot
            if abs(time.time() - closest.timestamp) > self.stale_timeout_s and (
                self._position_time is not None or self._attitude_time is not None
            ):
                return self._build_snapshot(target_timestamp)
            return closest

    def get_telemetry_for_frame(self, frame_idx: int, timestamp: float) -> Optional[Telemetry]:
        telem = self.get_latest_telemetry()
        if telem:
            return telem
        return Telemetry(
            timestamp=timestamp,
            latitude=self._lat,
            longitude=self._lon,
            altitude_agl=self._alt_agl,
            yaw_deg=self._yaw_deg,
            pitch_deg=self._pitch_deg,
            roll_deg=self._roll_deg,
            ground_speed=self._ground_speed,
        )

    def get_all_telemetry(self) -> List[Telemetry]:
        with self._lock:
            return list(self._telemetry_history)
