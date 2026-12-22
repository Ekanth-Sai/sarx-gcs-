"""Shared MAVLink 2 TUNNEL protocol for remote Pi script launching & log streaming.

Used by both the Raspberry Pi daemon (pi_scripts/pi_cmd_bridge.py) and the
Ground Station GUI (ground_station/ground_launcher.py) over the DroneBridge
ESP32 telemetry link.
"""

from __future__ import annotations

import json
import struct
from typing import Any, Dict, Optional

TUNNEL_PAYLOAD_TYPE = 0x5243  # 'RC' (Remote Command)
TUNNEL_MAX_PAYLOAD = 128
HEADER_FMT = "<BBH"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 4 bytes
MAX_BODY_SIZE = TUNNEL_MAX_PAYLOAD - HEADER_SIZE  # 124 bytes

# Component IDs
COMP_PI_BRIDGE = 192  # MAV_COMP_ID_ONBOARD_COMPUTER2
COMP_AUTOPILOT = 1

# Frame types
MSG_CMD = 1
MSG_STATUS = 2
MSG_LOG = 3
MSG_ACK = 4
MSG_KML_META = 5
MSG_KML_CHUNK = 6
MSG_ARGS_META = 7
MSG_ARGS_CHUNK = 8
MSG_SURVIVOR = 9
MSG_SURVIVOR_ACK = 10
MSG_TARGETS_META = 11
MSG_TARGETS_CHUNK = 12

# Target IDs
TARGET_BRIDGE = 0
TARGET_SCOUT = 1
TARGET_MISSION = 2

# Command IDs (Ground -> Pi)
CMD_START_SCOUT = 1
CMD_STOP_SCOUT = 2
CMD_START_MISSION = 3
CMD_STOP_MISSION = 4
CMD_GET_STATUS = 5
CMD_KML_UPLOAD = 6
CMD_ARGS_UPLOAD = 7
CMD_SYNC_SURVIVORS = 8
CMD_TARGETS_UPLOAD = 9

# Command flags
FLAG_SCOUT_STANDBY = 0x01
FLAG_USE_STAGED_ARGS = 0x02

CMD_NAMES = {
    CMD_START_SCOUT: "START_SCOUT",
    CMD_STOP_SCOUT: "STOP_SCOUT",
    CMD_START_MISSION: "START_MISSION",
    CMD_STOP_MISSION: "STOP_MISSION",
    CMD_GET_STATUS: "GET_STATUS",
    CMD_KML_UPLOAD: "KML_UPLOAD",
    CMD_ARGS_UPLOAD: "ARGS_UPLOAD",
    CMD_SYNC_SURVIVORS: "SYNC_SURVIVORS",
    CMD_TARGETS_UPLOAD: "TARGETS_UPLOAD",
}


def pack_frame(msg_type: int, seq: int = 0, flags: int = 0, body: bytes = b"") -> bytes:
    """Pack a TUNNEL payload (<= 128 bytes) with a 4-byte header."""
    if len(body) > MAX_BODY_SIZE:
        body = body[:MAX_BODY_SIZE]
    return struct.pack(HEADER_FMT, msg_type & 0xFF, seq & 0xFF, flags & 0xFFFF) + body


def unpack_frame(payload: bytes) -> Optional[Dict[str, Any]]:
    """Unpack a TUNNEL payload into a dict, or None if malformed."""
    if len(payload) < HEADER_SIZE:
        return None
    msg_type, seq, flags = struct.unpack(HEADER_FMT, payload[:HEADER_SIZE])
    return {
        "type": msg_type,
        "seq": seq,
        "flags": flags,
        "body": payload[HEADER_SIZE:],
    }


def make_cmd(cmd_id: int, seq: int) -> bytes:
    """Encode a ground-to-Pi command frame."""
    return pack_frame(MSG_CMD, seq=seq, flags=0, body=struct.pack("<B", cmd_id & 0xFF))


def parse_cmd(body: bytes) -> Optional[int]:
    """Decode command ID from MSG_CMD body."""
    if not body:
        return None
    return body[0]


def make_ack(cmd_id: int, seq: int, ok: bool, note: str = "") -> bytes:
    """Encode a Pi-to-ground command ACK frame."""
    note_bytes = note.encode("utf-8", errors="replace")[: MAX_BODY_SIZE - 2]
    body = struct.pack("<BB", cmd_id & 0xFF, 1 if ok else 0) + note_bytes
    return pack_frame(MSG_ACK, seq=seq, flags=0, body=body)


def parse_ack(body: bytes) -> Optional[Dict[str, Any]]:
    """Decode MSG_ACK body."""
    if len(body) < 2:
        return None
    return {
        "cmd_id": body[0],
        "ok": bool(body[1]),
        "note": body[2:].decode("utf-8", errors="replace"),
    }


def make_status(
    scout_running: bool,
    scout_code: Optional[int],
    mission_running: bool,
    mission_code: Optional[int],
    seq: int = 0,
    survivor_count: int = 0,
) -> bytes:
    """Encode compact JSON process status into MSG_STATUS."""
    obj = {
        "s": 1 if scout_running else 0,
        "sc": -1 if scout_code is None else int(scout_code),
        "m": 1 if mission_running else 0,
        "mc": -1 if mission_code is None else int(mission_code),
        "sv": int(survivor_count),
    }
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return pack_frame(MSG_STATUS, seq=seq, flags=0, body=body)


def parse_status(body: bytes) -> Optional[Dict[str, Any]]:
    """Decode MSG_STATUS JSON body."""
    try:
        obj = json.loads(body.decode("utf-8", errors="replace"))
        return {
            "scout_running": bool(obj.get("s", 0)),
            "scout_code": None if obj.get("sc", -1) == -1 else int(obj["sc"]),
            "mission_running": bool(obj.get("m", 0)),
            "mission_code": None if obj.get("mc", -1) == -1 else int(obj["mc"]),
            "survivor_count": int(obj.get("sv", 0)),
        }
    except Exception:
        return None


def make_log(target: int, line: str, seq: int = 0) -> bytes:
    """Encode a single stdout/stderr log line into MSG_LOG."""
    text_bytes = line.encode("utf-8", errors="replace")[: MAX_BODY_SIZE - 1]
    body = struct.pack("<B", target & 0xFF) + text_bytes
    return pack_frame(MSG_LOG, seq=seq, flags=0, body=body)


def parse_log(body: bytes) -> Optional[Dict[str, Any]]:
    """Decode MSG_LOG body."""
    if not body:
        return None
    return {
        "target": body[0],
        "line": body[1:].decode("utf-8", errors="replace"),
    }


# ---------------------------------------------------------------------------
# Additive extensions: command flags/args & zlib-compressed KML upload
# ---------------------------------------------------------------------------

def make_cmd_ex(cmd_id: int, seq: int, flags: int = 0, arg_text: str = "") -> bytes:
    """Encode a ground-to-Pi command frame with optional flags and UTF-8 argument."""
    arg_bytes = arg_text.encode("utf-8", errors="replace")[: MAX_BODY_SIZE - 1]
    body = struct.pack("<B", cmd_id & 0xFF) + arg_bytes
    return pack_frame(MSG_CMD, seq=seq, flags=flags, body=body)


def parse_cmd_ex(body: bytes) -> Optional[Dict[str, Any]]:
    """Decode MSG_CMD body into {'cmd_id': int, 'arg': str}."""
    if not body:
        return None
    return {
        "cmd_id": body[0],
        "arg": body[1:].decode("utf-8", errors="replace").strip(),
    }


def make_kml_meta(filename: str, total_chunks: int, crc32: int, seq: int = 0) -> bytes:
    """Encode MSG_KML_META header with chunk count, CRC32 of raw KML, and basename."""
    name_bytes = filename.encode("utf-8", errors="replace")[: MAX_BODY_SIZE - 6]
    body = struct.pack("<HI", total_chunks & 0xFFFF, crc32 & 0xFFFFFFFF) + name_bytes
    return pack_frame(MSG_KML_META, seq=seq, flags=0, body=body)


def parse_kml_meta(body: bytes) -> Optional[Dict[str, Any]]:
    """Decode MSG_KML_META body."""
    if len(body) < 7:
        return None
    total_chunks, crc32 = struct.unpack("<HI", body[:6])
    filename = body[6:].decode("utf-8", errors="replace").strip("\x00 ")
    if not filename:
        return None
    return {
        "total_chunks": total_chunks,
        "crc32": crc32,
        "filename": filename,
    }


def make_kml_chunk(chunk_idx: int, data: bytes, seq: int = 0) -> bytes:
    """Encode one compressed KML chunk; chunk_idx is stored in the 16-bit flags field."""
    return pack_frame(MSG_KML_CHUNK, seq=seq, flags=chunk_idx & 0xFFFF, body=data[:MAX_BODY_SIZE])


def parse_kml_chunk(frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Decode MSG_KML_CHUNK frame."""
    if frame.get("type") != MSG_KML_CHUNK:
        return None
    return {
        "chunk_idx": int(frame["flags"]),
        "data": frame["body"],
    }


def make_args_meta(target_cmd: int, total_chunks: int, crc32: int, seq: int = 0) -> bytes:
    """Encode MSG_ARGS_META header for multi-frame JSON CLI arguments."""
    body = struct.pack("<BHI", target_cmd & 0xFF, total_chunks & 0xFFFF, crc32 & 0xFFFFFFFF)
    return pack_frame(MSG_ARGS_META, seq=seq, flags=0, body=body)


def parse_args_meta(body: bytes) -> Optional[Dict[str, Any]]:
    """Decode MSG_ARGS_META body."""
    if len(body) < 7:
        return None
    target_cmd, total_chunks, crc32 = struct.unpack("<BHI", body[:7])
    return {
        "target_cmd": target_cmd,
        "total_chunks": total_chunks,
        "crc32": crc32,
    }


def make_args_chunk(chunk_idx: int, data: bytes, seq: int = 0) -> bytes:
    """Encode one compressed JSON CLI args chunk; chunk_idx is in flags."""
    return pack_frame(MSG_ARGS_CHUNK, seq=seq, flags=chunk_idx & 0xFFFF, body=data[:MAX_BODY_SIZE])


def parse_args_chunk(frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Decode MSG_ARGS_CHUNK frame."""
    if frame.get("type") != MSG_ARGS_CHUNK:
        return None
    return {
        "chunk_idx": int(frame["flags"]),
        "data": frame["body"],
    }


_SURVIVOR_FMT = "<Hddff"
_SURVIVOR_SIZE = struct.calcsize(_SURVIVOR_FMT)


def make_survivor(
    survivor_id: int,
    lat: float,
    lon: float,
    conf: float = 0.0,
    in_center: bool = False,
    seq: int = 0,
) -> bytes:
    """Encode one confirmed survivor coordinate (double-precision GPS) into MSG_SURVIVOR."""
    body = struct.pack(_SURVIVOR_FMT, survivor_id & 0xFFFF, float(lat), float(lon), float(conf), 1.0 if in_center else 0.0)
    return pack_frame(MSG_SURVIVOR, seq=seq, flags=1 if in_center else 0, body=body)


def parse_survivor(body: bytes, flags: int = 0) -> Optional[Dict[str, Any]]:
    """Decode MSG_SURVIVOR body."""
    if len(body) < _SURVIVOR_SIZE:
        return None
    sid, lat, lon, conf, center_f = struct.unpack(_SURVIVOR_FMT, body[:_SURVIVOR_SIZE])
    return {
        "id": int(sid),
        "lat": float(lat),
        "lon": float(lon),
        "conf": float(conf),
        "in_center": bool(flags & 0x01 or center_f >= 0.5),
    }


def make_survivor_ack(survivor_id: int, seq: int = 0) -> bytes:
    """Encode ground acknowledgement for a received survivor coordinate."""
    return pack_frame(MSG_SURVIVOR_ACK, seq=seq, flags=0, body=struct.pack("<H", survivor_id & 0xFFFF))


def parse_survivor_ack(body: bytes) -> Optional[int]:
    """Decode MSG_SURVIVOR_ACK survivor_id."""
    if len(body) < 2:
        return None
    return int(struct.unpack("<H", body[:2])[0])


def make_targets_meta(total_chunks: int, crc32: int, seq: int = 0) -> bytes:
    """Encode MSG_TARGETS_META header for uploading payload survivor targets."""
    body = struct.pack("<HI", total_chunks & 0xFFFF, crc32 & 0xFFFFFFFF)
    return pack_frame(MSG_TARGETS_META, seq=seq, flags=0, body=body)


def parse_targets_meta(body: bytes) -> Optional[Dict[str, Any]]:
    """Decode MSG_TARGETS_META body."""
    if len(body) < 6:
        return None
    total_chunks, crc32 = struct.unpack("<HI", body[:6])
    return {
        "total_chunks": int(total_chunks),
        "crc32": int(crc32),
    }


def make_targets_chunk(chunk_idx: int, data: bytes, seq: int = 0) -> bytes:
    """Encode one zlib-compressed survivor targets JSON chunk."""
    return pack_frame(MSG_TARGETS_CHUNK, seq=seq, flags=chunk_idx & 0xFFFF, body=data[:MAX_BODY_SIZE])


def parse_targets_chunk(frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Decode MSG_TARGETS_CHUNK frame."""
    if frame.get("type") != MSG_TARGETS_CHUNK:
        return None
    return {
        "chunk_idx": int(frame["flags"]),
        "data": frame["body"],
    }


# ---------------------------------------------------------------------------
# Shared CLI flag specifications (used by both Ground UI and Pi Bridge)
# Each tuple: (flag_name, kind, default_enabled, default_value, help_text)
#   kind in {"str", "int", "float", "bool"}
# Unset / disabled / empty flags are omitted completely (never passed as 0).
# ---------------------------------------------------------------------------

SCOUT_SCRIPTS = (
    "pi_scout_runner.py",
    "pi_scout_pixhawk_direct.py",
    "pi_delivery_vision.py",
)
DEFAULT_SCOUT_SCRIPT = "pi_scout_runner.py"

SCOUT_FLAG_SPEC = [
    ("--model", "str", True, "models/visdrone_yolo11n_640_ncnn_model", "YOLO model path"),
    ("--fps", "float", True, "6", "Target detection FPS"),
    ("--conf", "float", False, "0.25", "Confidence threshold"),
    ("--imgsz", "int", False, "640", "Inference image size"),
    ("--threads", "int", False, "4", "CPU threads"),
    ("--alt", "float", False, "20.0", "Fallback altitude AGL (m)"),
    ("--tilt", "float", False, "-30.0", "Camera mount pitch (deg)"),
    ("--hfov", "float", False, "62.2", "Camera horizontal FOV (deg)"),
    ("--width", "int", False, "1280", "Camera capture width (px)"),
    ("--height", "int", False, "720", "Camera capture height (px)"),
    ("--dedup", "float", False, "5.0", "Survivor dedup radius (m)"),
    ("--min-det", "int", False, "3", "Min detections to confirm"),
    ("--min-grazing-angle", "float", False, "45.0", "Min ray grazing angle (deg)"),
    ("--source", "str", False, "0", "Camera source index or video path"),
    ("--out-video", "str", False, "", "Output video filename"),
    ("--standby", "bool", False, "1", "Start in standby (wait for mission)"),
    ("--gui", "bool", False, "1", "Show live OpenCV window on Pi display/VTX"),
    ("--no-record", "bool", False, "1", "Disable video recording"),
    ("--center-circle-ratio", "float", False, "0.35", "Center circle radius ratio (0..1)"),
    ("--center-only", "bool", False, "1", "Only confirm survivors inside center circle"),
]

SCOUT_DIRECT_FLAG_SPEC = [
    ("--model", "str", True, "models/visdrone_yolo11n_640_ncnn_model", "YOLO model path"),
    ("--fps", "float", True, "6", "Target detection FPS"),
    ("--conf", "float", False, "0.25", "Confidence threshold"),
    ("--imgsz", "int", False, "640", "Inference image size"),
    ("--threads", "int", False, "4", "CPU threads"),
    ("--alt", "float", False, "20.0", "Fallback altitude AGL (m)"),
    ("--width", "int", False, "1280", "Camera capture width (px)"),
    ("--height", "int", False, "720", "Camera capture height (px)"),
    ("--dedup", "float", False, "8.0", "Survivor dedup radius (m, 20m default: 8.0)"),
    ("--min-det", "int", False, "3", "Min tracked frames to confirm pass"),
    ("--max-bank", "float", False, "15.0", "Max roll angle for valid tagging (deg)"),
    ("--max-pitch", "float", False, "18.0", "Max pitch angle for valid tagging (deg)"),
    ("--center-hysteresis", "float", False, "0.06", "Normalized dist rise to confirm local min"),
    ("--recede-frames", "int", False, "2", "Consecutive receding frames after min"),
    ("--exit-missed-frames", "int", False, "3", "Missed frames on exit to flush best tag"),
    ("--dwell-confirm", "float", False, "2.5", "Hover/slow confirm timeout (s)"),
    ("--center-circle-ratio", "float", False, "0.35", "Center reticle radius ratio (0..1)"),
    ("--center-only", "bool", False, "1", "Only sample frames inside center circle"),
    ("--source", "str", False, "0", "Camera source index or video path"),
    ("--out-video", "str", False, "", "Output video filename"),
    ("--standby", "bool", False, "1", "Start in standby (wait for mission)"),
    ("--gui", "bool", False, "1", "Show live OpenCV window on Pi display/VTX"),
    ("--no-record", "bool", False, "1", "Disable video recording"),
]

DELIVERY_VISION_FLAG_SPEC = [
    ("--model", "str", True, "models/visdrone_yolo11n_640_ncnn_model", "YOLO model path"),
    ("--fps", "float", True, "6", "Target detection FPS"),
    ("--conf", "float", False, "0.25", "Confidence threshold"),
    ("--imgsz", "int", False, "640", "Inference image size"),
    ("--threads", "int", False, "4", "CPU threads"),
    ("--width", "int", False, "1280", "Camera capture width (px)"),
    ("--height", "int", False, "720", "Camera capture height (px)"),
    ("--head-y-ratio", "float", False, "0.35", "BBox Y anchor for head (0=top, 0.5=center)"),
    ("--center-tol", "float", False, "0.12", "Normalized center tolerance box (0..1)"),
    ("--source", "str", False, "0", "Camera source index or video path"),
    ("--out-video", "str", False, "", "Output video filename"),
    ("--standby", "bool", False, "1", "Start in standby (wait for UDP start)"),
    ("--gui", "bool", False, "1", "Show live preview window with (0.5, 0.5) crosshair"),
    ("--no-record", "bool", False, "1", "Disable video recording"),
]

MISSION_SCRIPTS = (
    "saketh.py",
    "saketh2.py",
    "saketh_detect_land.py",
    "saketh_servo.py",
    "saketh_person_servo.py",
    "scout_sweep.py",
    "payload_delivery.py",
)
DEFAULT_MISSION_SCRIPT = "saketh.py"

MISSION_FLAG_SPEC = [
    ("--kml", "str", True, "cricket_ground.kml", "KML waypoint filename"),
    ("--alt", "float", True, "10", "Takeoff/cruise altitude (m)"),
    ("--delay", "int", True, "10", "Countdown timer before launch (s)"),
    ("--vision-port", "int", True, "14560", "pi_scout_runner UDP control port"),
    ("--dry-run", "bool", False, "1", "Dry-run: parse KML & check links only"),
    ("--launch", "str", False, "", "Optional launch coord 'lat,lon'"),
    ("--land", "str", False, "", "Optional land coord 'lat,lon'"),
    ("--use-kml-alt", "bool", False, "1", "Use positive KML altitudes"),
    ("--accept-radius", "float", False, "2.5", "Waypoint acceptance radius (m)"),
    ("--dwell", "float", False, "2.0", "Waypoint dwell time (s)"),
    ("--yaw-rate", "float", False, "45.0", "360-deg yaw rate (deg/s)"),
    ("--min-sats", "int", False, "8", "Min GPS satellites for prearm"),
    ("--max-hdop", "float", False, "2.0", "Max GPS HDOP for prearm"),
    ("--max-wp-dist", "float", False, "2000.0", "Max waypoint distance (m)"),
    ("--max-alt", "float", False, "120.0", "Max allowed altitude (m)"),
]

DETECT_LAND_MISSION_FLAG_SPEC = [
    ("--kml", "str", True, "cricket_ground.kml", "KML waypoint filename"),
    ("--alt", "float", True, "10", "Cruise/search altitude (m)"),
    ("--delay", "int", True, "10", "Countdown timer before launch (s)"),
    ("--vision-port", "int", True, "14560", "pi_scout_runner UDP control port"),
    ("--dry-run", "bool", False, "1", "Dry-run: verify KML & vision link only"),
    ("--land-offset-m", "float", False, "0.0", "Land meters SHORT of geotag (0=exact)"),
    ("--launch", "str", False, "", "Optional launch coord 'lat,lon'"),
    ("--land", "str", False, "", "Optional fallback land coord 'lat,lon'"),
    ("--land-at-launch", "bool", False, "1", "Land at --launch if no detection"),
    ("--use-kml-alt", "bool", False, "1", "Use positive KML altitudes"),
    ("--accept-radius", "float", False, "2.5", "Waypoint/landing acceptance radius (m)"),
    ("--dwell", "float", False, "0.0", "Pause at each path waypoint (s)"),
    ("--settle", "float", False, "2.0", "Hover-settle time before LAND (s)"),
    ("--min-sats", "int", False, "8", "Min GPS satellites for prearm"),
    ("--max-hdop", "float", False, "2.0", "Max GPS HDOP for prearm"),
    ("--min-battery", "int", False, "15", "Abort if battery <= this percent"),
    ("--max-wp-dist", "float", False, "2000.0", "Max waypoint distance (m)"),
    ("--max-alt", "float", False, "120.0", "Max allowed altitude (m)"),
    ("--allow-no-vision", "bool", False, "1", "Continue even if vision is offline"),
]

SERVO_MISSION_FLAG_SPEC = [
    ("--kml", "str", True, "cricket_ground.kml", "KML waypoint filename"),
    ("--alt", "float", True, "10", "Takeoff/cruise altitude (m)"),
    ("--delay", "int", True, "10", "Countdown timer before launch (s)"),
    ("--dry-run", "bool", False, "1", "Dry-run: check KML, SERVO params & cycle servos"),
    ("--servo-channels", "str", True, "9,10,11,12,13", "Servo channels in drop order"),
    ("--ignore-servos", "str", False, "", "Comma-separated servos to ignore (e.g. 12,13)"),
    ("--servo-open-pwm", "int", True, "1600", "PWM to OPEN/drop payload (us)"),
    ("--servo-close-pwm", "int", True, "900", "PWM for CLOSED/locked state (us)"),
    ("--servo-hold", "float", True, "2.0", "Hover hold after servo toggle (s)"),
    ("--no-servo-init-close", "bool", False, "1", "Skip closing active servos before arming"),
    ("--servo-reclose", "bool", False, "1", "Re-close servo after drop hold"),
    ("--dry-run-dwell", "float", False, "1.5", "Dwell per dry-run step (s)"),
    ("--launch", "str", False, "", "Optional launch coord 'lat,lon'"),
    ("--land", "str", False, "", "Optional land coord 'lat,lon'"),
    ("--land-at-launch", "bool", False, "1", "Land at --launch coord"),
    ("--use-kml-alt", "bool", False, "1", "Use positive KML altitudes"),
    ("--accept-radius", "float", False, "2.5", "Waypoint acceptance radius (m)"),
    ("--dwell", "float", False, "1.0", "Stabilize dwell at WP before drop (s)"),
    ("--min-sats", "int", False, "8", "Min GPS satellites for prearm"),
    ("--max-hdop", "float", False, "2.0", "Max GPS HDOP for prearm"),
    ("--max-wp-dist", "float", False, "2000.0", "Max waypoint distance (m)"),
    ("--max-alt", "float", False, "120.0", "Max allowed altitude (m)"),
]


PERSON_DETECT_LAND_MISSION_FLAG_SPEC = [
    ("--kml", "str", True, "cricket_ground.kml", "KML waypoint filename"),
    ("--alt", "float", True, "10", "Cruise/search altitude (m)"),
    ("--delay", "int", True, "10", "Countdown timer before launch (s)"),
    ("--vision-port", "int", True, "14560", "pi_scout_runner UDP control port"),
    ("--dry-run", "bool", False, "1", "Dry-run: verify KML & vision link only"),
    ("--land-offset-m", "float", False, "0.0", "Land meters SHORT of geotag (0=exact)"),
    ("--launch", "str", False, "", "Optional launch coord 'lat,lon'"),
    ("--land", "str", False, "", "Optional fallback land coord 'lat,lon'"),
    ("--land-at-launch", "bool", False, "1", "Land at --launch if no detection"),
    ("--use-kml-alt", "bool", False, "1", "Use positive KML altitudes"),
    ("--accept-radius", "float", False, "2.5", "Waypoint/landing acceptance radius (m)"),
    ("--dwell", "float", False, "0.0", "Pause at each path waypoint (s)"),
    ("--settle", "float", False, "2.0", "Hover-settle time before LAND (s)"),
    ("--min-sats", "int", False, "8", "Min GPS satellites for prearm"),
    ("--max-hdop", "float", False, "2.0", "Max GPS HDOP for prearm"),
    ("--min-battery", "int", False, "15", "Abort if battery <= this percent"),
    ("--max-wp-dist", "float", False, "2000.0", "Max waypoint distance (m)"),
    ("--max-alt", "float", False, "120.0", "Max allowed altitude (m)"),
    ("--allow-no-vision", "bool", False, "1", "Continue even if vision is offline"),
]

SERVO_MISSION_FLAG_SPEC = [
    *SERVO_MISSION_FLAG_SPEC[:3],
    ("--vision-port", "int", True, "14560", "pi_scout_runner UDP control port"),
    *SERVO_MISSION_FLAG_SPEC[3:],
]

SCOUT_SWEEP_FLAG_SPEC = [
    ("--kml", "str", True, "cricket_ground.kml", "Ordered WP or boundary KML file"),
    ("--alt", "float", True, "20.0", "Survey altitude (m)"),
    ("--delay", "int", True, "10", "Countdown timer before launch (s)"),
    ("--vision-port", "int", True, "14560", "Vision runner UDP control port"),
    ("--speed", "float", False, "0.0", "Survey groundspeed (m/s, 0=WPNAV default)"),
    ("--accept-radius", "float", False, "1.5", "Waypoint acceptance radius (m)"),
    ("--corner-delay", "float", False, "2.5", "Hover delay at corner before yawing (s)"),
    ("--post-yaw-delay", "float", False, "0.5", "Settle after yaw alignment (s)"),
    ("--settle-speed", "float", False, "0.5", "Max groundspeed considered stopped (m/s)"),
    ("--settle-timeout", "float", False, "4.0", "Max wait for deceleration at corner (s)"),
    ("--yaw-tol", "float", False, "8.0", "Heading alignment tolerance (deg)"),
    ("--yaw-timeout", "float", False, "8.0", "Max wait for yaw alignment (s)"),
    ("--turn-angle-deg", "float", False, "15.0", "Min heading change treated as corner (deg)"),
    ("--plan-grid", "bool", False, "1", "Generate lawnmower grid from boundary KML"),
    ("--raw-waypoints", "bool", False, "1", "Force treating KML points as raw ordered WPs"),
    ("--use-kml-alt", "bool", False, "1", "Honor positive KML waypoint altitudes"),
    ("--sweep-spacing", "float", False, "0.0", "(Grid) Sweep line spacing (m, 0=auto from alt/FOV)"),
    ("--hfov", "float", False, "94.4", "(Grid) Camera HFOV (deg) for auto sweep spacing"),
    ("--overlap", "float", False, "0.30", "(Grid) Swath overlap fraction (0..0.75)"),
    ("--sweep-angle", "str", False, "auto", "(Grid) Sweep heading deg or 'auto'"),
    ("--wp-spacing", "float", False, "0.0", "(Grid) Intermediate WP spacing along legs (m)"),
    ("--edge-margin", "float", False, "0.0", "(Grid) Inward edge margin (m)"),
    ("--dry-run", "bool", False, "1", "Dry-run: verify waypoints & links only"),
    ("--launch", "str", False, "", "Optional launch coord 'lat,lon'"),
    ("--land", "str", False, "", "Optional land coord 'lat,lon'"),
    ("--land-at-launch", "bool", False, "1", "Land at --launch coord"),
    ("--min-sats", "int", False, "8", "Min GPS satellites for prearm"),
    ("--max-hdop", "float", False, "2.0", "Max GPS HDOP for prearm"),
    ("--max-wp-dist", "float", False, "2000.0", "Max waypoint distance (m)"),
    ("--max-alt", "float", False, "120.0", "Max allowed altitude (m)"),
]

PAYLOAD_DELIVERY_FLAG_SPEC = [
    ("--targets", "str", True, "staged_targets.json", "Target survivors JSON/KML file"),
    ("--alt", "float", True, "12.0", "Cruise transit altitude (m)"),
    ("--drop-alt", "float", True, "6.0", "Payload drop altitude (m, 0=same as --alt)"),
    ("--delay", "int", True, "10", "Countdown timer before launch (s)"),
    ("--vision-port", "int", True, "14560", "Delivery vision UDP control port"),
    ("--dry-run", "bool", False, "1", "Dry-run: check targets, vision & servos only"),
    ("--servo-channels", "str", True, "9,10,11,12,13", "Servo channels in drop order"),
    ("--ignore-servos", "str", False, "", "Comma-separated servos to ignore"),
    ("--servo-open-pwm", "int", True, "1600", "PWM to OPEN/drop payload (us)"),
    ("--servo-close-pwm", "int", True, "900", "PWM for CLOSED/locked state (us)"),
    ("--servo-hold", "float", True, "2.0", "Hover hold after servo toggle (s)"),
    ("--servo-reclose", "bool", False, "1", "Re-close servo after drop hold"),
    ("--no-servo-init-close", "bool", False, "1", "Skip closing active servos before arming"),
    ("--dry-run-dwell", "float", False, "1.5", "Dwell per dry-run servo step (s)"),
    ("--cruise-circle-m", "float", True, "0.8", "Horizontal drop-circle radius at cruise alt (m)"),
    ("--drop-circle-m", "float", True, "0.5", "Tight horizontal drop-circle radius at drop alt (m)"),
    ("--fine-radius-m", "float", False, "1.2", "Switch to --fine-speed inside this radius (m)"),
    ("--center-speed", "float", False, "1.0", "Approach speed during visual centering (m/s)"),
    ("--fine-speed", "float", False, "0.5", "Slow settle & descent speed near drop circle (m/s)"),
    ("--cruise-speed", "float", False, "0.0", "Cruise speed to restore (0=auto-read WPNAV_SPEED)"),
    ("--max-tilt-deg", "float", True, "9.0", "Max |roll|/|pitch| allowed for drop lock (deg)"),
    ("--max-att-rate-dps", "float", False, "10.0", "Max |rollspeed|/|pitchspeed| for drop lock (deg/s)"),
    ("--max-att-deg", "float", False, "25.0", "Max |roll|/|pitch| for raycast updates (deg)"),
    ("--max-settle-speed", "float", False, "0.35", "Max groundspeed for drop lock (m/s)"),
    ("--lock-window", "int", False, "6", "Sliding window size in distinct vision frames"),
    ("--lock-window-s", "float", False, "1.5", "Max age of qualifying lock frames (s)"),
    ("--goto-deadband-m", "float", False, "0.15", "Resend goto only after target shifts >= this (m)"),
    ("--head-y-ratio", "float", True, "0.5", "BBox Y anchor for head (0=top, 0.5=center)"),
    ("--center-frames", "int", True, "3", "Valid locked frames required within window"),
    ("--smooth-window", "int", False, "5", "Median filter window for head GPS"),
    ("--outlier-jump-m", "float", False, "4.0", "Single-frame GPS jump rejection threshold (m)"),
    ("--recenter-timeout", "float", False, "10.0", "Max seconds for final drop-alt re-lock"),
    ("--hfov", "float", False, "94.4", "Override camera HFOV (deg; disables calibration file)"),
    ("--no-calibration", "bool", False, "1", "Ignore calibration YAML and use pinhole HFOV"),
    ("--no-rangefinder", "bool", False, "1", "Disable DISTANCE_SENSOR AGL (force EKF rel_alt)"),
    ("--allow-no-attitude", "bool", False, "1", "Allow flight even if ATTITUDE stream is missing"),
    ("--cam-offset-x-m", "float", False, "0.0", "Camera X offset in body FRD frame (+fwd, m)"),
    ("--cam-offset-y-m", "float", False, "0.0", "Camera Y offset in body FRD frame (+right, m)"),
    ("--bay-offset-x-m", "float", False, "0.0", "Payload bay X offset in body FRD frame (+fwd, m)"),
    ("--bay-offset-y-m", "float", False, "0.0", "Payload bay Y offset in body FRD frame (+right, m)"),
    ("--cam-yaw-deg", "float", False, "0.0", "Camera rotation relative to drone nose (deg)"),
    ("--search-wait", "float", False, "4.0", "Seconds to wait for person detection at target"),
    ("--center-timeout", "float", False, "20.0", "Max seconds for visual centering"),
    ("--drop-on-timeout", "bool", False, "1", "Drop at GPS if visual centering times out"),
    ("--launch", "str", False, "", "Optional launch coord 'lat,lon'"),
    ("--land", "str", False, "", "Optional land coord 'lat,lon'"),
    ("--land-at-launch", "bool", False, "1", "Land at --launch coord"),
    ("--accept-radius", "float", False, "2.5", "Target arrival radius (m)"),
    ("--min-sats", "int", False, "8", "Min GPS satellites for prearm"),
    ("--max-hdop", "float", False, "2.0", "Max GPS HDOP for prearm"),
    ("--max-wp-dist", "float", False, "2000.0", "Max target distance (m)"),
    ("--max-alt", "float", False, "120.0", "Max allowed altitude (m)"),
]


def get_scout_flag_spec(script_name: str) -> list:
    """Return the CLI flag specification for the selected scout/vision script."""
    name = script_name.strip()
    if name == "pi_scout_pixhawk_direct.py":
        return SCOUT_DIRECT_FLAG_SPEC
    if name == "pi_delivery_vision.py":
        return DELIVERY_VISION_FLAG_SPEC
    return SCOUT_FLAG_SPEC


def get_mission_flag_spec(script_name: str) -> list:
    """Return the CLI flag specification for the selected mission script."""
    name = script_name.strip()
    if name == "saketh_detect_land.py":
        return DETECT_LAND_MISSION_FLAG_SPEC
    if name == "saketh_servo.py":
        return SERVO_MISSION_FLAG_SPEC
    if name == "saketh_person_servo.py":
        return PERSON_SERVO_MISSION_FLAG_SPEC
    if name == "scout_sweep.py":
        return SCOUT_SWEEP_FLAG_SPEC
    if name == "payload_delivery.py":
        return PAYLOAD_DELIVERY_FLAG_SPEC
    return MISSION_FLAG_SPEC


def build_flag_args(
    spec: list,
    values: Dict[str, Any],
    path_resolver: Optional[Any] = None,
) -> list[str]:
    """Build CLI argument list from a flag spec and dict, omitting unset flags.

    Only flags present in `spec` with a non-None, non-empty value are emitted.
    """
    spec_map = {item[0]: item[1] for item in spec}
    out: list[str] = []
    for flag, kind, *_ in spec:
        if flag not in values:
            continue
        raw = values[flag]
        if raw is None:
            continue
        if kind == "bool":
            if bool(raw) and str(raw).strip().lower() not in ("0", "false", "no", ""):
                out.append(flag)
            continue
        text = str(raw).strip()
        if text == "":
            continue
        if kind == "int":
            text = str(int(text))
        elif kind == "float":
            text = str(float(text))
        if flag == "--kml" and path_resolver is not None:
            text = path_resolver(text)
        out.extend([flag, text])
    return out

