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
) -> bytes:
    """Encode compact JSON process status into MSG_STATUS."""
    obj = {
        "s": 1 if scout_running else 0,
        "sc": -1 if scout_code is None else int(scout_code),
        "m": 1 if mission_running else 0,
        "mc": -1 if mission_code is None else int(mission_code),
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


# ---------------------------------------------------------------------------
# Shared CLI flag specifications (used by both Ground UI and Pi Bridge)
# Each tuple: (flag_name, kind, default_enabled, default_value, help_text)
#   kind in {"str", "int", "float", "bool"}
# Unset / disabled / empty flags are omitted completely (never passed as 0).
# ---------------------------------------------------------------------------

SCOUT_FLAG_SPEC = [
    ("--model", "str", True, "models/yolo26n_640_ncnn_model", "YOLO model path"),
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
]

MISSION_SCRIPTS = ("saketh.py", "saketh2.py", "saketh_servo.py", "saketh_person_servo.py")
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


PERSON_SERVO_MISSION_FLAG_SPEC = [
    *SERVO_MISSION_FLAG_SPEC[:3],
    ("--vision-port", "int", True, "14560", "pi_scout_runner UDP control port"),
    *SERVO_MISSION_FLAG_SPEC[3:],
]


def get_mission_flag_spec(script_name: str) -> list:
    """Return the CLI flag specification for the selected mission script."""
    name = script_name.strip()
    if name == "saketh_servo.py":
        return SERVO_MISSION_FLAG_SPEC
    if name == "saketh_person_servo.py":
        return PERSON_SERVO_MISSION_FLAG_SPEC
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

