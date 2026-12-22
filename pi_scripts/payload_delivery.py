#!/usr/bin/env python3
"""Payload Delivery Drone Script — Target Navigation + Visual Head-Centering + Servo Drop.

Workflow:
  1. Load survivor target coordinates from --targets (JSON uploaded by Ground Station
     or .kml) and resolve active Pixhawk servo channels (--servo-channels / --ignore-servos).
  2. Pre-arm checks, close active servos (900 us), enter GUIDED, ARM, takeoff to --alt,
     and start vision (pi_scout_runner.py on --vision-port).
  3. For each target survivor coordinate:
       a. Navigate to (lat, lon) at cruise altitude --alt (using Pixhawk default speed).
       b. Hover and wait up to --search-wait seconds for downward (-90 deg) camera
          detection from pi_scout_runner.py.
       c. Visually center the drone over the person's head (--head-y-ratio inside bbox)
          using MAV_FRAME_BODY_OFFSET_NED velocity control until centered for
          --center-frames consecutive checks.
       d. If 0 < --drop-alt < --alt, descend to --drop-alt while maintaining centering.
       e. Release payload via next active Pixhawk servo channel (MAV_CMD_DO_SET_SERVO),
          hold --servo-hold seconds (and optionally --servo-reclose), then climb back to --alt.
  4. Return to stored takeoff/launch coordinate (or --land) and LAND.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import signal
import socket
import statistics
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
GEO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "geotag_vid_detection"))
if GEO_DIR not in sys.path:
    sys.path.insert(0, GEO_DIR)

from saketh_servo import (  # noqa: E402
    MavClient,
    Waypoint,
    check_guided_and_armed,
    get_effective_agl_m,
    haversine_m,
    mav_result_name,
    parse_kml,
    parse_lat_lon,
    parse_servo_channels,
    resolve_active_servos,
    run_servo_dry_run,
)
from src.core.types import Telemetry as GeoTelemetry  # noqa: E402
from src.geometry.camera import CameraModel  # noqa: E402
from src.geometry.raycast import RayCastEngine, metric_offsets_to_latlon  # noqa: E402
from src.geometry.transform import body_to_ned_matrix, camera_to_ned_matrix  # noqa: E402


class DeliveryVisionClient:
    """Fast localhost UDP client for pi_scout_runner.py control and live bounding boxes."""

    def __init__(self, port: int = 14560):
        self.addr = ("127.0.0.1", port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.12)
        self.active: Optional[bool] = None
        self.detections: List[Dict[str, Any]] = []
        self.det_age_s: Optional[float] = None
        self.frame_seq: int = 0
        self.frame_w: int = 1280
        self.frame_h: int = 720
        self._last_ok: float = 0.0
        self._lock = threading.Lock()

    def send_cmd_sync(self, cmd: str) -> bool:
        with self._lock:
            try:
                self.sock.sendto(json.dumps({"cmd": cmd}).encode("utf-8"), self.addr)
                data, _ = self.sock.recvfrom(16384)
                reply = json.loads(data.decode("utf-8"))
                self.active = bool(reply.get("active", False))
                raw_dets = reply.get("detections")
                self.detections = [dict(d) for d in raw_dets] if isinstance(raw_dets, list) else []
                self.det_age_s = reply.get("det_age_s")
                self.frame_seq = int(reply.get("frame_seq", 0))
                fw = reply.get("frame_w")
                fh = reply.get("frame_h")
                if fw and int(fw) > 0:
                    self.frame_w = int(fw)
                if fh and int(fh) > 0:
                    self.frame_h = int(fh)
                self._last_ok = time.time()
                return True
            except Exception:
                if self._last_ok == 0.0 or (time.time() - self._last_ok) > 3.0:
                    self.active = None
                    self.detections = []
                    self.det_age_s = None
                return False

    def send_overlay(self, overlay: Dict[str, Any]) -> None:
        """Fire-and-forget dynamic true-nadir overlay update to pi_delivery_vision.py."""
        msg = {"cmd": "overlay", **overlay}
        with self._lock:
            try:
                self.sock.sendto(json.dumps(msg).encode("utf-8"), self.addr)
            except Exception:
                pass

    def start(self) -> None:
        threading.Thread(target=self.send_cmd_sync, args=("start",), daemon=True).start()

    def stop(self) -> None:
        self.send_cmd_sync("stop")

    def poll_detections(self) -> Tuple[List[Dict[str, Any]], Optional[float], int]:
        self.send_cmd_sync("status")
        with self._lock:
            return list(self.detections), self.det_age_s, self.frame_seq

    def frame_size(self) -> Tuple[int, int]:
        with self._lock:
            return self.frame_w, self.frame_h


def send_body_velocity(
    mav: MavClient,
    vx_fwd: float,
    vy_right: float,
    vz_down: float = 0.0,
) -> None:
    """Send body-frame velocity command in ArduPilot GUIDED mode."""
    with mav._mav_lock:
        mav.master.mav.set_position_target_local_ned_send(
            0,
            mav._target_sys,
            mav._target_comp,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            0b0000111111000111,  # vx, vy, vz active
            0, 0, 0,
            float(vx_fwd), float(vy_right), float(vz_down),
            0, 0, 0,
            0, 0,
        )


def compute_head_centering_velocity(
    det: Dict[str, Any],
    head_y_ratio: float,
    gain: float,
    max_speed: float,
    cam_yaw_deg: float,
) -> Tuple[float, float, float, float]:
    """Compute (vx_fwd, vy_right, err_x, err_y) to center drone on person's head.

    Image coords are normalized [0..1] for bbox edges, with (0.5, 0.5) as frame center.
    err_x, err_y are normalized [-1..+1] offsets from center (+x right, +y down).
    For a downward (-90 deg) camera with top=drone nose (cam_yaw_deg=0):
      - target above center (err_y < 0) => fly forward (vx > 0)
      - target right of center (err_x > 0) => fly right (vy > 0)
    """
    xmin = float(det.get("xmin", 0.5))
    xmax = float(det.get("xmax", 0.5))
    ymin = float(det.get("ymin", 0.5))
    ymax = float(det.get("ymax", 0.5))

    anchor_x = 0.5 * (xmin + xmax)
    anchor_y = ymin + max(0.0, min(1.0, float(head_y_ratio))) * max(0.0, ymax - ymin)

    err_x = (anchor_x - 0.5) * 2.0
    err_y = (anchor_y - 0.5) * 2.0

    vx_cam = -err_y * gain
    vy_cam = err_x * gain

    theta = math.radians(cam_yaw_deg)
    ca = math.cos(theta)
    sa = math.sin(theta)
    vx = vx_cam * ca - vy_cam * sa
    vy = vx_cam * sa + vy_cam * ca

    speed = math.hypot(vx, vy)
    if speed > max_speed > 0.0:
        scale = max_speed / speed
        vx *= scale
        vy *= scale

    return vx, vy, err_x, err_y


def select_best_detection(dets: List[Dict[str, Any]], head_y_ratio: float) -> Optional[Dict[str, Any]]:
    """Pick the detection whose head anchor is closest to the image center."""
    if not dets:
        return None
    best = None
    best_dist = float("inf")
    for d in dets:
        xmin = float(d.get("xmin", 0.5))
        xmax = float(d.get("xmax", 0.5))
        ymin = float(d.get("ymin", 0.5))
        ymax = float(d.get("ymax", 0.5))
        ax = 0.5 * (xmin + xmax) - 0.5
        ay = (ymin + head_y_ratio * max(0.0, ymax - ymin)) - 0.5
        dist = math.hypot(ax, ay)
        if dist < best_dist:
            best_dist = dist
            best = d
    return best


def load_scout_camera_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load camera defaults from geotag_vid_detection/config/scout_config.yaml."""
    path = config_path or os.path.join(GEO_DIR, "config", "scout_config.yaml")
    if not os.path.exists(path):
        return {}
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return dict(data.get("camera") or {})
    except Exception as exc:
        print(f"[warn] Could not read camera config {path}: {exc}")
        return {}


def build_camera_and_raycaster(
    width: int,
    height: int,
    cam_cfg: Dict[str, Any],
    hfov_override: Optional[float] = None,
    calibration_override: Optional[str] = None,
    no_calibration: bool = False,
    mount_pitch_deg: Optional[float] = None,
    mount_roll_deg: Optional[float] = None,
    mount_yaw_deg: Optional[float] = None,
) -> Tuple[CameraModel, RayCastEngine]:
    """Build CameraModel + RayCastEngine reusing geotag_vid_detection geometry."""
    cfg_hfov = float(cam_cfg.get("hfov_deg", 62.2))
    cfg_cal = cam_cfg.get("calibration_file")
    cal_path = None
    if not no_calibration and hfov_override is None:
        raw_cal = calibration_override or cfg_cal
        if raw_cal:
            candidate = raw_cal if os.path.isabs(raw_cal) else os.path.join(GEO_DIR, raw_cal)
            if os.path.exists(candidate):
                cal_path = candidate

    if cal_path is not None:
        cam_model = CameraModel.from_calibration_file(cal_path, width=width, height=height)
        if abs(cam_model.hfov_deg - cfg_hfov) > 5.0:
            if calibration_override is None:
                print(
                    f"[warn] Calibration {os.path.basename(cal_path)} has HFOV={cam_model.hfov_deg:.1f} deg, "
                    f"which disagrees with scout_config.yaml hfov_deg={cfg_hfov:.1f} deg! "
                    f"Ignoring mismatched calibration and using pinhole HFOV={cfg_hfov:.1f} deg. "
                    f"Pass --calibration-file explicitly to force it, or recalibrate the wide lens."
                )
                cam_model = CameraModel(width=width, height=height, hfov_deg=cfg_hfov)
            else:
                print(
                    f"[warn] Explicit calibration {os.path.basename(cal_path)} has HFOV={cam_model.hfov_deg:.1f} deg "
                    f"(scout_config.yaml specifies {cfg_hfov:.1f} deg)."
                )
    else:
        hfov = float(hfov_override) if hfov_override is not None else cfg_hfov
        cam_model = CameraModel(width=width, height=height, hfov_deg=hfov)

    mp = float(cam_cfg.get("mount_pitch_deg", -90.0)) if mount_pitch_deg is None else float(mount_pitch_deg)
    mr = float(cam_cfg.get("mount_roll_deg", 0.0)) if mount_roll_deg is None else float(mount_roll_deg)
    my = float(cam_cfg.get("mount_yaw_deg", 0.0)) if mount_yaw_deg is None else float(mount_yaw_deg)
    engine = RayCastEngine(
        camera=cam_model,
        mount_pitch_deg=mp,
        mount_roll_deg=mr,
        mount_yaw_deg=my,
        max_usable_range_m=60.0,
        min_grazing_angle_deg=25.0,
    )
    return cam_model, engine


def project_nadir_pixel_norm(
    camera: CameraModel,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    mount_pitch_deg: float = -90.0,
    mount_roll_deg: float = 0.0,
    mount_yaw_deg: float = 0.0,
    bay_offset_xy_m: Tuple[float, float] = (0.0, 0.0),
    cam_offset_xy_m: Tuple[float, float] = (0.0, 0.0),
    alt_agl_m: float = 0.0,
) -> Optional[Tuple[float, float]]:
    """Project true straight-down nadir (or payload-bay nadir) into normalized image coords.

    Returns (u_norm, v_norm) where the ground point directly beneath the Pixhawk
    (or payload release bay when offset args are non-zero) appears right now.
    """
    R_ned_c = camera_to_ned_matrix(
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        mount_pitch_deg=mount_pitch_deg,
        mount_roll_deg=mount_roll_deg,
        mount_yaw_deg=mount_yaw_deg,
    )
    dx = float(bay_offset_xy_m[0]) - float(cam_offset_xy_m[0])
    dy = float(bay_offset_xy_m[1]) - float(cam_offset_xy_m[1])
    if (abs(dx) > 1e-4 or abs(dy) > 1e-4) and alt_agl_m > 0.3:
        R_ned_b = body_to_ned_matrix(yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg)
        d_ned = R_ned_b @ np.array([dx, dy, 0.0], dtype=np.float64)
        nadir_ned = np.array([d_ned[0], d_ned[1], float(alt_agl_m)], dtype=np.float64)
    else:
        nadir_ned = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    nadir_cam = R_ned_c.T @ nadir_ned
    uv = camera.project_point_to_pixel(nadir_cam)
    if uv is None:
        return None
    u, v = uv
    if camera.width <= 0 or camera.height <= 0:
        return None
    return u / float(camera.width), v / float(camera.height)


def compute_bay_command_latlon(
    target_lat: float,
    target_lon: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    bay_offset_xy_m: Tuple[float, float],
) -> Tuple[float, float]:
    """Shift a target Earth-fixed coordinate so the payload bay sits directly over it.

    bay_offset_xy_m = (dx_fwd, dy_right) in drone body FRD frame (m).
    """
    bx, by = float(bay_offset_xy_m[0]), float(bay_offset_xy_m[1])
    if abs(bx) <= 1e-4 and abs(by) <= 1e-4:
        return target_lat, target_lon
    R_ned_b = body_to_ned_matrix(yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg)
    bay_ned = R_ned_b @ np.array([bx, by, 0.0], dtype=np.float64)
    return metric_offsets_to_latlon(target_lat, target_lon, -float(bay_ned[0]), -float(bay_ned[1]))


def head_anchor_norm(det: Dict[str, Any], head_y_ratio: float) -> Tuple[float, float]:
    """Return normalized (x, y) head anchor inside a person bounding box."""
    xmin = float(det.get("xmin", 0.5))
    xmax = float(det.get("xmax", 0.5))
    ymin = float(det.get("ymin", 0.5))
    ymax = float(det.get("ymax", 0.5))
    ratio = max(0.0, min(1.0, float(head_y_ratio)))
    return 0.5 * (xmin + xmax), ymin + ratio * max(0.0, ymax - ymin)


def select_best_detection_for_nadir(
    dets: List[Dict[str, Any]],
    head_y_ratio: float,
    nadir_norm: Tuple[float, float] = (0.5, 0.5),
) -> Optional[Dict[str, Any]]:
    """Pick the detection whose head anchor is closest to the attitude-compensated nadir."""
    if not dets:
        return None
    nx, ny = nadir_norm
    best = None
    best_dist = float("inf")
    for d in dets:
        ax, ay = head_anchor_norm(d, head_y_ratio)
        dist = math.hypot(ax - nx, ay - ny)
        if dist < best_dist:
            best_dist = dist
            best = d
    return best


def estimate_head_ground_position(
    det: Dict[str, Any],
    head_y_ratio: float,
    lat: float,
    lon: float,
    alt_agl_m: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    engine: RayCastEngine,
    cam_offset_xy_m: Tuple[float, float] = (0.0, 0.0),
    bay_offset_xy_m: Tuple[float, float] = (0.0, 0.0),
) -> Optional[Dict[str, float]]:
    """Raycast the person's head pixel with attitude & lever-arm compensation to Earth-frame GPS.

    dist_m is measured horizontally from the payload release bay (equal to Pixhawk when offsets are 0).
    """
    if alt_agl_m <= 0.3:
        return None
    ax, ay = head_anchor_norm(det, head_y_ratio)
    u = ax * engine.camera.width
    v = ay * engine.camera.height
    geo_tlm = GeoTelemetry(
        timestamp=0.0,
        latitude=lat,
        longitude=lon,
        altitude_agl=alt_agl_m,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
    )
    gt = engine.pixel_to_geotag(u, v, geo_tlm)
    if gt is None:
        return None

    cx, cy = float(cam_offset_xy_m[0]), float(cam_offset_xy_m[1])
    bx, by = float(bay_offset_xy_m[0]), float(bay_offset_xy_m[1])
    if abs(cx) > 1e-4 or abs(cy) > 1e-4 or abs(bx) > 1e-4 or abs(by) > 1e-4:
        R_ned_b = body_to_ned_matrix(yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg)
        cam_ned = R_ned_b @ np.array([cx, cy, 0.0], dtype=np.float64)
        bay_ned = R_ned_b @ np.array([bx, by, 0.0], dtype=np.float64)
        target_n = float(cam_ned[0]) + gt.north_offset_m
        target_e = float(cam_ned[1]) + gt.east_offset_m
        t_lat, t_lon = metric_offsets_to_latlon(lat, lon, target_n, target_e)
        bay_n_err = target_n - float(bay_ned[0])
        bay_e_err = target_e - float(bay_ned[1])
        dist_m = math.hypot(bay_n_err, bay_e_err)
    else:
        t_lat, t_lon = gt.latitude, gt.longitude
        target_n, target_e = gt.north_offset_m, gt.east_offset_m
        dist_m = gt.distance_from_drone_m

    return {
        "lat": t_lat,
        "lon": t_lon,
        "north_m": target_n,
        "east_m": target_e,
        "dist_m": dist_m,
        "grazing_deg": gt.ray_grazing_angle_deg,
        "conf": float(det.get("conf", 0.0)),
        "anchor_x": ax,
        "anchor_y": ay,
    }


def evaluate_lock_conditions(
    roll_deg: float,
    pitch_deg: float,
    rollspeed_dps: float,
    pitchspeed_dps: float,
    groundspeed_ms: float,
    max_tilt_deg: float,
    max_att_rate_dps: float,
    max_settle_speed: float,
) -> Dict[str, bool]:
    """Check hover-attitude, angular-rate, and groundspeed lock conditions."""
    attitude_ok = abs(roll_deg) <= max_tilt_deg and abs(pitch_deg) <= max_tilt_deg
    if max_att_rate_dps > 0.0:
        rate_ok = abs(rollspeed_dps) <= max_att_rate_dps and abs(pitchspeed_dps) <= max_att_rate_dps
    else:
        rate_ok = True
    settled_ok = groundspeed_ms <= max_settle_speed
    return {
        "attitude_ok": attitude_ok,
        "rate_ok": rate_ok,
        "settled_ok": settled_ok,
    }


class SlidingWindowLockGate:
    """Frame-seq deduplicated sliding-window drop-lock gate.

    Tolerates brief missed detections without resetting progress, while still
    clearing immediately if a fresh detection explicitly falls outside the circle.
    """

    def __init__(self, required_frames: int = 3, window_frames: int = 6, window_s: float = 1.5):
        self.required_frames = max(1, int(required_frames))
        self.window_frames = max(self.required_frames, int(window_frames))
        self.window_s = max(0.2, float(window_s))
        self._history: "deque[Tuple[float, bool]]" = deque(maxlen=self.window_frames)
        self._last_seq: int = -1

    def reset(self) -> None:
        self._history.clear()

    def _prune_and_count(self, now_mono: float) -> int:
        while self._history and (now_mono - self._history[0][0]) > self.window_s:
            self._history.popleft()
        return sum(1 for _ts, ok in self._history if ok)

    def record(
        self,
        frame_seq: int,
        now_mono: float,
        has_det: bool,
        in_circle: bool,
        conditions_ok: bool,
        far_outside: bool = True,
    ) -> Tuple[bool, int]:
        """Record a vision observation; returns (locked, valid_count_in_window).

        When far_outside is True and a fresh detection is outside the circle,
        the history is cleared immediately. Marginal outside frames (far_outside=False)
        are recorded as False so a single noisy edge frame does not erase progress.
        """
        if frame_seq > 0 and frame_seq != self._last_seq:
            self._last_seq = frame_seq
            if has_det and not in_circle and far_outside:
                self._history.clear()
                return False, 0
            valid = bool(has_det and in_circle and conditions_ok)
            self._history.append((now_mono, valid))
        count = self._prune_and_count(now_mono)
        return count >= self.required_frames, count


class GotoDeadband:
    """Suppresses tiny noisy setpoint updates while maintaining periodic keepalive."""

    def __init__(self, deadband_m: float = 0.15, refresh_s: float = 0.5):
        self.deadband_m = max(0.0, float(deadband_m))
        self.refresh_s = max(0.05, float(refresh_s))
        self._last_lat: Optional[float] = None
        self._last_lon: Optional[float] = None
        self._last_alt: Optional[float] = None
        self._last_ts: float = 0.0

    def should_send(self, lat: float, lon: float, alt_m: float, now_mono: float) -> bool:
        if self._last_lat is None or self._last_lon is None or self._last_alt is None:
            return True
        if abs(alt_m - self._last_alt) > 0.05:
            return True
        if (now_mono - self._last_ts) >= self.refresh_s:
            return True
        return haversine_m(self._last_lat, self._last_lon, lat, lon) >= self.deadband_m

    def record_sent(self, lat: float, lon: float, alt_m: float, now_mono: float) -> None:
        self._last_lat = lat
        self._last_lon = lon
        self._last_alt = alt_m
        self._last_ts = now_mono


class RobustTargetEstimator:
    """Rolling median filter with outlier rejection for Earth-fixed head GPS.

    Keeps the last smoothed coordinate across brief detection dropouts so the
    drone never snaps back to the original Scout GPS pin.
    """

    def __init__(self, window: int = 5, outlier_jump_m: float = 4.0):
        self.window = max(1, int(window))
        self.outlier_jump_m = max(0.5, float(outlier_jump_m))
        self._samples: "deque[Tuple[float, float]]" = deque(maxlen=self.window)
        self._pending_outlier: Optional[Tuple[float, float]] = None
        self.lat: Optional[float] = None
        self.lon: Optional[float] = None
        self.sample_count: int = 0

    @property
    def has_estimate(self) -> bool:
        return self.lat is not None and self.lon is not None

    def update(self, lat: float, lon: float) -> Tuple[float, float, bool]:
        """Incorporate a new head GPS estimate. Returns (est_lat, est_lon, accepted)."""
        if self.has_estimate and self.sample_count >= 2:
            jump = haversine_m(self.lat, self.lon, lat, lon)  # type: ignore[arg-type]
            if jump > self.outlier_jump_m:
                if self._pending_outlier is not None:
                    pend_gap = haversine_m(self._pending_outlier[0], self._pending_outlier[1], lat, lon)
                    if pend_gap <= self.outlier_jump_m * 0.6:
                        # Consistent new location across 2 consecutive frames -> reset window
                        self._samples.clear()
                        self._samples.append(self._pending_outlier)
                        self._samples.append((lat, lon))
                        self._pending_outlier = None
                    else:
                        self._pending_outlier = (lat, lon)
                        return self.lat, self.lon, False  # type: ignore[return-value]
                else:
                    self._pending_outlier = (lat, lon)
                    return self.lat, self.lon, False  # type: ignore[return-value]
            else:
                self._pending_outlier = None
        else:
            self._pending_outlier = None

        self._samples.append((lat, lon))
        self.sample_count += 1
        lats = [p[0] for p in self._samples]
        lons = [p[1] for p in self._samples]
        self.lat = float(statistics.median(lats))
        self.lon = float(statistics.median(lons))
        return self.lat, self.lon, True


def load_targets(targets_path: Optional[str], kml_path: Optional[str], default_alt: float) -> List[Dict[str, Any]]:
    """Load delivery target list from JSON or KML."""
    src = targets_path or kml_path
    if not src:
        raise ValueError("Provide --targets <json/kml> or --kml <kml>")
    if not os.path.isabs(src) and not os.path.exists(src):
        candidate = os.path.join(SCRIPT_DIR, src)
        if os.path.exists(candidate):
            src = candidate
    if not os.path.exists(src):
        raise FileNotFoundError(f"Targets file not found: {src}")

    if src.lower().endswith(".kml"):
        wps = parse_kml(src, default_alt, use_kml_alt=False)
        return [
            {"id": idx, "lat": wp.lat, "lon": wp.lon, "alt": wp.alt}
            for idx, wp in enumerate(wps, 1)
        ]

    with open(src, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        items = raw.get("targets") if isinstance(raw.get("targets"), list) else raw.get("survivors", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported JSON target structure in {src}")

    targets: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue
        lat = float(item.get("lat", item.get("latitude")))
        lon = float(item.get("lon", item.get("longitude")))
        alt = float(item.get("alt", default_alt))
        if alt <= 0:
            alt = default_alt
        tid = int(item.get("id", item.get("survivor_id", idx)))
        targets.append({"id": tid, "lat": lat, "lon": lon, "alt": alt})
    return targets


def resolve_cruise_circle_m(cruise_circle_arg: float, alt_m: float) -> float:
    """Return explicit cruise circle radius, or auto-scale with altitude when <= 0."""
    if cruise_circle_arg > 0.0:
        return float(cruise_circle_arg)
    return round(max(0.8, 0.08 * max(0.0, float(alt_m))), 2)


class SpeedController:
    """Rate-limited helper with hysteresis to change ArduPilot GUIDED groundspeed by tier."""

    def __init__(
        self,
        mav: MavClient,
        outer_speed: float,
        fine_speed: float,
        cruise_speed: Optional[float],
        hysteresis_m: float = 0.5,
        min_switch_s: float = 1.0,
    ):
        self.mav = mav
        self.outer_speed = max(0.1, float(outer_speed))
        self.fine_speed = max(0.1, float(fine_speed))
        self.cruise_speed = cruise_speed if (cruise_speed is not None and cruise_speed > 0.0) else None
        self.hysteresis_m = max(0.0, float(hysteresis_m))
        self.min_switch_s = max(0.0, float(min_switch_s))
        self._active_tier: Optional[str] = None
        self._last_switch_ts: float = 0.0

    def set_tier(self, tier: str, now_mono: Optional[float] = None) -> None:
        if tier == self._active_tier:
            return
        now = time.monotonic() if now_mono is None else float(now_mono)
        if tier == "outer":
            self.mav.set_speed(self.outer_speed)
            self._active_tier = tier
            self._last_switch_ts = now
            print(f"[speed] Approach speed -> {self.outer_speed:.2f} m/s")
        elif tier == "fine":
            self.mav.set_speed(self.fine_speed)
            self._active_tier = tier
            self._last_switch_ts = now
            print(f"[speed] Fine-center speed -> {self.fine_speed:.2f} m/s")

    def update_for_distance(
        self,
        dist_m: Optional[float],
        fine_radius_m: float,
        now_mono: Optional[float] = None,
    ) -> None:
        """Select 'outer' or 'fine' tier with hysteresis and cooldown; hold tier when dist_m is None."""
        if dist_m is None:
            return
        now = time.monotonic() if now_mono is None else float(now_mono)
        if self._active_tier not in ("outer", "fine"):
            desired = "fine" if dist_m <= fine_radius_m else "outer"
            self.set_tier(desired, now_mono=now)
            return
        if (now - self._last_switch_ts) < self.min_switch_s:
            return
        if self._active_tier == "outer" and dist_m <= fine_radius_m:
            self.set_tier("fine", now_mono=now)
        elif self._active_tier == "fine" and dist_m > (fine_radius_m + self.hysteresis_m):
            self.set_tier("outer", now_mono=now)

    def restore_cruise(self) -> None:
        if self._active_tier == "cruise":
            return
        if self.cruise_speed is not None:
            self.mav.set_speed(self.cruise_speed)
            print(f"[speed] Restored cruise speed -> {self.cruise_speed:.2f} m/s")
        self._active_tier = "cruise"
        self._last_switch_ts = 0.0


def _send_live_overlay(
    vision: DeliveryVisionClient,
    engine: RayCastEngine,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    alt_agl_m: float,
    circle_radius_m: float,
    phase: str,
    dist_m: Optional[float],
    level_ok: bool,
    settled_ok: bool,
    locked: bool,
    rate_ok: bool = True,
    alt_src: str = "EKF",
    cam_offset_xy_m: Tuple[float, float] = (0.0, 0.0),
    bay_offset_xy_m: Tuple[float, float] = (0.0, 0.0),
) -> Optional[Tuple[float, float]]:
    nadir = project_nadir_pixel_norm(
        engine.camera,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        mount_pitch_deg=engine.mount_pitch_deg,
        mount_roll_deg=engine.mount_roll_deg,
        mount_yaw_deg=engine.mount_yaw_deg,
        bay_offset_xy_m=bay_offset_xy_m,
        cam_offset_xy_m=cam_offset_xy_m,
        alt_agl_m=alt_agl_m,
    )
    if nadir is None:
        return None
    circle_r_norm = 0.0
    if alt_agl_m > 0.3 and engine.camera.width > 0:
        circle_r_px = (circle_radius_m / alt_agl_m) * engine.camera.fx
        circle_r_norm = max(0.01, min(0.49, circle_r_px / float(engine.camera.width)))
    vision.send_overlay(
        {
            "nadir_x": round(nadir[0], 4),
            "nadir_y": round(nadir[1], 4),
            "circle_r_norm": round(circle_r_norm, 4),
            "circle_m": round(circle_radius_m, 2),
            "dist_m": round(dist_m, 2) if dist_m is not None else None,
            "roll_deg": round(roll_deg, 1),
            "pitch_deg": round(pitch_deg, 1),
            "phase": phase,
            "level_ok": bool(level_ok),
            "rate_ok": bool(rate_ok),
            "settled_ok": bool(settled_ok),
            "locked": bool(locked),
            "alt_src": alt_src,
        }
    )
    return nadir


def _send_goto(
    mav: MavClient,
    lat: float,
    lon: float,
    alt_m: float,
    hold_yaw_deg: Optional[float] = None,
) -> None:
    """Send GUIDED position target, locking heading temporarily when hold_yaw_deg is set."""
    if hold_yaw_deg is not None:
        mav.goto_with_yaw(lat, lon, alt_m, hold_yaw_deg)
    else:
        mav.goto(lat, lon, alt_m)


def center_on_head(
    mav: MavClient,
    vision: DeliveryVisionClient,
    engine: RayCastEngine,
    speed_ctrl: SpeedController,
    estimator: RobustTargetEstimator,
    hold_lat: float,
    hold_lon: float,
    alt_m: float,
    circle_radius_m: float,
    capture_latency_s: float,
    args: argparse.Namespace,
    guided_lost: int,
    timeout_s: float,
    phase: str = "CENTER",
    hold_yaw_deg: Optional[float] = None,
) -> Tuple[bool, bool, int, float, float]:
    """Attitude-compensated Earth-fixed head centering using deadbanded goto() + sliding lock gate.

    When hold_yaw_deg is provided, holds that compass heading throughout centering so
    ArduCopter does not whip the nose around small target corrections.

    Returns (abort_ok, centered_ok, updated_guided_lost, best_lat, best_lon).
    """
    cam_off = (float(args.cam_offset_x_m), float(args.cam_offset_y_m))
    bay_off = (float(args.bay_offset_x_m), float(args.bay_offset_y_m))
    lock_gate = SlidingWindowLockGate(
        required_frames=args.center_frames,
        window_frames=args.lock_window,
        window_s=args.lock_window_s,
    )
    goto_gate = GotoDeadband(
        deadband_m=args.goto_deadband_m,
        refresh_s=args.goto_refresh_s,
    )
    start_ts = time.time()
    last_log = 0.0
    last_seq = -1
    rs_ema = 0.0
    ps_ema = 0.0
    ema_init = False
    effective_fine_radius_m = max(float(args.fine_radius_m), float(circle_radius_m) + 0.3)
    clear_radius_m = max(float(circle_radius_m) * float(args.lock_clear_ratio), float(circle_radius_m) + 0.25)
    polls = 0
    fresh_polls = 0
    in_circle_polls = 0
    best_r_m: Optional[float] = None
    last_blockers = "none"

    while True:
        tlm = mav.snapshot()
        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
        if not ok:
            return False, False, guided_lost, estimator.lat or hold_lat, estimator.lon or hold_lon

        elapsed = time.time() - start_ts
        if elapsed > timeout_s:
            fresh_pct = (100.0 * fresh_polls / polls) if polls > 0 else 0.0
            best_txt = f"{best_r_m:.2f}m" if best_r_m is not None else "n/a"
            print(
                f"[{phase.lower()}] Timeout after {elapsed:.1f}s: "
                f"fresh={fresh_polls}/{polls} ({fresh_pct:.0f}%) | "
                f"in_circle={in_circle_polls} | best_r={best_txt} (circle<={circle_radius_m:.2f}m) | "
                f"last={last_blockers}"
            )
            return True, False, guided_lost, estimator.lat or hold_lat, estimator.lon or hold_lon

        dets, det_age, fseq = vision.poll_detections()
        now_mono = time.monotonic()
        fresh = bool(dets) and (det_age is None or det_age <= 0.7)
        polls += 1
        if fresh:
            fresh_polls += 1

        yaw_fallback = tlm.yaw_deg if tlm.yaw_deg is not None else (tlm.hdg_deg if tlm.hdg_deg is not None else 0.0)
        capture_mono = now_mono - (float(det_age) if det_age is not None else 0.0) - capture_latency_s
        synced_att = mav.get_attitude_at(capture_mono)
        if synced_att is not None:
            roll_s, pitch_s, yaw_s = synced_att
        else:
            roll_s, pitch_s, yaw_s = tlm.roll_deg, tlm.pitch_deg, yaw_fallback

        alt_agl, alt_src = get_effective_agl_m(
            tlm, alt_m, use_rangefinder=not args.no_rangefinder, now_mono=now_mono
        )
        live_nadir = project_nadir_pixel_norm(
            engine.camera,
            roll_deg=tlm.roll_deg,
            pitch_deg=tlm.pitch_deg,
            yaw_deg=yaw_fallback,
            mount_pitch_deg=engine.mount_pitch_deg,
            mount_roll_deg=engine.mount_roll_deg,
            mount_yaw_deg=engine.mount_yaw_deg,
            bay_offset_xy_m=bay_off,
            cam_offset_xy_m=cam_off,
            alt_agl_m=alt_agl,
        ) or (0.5, 0.5)

        if not ema_init:
            rs_ema = abs(tlm.rollspeed_dps)
            ps_ema = abs(tlm.pitchspeed_dps)
            ema_init = True
        else:
            rs_ema = 0.4 * abs(tlm.rollspeed_dps) + 0.6 * rs_ema
            ps_ema = 0.4 * abs(tlm.pitchspeed_dps) + 0.6 * ps_ema

        cond = evaluate_lock_conditions(
            roll_deg=tlm.roll_deg,
            pitch_deg=tlm.pitch_deg,
            rollspeed_dps=rs_ema,
            pitchspeed_dps=ps_ema,
            groundspeed_ms=tlm.groundspeed_ms,
            max_tilt_deg=args.max_tilt_deg,
            max_att_rate_dps=args.max_att_rate_dps,
            max_settle_speed=args.max_settle_speed,
        )
        level_ok = cond["attitude_ok"]
        rate_ok = cond["rate_ok"]
        settled_ok = cond["settled_ok"]
        att_valid = abs(roll_s) <= args.max_att_deg and abs(pitch_s) <= args.max_att_deg

        det = select_best_detection_for_nadir(dets, args.head_y_ratio, live_nadir) if fresh else None
        est: Optional[Dict[str, float]] = None
        if det is not None and att_valid and tlm.lat != 0.0 and tlm.lon != 0.0:
            est = estimate_head_ground_position(
                det=det,
                head_y_ratio=args.head_y_ratio,
                lat=tlm.lat,
                lon=tlm.lon,
                alt_agl_m=alt_agl,
                roll_deg=roll_s,
                pitch_deg=pitch_s,
                yaw_deg=yaw_s,
                engine=engine,
                cam_offset_xy_m=cam_off,
                bay_offset_xy_m=bay_off,
            )

        is_new_frame = fseq > 0 and fseq != last_seq
        if est is not None and is_new_frame:
            estimator.update(est["lat"], est["lon"])
        if is_new_frame:
            last_seq = fseq

        # Smooth Earth-fixed position command: NEVER snap back to original Scout GPS on brief dropout
        if estimator.has_estimate:
            target_lat, target_lon = estimator.lat, estimator.lon  # type: ignore[assignment]
            cmd_lat, cmd_lon = compute_bay_command_latlon(
                target_lat, target_lon, yaw_fallback, tlm.pitch_deg, tlm.roll_deg, bay_off
            )
            gps_dist_m = haversine_m(tlm.lat, tlm.lon, cmd_lat, cmd_lon) if tlm.lat != 0.0 else 0.0
        else:
            target_lat, target_lon = hold_lat, hold_lon
            cmd_lat, cmd_lon = hold_lat, hold_lon
            gps_dist_m = haversine_m(tlm.lat, tlm.lon, hold_lat, hold_lon) if tlm.lat != 0.0 else 0.0

        dist_m = est["dist_m"] if est is not None else (gps_dist_m if estimator.has_estimate else None)
        if est is not None:
            if best_r_m is None or est["dist_m"] < best_r_m:
                best_r_m = est["dist_m"]

        # Hold speed tier during brief detection dropouts once a head estimate exists
        tier_dist_m = est["dist_m"] if est is not None else (None if estimator.has_estimate else gps_dist_m)
        speed_ctrl.update_for_distance(tier_dist_m, effective_fine_radius_m, now_mono=now_mono)

        if goto_gate.should_send(cmd_lat, cmd_lon, alt_m, now_mono):
            _send_goto(mav, cmd_lat, cmd_lon, alt_m, hold_yaw_deg=hold_yaw_deg)
            goto_gate.record_sent(cmd_lat, cmd_lon, alt_m, now_mono)

        in_circle = est is not None and est["dist_m"] <= circle_radius_m
        if in_circle:
            in_circle_polls += 1
        far_outside = est is not None and est["dist_m"] > clear_radius_m
        conditions_ok = level_ok and rate_ok and settled_ok
        locked_done, valid_count = lock_gate.record(
            frame_seq=fseq,
            now_mono=now_mono,
            has_det=(est is not None),
            in_circle=in_circle,
            conditions_ok=conditions_ok,
            far_outside=far_outside,
        )
        locked_now = in_circle and conditions_ok
        if locked_now:
            last_blockers = "locked"
            if time.time() - last_log >= 0.6:
                last_log = time.time()
                print(
                    f"[{phase.lower()}] LOCKING ({valid_count}/{args.center_frames} in win {args.lock_window}) "
                    f"r={est['dist_m']:.2f}m <= {circle_radius_m:.2f}m [{alt_src}] | "
                    f"R={tlm.roll_deg:+.1f} P={tlm.pitch_deg:+.1f} rate=({rs_ema:.1f},{ps_ema:.1f})dps "
                    f"gs={tlm.groundspeed_ms:.2f}m/s"
                )
            if locked_done:
                _send_live_overlay(
                    vision, engine, tlm.roll_deg, tlm.pitch_deg, yaw_fallback,
                    alt_agl, circle_radius_m, phase, est["dist_m"],
                    level_ok, settled_ok, locked=True, rate_ok=rate_ok, alt_src=alt_src,
                    cam_offset_xy_m=cam_off, bay_offset_xy_m=bay_off,
                )
                return True, True, guided_lost, cmd_lat, cmd_lon
        else:
            if est is None:
                last_blockers = "no fresh target" if not fresh else "tilt too high for raycast"
            else:
                gates = []
                if not in_circle:
                    gates.append(f"r={est['dist_m']:.2f}>{circle_radius_m:.2f}m")
                if not level_ok:
                    gates.append(f"tilt(R={tlm.roll_deg:+.1f},P={tlm.pitch_deg:+.1f})")
                if not rate_ok:
                    gates.append(f"rate({rs_ema:.1f},{ps_ema:.1f}dps)")
                if not settled_ok:
                    gates.append(f"gs={tlm.groundspeed_ms:.2f}m/s")
                last_blockers = ", ".join(gates)
            if time.time() - last_log >= 1.0:
                last_log = time.time()
                if est is None:
                    print(
                        f"[{phase.lower()}] Holding ({elapsed:.1f}/{timeout_s:.1f}s): {last_blockers} "
                        f"(win={valid_count}/{args.center_frames}) [{alt_src}] | "
                        f"est={'yes' if estimator.has_estimate else 'no'} "
                        f"R={tlm.roll_deg:+.1f} P={tlm.pitch_deg:+.1f}"
                    )
                else:
                    print(
                        f"[{phase.lower()}] Moving to head ({est['north_m']:+.2f}N, {est['east_m']:+.2f}E) "
                        f"[{alt_src}] win={valid_count}/{args.center_frames} | wait: {last_blockers}"
                    )

        _send_live_overlay(
            vision, engine, tlm.roll_deg, tlm.pitch_deg, yaw_fallback,
            alt_agl, circle_radius_m, phase, dist_m,
            level_ok, settled_ok, locked=locked_now, rate_ok=rate_ok, alt_src=alt_src,
            cam_offset_xy_m=cam_off, bay_offset_xy_m=bay_off,
        )
        time.sleep(0.1)


def hover_and_drop_servo(
    mav: MavClient,
    lat: float,
    lon: float,
    alt_m: float,
    target_id: int,
    drop_num: int,
    ch: int,
    current_pwm: int,
    open_pwm: int,
    close_pwm: int,
    hold_s: float,
    reclose: bool,
    guided_lost: int,
    hold_yaw_deg: Optional[float] = None,
) -> Tuple[bool, int, int]:
    """Hold current centered coordinate (and optional heading) and actuate the payload release servo."""
    target_pwm = open_pwm if current_pwm == close_pwm else close_pwm
    action_label = "OPEN" if target_pwm == open_pwm else "CLOSE"
    print(
        f"[drop] Target #{target_id} (drop #{drop_num}): "
        f"ch {ch} ({current_pwm} -> {target_pwm} us, {action_label}) at ({lat:.7f}, {lon:.7f})..."
    )
    ack_ok, ack_res = mav.set_servo(ch, target_pwm, wait_ack=True, timeout=1.5)
    print(f"[drop] Target #{target_id}: ch {ch} ACK={mav_result_name(ack_res)} (ok={ack_ok})")

    hold_end = time.time() + max(0.0, hold_s)
    while time.time() < hold_end:
        tlm = mav.snapshot()
        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
        if not ok:
            return False, guided_lost, target_pwm
        _send_goto(mav, lat, lon, alt_m, hold_yaw_deg=hold_yaw_deg)
        time.sleep(0.1)

    final_pwm = target_pwm
    if reclose and target_pwm != close_pwm:
        print(f"[drop] Target #{target_id}: re-closing ch {ch} -> {close_pwm} us")
        mav.set_servo(ch, close_pwm, wait_ack=True, timeout=1.5)
        final_pwm = close_pwm
        reclose_end = time.time() + 0.4
        while time.time() < reclose_end:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return False, guided_lost, final_pwm
            _send_goto(mav, lat, lon, alt_m, hold_yaw_deg=hold_yaw_deg)
            time.sleep(0.1)

    return True, guided_lost, final_pwm


def run_mission(args: argparse.Namespace) -> int:
    try:
        all_channels = parse_servo_channels(args.servo_channels, allow_empty=False)
    except ValueError as exc:
        print(f"[error] Invalid --servo-channels: {exc}")
        return 1

    ignore_channels: List[int] = []
    if args.ignore_servos.strip():
        try:
            ignore_channels = parse_servo_channels(args.ignore_servos, allow_empty=True)
        except ValueError as exc:
            print(f"[error] Invalid --ignore-servos: {exc}")
            return 1

    servo_channels = resolve_active_servos(all_channels, ignore_channels)
    if not servo_channels:
        print("[error] No active servo channels remain after applying --ignore-servos.")
        return 1

    try:
        targets = load_targets(args.targets, args.kml, args.alt)
    except Exception as exc:
        print(f"[error] Failed loading targets: {exc}")
        return 1

    if not targets:
        print("[error] Target list is empty. Upload or assign survivor coordinates first.")
        return 1

    launch_pt: Optional[Tuple[float, float]] = parse_lat_lon(args.launch) if args.launch else None
    land_pt: Optional[Tuple[float, float]] = parse_lat_lon(args.land) if args.land else None
    if args.land_at_launch and land_pt is None:
        if launch_pt is None:
            print("[error] --land-at-launch requires --launch LAT,LON")
            return 1
        land_pt = launch_pt

    drop_alt = args.drop_alt if args.drop_alt > 0.0 else args.alt
    cruise_circle_m = resolve_cruise_circle_m(args.cruise_circle_m, args.alt)
    cruise_circle_tag = "auto" if args.cruise_circle_m <= 0.0 else "manual"

    cam_cfg = load_scout_camera_config()
    capture_latency_s = (
        float(cam_cfg.get("capture_latency_s", 0.04))
        if args.capture_latency is None
        else max(0.0, float(args.capture_latency))
    )
    mount_yaw = args.cam_yaw_deg if args.cam_yaw_deg != 0.0 else float(cam_cfg.get("mount_yaw_deg", 0.0))
    init_w = int(cam_cfg.get("width", 1280))
    init_h = int(cam_cfg.get("height", 720))
    cam_model, ray_engine = build_camera_and_raycaster(
        width=init_w,
        height=init_h,
        cam_cfg=cam_cfg,
        hfov_override=args.hfov,
        calibration_override=args.calibration_file,
        no_calibration=args.no_calibration,
        mount_pitch_deg=args.mount_pitch_deg,
        mount_yaw_deg=mount_yaw,
    )

    print("=" * 64)
    print("  PAYLOAD DELIVERY DRONE — ATTITUDE-COMPENSATED HEAD CENTERING")
    print("=" * 64)
    print(f"  Targets        : {len(targets)}")
    print(f"  Cruise Alt     : {args.alt:.1f} m | Drop Alt: {drop_alt:.1f} m")
    print(f"  Active Servos  : {servo_channels} (open={args.servo_open_pwm}us, close={args.servo_close_pwm}us)")
    print(
        f"  Camera Model   : {init_w}x{init_h} HFOV={cam_model.hfov_deg:.1f} deg "
        f"(mount_pitch={ray_engine.mount_pitch_deg:.1f}, yaw={ray_engine.mount_yaw_deg:.1f}, "
        f"cal={'yes' if cam_model._calibrated else 'pinhole'}, lat={capture_latency_s*1000:.0f}ms)"
    )
    print(
        f"  Drop Circles   : cruise<={cruise_circle_m:.2f}m ({cruise_circle_tag}) | drop<={args.drop_circle_m:.2f}m | "
        f"fine<={args.fine_radius_m:.2f}m (hyst={args.fine_hysteresis_m:.2f}m)"
    )
    print(
        f"  Center Speeds  : outer={args.center_speed:.2f}m/s | fine={args.fine_speed:.2f}m/s | "
        f"max_tilt={args.max_tilt_deg:.1f}deg | max_rate={args.max_att_rate_dps:.1f}dps | "
        f"settle_gs<={args.max_settle_speed:.2f}m/s"
    )
    print(
        f"  Lock & Setpoint: head_y={args.head_y_ratio:.2f} | {args.center_frames}-of-{args.lock_window} "
        f"({args.lock_window_s:.1f}s) | deadband={args.goto_deadband_m:.2f}m | "
        f"hdg_lock={'off' if args.no_lock_heading else 'on'} | "
        f"rf={'off' if args.no_rangefinder else 'auto'}"
    )
    print(
        f"  Lever Arms     : cam=({args.cam_offset_x_m:+.2f},{args.cam_offset_y_m:+.2f})m | "
        f"bay=({args.bay_offset_x_m:+.2f},{args.bay_offset_y_m:+.2f})m"
    )
    for i, t in enumerate(targets, 1):
        ch = servo_channels[(i - 1) % len(servo_channels)]
        print(f"    Target #{t['id']:2d}: ({t['lat']:.7f}, {t['lon']:.7f}) -> Servo ch {ch}")
    print("=" * 64)

    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    mav = MavClient(args.conn, baud=args.baud)
    vision: Optional[DeliveryVisionClient] = None

    try:
        if not mav.wait_heartbeat(timeout=30.0):
            print("[error] No MAVLink heartbeat received.")
            return 1
        mav.start()

        vision = DeliveryVisionClient(args.vision_port)
        if vision.send_cmd_sync("status"):
            print(f"[vision] Connected to delivery vision on UDP 127.0.0.1:{args.vision_port}")
            fw, fh = vision.frame_size()
            if fw != init_w or fh != init_h:
                cam_model, ray_engine = build_camera_and_raycaster(
                    width=fw,
                    height=fh,
                    cam_cfg=cam_cfg,
                    hfov_override=args.hfov,
                    calibration_override=args.calibration_file,
                    no_calibration=args.no_calibration,
                    mount_pitch_deg=args.mount_pitch_deg,
                    mount_yaw_deg=mount_yaw,
                )
        else:
            print(f"[warn] Delivery vision not responding on UDP 127.0.0.1:{args.vision_port}")

        time.sleep(1.0)
        tlm = mav.snapshot()
        print(
            f"[tlm] GPS fix={tlm.fix_type}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}, "
            f"att={'ok' if tlm.attitude_seen else 'pending'}, "
            f"batt={tlm.battery_remaining}%, mode={tlm.mode}, armed={tlm.armed}"
        )

        if args.dry_run:
            return run_servo_dry_run(mav, args, servo_channels)

        if not tlm.attitude_seen:
            att_wait_end = time.time() + 2.0
            mav.request_streams()
            while time.time() < att_wait_end:
                tlm = mav.snapshot()
                if tlm.attitude_seen:
                    break
                time.sleep(0.1)
            if not tlm.attitude_seen:
                if args.allow_no_attitude:
                    print("[warn] ATTITUDE stream missing, continuing with roll=0/pitch=0 (--allow-no-attitude).")
                else:
                    print(
                        "[error] Live ATTITUDE telemetry not received from Pixhawk! "
                        "Refusing to fly attitude-compensated drop without it "
                        "(pass --allow-no-attitude to override)."
                    )
                    return 1

        if args.delay > 0:
            print(f"\n[countdown] Starting Payload Delivery in {args.delay} seconds (Ctrl+C to abort)...")
            try:
                for sec in range(args.delay, 0, -1):
                    print(f"  T-{sec:2d}s ...", flush=True)
                    time.sleep(1.0)
            except KeyboardInterrupt:
                print("\n[abort] Countdown cancelled.")
                return 0

        # Pre-arm checks
        print("\n[prearm] Waiting for valid GPS 3D fix...")
        last_stream_req = time.time()
        while True:
            tlm = mav.snapshot()
            if tlm.last_heartbeat > 0 and (time.time() - tlm.last_heartbeat) > 5.0:
                print("[error] FC heartbeat lost. Aborting.")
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
            time.sleep(1.0)

        if 0 <= tlm.battery_remaining <= 15:
            print(f"[error] Battery too low ({tlm.battery_remaining}%). Aborting.")
            return 1

        samples: List[Tuple[float, float]] = []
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

        land_wp = (
            Waypoint(land_pt[0], land_pt[1], args.alt)
            if land_pt is not None
            else Waypoint(takeoff_lat, takeoff_lon, args.alt)
        )

        # Safety checks
        if args.alt <= 0.0 or args.alt > args.max_alt:
            print(f"[error] Cruise alt {args.alt:.1f}m out of range.")
            return 1
        for i, t in enumerate(targets, 1):
            d = haversine_m(takeoff_lat, takeoff_lon, t["lat"], t["lon"])
            if d > args.max_wp_dist:
                print(f"[error] Target {i} is {d:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting.")
                return 1

        # Close active servos before arming
        servo_state: Dict[int, int] = {ch: args.servo_close_pwm for ch in servo_channels}
        if not args.no_servo_init_close:
            print(f"[servo] Setting active servos {servo_channels} -> CLOSED ({args.servo_close_pwm} us)...")
            for ch in servo_channels:
                mav.set_servo(ch, args.servo_close_pwm, wait_ack=True, timeout=1.5)
                time.sleep(0.1)

        # GUIDED + ARM + Takeoff
        if tlm.mode.upper() != "GUIDED":
            mav.set_mode("GUIDED")
            deadline = time.time() + 6.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.mode.upper() == "GUIDED":
                    break
                time.sleep(0.2)
            if tlm.mode.upper() != "GUIDED":
                print(f"[error] Failed to enter GUIDED (current={tlm.mode}).")
                return 1

        if not tlm.armed:
            mav.arm()
            deadline = time.time() + 8.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.armed:
                    break
                if tlm.last_arm_ack_result not in (None, 0, 5):
                    print(f"[error] Arm rejected ({mav_result_name(tlm.last_arm_ack_result)}).")
                    return 1
                time.sleep(0.2)
            if not tlm.armed:
                print("[error] Arm timeout.")
                return 1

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
            if tlm.last_takeoff_ack_result not in (None, 0, 5):
                print(f"[error] Takeoff rejected -> LAND.")
                mav.land()
                return 1
            if tlm.rel_alt >= 0.95 * args.alt:
                print(f"[takeoff] Reached {tlm.rel_alt:.1f} m.")
                break
            elapsed = time.time() - takeoff_start
            if (elapsed > 35.0 and tlm.rel_alt < 0.5 * args.alt) or elapsed > 60.0:
                print("[error] Takeoff timeout -> LAND.")
                mav.land()
                return 1
            time.sleep(0.1)

        if launch_pt is not None:
            tlm = mav.snapshot()
            if haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1]) > args.accept_radius:
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(launch_pt[0], launch_pt[1], args.alt)
                    if haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1]) <= args.accept_radius:
                        break
                    time.sleep(0.1)

        # Query Pixhawk WPNAV_SPEED so we can restore cruise speed after slow centering
        cruise_speed_mps: Optional[float] = args.cruise_speed if args.cruise_speed > 0.0 else None
        if cruise_speed_mps is None:
            wpnav = mav.get_param("WPNAV_SPEED", timeout=1.5)
            if wpnav is not None and wpnav > 10.0:
                cruise_speed_mps = wpnav / 100.0
                print(f"[speed] Saved Pixhawk WPNAV_SPEED cruise speed: {cruise_speed_mps:.2f} m/s")
            else:
                print("[speed] Could not read WPNAV_SPEED; pass --cruise-speed to restore speed explicitly.")

        # Deliver payload to each survivor target
        drops_done = 0
        for idx, tgt in enumerate(targets):
            tid = int(tgt["id"])
            t_lat = float(tgt["lat"])
            t_lon = float(tgt["lon"])
            ch = servo_channels[idx % len(servo_channels)]
            drop_num = idx + 1

            print(f"\n[transit] Flying to Survivor #{tid} ({t_lat:.7f}, {t_lon:.7f}) at alt={args.alt:.1f}m...")
            last_log = 0.0
            while True:
                tlm = mav.snapshot()
                ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                if not ok:
                    return 1
                mav.goto(t_lat, t_lon, args.alt)
                dist = haversine_m(tlm.lat, tlm.lon, t_lat, t_lon)
                alt_ok = abs(tlm.rel_alt - args.alt) <= max(2.0, args.accept_radius)
                if time.time() - last_log >= 1.5:
                    last_log = time.time()
                    print(f"[transit] Target #{tid}: dist={dist:.1f}m | alt={tlm.rel_alt:.1f}m")
                if dist <= args.accept_radius and alt_ok:
                    break
                time.sleep(0.1)

            # Sync camera dimensions once vision responds
            fw, fh = vision.frame_size()
            if fw != ray_engine.camera.width or fh != ray_engine.camera.height:
                cam_model, ray_engine = build_camera_and_raycaster(
                    width=fw,
                    height=fh,
                    cam_cfg=cam_cfg,
                    hfov_override=args.hfov,
                    calibration_override=args.calibration_file,
                    no_calibration=args.no_calibration,
                    mount_pitch_deg=args.mount_pitch_deg,
                    mount_yaw_deg=mount_yaw,
                )

            speed_ctrl = SpeedController(
                mav=mav,
                outer_speed=args.center_speed,
                fine_speed=args.fine_speed,
                cruise_speed=cruise_speed_mps,
                hysteresis_m=args.fine_hysteresis_m,
                min_switch_s=args.speed_switch_cooldown_s,
            )
            estimator = RobustTargetEstimator(
                window=args.smooth_window,
                outlier_jump_m=args.outlier_jump_m,
            )

            # Temporarily lock arrival heading during CENTER / DESCEND / LOCK / DROP only
            hold_yaw_deg: Optional[float] = None
            if not args.no_lock_heading:
                tlm_arr = mav.snapshot()
                raw_yaw = tlm_arr.yaw_deg if tlm_arr.yaw_deg is not None else tlm_arr.hdg_deg
                if raw_yaw is not None:
                    hold_yaw_deg = float(raw_yaw) % 360.0
            hdg_note = f"hdg_lock={hold_yaw_deg:.1f}deg" if hold_yaw_deg is not None else "hdg_lock=off"

            try:
                # Slow, attitude-compensated visual centering over person's head at cruise alt
                print(
                    f"[center] Arrived at Target #{tid} -> attitude-compensated head centering "
                    f"(circle<={cruise_circle_m:.2f}m, {hdg_note})..."
                )
                ok, centered, guided_lost, est_lat, est_lon = center_on_head(
                    mav=mav,
                    vision=vision,
                    engine=ray_engine,
                    speed_ctrl=speed_ctrl,
                    estimator=estimator,
                    hold_lat=t_lat,
                    hold_lon=t_lon,
                    alt_m=args.alt,
                    circle_radius_m=cruise_circle_m,
                    capture_latency_s=capture_latency_s,
                    args=args,
                    guided_lost=guided_lost,
                    timeout_s=max(args.center_timeout, args.search_wait),
                    phase="CENTER",
                    hold_yaw_deg=hold_yaw_deg,
                )
                if not ok:
                    return 1

                if not centered and not args.drop_on_timeout:
                    print(f"[warn] Target #{tid}: could not visually lock head (timeout). Skipping drop.")
                    continue

                drop_lat, drop_lon = est_lat, est_lon

                # Descend vertically to drop_alt while continuously refining Earth-fixed head GPS
                if drop_alt < args.alt - 0.5:
                    print(f"[descend] Descending to {drop_alt:.1f}m over smoothed head ({drop_lat:.7f}, {drop_lon:.7f})...")
                    speed_ctrl.set_tier("fine")
                    cam_off = (float(args.cam_offset_x_m), float(args.cam_offset_y_m))
                    bay_off = (float(args.bay_offset_x_m), float(args.bay_offset_y_m))
                    desc_goto_gate = GotoDeadband(
                        deadband_m=args.goto_deadband_m,
                        refresh_s=args.goto_refresh_s,
                    )
                    desc_start = time.time()
                    desc_last_seq = -1
                    while True:
                        tlm = mav.snapshot()
                        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                        if not ok:
                            return 1
                        if tlm.rel_alt <= drop_alt + 0.6:
                            break
                        if time.time() - desc_start > 25.0:
                            print("[descend] Descent timeout, proceeding at current altitude.")
                            break

                        dets, det_age, fseq = vision.poll_detections()
                        now_mono = time.monotonic()
                        fresh = bool(dets) and (det_age is None or det_age <= 0.7)
                        yaw_fb = tlm.yaw_deg if tlm.yaw_deg is not None else (tlm.hdg_deg or 0.0)
                        cap_mono = now_mono - (float(det_age) if det_age is not None else 0.0) - capture_latency_s
                        synced = mav.get_attitude_at(cap_mono)
                        r_s, p_s, y_s = synced if synced is not None else (tlm.roll_deg, tlm.pitch_deg, yaw_fb)
                        alt_agl, alt_src = get_effective_agl_m(
                            tlm, drop_alt, use_rangefinder=not args.no_rangefinder, now_mono=now_mono
                        )
                        nadir = project_nadir_pixel_norm(
                            ray_engine.camera, tlm.roll_deg, tlm.pitch_deg, yaw_fb,
                            ray_engine.mount_pitch_deg, ray_engine.mount_roll_deg, ray_engine.mount_yaw_deg,
                            bay_offset_xy_m=bay_off, cam_offset_xy_m=cam_off, alt_agl_m=alt_agl,
                        ) or (0.5, 0.5)
                        det = select_best_detection_for_nadir(dets, args.head_y_ratio, nadir) if fresh else None
                        dist_m: Optional[float] = None
                        if det is not None and abs(r_s) <= args.max_att_deg and abs(p_s) <= args.max_att_deg and tlm.lat != 0.0:
                            est = estimate_head_ground_position(
                                det, args.head_y_ratio, tlm.lat, tlm.lon, alt_agl, r_s, p_s, y_s, ray_engine,
                                cam_offset_xy_m=cam_off, bay_offset_xy_m=bay_off,
                            )
                            if est is not None:
                                dist_m = est["dist_m"]
                                if fseq > 0 and fseq != desc_last_seq:
                                    tgt_lat, tgt_lon, _ = estimator.update(est["lat"], est["lon"])
                                    drop_lat, drop_lon = compute_bay_command_latlon(
                                        tgt_lat, tgt_lon, yaw_fb, tlm.pitch_deg, tlm.roll_deg, bay_off
                                    )
                                    desc_last_seq = fseq

                        if desc_goto_gate.should_send(drop_lat, drop_lon, drop_alt, now_mono):
                            _send_goto(mav, drop_lat, drop_lon, drop_alt, hold_yaw_deg=hold_yaw_deg)
                            desc_goto_gate.record_sent(drop_lat, drop_lon, drop_alt, now_mono)
                        desc_cond = evaluate_lock_conditions(
                            tlm.roll_deg, tlm.pitch_deg, tlm.rollspeed_dps, tlm.pitchspeed_dps,
                            tlm.groundspeed_ms, args.max_tilt_deg, args.max_att_rate_dps, args.max_settle_speed,
                        )
                        _send_live_overlay(
                            vision, ray_engine, tlm.roll_deg, tlm.pitch_deg, yaw_fb,
                            alt_agl, args.drop_circle_m, "DESCEND", dist_m,
                            desc_cond["attitude_ok"], desc_cond["settled_ok"],
                            locked=False, rate_ok=desc_cond["rate_ok"], alt_src=alt_src,
                            cam_offset_xy_m=cam_off, bay_offset_xy_m=bay_off,
                        )
                        time.sleep(0.1)

                    # Final tight drop-circle lock at drop_alt
                    print(f"[lock] Final drop-circle lock at {drop_alt:.1f}m (r<={args.drop_circle_m:.2f}m)...")
                    ok, recentered, guided_lost, est_lat, est_lon = center_on_head(
                        mav=mav,
                        vision=vision,
                        engine=ray_engine,
                        speed_ctrl=speed_ctrl,
                        estimator=estimator,
                        hold_lat=drop_lat,
                        hold_lon=drop_lon,
                        alt_m=drop_alt,
                        circle_radius_m=args.drop_circle_m,
                        capture_latency_s=capture_latency_s,
                        args=args,
                        guided_lost=guided_lost,
                        timeout_s=args.recenter_timeout,
                        phase="LOCK",
                        hold_yaw_deg=hold_yaw_deg,
                    )
                    if not ok:
                        return 1
                    drop_lat, drop_lon = est_lat, est_lon
                    if not recentered:
                        print(f"[warn] Target #{tid}: tight re-lock timed out; dropping at best smoothed estimate.")

                # Execute servo payload release holding locked Earth-fixed coordinate
                ok, guided_lost, new_pwm = hover_and_drop_servo(
                    mav=mav,
                    lat=drop_lat,
                    lon=drop_lon,
                    alt_m=drop_alt,
                    target_id=tid,
                    drop_num=drop_num,
                    ch=ch,
                    current_pwm=servo_state[ch],
                    open_pwm=args.servo_open_pwm,
                    close_pwm=args.servo_close_pwm,
                    hold_s=args.servo_hold,
                    reclose=args.servo_reclose,
                    guided_lost=guided_lost,
                    hold_yaw_deg=hold_yaw_deg,
                )
                servo_state[ch] = new_pwm
                if not ok:
                    return 1
                drops_done += 1
            finally:
                # Always restore cruise speed before climbing/transiting to next target or RTL
                speed_ctrl.restore_cruise()

            # Climb back to cruise alt before transiting to next target
            if drop_alt < args.alt - 0.5:
                print(f"[climb] Climbing back to cruise alt {args.alt:.1f}m...")
                climb_start = time.time()
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(drop_lat, drop_lon, args.alt)
                    if tlm.rel_alt >= args.alt - 0.7 or (time.time() - climb_start) > 20.0:
                        break
                    time.sleep(0.1)

        # Return to launch/land and LAND
        print(f"\n[rtl] Delivery sequence complete (drops={drops_done}/{len(targets)}) -> returning to land point...")
        settle_until = 0.0
        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
            mav.goto(land_wp.lat, land_wp.lon, land_wp.alt)
            d_land = haversine_m(tlm.lat, tlm.lon, land_wp.lat, land_wp.lon)
            if d_land <= args.accept_radius:
                if settle_until == 0.0:
                    settle_until = time.time() + 2.0
                elif time.time() >= settle_until:
                    break
            elif settle_until > 0.0 and d_land > args.accept_radius * 1.5:
                settle_until = 0.0
            time.sleep(0.1)

        print("[land] Commanding LAND...")
        mav.land()
        saw_land = False
        land_start = time.time()
        land_timeout_s = max(90.0, land_wp.alt / 0.3 + 30.0)
        while True:
            tlm = mav.snapshot()
            now = time.time()
            mode_upper = tlm.mode.upper()
            if mode_upper == "LAND":
                saw_land = True
            elif (saw_land and mode_upper) or (
                mode_upper and mode_upper not in ("GUIDED", "LAND") and (now - land_start) >= 1.0
            ):
                break
            if not tlm.armed:
                print("[land] Touchdown & disarmed! Payload delivery mission complete.")
                break
            if tlm.last_heartbeat > 0 and (now - tlm.last_heartbeat) > 5.0:
                break
            if (now - land_start) >= land_timeout_s:
                break
            time.sleep(0.3)

        return 0

    except KeyboardInterrupt:
        print("\n[abort] Ctrl+C / stop received!")
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if vision is not None:
            vision.stop()
        mav.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Payload Delivery Drone with Head-Centering + Servo Drop")
    p.add_argument("--targets", default="staged_targets.json", help="Path to survivor targets JSON or KML")
    p.add_argument("--kml", default=None, help="Optional fallback KML path for targets")
    p.add_argument("--alt", type=float, default=12.0, help="Cruise transit altitude in meters (default 12)")
    p.add_argument("--drop-alt", type=float, default=6.0, help="Delivery altitude in meters (0 = same as --alt)")
    p.add_argument("--launch", default=None, help="Optional launch coordinate 'lat,lon'")
    p.add_argument("--land", default=None, help="Optional land coordinate 'lat,lon'")
    p.add_argument("--land-at-launch", action="store_true", help="Land at --launch coordinate")
    p.add_argument("--conn", default="udpin:127.0.0.1:14552", help="MAVLink connection string")
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate if not UDP")
    p.add_argument("--delay", type=int, default=10, help="Countdown seconds before launch")
    p.add_argument("--accept-radius", type=float, default=2.5, help="Target GPS arrival radius in m")
    p.add_argument("--vision-port", type=int, default=14560, help="pi_scout_runner UDP control port")
    p.add_argument("--servo-channels", default="9,10,11,12,13", help="Servo channels in drop order")
    p.add_argument("--ignore-servos", default="", help="Comma-separated servo channels to skip")
    p.add_argument("--servo-open-pwm", type=int, default=1600, help="PWM to OPEN/drop payload (us)")
    p.add_argument("--servo-close-pwm", type=int, default=900, help="PWM for CLOSED/locked state (us)")
    p.add_argument("--servo-hold", type=float, default=2.0, help="Hover hold after servo toggle (s)")
    p.add_argument("--servo-reclose", action="store_true", help="Re-close servo after drop hold")
    p.add_argument("--no-servo-init-close", action="store_true", help="Skip closing servos before arming")
    p.add_argument("--dry-run-dwell", type=float, default=1.5, help="Dwell per dry-run servo step (s)")
    p.add_argument("--center-tol", type=float, default=0.12, help="Legacy normalized tolerance (unused in metric mode)")
    p.add_argument("--cruise-circle-m", type=float, default=0.0, help="Cruise-alt drop circle radius in m (0=auto max(0.8, 0.08*alt))")
    p.add_argument("--drop-circle-m", type=float, default=0.5, help="Metric drop-circle radius at drop alt (m)")
    p.add_argument("--fine-radius-m", type=float, default=1.2, help="Switch to --fine-speed inside this distance (m)")
    p.add_argument("--fine-hysteresis-m", type=float, default=0.5, help="Extra margin before leaving --fine-speed (m)")
    p.add_argument("--speed-switch-cooldown-s", type=float, default=1.0, help="Min seconds between speed tier changes")
    p.add_argument("--center-speed", type=float, default=1.0, help="Approach speed during visual centering (m/s)")
    p.add_argument("--fine-speed", type=float, default=0.5, help="Slow settle speed near drop circle (m/s)")
    p.add_argument("--cruise-speed", type=float, default=0.0, help="Cruise speed to restore (0=auto-read WPNAV_SPEED)")
    p.add_argument("--max-tilt-deg", type=float, default=9.0, help="Max |roll|/|pitch| angle allowed for drop lock (deg)")
    p.add_argument("--max-att-rate-dps", type=float, default=20.0, help="Max |rollspeed|/|pitchspeed| allowed for drop lock (deg/s; 0=off)")
    p.add_argument("--max-att-deg", type=float, default=25.0, help="Max roll/pitch angle allowed for raycast update (deg)")
    p.add_argument("--max-settle-speed", type=float, default=0.65, help="Max groundspeed allowed for drop lock (m/s)")
    p.add_argument("--lock-window", type=int, default=12, help="Sliding window size in distinct vision frames")
    p.add_argument("--lock-window-s", type=float, default=2.5, help="Max age of qualifying frames in lock window (s)")
    p.add_argument("--lock-clear-ratio", type=float, default=1.5, help="Clear lock window only when r > ratio * circle")
    p.add_argument("--goto-deadband-m", type=float, default=0.15, help="Resend goto only when target shifts >= this (m)")
    p.add_argument("--goto-refresh-s", type=float, default=0.5, help="Periodic goto keepalive interval (s)")
    p.add_argument("--no-rangefinder", action="store_true", help="Disable DISTANCE_SENSOR AGL (force EKF relative_alt)")
    p.add_argument("--no-lock-heading", action="store_true", help="Allow ArduCopter to yaw during centering/descent/drop")
    p.add_argument("--allow-no-attitude", action="store_true", help="Allow flight even if ATTITUDE stream is missing")
    p.add_argument("--cam-offset-x-m", type=float, default=0.0, help="Camera X offset in body FRD frame (+forward, m)")
    p.add_argument("--cam-offset-y-m", type=float, default=0.0, help="Camera Y offset in body FRD frame (+right, m)")
    p.add_argument("--bay-offset-x-m", type=float, default=0.0, help="Payload bay X offset in body FRD frame (+forward, m)")
    p.add_argument("--bay-offset-y-m", type=float, default=0.0, help="Payload bay Y offset in body FRD frame (+right, m)")
    p.add_argument("--smooth-window", type=int, default=5, help="Median filter window for head GPS estimates")
    p.add_argument("--outlier-jump-m", type=float, default=4.0, help="Reject single-frame GPS jumps above this (m)")
    p.add_argument("--recenter-timeout", type=float, default=10.0, help="Max seconds for final drop-alt lock")
    p.add_argument("--hfov", type=float, default=None, help="Override camera HFOV (deg; disables calibration file)")
    p.add_argument("--calibration-file", default=None, help="Override camera calibration YAML path")
    p.add_argument("--no-calibration", action="store_true", help="Ignore calibration YAML and use pinhole HFOV")
    p.add_argument("--mount-pitch-deg", type=float, default=None, help="Override camera mount pitch deg (-90=nadir)")
    p.add_argument("--capture-latency", type=float, default=None, help="Camera capture latency in seconds for attitude sync")
    p.add_argument("--head-y-ratio", type=float, default=0.5, help="BBox Y anchor for head (0=top, 0.5=center)")
    p.add_argument("--center-frames", type=int, default=3, help="Valid locked frames required within lock window")
    p.add_argument("--center-gain", type=float, default=1.2, help="Legacy velocity P-gain (kept for compat)")
    p.add_argument("--max-center-speed", type=float, default=0.8, help="Legacy max velocity speed (kept for compat)")
    p.add_argument("--cam-yaw-deg", type=float, default=0.0, help="Camera rotation relative to drone nose (deg)")
    p.add_argument("--search-wait", type=float, default=4.0, help="Min wait for detection at target (s)")
    p.add_argument("--center-timeout", type=float, default=30.0, help="Max seconds for visual centering")
    p.add_argument("--drop-on-timeout", action="store_true", help="Drop at GPS if visual centering times out")
    p.add_argument("--min-sats", type=int, default=8, help="Min GPS satellites for prearm")
    p.add_argument("--max-hdop", type=float, default=2.0, help="Max GPS HDOP for prearm")
    p.add_argument("--max-wp-dist", type=float, default=2000.0, help="Max target distance in m")
    p.add_argument("--max-alt", type=float, default=120.0, help="Max allowed altitude in m")
    p.add_argument("--dry-run", action="store_true", help="Check targets, links, and cycle-test servos")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_mission(parse_args()))
