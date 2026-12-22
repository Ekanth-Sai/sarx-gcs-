"""
================================================================================
 NIDAR SCOUT DRONE - DIRECT PIXHAWK GPS + CLOSEST-TO-CENTER VISION RUNNER
================================================================================
Companion computer vision pipeline for a -90 deg nadir camera when the Scout
drone sweeps at ~20 m AGL and Payload Delivery performs final visual centering:
- No ray-casting or camera-plane projection math
- Pairs each frame with capture-timestamp-synced Pixhawk telemetry
- Tracks each detected person across frames using bounding-box center
- Records the Pixhawk's own GPS at the frame where the person is closest
  to the center of the camera frame (local minimum / closest point of approach)
- Locks and confirms each survivor once past the center minimum, on track exit,
  or after a dwell timeout, then deduplicates across sweep passes
- Exposes the exact same localhost UDP :14560 control & status protocol as
  pi_scout_runner.py so scout_sweep.py, payload_delivery.py, and
  pi_cmd_bridge.py work seamlessly without modification.
"""

import os
import sys

# Limit OpenMP/BLAS thread contention on Raspberry Pi before importing cv2/numpy/ncnn/onnxruntime
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import signal
import socket
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2

# Ensure geotag_vid_detection root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.camera.threaded_capture import ThreadedCamera
from src.core.types import Detection, Geotag, Telemetry
from src.detection.base import BaseDetector
from src.detection.ncnn_detector import NcnnPersonDetector
from src.detection.onnx_detector import OnnxPersonDetector
from src.geotagging.dedup_table import GlobalSurvivorTable, SurvivorTarget
from src.telemetry.mavlink_reader import PixhawkMavlinkReader
from src.telemetry.param_logger import TelemetryParameterLogger
from src.tracking.tracker import MultiObjectTracker, TrackState


# Optimal defaults tuned for 20 m AGL nadir (-90 deg) sweep (94.4 deg HFOV, 3-5 m/s, ~6 FPS)
DEFAULT_20M_ALT_AGL_M = 20.0
DEFAULT_20M_DEDUP_RADIUS_M = 8.0
DEFAULT_20M_MIN_DETECTIONS = 3
DEFAULT_20M_MAX_BANK_DEG = 15.0
DEFAULT_20M_MAX_PITCH_DEG = 18.0
DEFAULT_20M_CENTER_CIRCLE_RATIO = 0.35
DEFAULT_20M_CENTER_HYSTERESIS = 0.06
DEFAULT_20M_RECEDE_FRAMES = 2
DEFAULT_20M_EXIT_MISSED_FRAMES = 3
DEFAULT_20M_DWELL_CONFIRM_S = 2.5

_SQRT2 = math.sqrt(2.0)


def _safe_print(*args, **kwargs) -> None:
    """Print without crashing if stdout/stderr pipe closed during teardown."""
    try:
        print(*args, **kwargs)
    except (BrokenPipeError, OSError):
        pass


def _has_display() -> bool:
    return sys.platform == "win32" or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


def load_yaml_config(config_path: str = "config/scout_config.yaml") -> Dict[str, Any]:
    """Load default parameters from YAML config file if present."""
    if not os.path.exists(config_path):
        alt_path = os.path.join(os.path.dirname(__file__), config_path)
        if os.path.exists(alt_path):
            config_path = alt_path
        else:
            return {}

    try:
        import yaml

        with open(config_path, "r") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[Config] Warning: Could not parse {config_path}: {e}")
        return {}


def normalized_center_distance(u: float, v: float, frame_w: int, frame_h: int) -> float:
    """Compute normalized Euclidean distance from image center in [0, sqrt(2)]."""
    if frame_w <= 0 or frame_h <= 0:
        return _SQRT2
    half_w = frame_w / 2.0
    half_h = frame_h / 2.0
    nx = (u - half_w) / half_w
    ny = (v - half_h) / half_h
    return math.hypot(nx, ny)


@dataclass
class BestCenterSample:
    """Snapshot of the Pixhawk GPS when a tracked person was closest to frame center."""

    center_dist_norm: float
    latitude: float
    longitude: float
    telemetry: Telemetry
    det_confidence: float
    timestamp: float
    frame_idx: int
    image_timestamp_utc: str
    pixel_u: float
    pixel_v: float
    track_frames: int


@dataclass
class _TrackCenterState:
    """Per-track state for closest-to-center local-minimum detection."""

    track_id: int
    best: Optional[BestCenterSample] = None
    last_dc: Optional[float] = None
    recede_streak: int = 0
    total_frames: int = 0
    emitted: bool = False


class ClosestCenterDirectTagger:
    """Selects each track's closest-to-center Pixhawk GPS and confirms it once per pass."""

    def __init__(
        self,
        min_detections: int = DEFAULT_20M_MIN_DETECTIONS,
        center_hysteresis: float = DEFAULT_20M_CENTER_HYSTERESIS,
        recede_frames: int = DEFAULT_20M_RECEDE_FRAMES,
        exit_missed_frames: int = DEFAULT_20M_EXIT_MISSED_FRAMES,
        dwell_confirm_s: float = DEFAULT_20M_DWELL_CONFIRM_S,
        center_circle_ratio: float = DEFAULT_20M_CENTER_CIRCLE_RATIO,
        center_only: bool = False,
        max_bank_deg: float = DEFAULT_20M_MAX_BANK_DEG,
        max_pitch_deg: float = DEFAULT_20M_MAX_PITCH_DEG,
    ):
        self.min_detections = max(1, int(min_detections))
        self.center_hysteresis = max(0.0, float(center_hysteresis))
        self.recede_frames = max(1, int(recede_frames))
        self.exit_missed_frames = max(1, int(exit_missed_frames))
        self.dwell_confirm_s = max(0.2, float(dwell_confirm_s))
        self.center_circle_ratio = max(0.0, min(1.0, float(center_circle_ratio)))
        self.center_only = bool(center_only)
        self.max_bank_deg = float(max_bank_deg)
        self.max_pitch_deg = float(max_pitch_deg)
        self._states: Dict[int, _TrackCenterState] = {}

    def reset(self) -> None:
        self._states.clear()

    def get_track_state(self, track_id: int) -> Optional[_TrackCenterState]:
        return self._states.get(track_id)

    def _is_attitude_stable(self, telem: Telemetry) -> bool:
        return (
            abs(telem.roll_deg) <= self.max_bank_deg
            and abs(telem.pitch_deg) <= self.max_pitch_deg
        )

    def _is_inside_center_circle(
        self, u: float, v: float, frame_w: int, frame_h: int
    ) -> bool:
        if not self.center_only or self.center_circle_ratio <= 0.0:
            return True
        if frame_w <= 0 or frame_h <= 0:
            return False
        half_w = frame_w / 2.0
        half_h = frame_h / 2.0
        circle_r_px = self.center_circle_ratio * min(frame_w, frame_h) / 2.0
        dx = u - half_w
        dy = v - half_h
        return (dx * dx + dy * dy) <= (circle_r_px * circle_r_px)

    @staticmethod
    def _should_replace_best(
        current: Optional[BestCenterSample],
        new_dc: float,
        new_telem: Telemetry,
    ) -> bool:
        if current is None:
            return True
        # Always prefer live Pixhawk GPS over defaulted fallback telemetry
        if current.telemetry.using_defaults and not new_telem.using_defaults:
            return True
        if not current.telemetry.using_defaults and new_telem.using_defaults:
            return False
        return new_dc < current.center_dist_norm

    @staticmethod
    def _emit_to_table(
        state: _TrackCenterState,
        table: GlobalSurvivorTable,
    ) -> Optional[Tuple[int, BestCenterSample, Optional[SurvivorTarget]]]:
        if state.emitted or state.best is None:
            return None
        if state.total_frames < table.min_detections_to_confirm:
            return None

        best = state.best
        # Higher weight when closer to exact frame center so direct overhead passes dominate
        geom_conf = max(0.1, min(1.0, 1.0 - 0.85 * (best.center_dist_norm / _SQRT2)))
        geotag = Geotag(
            latitude=best.latitude,
            longitude=best.longitude,
            distance_from_drone_m=0.0,
            east_offset_m=0.0,
            north_offset_m=0.0,
            confidence=geom_conf,
            ray_grazing_angle_deg=90.0,
        )
        survivor = table.process_geotag(
            geotag,
            timestamp=best.timestamp,
            track_id=state.track_id,
            track_length=max(best.track_frames, state.total_frames),
            frame_idx=best.frame_idx,
            telemetry=best.telemetry,
            image_timestamp_utc=best.image_timestamp_utc,
            detection_confidence=best.det_confidence,
        )
        state.emitted = True
        return state.track_id, best, survivor

    def update(
        self,
        active_tracks: Dict[int, TrackState],
        telem: Telemetry,
        frame_w: int,
        frame_h: int,
        timestamp: float,
        frame_idx: int,
        image_timestamp_utc: str,
        table: GlobalSurvivorTable,
    ) -> List[Tuple[int, BestCenterSample, Optional[SurvivorTarget]]]:
        """Update per-track closest-to-center state and return newly emitted confirmations."""
        emitted: List[Tuple[int, BestCenterSample, Optional[SurvivorTarget]]] = []
        attitude_ok = self._is_attitude_stable(telem)

        # 1. Inspect every track currently held by MultiObjectTracker
        for tid, track in active_tracks.items():
            state = self._states.get(tid)
            if state is None:
                state = _TrackCenterState(track_id=tid)
                self._states[tid] = state

            state.total_frames = max(state.total_frames, track.total_frames)
            if state.emitted:
                continue

            if track.missed_frames == 0 and track.history:
                # Use raw bbox center of this frame's detection to avoid EMA lag
                latest_det = track.history[-1]
                u, v = latest_det.bbox.center
                dc = normalized_center_distance(u, v, frame_w, frame_h)
                state.last_dc = dc

                in_gate = self._is_inside_center_circle(u, v, frame_w, frame_h)
                if attitude_ok and in_gate:
                    if self._should_replace_best(state.best, dc, telem):
                        state.best = BestCenterSample(
                            center_dist_norm=dc,
                            latitude=telem.latitude,
                            longitude=telem.longitude,
                            telemetry=telem,
                            det_confidence=latest_det.bbox.confidence,
                            timestamp=timestamp,
                            frame_idx=frame_idx,
                            image_timestamp_utc=image_timestamp_utc,
                            pixel_u=u,
                            pixel_v=v,
                            track_frames=track.total_frames,
                        )
                        state.recede_streak = 0
                    elif state.best is not None and dc > (state.best.center_dist_norm + self.center_hysteresis):
                        state.recede_streak += 1
                    else:
                        state.recede_streak = 0

                if state.best is not None and state.total_frames >= self.min_detections:
                    # Confirm once person has clearly passed closest-to-center or lingered in frame
                    passed_min = state.recede_streak >= self.recede_frames
                    dwell_elapsed = (timestamp - state.best.timestamp) >= self.dwell_confirm_s
                    if passed_min or dwell_elapsed:
                        res = self._emit_to_table(state, table)
                        if res is not None:
                            emitted.append(res)
            else:
                # Flush if the person exited the frame right after reaching best center
                if (
                    state.best is not None
                    and state.total_frames >= self.min_detections
                    and track.missed_frames >= self.exit_missed_frames
                ):
                    res = self._emit_to_table(state, table)
                    if res is not None:
                        emitted.append(res)

        # 2. Flush & clean up tracks evicted from MultiObjectTracker
        stale_tids = [tid for tid in self._states if tid not in active_tracks]
        for tid in stale_tids:
            state = self._states.pop(tid)
            if not state.emitted and state.best is not None and state.total_frames >= self.min_detections:
                res = self._emit_to_table(state, table)
                if res is not None:
                    emitted.append(res)

        return emitted

    def flush_all(
        self,
        table: GlobalSurvivorTable,
    ) -> List[Tuple[int, BestCenterSample, Optional[SurvivorTarget]]]:
        """Flush any remaining qualified tracks at session stop or shutdown."""
        emitted: List[Tuple[int, BestCenterSample, Optional[SurvivorTarget]]] = []
        for state in self._states.values():
            if not state.emitted and state.best is not None and state.total_frames >= self.min_detections:
                res = self._emit_to_table(state, table)
                if res is not None:
                    emitted.append(res)
        return emitted


class PiScoutDirectPipeline:
    """Direct Pixhawk GPS + closest-to-center embedded scout pipeline."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

        # Connection settings
        conn = cfg.get("connection", {})
        self.mavlink_port = conn.get("port", "/dev/ttyACM0")
        self.mavlink_baud = int(conn.get("baudrate", 115200))
        self.timeout_s = float(conn.get("timeout_s", 10.0))
        self.stale_timeout_s = float(conn.get("stale_timeout_s", 2.0))
        self.min_satellites = int(conn.get("min_satellites", 0))
        raw_max_hdop = conn.get("max_hdop")
        self.max_hdop = float(raw_max_hdop) if raw_max_hdop is not None else None
        self.stream_rates_hz = conn.get("stream_rates_hz")
        self.mock_telem = bool(conn.get("fallback_if_unconnected", True))

        # Flight settings (20 m AGL defaults unless overridden by direct_flight / CLI)
        flt = cfg.get("flight", {})
        dflt = cfg.get("direct_flight", {})
        self.default_alt_agl = float(
            dflt.get("default_altitude_agl_m", DEFAULT_20M_ALT_AGL_M)
        )
        self.default_speed = float(flt.get("default_speed_mps", 5.0))
        self.origin_lat = float(flt.get("origin_lat", 17.385044))
        self.origin_lon = float(flt.get("origin_lon", 78.486671))

        # Camera settings
        cam = cfg.get("camera", {})
        self.camera_source = cam.get("source", 0)
        self.camera_backend = str(cam.get("backend", "auto")).lower()
        self.camera_width = int(cam.get("width", 1280))
        self.camera_height = int(cam.get("height", 720))
        self.shutter_us = int(cam.get("shutter_us", 0))
        self.exposure_mode = str(cam.get("exposure_mode", "sport"))
        self.analogue_gain = float(cam.get("analogue_gain", 0.0))
        self.invert_vertical = bool(cam.get("invert_vertical", False))

        # Detection settings
        det = cfg.get("detection", {})
        self.det_backend = str(det.get("backend", "auto")).lower()
        self.model_path = det.get("model_path", "models/visdrone_yolo11n_640_ncnn_model")
        self.fallback_onnx_path = det.get("fallback_onnx_path", "models/yolo11n_640.onnx")
        self.imgsz = int(det.get("imgsz", 640))
        self.confidence_thresh = float(det.get("confidence_threshold", 0.25))
        self.nms_thresh = float(det.get("nms_threshold", 0.45))
        self.num_threads = int(det.get("cpu_threads", 4))
        self.target_fps = float(det.get("target_fps", 6.0))

        # Direct center-tagging settings (tuned for 20 m AGL; independent of raycast YAML)
        dgeo = cfg.get("direct_geotagging", {})
        self.dedup_radius_m = float(dgeo.get("dedup_radius_m", DEFAULT_20M_DEDUP_RADIUS_M))
        self.min_detections = int(dgeo.get("min_detections_to_confirm", DEFAULT_20M_MIN_DETECTIONS))
        self.max_bank_deg = float(dgeo.get("max_bank_deg", DEFAULT_20M_MAX_BANK_DEG))
        self.max_pitch_deg = float(dgeo.get("max_pitch_deg", DEFAULT_20M_MAX_PITCH_DEG))
        self.center_circle_ratio = max(
            0.0,
            min(1.0, float(dgeo.get("center_circle_ratio", DEFAULT_20M_CENTER_CIRCLE_RATIO))),
        )
        self.center_only = bool(dgeo.get("center_only", False))
        self.center_hysteresis = float(
            dgeo.get("center_hysteresis", DEFAULT_20M_CENTER_HYSTERESIS)
        )
        self.recede_frames = int(dgeo.get("recede_frames", DEFAULT_20M_RECEDE_FRAMES))
        self.exit_missed_frames = int(
            dgeo.get("exit_missed_frames", DEFAULT_20M_EXIT_MISSED_FRAMES)
        )
        self.dwell_confirm_s = float(
            dgeo.get("dwell_confirm_s", DEFAULT_20M_DWELL_CONFIRM_S)
        )

        # Output settings
        out = cfg.get("output", {})
        self.base_output_dir = out.get("directory", "output")
        self.headless = bool(out.get("headless", True))
        if not self.headless and not _has_display():
            print("[WARN] No display detected; forcing headless output.")
            self.headless = True
        self.save_video = bool(out.get("record_video", True))
        self.video_filename_cfg = out.get("video_filename") or ""
        self.video_codec = str(out.get("video_codec", "mp4v")).strip() or "mp4v"
        ext = str(out.get("video_extension", ".mp4")).strip() or ".mp4"
        self.video_extension = ext if ext.startswith(".") else f".{ext}"
        self.live_json_filename_cfg = out.get("live_json_filename") or ""
        self.live_csv_filename_cfg = out.get("live_csv_filename") or ""
        self.update_interval_s = float(out.get("update_interval_s", 2.0))
        self.telemetry_log_flush_interval = int(out.get("telemetry_log_flush_interval", 10))
        self.output_dir = self.base_output_dir
        self.live_json_path = ""
        self.live_csv_path = ""
        self.video_out_path = ""
        self.raw_video_out_path = ""
        self._last_export_time = 0.0

        # Standby / remote control settings
        self.standby = bool(cfg.get("standby", False))
        self.ctrl_port = int(cfg.get("ctrl_port", 14560))
        self.max_frames = cfg.get("max_frames")
        self.detecting = not self.standby
        self._ctrl_lock = threading.Lock()
        self._ctrl_sock: Optional[socket.socket] = None
        self._shutting_down = False
        self._frame_width = self.camera_width
        self._frame_height = self.camera_height
        self._latest_det_lock = threading.Lock()
        self._latest_detections: List[Dict[str, Any]] = []
        self._latest_det_ts: float = 0.0
        self._det_frame_seq: int = 0
        self._center_dist_by_survivor: Dict[int, float] = {}

        self.running = False
        self.camera: Optional[ThreadedCamera] = None
        self.mavlink: Optional[PixhawkMavlinkReader] = None
        self.detector: Optional[BaseDetector] = None
        self.tracker: Optional[MultiObjectTracker] = None
        self.tagger: Optional[ClosestCenterDirectTagger] = None
        self.survivor_table: Optional[GlobalSurvivorTable] = None
        self.param_logger: Optional[TelemetryParameterLogger] = None
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.raw_video_writer: Optional[cv2.VideoWriter] = None

    def _create_detector(self) -> BaseDetector:
        """Create NCNN detector (primary) with ONNX Runtime fallback."""
        backend = self.det_backend
        if backend == "onnx" or (backend == "auto" and str(self.model_path).lower().endswith(".onnx")):
            print(f"[3/4] Loading ONNX Person Detector: {self.model_path} (threads: {self.num_threads})...")
            return OnnxPersonDetector(
                model_path=self.model_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                num_threads=self.num_threads,
            )

        if backend == "ncnn":
            print(f"[3/4] Loading NCNN Person Detector: {self.model_path} (imgsz: {self.imgsz}, threads: {self.num_threads})...")
            return NcnnPersonDetector(
                model_path=self.model_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                imgsz=self.imgsz,
                num_threads=self.num_threads,
            )

        try:
            print(f"[3/4] Loading NCNN Person Detector: {self.model_path} (imgsz: {self.imgsz}, threads: {self.num_threads})...")
            return NcnnPersonDetector(
                model_path=self.model_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                imgsz=self.imgsz,
                num_threads=self.num_threads,
            )
        except (FileNotFoundError, ImportError, OSError) as exc:
            print(f"[WARN] NCNN detector unavailable ({exc}); falling back to ONNX: {self.fallback_onnx_path}")
            return OnnxPersonDetector(
                model_path=self.fallback_onnx_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                num_threads=self.num_threads,
            )

    def _make_tracker(self) -> MultiObjectTracker:
        return MultiObjectTracker(
            iou_threshold=0.15,
            min_hits_to_confirm=self.min_detections,
            anchor_mode="center",
        )

    def _make_tagger(self) -> ClosestCenterDirectTagger:
        return ClosestCenterDirectTagger(
            min_detections=self.min_detections,
            center_hysteresis=self.center_hysteresis,
            recede_frames=self.recede_frames,
            exit_missed_frames=self.exit_missed_frames,
            dwell_confirm_s=self.dwell_confirm_s,
            center_circle_ratio=self.center_circle_ratio,
            center_only=self.center_only,
            max_bank_deg=self.max_bank_deg,
            max_pitch_deg=self.max_pitch_deg,
        )

    def _make_survivor_table(self) -> GlobalSurvivorTable:
        return GlobalSurvivorTable(
            dedup_radius_m=self.dedup_radius_m,
            min_detections_to_confirm=self.min_detections,
        )

    def initialize(self) -> None:
        print("\n" + "=" * 78)
        print(" INITIALIZING PI SCOUT DIRECT PIXHAWK GPS PIPELINE")
        print("=" * 78)

        # 1. Start Threaded Camera Grabber
        print(f"[1/4] Initializing Camera Stream from source: {self.camera_source} (backend: {self.camera_backend})...")
        self.camera = ThreadedCamera(
            source=self.camera_source,
            width=self.camera_width,
            height=self.camera_height,
            target_fps=self.target_fps,
            shutter_us=self.shutter_us,
            exposure_mode=self.exposure_mode,
            analogue_gain=self.analogue_gain,
            invert_vertical=self.invert_vertical,
            backend=self.camera_backend,
        )
        self.camera.start()

        t_cam_wait = time.time()
        while time.time() - t_cam_wait < 2.5:
            has_frame, frame, _, _ = self.camera.read_latest()
            if has_frame and frame is not None:
                break
            time.sleep(0.1)

        width = self.camera.actual_width
        height = self.camera.actual_height
        self._frame_width = width
        self._frame_height = height
        print(f"      Camera Ready: {width}x{height} @ {self.camera.actual_fps:.1f} FPS")

        # 2. Start Asynchronous MAVLink Receiver
        print(f"[2/4] Initializing MAVLink connection ({self.mavlink_port} @ {self.mavlink_baud} baud)...")
        self.mavlink = PixhawkMavlinkReader(
            connection_string=self.mavlink_port,
            baudrate=self.mavlink_baud,
            stream_rate_hz=20,
            default_altitude_m=self.default_alt_agl,
            default_speed_mps=self.default_speed,
            origin_lat=self.origin_lat,
            origin_lon=self.origin_lon,
            mock_if_missing=self.mock_telem,
            timeout_s=self.timeout_s,
            stale_timeout_s=self.stale_timeout_s,
            stream_rates_hz=self.stream_rates_hz,
            min_satellites=self.min_satellites,
            max_hdop=self.max_hdop,
        )
        self.mavlink.start()

        # 3. Load Person Detector
        self.detector = self._create_detector()

        # 4. Initialize Tracker, Closest-Center Direct Tagger & Dedup Table
        print(
            f"[4/4] Initializing Closest-Center Direct Tagger "
            f"(Dedup: {self.dedup_radius_m}m, MinDet: {self.min_detections}, "
            f"MaxBank/Pitch: {self.max_bank_deg}°/{self.max_pitch_deg}°, "
            f"CenterOnly: {self.center_only})..."
        )
        self.tracker = self._make_tracker()
        self.tagger = self._make_tagger()
        self.survivor_table = self._make_survivor_table()

        self._start_ctrl_server()

        if self.detecting:
            self._start_session()
        else:
            print("      [STANDBY] Camera & detector warm. Waiting for START command (GCS or Mission)...")

        print("=" * 78)
        print(" SCOUT DIRECT-GPS PIPELINE ONLINE & READY FOR FLIGHT")
        print("=" * 78 + "\n")

    def _start_session(self) -> None:
        """Open a new timestamped output folder + VideoWriter and enable detection."""
        with self._ctrl_lock:
            if self.video_writer is not None:
                self.detecting = True
                return
            run_timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            self.output_dir = os.path.join(self.base_output_dir, run_timestamp)
            os.makedirs(self.output_dir, exist_ok=True)
            self.live_json_path = os.path.join(
                self.output_dir, self.live_json_filename_cfg or f"{run_timestamp}.json"
            )
            self.live_csv_path = os.path.join(
                self.output_dir, self.live_csv_filename_cfg or f"{run_timestamp}.csv"
            )
            video_name = self.video_filename_cfg or f"{run_timestamp}{self.video_extension}"
            self.video_out_path = os.path.join(self.output_dir, video_name)
            raw_stem, raw_ext = os.path.splitext(video_name)
            self.raw_video_out_path = os.path.join(self.output_dir, f"{raw_stem}_raw{raw_ext}")

            self.tracker = self._make_tracker()
            self.tagger = self._make_tagger()
            self.survivor_table = self._make_survivor_table()
            self._center_dist_by_survivor.clear()
            self.param_logger = TelemetryParameterLogger(
                self.output_dir,
                flush_interval=self.telemetry_log_flush_interval,
            )
            self._last_export_time = 0.0

            if self.save_video:
                self.video_writer = self._open_video_writer(self.video_out_path)
                self.raw_video_writer = self._open_video_writer(self.raw_video_out_path)
                print(f"[Vision] Recording started ({self.video_codec}) -> {self.video_out_path}", flush=True)
                if self.raw_video_writer is not None:
                    print(f"[Vision] Raw recording started ({self.video_codec}) -> {self.raw_video_out_path}", flush=True)
            else:
                print("[Vision] Detection started (video recording disabled)", flush=True)
            self.detecting = True

    def _open_video_writer(self, out_path: Optional[str] = None) -> Optional[cv2.VideoWriter]:
        target_path = out_path or self.video_out_path
        fps = min(15.0, self.target_fps)
        size = (self._frame_width, self._frame_height)
        fourcc = cv2.VideoWriter_fourcc(*self.video_codec[:4])
        writer = cv2.VideoWriter(target_path, fourcc, fps, size)
        if writer.isOpened():
            return writer
        writer.release()
        print(f"[WARN] Could not open VideoWriter for {target_path}; video recording disabled.")
        return None

    def _record_best_center_distances(
        self, emitted: List[Tuple[int, BestCenterSample, Optional[SurvivorTarget]]]
    ) -> None:
        for _, sample, survivor in emitted:
            if survivor is None:
                continue
            sid = survivor.survivor_id
            prev = self._center_dist_by_survivor.get(sid)
            if prev is None or sample.center_dist_norm < prev:
                self._center_dist_by_survivor[sid] = sample.center_dist_norm

    def _stop_session(self) -> None:
        """Flush pending tracks, pause detection, export final JSON/CSV, and finalize MP4."""
        with self._ctrl_lock:
            was_detecting = self.detecting
            self.detecting = False
            if was_detecting and self.tagger is not None and self.survivor_table is not None:
                flushed = self.tagger.flush_all(self.survivor_table)
                self._record_best_center_distances(flushed)

            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
                print(f"[Vision] Recording stopped & saved -> {self.video_out_path}", flush=True)
            elif was_detecting:
                print("[Vision] Detection paused -> entering STANDBY", flush=True)
            if self.raw_video_writer is not None:
                self.raw_video_writer.release()
                self.raw_video_writer = None
                print(f"[Vision] Raw recording stopped & saved -> {self.raw_video_out_path}", flush=True)
            if was_detecting and self.survivor_table and self.live_json_path:
                confirmed = self.survivor_table.get_confirmed_survivors()
                self._export_live_survivors(confirmed)
            if self.param_logger is not None:
                self.param_logger.close()
                self.param_logger = None
        with self._latest_det_lock:
            self._latest_detections = []
            self._latest_det_ts = 0.0
            self._det_frame_seq = 0

    def _start_ctrl_server(self) -> None:
        """Listen on localhost UDP for start/stop/status commands from autonomy FSM."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("127.0.0.1", self.ctrl_port))
            sock.settimeout(0.5)
            self._ctrl_sock = sock
        except Exception as e:
            print(f"[Vision] Warning: could not bind control port 127.0.0.1:{self.ctrl_port}: {e}")
            return

        def _loop() -> None:
            while self._ctrl_sock is not None:
                try:
                    data, addr = self._ctrl_sock.recvfrom(1024)
                except socket.timeout:
                    continue
                except Exception:
                    break
                try:
                    msg = json.loads(data.decode("utf-8"))
                except Exception:
                    continue
                cmd = msg.get("cmd")
                if cmd == "start":
                    self._start_session()
                elif cmd == "stop":
                    self._stop_session()

                confirmed: List[SurvivorTarget] = []
                table = self.survivor_table
                if table is not None:
                    for _ in range(3):
                        try:
                            confirmed = table.get_confirmed_survivors()
                            break
                        except RuntimeError:
                            continue
                all_s = [
                    {
                        "id": s.survivor_id,
                        "lat": round(s.latitude, 7),
                        "lon": round(s.longitude, 7),
                        "conf": round(s.confidence, 3),
                    }
                    for s in confirmed
                ]
                first_s = all_s[0] if all_s else None
                with self._latest_det_lock:
                    det_list = list(self._latest_detections)
                    det_ts = self._latest_det_ts
                    det_seq = self._det_frame_seq
                det_age = (time.monotonic() - det_ts) if det_ts > 0.0 else None
                reply = json.dumps({
                    "active": self.detecting,
                    "recording": self.video_writer is not None,
                    "survivors": len(all_s),
                    "first_survivor": first_s,
                    "all_survivors": all_s,
                    "frame_w": self._frame_width,
                    "frame_h": self._frame_height,
                    "frame_seq": det_seq,
                    "det_age_s": round(det_age, 3) if det_age is not None else None,
                    "detections": det_list,
                }).encode("utf-8")
                try:
                    self._ctrl_sock.sendto(reply, addr)
                except Exception:
                    pass

        threading.Thread(target=_loop, daemon=True, name="Vision-Direct-Ctrl").start()
        print(f"      Control IPC listening on udp:127.0.0.1:{self.ctrl_port}")

    def _build_det_snapshot(
        self, detections: List[Detection], fw: int, fh: int
    ) -> List[Dict[str, Any]]:
        det_snapshot: List[Dict[str, Any]] = []
        half_w = fw / 2.0 if fw > 0 else 1.0
        half_h = fh / 2.0 if fh > 0 else 1.0
        frame_area = float(fw * fh) if (fw > 0 and fh > 0) else 1.0
        circle_r_px = self.center_circle_ratio * min(fw, fh) / 2.0
        for d in sorted(detections, key=lambda x: x.bbox.confidence, reverse=True)[:5]:
            b = d.bbox
            cx_px = (b.xmin + b.xmax) / 2.0
            cy_px = (b.ymin + b.ymax) / 2.0
            area_r = max(0.0, (b.xmax - b.xmin) * (b.ymax - b.ymin)) / frame_area
            in_c = (
                ((cx_px - half_w) ** 2 + (cy_px - half_h) ** 2) <= (circle_r_px ** 2)
                if circle_r_px > 0
                else True
            )
            det_snapshot.append({
                "xmin": round(b.xmin / fw, 4) if fw > 0 else 0.0,
                "ymin": round(b.ymin / fh, 4) if fh > 0 else 0.0,
                "xmax": round(b.xmax / fw, 4) if fw > 0 else 0.0,
                "ymax": round(b.ymax / fh, 4) if fh > 0 else 0.0,
                "cx_norm": round((cx_px - half_w) / half_w, 4),
                "cy_norm": round((cy_px - half_h) / half_h, 4),
                "area_ratio": round(area_r, 4),
                "conf": round(b.confidence, 3),
                "in_center": in_c,
            })
        return det_snapshot

    def run(self) -> None:
        def _handle_sigterm(_signum, _frame) -> None:
            _safe_print("\n[!] SIGTERM received, shutting down cleanly...")
            self.running = False

        def _handle_sigint(_signum, _frame) -> None:
            if self._shutting_down:
                return
            if self.running:
                _safe_print("\n[!] SIGINT received, finishing frame and shutting down cleanly...")
                self.running = False
            else:
                raise KeyboardInterrupt

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        signal.signal(signal.SIGINT, _handle_sigint)

        frame_count = 0
        t_start = time.time()
        last_survivor_count = 0
        last_cam_warn = time.time()
        min_frame_time = 1.0 / max(1.0, self.target_fps)

        try:
            self.initialize()
            self.running = True
            while self.running:
                if self.max_frames is not None and frame_count >= int(self.max_frames):
                    break
                t0 = time.time()

                # 1. Fetch Latest Camera Frame (Zero Lag)
                has_frame, frame, _, f_time = self.camera.read_latest()
                if not has_frame or frame is None:
                    if self.camera.is_video_file and not self.camera.is_alive():
                        print("[i] End of video stream reached.")
                        break
                    if time.time() - last_cam_warn > 4.0:
                        print(f"[*] Waiting for camera frames from source {self.camera_source} (is camera plugged in?)...")
                        last_cam_warn = time.time()
                    time.sleep(0.02)
                    continue

                if not self.detecting:
                    if not self.headless:
                        cv2.putText(
                            frame, "STANDBY - WAITING FOR START COMMAND",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2,
                        )
                        cv2.imshow("NIDAR Pi Scout Direct", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    time.sleep(0.08)
                    continue

                frame_count += 1
                try:
                    timestamp = f_time - t_start
                    frame_timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

                    # 2. Fetch Pixhawk Telemetry synced to frame capture timestamp
                    telem = self.mavlink.get_telemetry_at(f_time)
                    if telem is None:
                        telem = Telemetry(
                            timestamp=timestamp,
                            latitude=self.origin_lat,
                            longitude=self.origin_lon,
                            altitude_agl=self.default_alt_agl,
                            yaw_deg=0.0,
                            pitch_deg=0.0,
                            roll_deg=0.0,
                            ground_speed=self.default_speed,
                            using_defaults=True,
                            altitude_source="default",
                        )

                    if self.param_logger is not None:
                        self.param_logger.log(telem)

                    # 3. Detect Persons & publish UDP detection snapshot for payload_delivery
                    detections = self.detector.detect(frame, frame_idx=frame_count, timestamp=timestamp)
                    fh, fw = frame.shape[:2]
                    self._frame_width = fw
                    self._frame_height = fh
                    det_snapshot = self._build_det_snapshot(detections, fw, fh)
                    with self._latest_det_lock:
                        self._latest_detections = det_snapshot
                        self._latest_det_ts = time.monotonic()
                        self._det_frame_seq = frame_count

                    # 4. Track & capture Pixhawk GPS at closest-to-center local minimum
                    self.tracker.update(detections, frame_count)
                    newly_emitted = self.tagger.update(
                        active_tracks=self.tracker.active_tracks,
                        telem=telem,
                        frame_w=fw,
                        frame_h=fh,
                        timestamp=timestamp,
                        frame_idx=frame_count,
                        image_timestamp_utc=frame_timestamp_utc,
                        table=self.survivor_table,
                    )
                    self._record_best_center_distances(newly_emitted)

                    # 5. Log newly confirmed survivors & periodically export JSON/CSV
                    confirmed_survivors = self.survivor_table.get_confirmed_survivors()
                    if len(confirmed_survivors) > last_survivor_count:
                        new_count = len(confirmed_survivors) - last_survivor_count
                        for c in confirmed_survivors[-new_count:]:
                            dc_val = self._center_dist_by_survivor.get(c.survivor_id)
                            dc_str = f"{dc_val:.3f}" if dc_val is not None else "n/a"
                            print(
                                f"\033[92m[SURVIVOR CONFIRMED - DIRECT GPS] ID: #{c.survivor_id:02d} | "
                                f"Pixhawk GPS: ({c.latitude:.7f}, {c.longitude:.7f}) | "
                                f"CenterDist: {dc_str} | Conf: {c.confidence:.2f} | "
                                f"Defaults: {c.using_defaults}\033[0m"
                            )
                        last_survivor_count = len(confirmed_survivors)
                        self._export_live_survivors(confirmed_survivors)
                        self._last_export_time = time.monotonic()
                    elif confirmed_survivors and (time.monotonic() - self._last_export_time) >= self.update_interval_s:
                        self._export_live_survivors(confirmed_survivors)
                        self._last_export_time = time.monotonic()

                    # 6. Render Visualization / Video Recording
                    with self._ctrl_lock:
                        if self.detecting and (self.save_video or not self.headless):
                            if self.raw_video_writer:
                                self.raw_video_writer.write(frame)

                            self._annotate_frame(
                                frame,
                                detections,
                                newly_emitted,
                                telem,
                                timestamp,
                                len(confirmed_survivors),
                            )

                            if self.video_writer:
                                self.video_writer.write(frame)

                            if not self.headless:
                                try:
                                    cv2.imshow("NIDAR Pi Scout Direct", frame)
                                    if cv2.waitKey(1) & 0xFF == ord("q"):
                                        break
                                except cv2.error as exc:
                                    print(f"[WARN] OpenCV GUI unavailable ({exc}); switching to headless mode.")
                                    self.headless = True
                except Exception as exc:
                    print(f"[ERROR] Frame {frame_count} failed ({type(exc).__name__}: {exc})", flush=True)
                    traceback.print_exc()
                    time.sleep(0.05)
                    continue

                # 7. Adaptive CPU Throttling
                if not self.camera.is_video_file:
                    elapsed = time.time() - t0
                    sleep_needed = min_frame_time - elapsed
                    if sleep_needed > 0:
                        time.sleep(sleep_needed)

                if frame_count == 1 or frame_count % 30 == 0:
                    actual_fps = frame_count / max(0.1, time.time() - t_start)
                    inf_ms = getattr(self.detector, "last_inference_ms", 0.0)
                    if telem.using_defaults:
                        reasons = (
                            self.mavlink.get_defaulted_fields()
                            if self.mavlink and hasattr(self.mavlink, "get_defaulted_fields")
                            else []
                        )
                        telem_mode = f"DEFAULT({','.join(reasons)})" if reasons else "DEFAULT"
                    else:
                        telem_mode = "LIVE"
                    print(
                        f"  [Status] Frames: {frame_count:04d} | "
                        f"Speed: {actual_fps:.1f} FPS (inf {inf_ms:.1f}ms) | "
                        f"Alt AGL: {telem.altitude_agl:.1f}m ({telem.altitude_source}) | "
                        f"Telem: {telem_mode} | "
                        f"Attitude (P/R/Y): {telem.pitch_deg:.1f}°/{telem.roll_deg:.1f}°/{telem.yaw_deg:.0f}° | "
                        f"Survivors: {len(confirmed_survivors)}"
                    )

        except KeyboardInterrupt:
            _safe_print("\n[!] User interrupted mission.")
        finally:
            self._shutting_down = True
            try:
                self.shutdown()
            finally:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)

    def _export_live_survivors(self, survivors: List[SurvivorTarget]) -> None:
        """Export real-time JSON and CSV for delivery drones & ground control station."""
        data = [
            {
                "survivor_id": s.survivor_id,
                "latitude": round(s.latitude, 7),
                "longitude": round(s.longitude, 7),
                "confidence": round(s.confidence, 3),
                "detection_count": s.detection_count,
                "first_seen": round(s.first_detected_ts, 2),
                "last_seen": round(s.last_detected_ts, 2),
                "using_defaults": s.using_defaults,
                "best_center_dist_norm": round(
                    self._center_dist_by_survivor[s.survivor_id], 4
                )
                if s.survivor_id in self._center_dist_by_survivor
                else None,
                "detections": s.detection_records,
            }
            for s in survivors
        ]
        temp_json = self.live_json_path + ".tmp"
        with open(temp_json, "w") as f:
            json.dump(
                {"mode": "pixhawk_direct_center", "survivors": data, "timestamp": time.time()},
                f,
                indent=2,
            )
        os.replace(temp_json, self.live_json_path)

        temp_csv = self.live_csv_path + ".tmp"
        with open(temp_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id", "latitude", "longitude", "confidence", "detections",
                "first_seen", "last_seen", "using_defaults", "best_center_dist_norm",
            ])
            for s in survivors:
                dc_val = self._center_dist_by_survivor.get(s.survivor_id)
                writer.writerow([
                    s.survivor_id,
                    f"{s.latitude:.7f}",
                    f"{s.longitude:.7f}",
                    f"{s.confidence:.2f}",
                    s.detection_count,
                    f"{s.first_detected_ts:.2f}",
                    f"{s.last_detected_ts:.2f}",
                    s.using_defaults,
                    f"{dc_val:.4f}" if dc_val is not None else "",
                ])
        os.replace(temp_csv, self.live_csv_path)

    def _annotate_frame(
        self,
        frame,
        detections: List[Detection],
        newly_emitted: List[Tuple[int, BestCenterSample, Optional[SurvivorTarget]]],
        telem: Telemetry,
        timestamp: float,
        survivor_count: int,
    ) -> None:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 36), (20, 25, 35), -1)
        telem_tag = "DEFAULT/SIM" if telem.using_defaults else "LIVE"
        hud_color = (0, 80, 255) if telem.using_defaults else (50, 240, 240)
        hud_str = (
            f"DIRECT GPS [{telem_tag}] | T: {timestamp:05.1f}s | "
            f"GPS: ({telem.latitude:.6f}, {telem.longitude:.6f}) | "
            f"ALT: {telem.altitude_agl:.1f}m | SURVIVORS: {survivor_count}"
        )
        cv2.putText(frame, hud_str, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, hud_color, 2)

        for d in detections:
            b = d.bbox
            x1, y1, x2, y2 = int(b.xmin), int(b.ymin), int(b.xmax), int(b.ymax)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

        if self.center_circle_ratio > 0:
            cx_i, cy_i = w // 2, h // 2
            rad_i = max(8, int(self.center_circle_ratio * min(w, h) / 2.0))
            cv2.circle(frame, (cx_i, cy_i), rad_i, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.line(frame, (cx_i - 14, cy_i), (cx_i + 14, cy_i), (0, 220, 255), 1, cv2.LINE_AA)
            cv2.line(frame, (cx_i, cy_i - 14), (cx_i, cy_i + 14), (0, 220, 255), 1, cv2.LINE_AA)

        if self.tracker is not None and self.tagger is not None:
            for tid, track in self.tracker.active_tracks.items():
                if track.missed_frames != 0 or not track.history:
                    continue
                u, v = track.history[-1].bbox.center
                st = self.tagger.get_track_state(tid)
                best_str = (
                    f" best={st.best.center_dist_norm:.2f}"
                    if st is not None and st.best is not None
                    else ""
                )
                tag_str = " LOCKED" if (st is not None and st.emitted) else ""
                cv2.circle(frame, (int(u), int(v)), 4, (255, 180, 0), -1)
                cv2.putText(
                    frame,
                    f"T#{tid}{best_str}{tag_str}",
                    (int(u) + 8, int(v) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 220, 50),
                    1,
                )

        for tid, sample, survivor in newly_emitted:
            sid = f"Survivor #{survivor.survivor_id}" if survivor else f"Track #{tid}"
            cv2.circle(frame, (int(sample.pixel_u), int(sample.pixel_v)), 7, (0, 0, 255), -1)
            label = f"[TAGGED] {sid} ({sample.latitude:.6f}, {sample.longitude:.6f})"
            cv2.putText(
                frame,
                label,
                (max(10, int(sample.pixel_u) - 40), min(h - 15, int(sample.pixel_v) + 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                2,
            )

    def shutdown(self) -> None:
        self._shutting_down = True
        _safe_print("\n" + "=" * 78)
        _safe_print(" SHUTTING DOWN PI SCOUT DIRECT-GPS PIPELINE")
        _safe_print("=" * 78)

        if self._ctrl_sock:
            try:
                self._ctrl_sock.close()
            except Exception:
                pass
            self._ctrl_sock = None

        confirmed: List[SurvivorTarget] = []
        with self._ctrl_lock:
            was_detecting = self.detecting
            self.detecting = False
            if was_detecting and self.tagger is not None and self.survivor_table is not None:
                flushed = self.tagger.flush_all(self.survivor_table)
                self._record_best_center_distances(flushed)

            for attr_name in ("video_writer", "raw_video_writer"):
                writer = getattr(self, attr_name)
                if writer is not None:
                    try:
                        writer.release()
                    except Exception as exc:
                        _safe_print(f"[WARN] Failed releasing {attr_name}: {exc}")
                    setattr(self, attr_name, None)

            if self.param_logger is not None:
                try:
                    self.param_logger.close()
                except Exception as exc:
                    _safe_print(f"[WARN] Failed closing param_logger: {exc}")
                self.param_logger = None

            confirmed = self.survivor_table.get_confirmed_survivors() if self.survivor_table else []
            if self.live_json_path and self.live_csv_path:
                try:
                    self._export_live_survivors(confirmed)
                except Exception as exc:
                    _safe_print(f"[WARN] Failed exporting final survivors: {exc}")

        if self.camera:
            try:
                self.camera.stop()
            except Exception as exc:
                _safe_print(f"[WARN] Camera stop error: {exc}")
        if self.mavlink:
            try:
                self.mavlink.stop()
            except Exception as exc:
                _safe_print(f"[WARN] MAVLink stop error: {exc}")
        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        _safe_print(f"[+] Total Unique Confirmed Survivors Identified: {len(confirmed)}")
        for s in confirmed:
            dc_val = self._center_dist_by_survivor.get(s.survivor_id)
            dc_str = f"{dc_val:.3f}" if dc_val is not None else "n/a"
            _safe_print(
                f"   Survivor #{s.survivor_id:02d}: "
                f"Lat={s.latitude:.7f}, Lon={s.longitude:.7f} | "
                f"CenterDist={dc_str} | Conf={s.confidence:.2f} | Passes={s.detection_count}"
            )
        _safe_print(f"[+] Target files written to folder: {self.output_dir}")
        _safe_print(f"    - JSON:  {self.live_json_path}")
        _safe_print(f"    - CSV:   {self.live_csv_path}")
        if self.save_video:
            _safe_print(f"    - Video: {self.video_out_path}")
        _safe_print("=" * 78 + "\n")


def build_arg_parser(defaults: Dict[str, Any]) -> argparse.ArgumentParser:
    conn = defaults.get("connection", {})
    flt = defaults.get("flight", {})
    dflt = defaults.get("direct_flight", {})
    cam = defaults.get("camera", {})
    det = defaults.get("detection", {})
    dgeo = defaults.get("direct_geotagging", {})
    out = defaults.get("output", {})

    parser = argparse.ArgumentParser(
        description="NIDAR Scout Drone Direct Pixhawk GPS + Closest-to-Center Runner"
    )
    parser.add_argument("--config", default="config/scout_config.yaml", help="Path to YAML configuration file")

    # Connection overrides
    parser.add_argument("--port", default=conn.get("port", "/dev/ttyACM0"),
                        help="MAVLink port (/dev/ttyACM0, /dev/serial0, /dev/ttyUSB0, COMx, or auto)")
    parser.add_argument("--baud", type=int, default=conn.get("baudrate", 115200),
                        help="MAVLink baud rate (default: 115200)")

    # Camera overrides
    parser.add_argument("--source", default=str(cam.get("source", 0)),
                        help="Camera index (0, 1), /dev/video0, or video file path (.mp4)")
    parser.add_argument("--shutter", type=int, default=cam.get("shutter_us", 0),
                        help="CSI camera shutter speed in microseconds (0 = auto-sport)")
    parser.add_argument("--gain", type=float, default=cam.get("analogue_gain", 0.0),
                        help="Analogue gain when using fixed --shutter > 0")
    parser.add_argument("--invert-vertical", dest="invert_vertical", action="store_true",
                        default=bool(cam.get("invert_vertical", False)),
                        help="Flip camera frames vertically")
    parser.add_argument("--no-invert-vertical", dest="invert_vertical", action="store_false",
                        help="Disable vertical camera flip")
    parser.add_argument("--width", type=int, default=None, help="Override camera capture width in pixels")
    parser.add_argument("--height", type=int, default=None, help="Override camera capture height in pixels")
    parser.add_argument("--resolution", default=None, help="Override camera resolution (720, 1080, or WIDTHxHEIGHT)")

    # Flight fallback overrides
    parser.add_argument("--alt", type=float,
                        default=dflt.get("default_altitude_agl_m", DEFAULT_20M_ALT_AGL_M),
                        help="Default fallback altitude AGL in meters (default: 20.0)")
    parser.add_argument("--speed", type=float, default=flt.get("default_speed_mps", 5.0),
                        help="Default fallback flight speed in m/s")

    # Detection & performance overrides
    parser.add_argument("--backend", default=det.get("backend", "auto"),
                        choices=["auto", "ncnn", "onnx"],
                        help="Detection backend: auto, ncnn, or onnx")
    parser.add_argument("--model", default=det.get("model_path", "models/visdrone_yolo11n_640_ncnn_model"),
                        help="Path to NCNN model directory or ONNX model")
    parser.add_argument("--imgsz", type=int, default=det.get("imgsz", 640),
                        help="Square inference input size for NCNN (multiple of 32)")
    parser.add_argument("--fps", type=float, default=det.get("target_fps", 6.0),
                        help="Target inference processing FPS")
    parser.add_argument("--threads", type=int, default=det.get("cpu_threads", 4),
                        help="CPU threads for detector runtime (default: 4)")
    parser.add_argument("--conf", type=float, default=det.get("confidence_threshold", 0.25),
                        help="YOLO person confidence threshold (default: 0.25)")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after processing this many frames")

    # Direct center-tagging overrides (tuned for 20 m AGL)
    parser.add_argument("--dedup", "--dedup-radius", dest="dedup", type=float,
                        default=dgeo.get("dedup_radius_m", DEFAULT_20M_DEDUP_RADIUS_M),
                        help="Survivor deduplication radius in meters (default: 8.0 for 20 m alt)")
    parser.add_argument("--min-det", type=int,
                        default=dgeo.get("min_detections_to_confirm", DEFAULT_20M_MIN_DETECTIONS),
                        help="Minimum tracked frames before a pass can confirm a survivor (default: 3)")
    parser.add_argument("--max-bank", type=float,
                        default=dgeo.get("max_bank_deg", DEFAULT_20M_MAX_BANK_DEG),
                        help="Max roll angle in degrees for valid center tagging (default: 15.0)")
    parser.add_argument("--max-pitch", type=float,
                        default=dgeo.get("max_pitch_deg", DEFAULT_20M_MAX_PITCH_DEG),
                        help="Max pitch angle in degrees for valid center tagging (default: 18.0)")
    parser.add_argument("--center-hysteresis", type=float,
                        default=dgeo.get("center_hysteresis", DEFAULT_20M_CENTER_HYSTERESIS),
                        help="Normalized distance increase above minimum to detect receding (default: 0.06)")
    parser.add_argument("--recede-frames", type=int,
                        default=dgeo.get("recede_frames", DEFAULT_20M_RECEDE_FRAMES),
                        help="Consecutive receding frames after minimum to confirm tag (default: 2)")
    parser.add_argument("--exit-missed-frames", type=int,
                        default=dgeo.get("exit_missed_frames", DEFAULT_20M_EXIT_MISSED_FRAMES),
                        help="Missed frames after leaving view to flush best tag (default: 3)")
    parser.add_argument("--dwell-confirm", type=float,
                        default=dgeo.get("dwell_confirm_s", DEFAULT_20M_DWELL_CONFIRM_S),
                        help="Seconds without center improvement before confirming slow/hover tracks (default: 2.5)")
    parser.add_argument("--center-circle-ratio", type=float,
                        default=dgeo.get("center_circle_ratio", DEFAULT_20M_CENTER_CIRCLE_RATIO),
                        help="Center reticle radius ratio of half-min-frame (0 disables; default: 0.35)")
    parser.add_argument("--center-only", action="store_true",
                        default=bool(dgeo.get("center_only", False)),
                        help="Only consider frames where person falls inside the center circle")

    # Output & IPC options
    parser.add_argument("--headless", action="store_true", default=out.get("headless", True),
                        help="Run without GUI display window")
    parser.add_argument("--gui", dest="headless", action="store_false",
                        help="Show live OpenCV visual display window")
    parser.add_argument("--record", action="store_true", default=out.get("record_video", True),
                        help="Record annotated mission video")
    parser.add_argument("--no-record", dest="record", action="store_false",
                        help="Disable mission video recording")
    parser.add_argument("--out-video", default=out.get("video_filename") or None,
                        help="Output video filename (default: <timestamp>.mp4)")
    parser.add_argument("--standby", action="store_true", default=False,
                        help="Start with camera & detector warm, waiting for UDP/GCS start command")
    parser.add_argument("--ctrl-port", type=int, default=14560,
                        help="Localhost UDP port for remote start/stop/status commands (default: 14560)")

    return parser


def print_active_flags(args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    """Print all active CLI flags and resolved camera settings at launch."""
    cam = cfg.get("camera", {})
    print("\n" + "=" * 78)
    print(" ACTIVE LAUNCH FLAGS & RESOLVED PARAMETERS (DIRECT PIXHAWK GPS)")
    print("=" * 78)
    for key in sorted(vars(args)):
        flag_name = f"--{key.replace('_', '-')}"
        print(f"  {flag_name:<22}: {getattr(args, key)!r}")
    print(f"  {'resolved-size':<22}: {cam.get('width', 1280)}x{cam.get('height', 720)}")
    print(f"  {'exposure-mode':<22}: {cam.get('exposure_mode', 'sport')!r}")
    print("=" * 78, flush=True)


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Merge parsed CLI arguments into the loaded YAML config dictionary."""
    cfg.setdefault("connection", {})["port"] = args.port
    cfg.setdefault("connection", {})["baudrate"] = args.baud

    src = int(args.source) if args.source.isdigit() else args.source
    cam_cfg = cfg.setdefault("camera", {})
    cam_cfg["source"] = src
    cam_cfg["shutter_us"] = args.shutter
    cam_cfg["analogue_gain"] = args.gain
    cam_cfg["invert_vertical"] = args.invert_vertical
    if args.resolution is not None:
        presets = {"720": (1280, 720), "1080": (1920, 1080)}
        res = str(args.resolution).strip().lower()
        if res in presets:
            rw, rh = presets[res]
        elif "x" in res:
            w_s, h_s = res.split("x", 1)
            rw, rh = int(w_s), int(h_s)
        else:
            raise ValueError(f"Invalid --resolution '{args.resolution}'. Use 720, 1080, or WIDTHxHEIGHT.")
        cam_cfg["width"] = rw
        cam_cfg["height"] = rh
    if args.width is not None:
        if args.width <= 0:
            raise ValueError(f"Invalid --width '{args.width}'. Must be > 0.")
        cam_cfg["width"] = args.width
    if args.height is not None:
        if args.height <= 0:
            raise ValueError(f"Invalid --height '{args.height}'. Must be > 0.")
        cam_cfg["height"] = args.height

    cfg.setdefault("direct_flight", {})["default_altitude_agl_m"] = args.alt
    cfg.setdefault("flight", {})["default_speed_mps"] = args.speed

    det_cfg = cfg.setdefault("detection", {})
    det_cfg["backend"] = args.backend
    det_cfg["model_path"] = args.model
    det_cfg["imgsz"] = args.imgsz
    det_cfg["target_fps"] = args.fps
    det_cfg["cpu_threads"] = args.threads
    det_cfg["confidence_threshold"] = args.conf
    if args.max_frames is not None:
        cfg["max_frames"] = args.max_frames

    dgeo_cfg = cfg.setdefault("direct_geotagging", {})
    dgeo_cfg["dedup_radius_m"] = args.dedup
    dgeo_cfg["min_detections_to_confirm"] = args.min_det
    dgeo_cfg["max_bank_deg"] = args.max_bank
    dgeo_cfg["max_pitch_deg"] = args.max_pitch
    dgeo_cfg["center_hysteresis"] = args.center_hysteresis
    dgeo_cfg["recede_frames"] = args.recede_frames
    dgeo_cfg["exit_missed_frames"] = args.exit_missed_frames
    dgeo_cfg["dwell_confirm_s"] = args.dwell_confirm
    dgeo_cfg["center_circle_ratio"] = max(0.0, min(1.0, float(args.center_circle_ratio)))
    dgeo_cfg["center_only"] = bool(args.center_only)

    out_cfg = cfg.setdefault("output", {})
    out_cfg["headless"] = args.headless
    out_cfg["record_video"] = args.record
    if args.out_video:
        out_cfg["video_filename"] = args.out_video
    cfg["standby"] = args.standby
    cfg["ctrl_port"] = args.ctrl_port
    return cfg


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="config/scout_config.yaml")
    pre_args, _ = pre_parser.parse_known_args()

    cfg = load_yaml_config(pre_args.config)
    parser = build_arg_parser(cfg)
    args = parser.parse_args()
    apply_cli_overrides(cfg, args)

    print_active_flags(args, cfg)
    pipeline = PiScoutDirectPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
