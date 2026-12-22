"""
================================================================================
 NIDAR SCOUT DRONE - RASPBERRY PI REAL-TIME EMBEDDED GEOTAGGING RUNNER
================================================================================
Optimized companion computer runner for Raspberry Pi 4 / Pi 5:
- Fully configurable via config/scout_config.yaml or CLI arguments (no hardcoding)
- Supports Direct USB to Cube Orange (/dev/ttyACM0), UART (/dev/serial0), or Auto-detect
- Baudrate variable (default 115200)
- Zero PyTorch overhead: Pure ONNX Runtime person detector (class 0 only)
- Zero camera lag: Threaded frame grabber flushes hardware queues continuously
- Zero telemetry jitter: Background MAVLink thread continuously syncs Pixhawk
- Accurate ray-casting: Computes true ground WGS84 GPS coordinates
- Deduplication: Merges multiple detections into unique survivor targets
- Live output: Streams to terminal, JSON, and CSV for ground control & delivery drones
"""

import os
import sys

# Limit OpenMP/BLAS thread contention on Raspberry Pi before importing cv2/numpy/ncnn/onnxruntime
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
import json
import csv
import signal
import socket
import threading
import traceback
import argparse
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

from src.core.types import Telemetry, Geotag
from src.geometry.camera import CameraModel
from src.geometry.raycast import RayCastEngine
from src.detection.base import BaseDetector
from src.detection.onnx_detector import OnnxPersonDetector
from src.detection.ncnn_detector import NcnnPersonDetector
from src.tracking.tracker import MultiObjectTracker
from src.geotagging.dedup_table import GlobalSurvivorTable, SurvivorTarget
from src.telemetry.mavlink_reader import PixhawkMavlinkReader
from src.telemetry.param_logger import TelemetryParameterLogger
from src.camera.threaded_capture import ThreadedCamera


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
    """Loads default parameters from YAML config file if present."""
    if not os.path.exists(config_path):
        # Fallback to parent path check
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


class PiScoutPipeline:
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

        # Flight settings
        flt = cfg.get("flight", {})
        self.default_alt_agl = float(flt.get("default_altitude_agl_m", 20.0))
        self.default_speed = float(flt.get("default_speed_mps", 5.0))
        self.origin_lat = float(flt.get("origin_lat", 17.385044))
        self.origin_lon = float(flt.get("origin_lon", 78.486671))

        # Camera settings
        cam = cfg.get("camera", {})
        self.camera_source = cam.get("source", 0)
        self.camera_backend = str(cam.get("backend", "auto")).lower()
        self.camera_width = int(cam.get("width", 1280))
        self.camera_height = int(cam.get("height", 720))
        self.camera_tilt_deg = float(cam.get("mount_pitch_deg", -30.0))
        self.camera_roll_deg = float(cam.get("mount_roll_deg", 0.0))
        self.camera_yaw_deg = float(cam.get("mount_yaw_deg", 0.0))
        self.hfov_deg = float(cam.get("hfov_deg", 62.2))
        self.calibration_file = cam.get("calibration_file")
        self.shutter_us = int(cam.get("shutter_us", 0))
        self.exposure_mode = str(cam.get("exposure_mode", "sport"))
        self.analogue_gain = float(cam.get("analogue_gain", 0.0))
        self.capture_latency_s = max(0.0, float(cam.get("capture_latency_s", 0.04)))

        # Detection settings
        det = cfg.get("detection", {})
        self.det_backend = str(det.get("backend", "auto")).lower()
        self.model_path = det.get("model_path", "models/visdrone_yolo11n_640_ncnn_model")
        self.fallback_onnx_path = det.get("fallback_onnx_path", "models/yolo11n_640.onnx")
        self.imgsz = int(det.get("imgsz", 640))
        self.confidence_thresh = float(det.get("confidence_threshold", 0.25))
        self.nms_thresh = float(det.get("nms_threshold", 0.45))
        self.num_threads = int(det.get("cpu_threads", 4))
        self.target_fps = float(det.get("target_fps", 5.5))

        # Geotagging settings
        geo = cfg.get("geotagging", {})
        self.dedup_radius_m = float(geo.get("dedup_radius_m", 12.0))
        self.min_detections = int(geo.get("min_detections_to_confirm", 3))
        self.max_usable_range = float(geo.get("max_usable_range_m", 75.0))
        self.min_grazing_angle_deg = self._resolve_min_grazing_angle(geo)
        self.max_bank_deg = float(geo.get("max_bank_deg", 20.0))
        self.max_pitch_deg = float(geo.get("max_pitch_deg", 25.0))
        self.anchor_mode_cfg = str(geo.get("anchor_mode", "bottom_center")).strip().lower()
        if self.anchor_mode_cfg not in ("bottom_center", "center", "auto"):
            raise ValueError(
                f"geotagging.anchor_mode must be 'bottom_center', 'center', or 'auto', got {self.anchor_mode_cfg!r}"
            )
        self.center_circle_ratio = max(0.0, min(1.0, float(geo.get("center_circle_ratio", 0.35))))
        self.center_only = bool(geo.get("center_only", False))

        # Output settings: each active detection/recording session gets a unique timestamped subfolder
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

        self.running = False
        self.camera: Optional[ThreadedCamera] = None
        self.mavlink: Optional[PixhawkMavlinkReader] = None
        self.detector: Optional[BaseDetector] = None
        self.tracker: Optional[MultiObjectTracker] = None
        self.engine: Optional[RayCastEngine] = None
        self.survivor_table: Optional[GlobalSurvivorTable] = None
        self._valid_geotag_hits: Dict[int, int] = {}
        self.param_logger: Optional[TelemetryParameterLogger] = None
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.raw_video_writer: Optional[cv2.VideoWriter] = None

    def _resolve_min_grazing_angle(self, geo: dict) -> float:
        """Selects min_grazing_angle_deg from explicit override, per-tilt map, or scalar default."""
        if geo.get("min_grazing_angle_override") and geo.get("min_grazing_angle_deg") is not None:
            return float(geo["min_grazing_angle_deg"])
        by_tilt = geo.get("min_grazing_angle_by_tilt")
        if isinstance(by_tilt, dict) and by_tilt:
            for tilt_key, angle in by_tilt.items():
                try:
                    if abs(float(tilt_key) - self.camera_tilt_deg) <= 2.0:
                        return float(angle)
                except (TypeError, ValueError):
                    continue
        raw = geo.get("min_grazing_angle_deg", 20.0)
        if raw is None or str(raw).strip().lower() == "auto":
            if self.camera_tilt_deg <= -75.0:
                return 45.0
            if self.camera_tilt_deg <= -45.0:
                return 30.0
            return 25.0
        return float(raw)

    def _create_detector(self) -> BaseDetector:
        """Creates NCNN detector (primary) with ONNX Runtime fallback."""
        backend = self.det_backend
        if backend == "onnx" or (backend == "auto" and str(self.model_path).lower().endswith(".onnx")):
            print(f"[3/5] Loading ONNX Person Detector: {self.model_path} (threads: {self.num_threads})...")
            return OnnxPersonDetector(
                model_path=self.model_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                num_threads=self.num_threads,
            )

        if backend == "ncnn":
            print(f"[3/5] Loading NCNN Person Detector: {self.model_path} (imgsz: {self.imgsz}, threads: {self.num_threads})...")
            return NcnnPersonDetector(
                model_path=self.model_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                imgsz=self.imgsz,
                num_threads=self.num_threads,
            )

        # Auto: prefer NCNN, fall back to ONNX Runtime
        try:
            print(f"[3/5] Loading NCNN Person Detector: {self.model_path} (imgsz: {self.imgsz}, threads: {self.num_threads})...")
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

    @property
    def _anchor_mode(self) -> str:
        if self.anchor_mode_cfg == "auto":
            return "center" if self.camera_tilt_deg <= -75.0 else "bottom_center"
        return self.anchor_mode_cfg

    def initialize(self):
        print("\n" + "=" * 78)
        print(" INITIALIZING PI SCOUT EMBEDDED PIPELINE")
        print("=" * 78)

        # 1. Start Threaded Camera Grabber
        print(f"[1/5] Initializing Camera Stream from source: {self.camera_source} (backend: {self.camera_backend})...")
        self.camera = ThreadedCamera(
            source=self.camera_source,
            width=self.camera_width,
            height=self.camera_height,
            target_fps=self.target_fps,
            shutter_us=self.shutter_us,
            exposure_mode=self.exposure_mode,
            analogue_gain=self.analogue_gain,
            backend=self.camera_backend,
        )
        self.camera.start()
        
        # Camera sensor warm-up (wait up to 2.5s for first valid frame)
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
        print(f"[2/5] Initializing MAVLink connection ({self.mavlink_port} @ {self.mavlink_baud} baud)...")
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

        # 3. Load Person Detector (NCNN primary, ONNX fallback)
        self.detector = self._create_detector()

        # 4. Geometry & Ray-Cast Engine
        if self.calibration_file:
            cal_path = self.calibration_file
            if not os.path.isabs(cal_path) and not os.path.exists(cal_path):
                cal_path = os.path.join(os.path.dirname(__file__), cal_path)
            print(f"[4/5] Initializing Ray-Cast Engine from calibration: {cal_path} (Cam Tilt: {self.camera_tilt_deg}°)...")
            cam_model = CameraModel.from_calibration_file(cal_path, width=width, height=height)
        else:
            print(f"[4/5] Initializing Ray-Cast Engine (FOV: {self.hfov_deg}°, Cam Tilt: {self.camera_tilt_deg}°, Min Grazing: {self.min_grazing_angle_deg}°)...")
            cam_model = CameraModel(width=width, height=height, hfov_deg=self.hfov_deg)
        self.engine = RayCastEngine(
            camera=cam_model,
            mount_pitch_deg=self.camera_tilt_deg,
            mount_roll_deg=self.camera_roll_deg,
            mount_yaw_deg=self.camera_yaw_deg,
            max_usable_range_m=self.max_usable_range,
            min_grazing_angle_deg=self.min_grazing_angle_deg,
        )

        # 5. Tracker & Deduplication Table
        print(f"[5/5] Initializing Tracker ({self._anchor_mode}) & Survivor Dedup Table (Radius: {self.dedup_radius_m}m)...")
        self.tracker = MultiObjectTracker(
            iou_threshold=0.25,
            min_hits_to_confirm=self.min_detections,
            anchor_mode=self._anchor_mode,
        )
        self.survivor_table = GlobalSurvivorTable(
            dedup_radius_m=self.dedup_radius_m,
            min_detections_to_confirm=self.min_detections,
        )

        # Start local UDP control server for GCS / Autonomy FSM triggers
        self._start_ctrl_server()

        if self.detecting:
            self._start_session()
        else:
            print("      [STANDBY] Camera & ONNX model warm. Waiting for START command (GCS or Mission)...")

        print("=" * 78)
        print(" SCOUT PIPELINE ONLINE & READY FOR FLIGHT")
        print("=" * 78 + "\n")

    def _start_session(self) -> None:
        """Opens a new timestamped output folder + VideoWriter and enables detection."""
        with self._ctrl_lock:
            if self.video_writer is not None:
                self.detecting = True
                return
            run_timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            self.output_dir = os.path.join(self.base_output_dir, run_timestamp)
            os.makedirs(self.output_dir, exist_ok=True)
            self.live_json_path = os.path.join(self.output_dir, self.live_json_filename_cfg or f"{run_timestamp}.json")
            self.live_csv_path = os.path.join(self.output_dir, self.live_csv_filename_cfg or f"{run_timestamp}.csv")
            video_name = self.video_filename_cfg or f"{run_timestamp}{self.video_extension}"
            self.video_out_path = os.path.join(self.output_dir, video_name)
            raw_stem, raw_ext = os.path.splitext(video_name)
            self.raw_video_out_path = os.path.join(self.output_dir, f"{raw_stem}_raw{raw_ext}")

            self.tracker = MultiObjectTracker(
                iou_threshold=0.25,
                min_hits_to_confirm=self.min_detections,
                anchor_mode=self._anchor_mode,
            )
            self.survivor_table = GlobalSurvivorTable(
                dedup_radius_m=self.dedup_radius_m,
                min_detections_to_confirm=self.min_detections,
            )
            self._valid_geotag_hits.clear()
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
                print(f"[Vision] Detection started (video recording disabled)", flush=True)
            self.detecting = True

    def _open_video_writer(self, out_path: Optional[str] = None) -> Optional[cv2.VideoWriter]:
        """Opens standard MP4 VideoWriter."""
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

    def _stop_session(self) -> None:
        """Pauses detection, exports final JSON/CSV, and finalizes the .mp4 file."""
        with self._ctrl_lock:
            was_detecting = self.detecting
            self.detecting = False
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
        """Listens on localhost UDP for start/stop/status commands from autonomy FSM."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("127.0.0.1", self.ctrl_port))
            sock.settimeout(0.5)
            self._ctrl_sock = sock
        except Exception as e:
            print(f"[Vision] Warning: could not bind control port 127.0.0.1:{self.ctrl_port}: {e}")
            return

        def _loop():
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
                confirmed = []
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

        threading.Thread(target=_loop, daemon=True, name="Vision-Ctrl").start()
        print(f"      Control IPC listening on udp:127.0.0.1:{self.ctrl_port}")

    def run(self):
        def _handle_sigterm(signum, frame):
            _safe_print("\n[!] SIGTERM received, shutting down cleanly...")
            self.running = False

        def _handle_sigint(signum, frame):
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
                has_frame, frame, raw_idx, f_time = self.camera.read_latest()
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
                        cv2.imshow("NIDAR Pi Scout Live", frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    time.sleep(0.08)
                    continue

                frame_count += 1
                try:
                    timestamp = f_time - t_start
                    frame_timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

                    # 2. Fetch Pixhawk Telemetry synced to frame capture timestamp (compensating capture latency)
                    telem = self.mavlink.get_telemetry_at(f_time - self.capture_latency_s)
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

                    # 3. Detect Persons
                    detections = self.detector.detect(frame, frame_idx=frame_count, timestamp=timestamp)
                    fh, fw = frame.shape[:2]
                    self._frame_width = fw
                    self._frame_height = fh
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
                        in_c = ((cx_px - half_w) ** 2 + (cy_px - half_h) ** 2) <= (circle_r_px ** 2) if circle_r_px > 0 else True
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
                    with self._latest_det_lock:
                        self._latest_detections = det_snapshot
                        self._latest_det_ts = time.monotonic()
                        self._det_frame_seq = frame_count

                    # 4. Multi-Object Tracking across consecutive frames
                    active_tracks = self.tracker.update(detections, frame_count)
                    if self._valid_geotag_hits:
                        live_tids = self.tracker.active_tracks
                        for stale_tid in [tid for tid in self._valid_geotag_hits if tid not in live_tids]:
                            del self._valid_geotag_hits[stale_tid]

                    # 5. Ray-Casting & Spatial Deduplication (skip during steep banked turns or live GPS loss)
                    confirmed_in_frame = []
                    live_telem_lost = bool(self.mavlink and self.mavlink.is_connected and telem.using_defaults)
                    attitude_stable = (
                        abs(telem.roll_deg) <= self.max_bank_deg
                        and abs(telem.pitch_deg) <= self.max_pitch_deg
                    )
                    if attitude_stable and not live_telem_lost:
                        for track in active_tracks:
                            if self.center_only and circle_r_px > 0:
                                dx = track.smooth_u - half_w
                                dy = track.smooth_v - half_h
                                if (dx * dx + dy * dy) > (circle_r_px * circle_r_px):
                                    continue
                            geotag = self.engine.pixel_to_geotag(
                                track.smooth_u,
                                track.smooth_v,
                                telem,
                                custom_mount_pitch_deg=self.camera_tilt_deg,
                            )
                            if geotag:
                                valid_hits = self._valid_geotag_hits.get(track.track_id, 0) + 1
                                self._valid_geotag_hits[track.track_id] = valid_hits
                                det_conf = track.history[-1].bbox.confidence if track.history else geotag.confidence
                                survivor = self.survivor_table.process_geotag(
                                    geotag,
                                    timestamp,
                                    track.track_id,
                                    valid_hits,
                                    frame_idx=frame_count,
                                    telemetry=telem,
                                    image_timestamp_utc=frame_timestamp_utc,
                                    detection_confidence=det_conf,
                                )
                                confirmed_in_frame.append((track, geotag, survivor))

                    # 6. Check for newly confirmed survivors and broadcast (throttled updates)
                    confirmed_survivors = self.survivor_table.get_confirmed_survivors()
                    if len(confirmed_survivors) > last_survivor_count:
                        new_count = len(confirmed_survivors) - last_survivor_count
                        for c in confirmed_survivors[-new_count:]:
                            print(
                                f"\033[92m[SURVIVOR CONFIRMED] ID: #{c.survivor_id:02d} | "
                                f"GPS: ({c.latitude:.7f}, {c.longitude:.7f}) | "
                                f"Conf: {c.confidence:.2f} | Detections: {c.detection_count} | "
                                f"Defaults: {c.using_defaults}\033[0m"
                            )
                        last_survivor_count = len(confirmed_survivors)
                        self._export_live_survivors(confirmed_survivors)
                        self._last_export_time = time.monotonic()
                    elif confirmed_survivors and (time.monotonic() - self._last_export_time) >= self.update_interval_s:
                        self._export_live_survivors(confirmed_survivors)
                        self._last_export_time = time.monotonic()

                    # 7. Render Visualization / Video Recording
                    with self._ctrl_lock:
                        if self.detecting and (self.save_video or not self.headless):
                            if self.raw_video_writer:
                                self.raw_video_writer.write(frame)

                            self._annotate_frame(frame, detections, confirmed_in_frame, telem, timestamp, len(confirmed_survivors))

                            if self.video_writer:
                                self.video_writer.write(frame)

                            if not self.headless:
                                try:
                                    cv2.imshow("NIDAR Pi Scout Live", frame)
                                    if cv2.waitKey(1) & 0xFF == ord('q'):
                                        break
                                except cv2.error as exc:
                                    print(f"[WARN] OpenCV GUI unavailable ({exc}); switching to headless mode.")
                                    self.headless = True
                except Exception as exc:
                    print(f"[ERROR] Frame {frame_count} failed ({type(exc).__name__}: {exc})", flush=True)
                    traceback.print_exc()
                    time.sleep(0.05)
                    continue

                # 8. Adaptive CPU Throttling (Preserve Pi Thermals on live camera)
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

    def _export_live_survivors(self, survivors: List[SurvivorTarget]):
        """Exports real-time JSON and CSV for delivery drones & ground control station."""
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
                "detections": s.detection_records,
            }
            for s in survivors
        ]
        temp_json = self.live_json_path + ".tmp"
        with open(temp_json, "w") as f:
            json.dump({"survivors": data, "timestamp": time.time()}, f, indent=2)
        os.replace(temp_json, self.live_json_path)

        temp_csv = self.live_csv_path + ".tmp"
        with open(temp_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id", "latitude", "longitude", "confidence", "detections",
                "first_seen", "last_seen", "using_defaults",
            ])
            for s in survivors:
                writer.writerow([
                    s.survivor_id,
                    f"{s.latitude:.7f}",
                    f"{s.longitude:.7f}",
                    f"{s.confidence:.2f}",
                    s.detection_count,
                    f"{s.first_detected_ts:.2f}",
                    f"{s.last_detected_ts:.2f}",
                    s.using_defaults,
                ])
        os.replace(temp_csv, self.live_csv_path)

    def _annotate_frame(self, frame, detections, confirmed_geotags, telem, timestamp, survivor_count):
        h, w = frame.shape[:2]
        # Top HUD bar
        cv2.rectangle(frame, (0, 0), (w, 36), (20, 25, 35), -1)
        telem_tag = "DEFAULT/SIM" if telem.using_defaults else "LIVE"
        hud_color = (0, 80, 255) if telem.using_defaults else (50, 240, 240)
        hud_str = (
            f"NIDAR SCOUT [{telem_tag}] | T: {timestamp:05.1f}s | "
            f"GPS: ({telem.latitude:.6f}, {telem.longitude:.6f}) | "
            f"ALT: {telem.altitude_agl:.1f}m ({telem.altitude_source}) | "
            f"SURVIVORS: {survivor_count}"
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

        for track, geotag, survivor in confirmed_geotags:
            u, v = int(track.smooth_u), int(track.smooth_v)
            cv2.circle(frame, (u, v), 5, (0, 0, 255), -1)
            sid = f"Survivor #{survivor.survivor_id}" if survivor else f"Track #{track.track_id}"
            label = f"{sid} ({geotag.latitude:.6f}, {geotag.longitude:.6f})"
            cv2.putText(frame, label, (u - 10, v + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 50), 1)

    def shutdown(self):
        self._shutting_down = True
        _safe_print("\n" + "=" * 78)
        _safe_print(" SHUTTING DOWN PI SCOUT PIPELINE")
        _safe_print("=" * 78)

        # 1. Close UDP control server so no new session starts during teardown
        if self._ctrl_sock:
            try:
                self._ctrl_sock.close()
            except Exception:
                pass
            self._ctrl_sock = None

        # 2. Finalize VideoWriters and output files FIRST so camera/MAVLink teardown
        #    delays or errors can never leave an unfinalized/corrupted MP4.
        confirmed = []
        with self._ctrl_lock:
            self.detecting = False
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

        # 3. Stop camera, MAVLink reader, and any OpenCV GUI windows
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
            _safe_print(
                f"   Survivor #{s.survivor_id:02d}: "
                f"Lat={s.latitude:.7f}, Lon={s.longitude:.7f} | "
                f"Confidence={s.confidence:.2f} | Frames={s.detection_count}"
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
    cam = defaults.get("camera", {})
    det = defaults.get("detection", {})
    geo = defaults.get("geotagging", {})
    out = defaults.get("output", {})

    parser = argparse.ArgumentParser(description="NIDAR Scout Drone Embedded Runner")
    parser.add_argument("--config", default="config/scout_config.yaml", help="Path to YAML configuration file")

    # Connection overrides
    parser.add_argument("--port", default=conn.get("port", "/dev/ttyACM0"),
                        help="MAVLink port (/dev/ttyACM0, /dev/serial0, /dev/ttyUSB0, COMx, or auto)")
    parser.add_argument("--baud", type=int, default=conn.get("baudrate", 115200),
                        help="MAVLink baud rate (default: 115200)")

    # Camera overrides
    parser.add_argument("--source", default=str(cam.get("source", 0)),
                        help="Camera index (0, 1), /dev/video0, or video file path (.mp4)")
    parser.add_argument("--tilt", type=float, default=cam.get("mount_pitch_deg", -30.0),
                        help="Camera mount tilt angle below horizon in degrees (e.g. -30.0)")
    parser.add_argument("--hfov", type=float, default=cam.get("hfov_deg", 62.2),
                        help="Camera horizontal FOV in degrees (IMX219 standard: 62.2, wide: 120.0)")
    parser.add_argument("--shutter", type=int, default=cam.get("shutter_us", 0),
                        help="CSI camera shutter speed in microseconds (0 = auto-sport, e.g. 2000 = 1/500s)")
    parser.add_argument("--gain", type=float, default=cam.get("analogue_gain", 0.0),
                        help="Analogue gain when using fixed --shutter > 0 (0.0 = default 4.0x)")

    # Flight overrides
    parser.add_argument("--alt", type=float, default=flt.get("default_altitude_agl_m", 20.0),
                        help="Default fallback altitude AGL in meters")
    parser.add_argument("--speed", type=float, default=flt.get("default_speed_mps", 5.0),
                        help="Default fallback flight speed in m/s")

    # Detection & performance overrides
    parser.add_argument("--backend", default=det.get("backend", "auto"),
                        choices=["auto", "ncnn", "onnx"],
                        help="Detection backend: auto (NCNN primary, ONNX fallback), ncnn, or onnx")
    parser.add_argument("--model", default=det.get("model_path", "models/visdrone_yolo11n_640_ncnn_model"),
                        help="Path to NCNN model directory or ONNX model")
    parser.add_argument("--imgsz", type=int, default=det.get("imgsz", 640),
                        help="Square inference input size for NCNN (multiple of 32)")
    parser.add_argument("--fps", type=float, default=det.get("target_fps", 5.5),
                        help="Target inference processing FPS to protect Pi thermals")
    parser.add_argument("--threads", type=int, default=det.get("cpu_threads", 4),
                        help="CPU threads for ONNX runtime (default: 4)")
    parser.add_argument("--conf", type=float, default=det.get("confidence_threshold", 0.25),
                        help="YOLO person confidence threshold (default: 0.25)")
    parser.add_argument("--calibration", default=cam.get("calibration_file"),
                        help="Optional YAML camera calibration file with K and D")
    parser.add_argument("--width", type=int, default=None,
                        help="Override camera capture width in pixels (e.g. 1280)")
    parser.add_argument("--height", type=int, default=None,
                        help="Override camera capture height in pixels (e.g. 720)")
    parser.add_argument("--resolution", default=None,
                        help="Override camera resolution (e.g. 720, 1080, or WIDTHxHEIGHT)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Stop after processing this many frames")

    # Geotagging & Dedup overrides
    parser.add_argument("--dedup", "--dedup-radius", dest="dedup", type=float,
                        default=geo.get("dedup_radius_m", 12.0),
                        help="Survivor deduplication cluster radius in meters")
    parser.add_argument("--min-det", type=int, default=geo.get("min_detections_to_confirm", 3),
                        help="Consecutive detections needed to confirm survivor")
    parser.add_argument("--min-grazing-angle", type=float, default=None,
                        help="Minimum ray grazing angle in degrees (overrides YAML min_grazing_angle_deg and per-tilt map)")
    parser.add_argument("--center-circle-ratio", type=float,
                        default=geo.get("center_circle_ratio", 0.35),
                        help="Center target circle radius ratio of half-min-frame (0 disables)")
    parser.add_argument("--center-only", action="store_true",
                        default=bool(geo.get("center_only", False)),
                        help="Only confirm survivors whose anchor falls inside the center circle")

    # Output options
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
                        help="Start with camera & ONNX model warm, waiting for UDP/GCS start command")
    parser.add_argument("--ctrl-port", type=int, default=14560,
                        help="Localhost UDP port for remote start/stop commands (default: 14560)")

    return parser


def print_active_flags(args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    """Print all active CLI flags and resolved camera settings at launch."""
    cam = cfg.get("camera", {})
    print("\n" + "=" * 78)
    print(" ACTIVE LAUNCH FLAGS & RESOLVED PARAMETERS")
    print("=" * 78)
    for key in sorted(vars(args)):
        flag_name = f"--{key.replace('_', '-')}"
        print(f"  {flag_name:<20}: {getattr(args, key)!r}")
    print(f"  {'resolved-size':<20}: {cam.get('width', 1280)}x{cam.get('height', 720)}")
    print(f"  {'exposure-mode':<20}: {cam.get('exposure_mode', 'sport')!r}")
    print("=" * 78, flush=True)


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Merge parsed CLI arguments into the loaded YAML config dictionary."""
    cfg.setdefault("connection", {})["port"] = args.port
    cfg.setdefault("connection", {})["baudrate"] = args.baud

    src = int(args.source) if args.source.isdigit() else args.source
    cam_cfg = cfg.setdefault("camera", {})
    cam_cfg["source"] = src
    cam_cfg["mount_pitch_deg"] = args.tilt
    cam_cfg["hfov_deg"] = args.hfov
    cam_cfg["shutter_us"] = args.shutter
    cam_cfg["analogue_gain"] = args.gain
    if args.calibration is not None:
        cam_cfg["calibration_file"] = args.calibration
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

    cfg.setdefault("flight", {})["default_altitude_agl_m"] = args.alt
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

    geo_cfg = cfg.setdefault("geotagging", {})
    geo_cfg["dedup_radius_m"] = args.dedup
    geo_cfg["min_detections_to_confirm"] = args.min_det
    if args.min_grazing_angle is not None:
        if not (0.0 <= args.min_grazing_angle <= 90.0):
            raise ValueError(
                f"Invalid --min-grazing-angle '{args.min_grazing_angle}'. Must be between 0 and 90 degrees."
            )
        geo_cfg["min_grazing_angle_deg"] = args.min_grazing_angle
        geo_cfg["min_grazing_angle_override"] = True
    geo_cfg["center_circle_ratio"] = max(0.0, min(1.0, float(args.center_circle_ratio)))
    geo_cfg["center_only"] = bool(args.center_only)

    out_cfg = cfg.setdefault("output", {})
    out_cfg["headless"] = args.headless
    out_cfg["record_video"] = args.record
    if args.out_video:
        out_cfg["video_filename"] = args.out_video
    cfg["standby"] = args.standby
    cfg["ctrl_port"] = args.ctrl_port
    return cfg


def main():
    # 1. First parse --config if specified
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="config/scout_config.yaml")
    pre_args, _ = pre_parser.parse_known_args()

    # 2. Load YAML configuration
    cfg = load_yaml_config(pre_args.config)

    # 3. Parse all CLI flags (defaults populated from YAML)
    parser = build_arg_parser(cfg)
    args = parser.parse_args()

    # 4. Merge CLI overrides into cfg dict
    apply_cli_overrides(cfg, args)

    # 5. Print active flags and run pipeline
    print_active_flags(args, cfg)
    pipeline = PiScoutPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
