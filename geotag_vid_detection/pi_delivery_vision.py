#!/usr/bin/env python3
"""Lightweight Payload Delivery Vision Runner (No Raycasting / No MAVLink).

Minimal embedded vision loop built specifically for Sequence 2 (payload_delivery.py):
  - Threaded zero-lag camera capture (Picamera2 / OpenCV / video file)
  - NCNN YOLO person detector (primary) with ONNX Runtime fallback
  - Localhost UDP control & live bounding-box server (127.0.0.1:14560)
    compatible with payload_delivery.py and pi_cmd_bridge.py
  - No raycasting, no camera-angle math, no tracker, no dedup table, no MAVLink
  - Saves annotated (<timestamp>.mp4) and raw (<timestamp>_raw.mp4) recordings
    inside output/YYYY-MM-DD_HH-MM-SS/ (same convention as pi_scout_runner.py)
  - Crosshair overlay at frame center (0.5, 0.5), head-anchor marker, tolerance
    box, and connecting vector so you can visually verify centering
  - Optional --gui mode for live preview window (with safe headless fallback)
"""

from __future__ import annotations

import os
import sys

# Limit OpenMP/BLAS thread contention on Raspberry Pi before importing cv2/numpy/ncnn/onnxruntime
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import signal
import socket
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from src.camera.threaded_capture import ThreadedCamera
from src.core.types import Detection
from src.detection.base import BaseDetector
from src.detection.ncnn_detector import NcnnPersonDetector
from src.detection.onnx_detector import OnnxPersonDetector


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
    """Load optional camera/detection/output defaults from YAML config."""
    if not os.path.exists(config_path):
        alt_path = os.path.join(SCRIPT_DIR, config_path)
        if os.path.exists(alt_path):
            config_path = alt_path
        else:
            return {}
    try:
        import yaml

        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"[Config] Warning: Could not parse {config_path}: {exc}")
        return {}


def compute_head_error(
    det_norm: Dict[str, Any],
    head_y_ratio: float,
    center_tol: float,
    center_norm: Tuple[float, float] = (0.5, 0.5),
) -> Dict[str, Any]:
    """Compute head anchor and normalized offset from center_norm (default (0.5, 0.5)).

    err_x, err_y in [-1..+1] (+x right, +y down) relative to center_norm.
    """
    xmin = float(det_norm.get("xmin", 0.5))
    xmax = float(det_norm.get("xmax", 0.5))
    ymin = float(det_norm.get("ymin", 0.5))
    ymax = float(det_norm.get("ymax", 0.5))
    ratio = max(0.0, min(1.0, float(head_y_ratio)))
    cx, cy = float(center_norm[0]), float(center_norm[1])

    ax = 0.5 * (xmin + xmax)
    ay = ymin + ratio * max(0.0, ymax - ymin)
    ex = (ax - cx) * 2.0
    ey = (ay - cy) * 2.0
    dist = math.hypot(ax - cx, ay - cy)
    aligned = abs(ex) <= center_tol and abs(ey) <= center_tol
    return {
        "anchor_x": ax,
        "anchor_y": ay,
        "err_x": ex,
        "err_y": ey,
        "dist": dist,
        "aligned": aligned,
    }


def select_primary_detection(
    det_snapshot: List[Dict[str, Any]],
    head_y_ratio: float,
    center_tol: float,
    center_norm: Tuple[float, float] = (0.5, 0.5),
) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    """Pick the detection whose head anchor is closest to center_norm (dynamic nadir or (0.5, 0.5))."""
    best_idx: Optional[int] = None
    best_info: Optional[Dict[str, Any]] = None
    best_dist = float("inf")
    for idx, d in enumerate(det_snapshot):
        info = compute_head_error(
            d,
            head_y_ratio=head_y_ratio,
            center_tol=center_tol,
            center_norm=center_norm,
        )
        if info["dist"] < best_dist:
            best_dist = info["dist"]
            best_idx = idx
            best_info = info
    return best_idx, best_info


def draw_delivery_overlay(
    frame,
    det_snapshot: List[Dict[str, Any]],
    head_y_ratio: float,
    center_tol: float,
    fps: float,
    inf_ms: float,
    recording: bool,
    standby: bool = False,
    overlay: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Draw crosshair (dynamic true-nadir when overlay provided, else (0.5, 0.5)), drop circle, head anchor & vector."""
    h, w = frame.shape[:2]
    opt_cx, opt_cy = w // 2, h // 2
    use_dyn = (
        overlay is not None
        and overlay.get("nadir_x") is not None
        and overlay.get("nadir_y") is not None
    )
    if use_dyn:
        nadir_norm = (float(overlay["nadir_x"]), float(overlay["nadir_y"]))
        cx = int(round(nadir_norm[0] * w))
        cy = int(round(nadir_norm[1] * h))
        cx_draw = max(4, min(w - 5, cx))
        cy_draw = max(38, min(h - 5, cy))
    else:
        nadir_norm = (0.5, 0.5)
        cx, cy = opt_cx, opt_cy
        cx_draw, cy_draw = cx, cy

    primary_idx, primary_info = (
        select_primary_detection(det_snapshot, head_y_ratio, center_tol, center_norm=nadir_norm)
        if (det_snapshot and not standby)
        else (None, None)
    )
    aligned = bool(overlay.get("locked", False)) if use_dyn else bool(primary_info and primary_info["aligned"])

    # Color palette (BGR)
    crosshair_col = (0, 230, 0) if aligned else (0, 220, 255)
    tol_col = (0, 230, 0) if aligned else (200, 200, 0)

    # 1. Drop circle (attitude-compensated metric radius) or fallback tolerance box
    if use_dyn:
        # Subtle static optical center marker + shift vector so tilt compensation is visible
        cv2.line(frame, (opt_cx - 7, opt_cy), (opt_cx + 7, opt_cy), (120, 120, 120), 1)
        cv2.line(frame, (opt_cx, opt_cy - 7), (opt_cx, opt_cy + 7), (120, 120, 120), 1)
        cv2.putText(frame, "OPT", (opt_cx + 6, opt_cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 140, 140), 1, cv2.LINE_AA)
        cv2.line(frame, (opt_cx, opt_cy), (cx_draw, cy_draw), (160, 160, 160), 1, cv2.LINE_AA)
        circle_r_norm = float(overlay.get("circle_r_norm", 0.0) or 0.0)
        if circle_r_norm > 0.0:
            r_px = max(8, int(round(circle_r_norm * w)))
            cv2.circle(frame, (cx, cy), r_px, tol_col, 2 if aligned else 1, cv2.LINE_AA)
    elif center_tol > 0:
        half_tx = max(6, int(round((center_tol * 0.5) * w)))
        half_ty = max(6, int(round((center_tol * 0.5) * h)))
        cv2.rectangle(
            frame,
            (cx - half_tx, cy - half_ty),
            (cx + half_tx, cy + half_ty),
            tol_col,
            2 if aligned else 1,
            cv2.LINE_AA,
        )

    # 2. Subtle guide axes + crisp crosshair (true nadir or optical center)
    cv2.line(frame, (cx_draw, 36), (cx_draw, h), (70, 70, 70), 1)
    cv2.line(frame, (0, cy_draw), (w, cy_draw), (70, 70, 70), 1)
    arm = max(18, min(w, h) // 24)
    cv2.line(frame, (cx_draw - arm, cy_draw), (cx_draw + arm, cy_draw), crosshair_col, 2, cv2.LINE_AA)
    cv2.line(frame, (cx_draw, cy_draw - arm), (cx_draw, cy_draw + arm), crosshair_col, 2, cv2.LINE_AA)
    cv2.circle(frame, (cx_draw, cy_draw), 5, crosshair_col, 1, cv2.LINE_AA)
    cv2.circle(frame, (cx_draw, cy_draw), 2, crosshair_col, -1, cv2.LINE_AA)
    label_txt = "NADIR" if use_dyn else "(0.5, 0.5)"
    cv2.putText(
        frame,
        label_txt,
        (min(w - 60, cx_draw + 8), min(h - 8, cy_draw + 16)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        crosshair_col,
        1,
        cv2.LINE_AA,
    )

    # 3. Person bounding boxes & head anchors
    if not standby:
        for idx, d in enumerate(det_snapshot):
            x1 = int(round(float(d["xmin"]) * w))
            y1 = int(round(float(d["ymin"]) * h))
            x2 = int(round(float(d["xmax"]) * w))
            y2 = int(round(float(d["ymax"]) * h))
            conf = float(d.get("conf", 0.0))

            if idx == primary_idx and primary_info is not None:
                box_col = (0, 230, 0) if aligned else (0, 165, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 2)
                cv2.putText(
                    frame,
                    f"TARGET {conf:.2f}",
                    (x1, max(52, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_col,
                    2,
                    cv2.LINE_AA,
                )

                ax_px = int(round(primary_info["anchor_x"] * w))
                ay_px = int(round(primary_info["anchor_y"] * h))
                # Vector from head anchor to true-nadir crosshair (direction drone needs to align)
                cv2.arrowedLine(
                    frame,
                    (ax_px, ay_px),
                    (cx_draw, cy_draw),
                    box_col,
                    2,
                    cv2.LINE_AA,
                    tipLength=0.18,
                )
                cv2.circle(frame, (ax_px, ay_px), 7, (0, 0, 255) if not aligned else (0, 255, 0), -1, cv2.LINE_AA)
                cv2.circle(frame, (ax_px, ay_px), 8, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    f"HEAD ({primary_info['err_x']:+.2f}, {primary_info['err_y']:+.2f})",
                    (ax_px + 10, max(54, ay_px - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    box_col,
                    1,
                    cv2.LINE_AA,
                )
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
                cv2.putText(
                    frame,
                    f"person {conf:.2f}",
                    (x1, max(52, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (190, 190, 190),
                    1,
                    cv2.LINE_AA,
                )

    # 4. Top HUD bar
    cv2.rectangle(frame, (0, 0), (w, 34), (20, 25, 35), -1)
    if standby:
        state_txt = "STANDBY - WAITING FOR START"
        state_col = (0, 215, 255)
    elif use_dyn:
        phase = str(overlay.get("phase", "CENTER"))
        d_m = overlay.get("dist_m")
        d_txt = f"r={d_m:.2f}m" if d_m is not None else "r=--"
        r_d = float(overlay.get("roll_deg", 0.0))
        p_d = float(overlay.get("pitch_deg", 0.0))
        lvl = "LVL" if overlay.get("level_ok") else "TILT"
        stl = "HOLD" if overlay.get("settled_ok") else "MOV"
        alt_src = overlay.get("alt_src")
        src_tag = f" {alt_src}" if alt_src else ""
        rate_tag = ""
        if "rate_ok" in overlay:
            rate_tag = "/STBL" if overlay.get("rate_ok") else "/RATE"
        state_txt = f"{phase} {d_txt}{src_tag} R={r_d:+.1f} P={p_d:+.1f} [{lvl}{rate_tag}/{stl}]"
        state_col = (0, 235, 0) if aligned else (0, 165, 255)
    elif primary_info is None:
        state_txt = "NO TARGET"
        state_col = (180, 180, 180)
    elif aligned:
        state_txt = f"ALIGNED err=({primary_info['err_x']:+.2f},{primary_info['err_y']:+.2f})"
        state_col = (0, 235, 0)
    else:
        state_txt = f"ADJUSTING err=({primary_info['err_x']:+.2f},{primary_info['err_y']:+.2f})"
        state_col = (0, 165, 255)

    rec_tag = "REC" if recording else "NO-REC"
    hud = (
        f"DELIVERY VISION | {state_txt} | "
        f"{fps:.1f} FPS ({inf_ms:.0f}ms) | head_y={head_y_ratio:.2f} | {rec_tag}"
    )
    cv2.putText(frame, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, state_col, 2, cv2.LINE_AA)
    return primary_info, aligned


class DeliveryVisionPipeline:
    """Simple camera + YOLO person detector + UDP bbox server + crosshair video recorder."""

    WINDOW_NAME = "SARX Delivery Vision"

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

        cam = cfg.get("camera", {})
        self.camera_source = cam.get("source", 0)
        self.camera_backend = str(cam.get("backend", "auto")).lower()
        self.camera_width = int(cam.get("width", 1280))
        self.camera_height = int(cam.get("height", 720))
        self.shutter_us = int(cam.get("shutter_us", 0))
        self.exposure_mode = str(cam.get("exposure_mode", "sport"))
        self.analogue_gain = float(cam.get("analogue_gain", 0.0))
        self.invert_vertical = bool(cam.get("invert_vertical", False))

        det = cfg.get("detection", {})
        self.det_backend = str(det.get("backend", "auto")).lower()
        self.model_path = det.get("model_path", "models/visdrone_yolo11n_640_ncnn_model")
        self.fallback_onnx_path = det.get("fallback_onnx_path", "models/yolo11n_640.onnx")
        self.imgsz = int(det.get("imgsz", 640))
        self.confidence_thresh = float(det.get("confidence_threshold", 0.25))
        self.nms_thresh = float(det.get("nms_threshold", 0.45))
        self.num_threads = int(det.get("cpu_threads", 4))
        self.target_fps = float(det.get("target_fps", 6.0))

        # Delivery visual overlay settings (matches payload_delivery.py defaults)
        self.head_y_ratio = max(0.0, min(1.0, float(cfg.get("head_y_ratio", 0.5))))
        self.center_tol = max(0.0, min(1.0, float(cfg.get("center_tol", 0.12))))

        out = cfg.get("output", {})
        self.base_output_dir = out.get("directory", "output")
        self.headless = bool(out.get("headless", True))
        if not self.headless and not _has_display():
            print("[WARN] No display detected; forcing headless mode.")
            self.headless = True
        self.save_video = bool(out.get("record_video", True))
        self.video_filename_cfg = out.get("video_filename") or ""
        self.video_codec = str(out.get("video_codec", "mp4v")).strip() or "mp4v"
        ext = str(out.get("video_extension", ".mp4")).strip() or ".mp4"
        self.video_extension = ext if ext.startswith(".") else f".{ext}"

        self.output_dir = self.base_output_dir
        self.video_out_path = ""
        self.raw_video_out_path = ""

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
        self._overlay_lock = threading.Lock()
        self._latest_overlay: Optional[Dict[str, Any]] = None
        self._latest_overlay_ts: float = 0.0

        self.running = False
        self.camera: Optional[ThreadedCamera] = None
        self.detector: Optional[BaseDetector] = None
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.raw_video_writer: Optional[cv2.VideoWriter] = None

    def _create_detector(self) -> BaseDetector:
        backend = self.det_backend
        if backend == "onnx" or (backend == "auto" and str(self.model_path).lower().endswith(".onnx")):
            print(f"[2/2] Loading ONNX Person Detector: {self.model_path} (threads: {self.num_threads})...")
            return OnnxPersonDetector(
                model_path=self.model_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                num_threads=self.num_threads,
            )

        if backend == "ncnn":
            print(f"[2/2] Loading NCNN Person Detector: {self.model_path} (imgsz: {self.imgsz}, threads: {self.num_threads})...")
            return NcnnPersonDetector(
                model_path=self.model_path,
                confidence_threshold=self.confidence_thresh,
                nms_threshold=self.nms_thresh,
                imgsz=self.imgsz,
                num_threads=self.num_threads,
            )

        try:
            print(f"[2/2] Loading NCNN Person Detector: {self.model_path} (imgsz: {self.imgsz}, threads: {self.num_threads})...")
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

    def initialize(self) -> None:
        print("\n" + "=" * 72)
        print(" INITIALIZING DELIVERY VISION PIPELINE (NO RAYCAST / NO MAVLINK)")
        print("=" * 72)

        print(f"[1/2] Initializing Camera Stream from source: {self.camera_source} (backend: {self.camera_backend})...")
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

        t_wait = time.time()
        while time.time() - t_wait < 2.5:
            has_frame, frame, _, _ = self.camera.read_latest()
            if has_frame and frame is not None:
                break
            time.sleep(0.1)

        self._frame_width = self.camera.actual_width
        self._frame_height = self.camera.actual_height
        print(f"      Camera Ready: {self._frame_width}x{self._frame_height} @ {self.camera.actual_fps:.1f} FPS")

        self.detector = self._create_detector()
        self._start_ctrl_server()

        if self.detecting:
            self._start_session()
        else:
            print("      [STANDBY] Camera & detector warm. Waiting for UDP START command...")

        print("=" * 72)
        print(f" DELIVERY VISION READY (head_y_ratio={self.head_y_ratio:.2f}, center_tol={self.center_tol:.2f}, gui={not self.headless})")
        print("=" * 72 + "\n")

    def _open_video_writer(self, out_path: str) -> Optional[cv2.VideoWriter]:
        fps = min(15.0, max(1.0, self.target_fps))
        size = (self._frame_width, self._frame_height)
        fourcc = cv2.VideoWriter_fourcc(*self.video_codec[:4])
        writer = cv2.VideoWriter(out_path, fourcc, fps, size)
        if writer.isOpened():
            return writer
        writer.release()
        print(f"[WARN] Could not open VideoWriter for {out_path}; recording disabled for this stream.")
        return None

    def _start_session(self) -> None:
        with self._ctrl_lock:
            if self.video_writer is not None:
                self.detecting = True
                return
            run_timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            self.output_dir = os.path.join(self.base_output_dir, f"{run_timestamp}_delivery")
            os.makedirs(self.output_dir, exist_ok=True)
            video_name = self.video_filename_cfg or f"{run_timestamp}{self.video_extension}"
            self.video_out_path = os.path.join(self.output_dir, video_name)
            raw_stem, raw_ext = os.path.splitext(video_name)
            self.raw_video_out_path = os.path.join(self.output_dir, f"{raw_stem}_raw{raw_ext}")

            if self.save_video:
                self.video_writer = self._open_video_writer(self.video_out_path)
                self.raw_video_writer = self._open_video_writer(self.raw_video_out_path)
                print(f"[DeliveryVision] Recording started -> {self.video_out_path}", flush=True)
                if self.raw_video_writer is not None:
                    print(f"[DeliveryVision] Raw recording started -> {self.raw_video_out_path}", flush=True)
            else:
                print("[DeliveryVision] Detection started (video recording disabled)", flush=True)
            self.detecting = True

    def _stop_session(self) -> None:
        with self._ctrl_lock:
            was_detecting = self.detecting
            self.detecting = False
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
                print(f"[DeliveryVision] Recording stopped & saved -> {self.video_out_path}", flush=True)
            elif was_detecting:
                print("[DeliveryVision] Detection paused -> STANDBY", flush=True)
            if self.raw_video_writer is not None:
                self.raw_video_writer.release()
                self.raw_video_writer = None
                print(f"[DeliveryVision] Raw recording stopped & saved -> {self.raw_video_out_path}", flush=True)
        with self._latest_det_lock:
            self._latest_detections = []
            self._latest_det_ts = 0.0
            self._det_frame_seq = 0

    def _start_ctrl_server(self) -> None:
        """Listen on localhost UDP for start/stop/status commands from payload_delivery.py."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("127.0.0.1", self.ctrl_port))
            sock.settimeout(0.5)
            self._ctrl_sock = sock
        except Exception as exc:
            print(f"[DeliveryVision] Warning: could not bind control port 127.0.0.1:{self.ctrl_port}: {exc}")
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
                if cmd == "overlay":
                    with self._overlay_lock:
                        self._latest_overlay = dict(msg)
                        self._latest_overlay_ts = time.monotonic()
                    continue
                if cmd == "start":
                    self._start_session()
                elif cmd == "stop":
                    self._stop_session()

                with self._latest_det_lock:
                    det_list = list(self._latest_detections)
                    det_ts = self._latest_det_ts
                    det_seq = self._det_frame_seq
                det_age = (time.monotonic() - det_ts) if det_ts > 0.0 else None

                reply = json.dumps(
                    {
                        "active": self.detecting,
                        "recording": self.video_writer is not None,
                        "survivors": 0,
                        "first_survivor": None,
                        "all_survivors": [],
                        "frame_w": self._frame_width,
                        "frame_h": self._frame_height,
                        "frame_seq": det_seq,
                        "det_age_s": round(det_age, 3) if det_age is not None else None,
                        "detections": det_list,
                    }
                ).encode("utf-8")
                try:
                    self._ctrl_sock.sendto(reply, addr)
                except Exception:
                    pass

        threading.Thread(target=_loop, daemon=True, name="DeliveryVision-Ctrl").start()
        print(f"      Control IPC listening on udp:127.0.0.1:{self.ctrl_port}")

    def _build_det_snapshot(
        self, detections: List[Detection], fw: int, fh: int
    ) -> List[Dict[str, Any]]:
        half_w = fw / 2.0 if fw > 0 else 1.0
        half_h = fh / 2.0 if fh > 0 else 1.0
        frame_area = float(fw * fh) if (fw > 0 and fh > 0) else 1.0
        out: List[Dict[str, Any]] = []
        for d in sorted(detections, key=lambda x: x.bbox.confidence, reverse=True)[:5]:
            b = d.bbox
            cx_px = (b.xmin + b.xmax) / 2.0
            cy_px = (b.ymin + b.ymax) / 2.0
            area_r = max(0.0, (b.xmax - b.xmin) * (b.ymax - b.ymin)) / frame_area
            item = {
                "xmin": round(b.xmin / fw, 4) if fw > 0 else 0.0,
                "ymin": round(b.ymin / fh, 4) if fh > 0 else 0.0,
                "xmax": round(b.xmax / fw, 4) if fw > 0 else 0.0,
                "ymax": round(b.ymax / fh, 4) if fh > 0 else 0.0,
                "cx_norm": round((cx_px - half_w) / half_w, 4),
                "cy_norm": round((cy_px - half_h) / half_h, 4),
                "area_ratio": round(area_r, 4),
                "conf": round(b.confidence, 3),
            }
            info = compute_head_error(item, self.head_y_ratio, self.center_tol)
            item["in_center"] = info["aligned"]
            out.append(item)
        return out

    def run(self) -> None:
        def _handle_sigterm(_signum, _frame) -> None:
            _safe_print("\n[!] SIGTERM received, shutting down cleanly...")
            self.running = False

        def _handle_sigint(_signum, _frame) -> None:
            if self._shutting_down:
                return
            if self.running:
                _safe_print("\n[!] SIGINT received, finalizing video and shutting down...")
                self.running = False
            else:
                raise KeyboardInterrupt

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        signal.signal(signal.SIGINT, _handle_sigint)

        frame_count = 0
        t_start = time.time()
        last_cam_warn = time.time()
        min_frame_time = 1.0 / max(1.0, self.target_fps)

        try:
            self.initialize()
            self.running = True
            while self.running:
                if self.max_frames is not None and frame_count >= int(self.max_frames):
                    break
                t0 = time.time()

                has_frame, frame, _raw_idx, f_time, f_mono = self.camera.read_latest_with_mono()
                if not has_frame or frame is None:
                    if self.camera.is_video_file and not self.camera.is_alive():
                        print("[i] End of video stream reached.")
                        break
                    if time.time() - last_cam_warn > 4.0:
                        print(f"[*] Waiting for camera frames from source {self.camera_source}...")
                        last_cam_warn = time.time()
                    time.sleep(0.02)
                    continue

                if not self.detecting:
                    if not self.headless:
                        preview = frame.copy()
                        draw_delivery_overlay(
                            preview,
                            [],
                            self.head_y_ratio,
                            self.center_tol,
                            fps=0.0,
                            inf_ms=0.0,
                            recording=False,
                            standby=True,
                        )
                        try:
                            cv2.imshow(self.WINDOW_NAME, preview)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break
                        except cv2.error as exc:
                            print(f"[WARN] OpenCV GUI unavailable ({exc}); switching to headless mode.")
                            self.headless = True
                    time.sleep(0.06)
                    continue

                frame_count += 1
                try:
                    timestamp = f_time - t_start
                    fh, fw = frame.shape[:2]
                    self._frame_width = fw
                    self._frame_height = fh

                    detections = self.detector.detect(frame, frame_idx=frame_count, timestamp=timestamp)
                    det_snapshot = self._build_det_snapshot(detections, fw, fh)

                    with self._latest_det_lock:
                        self._latest_detections = det_snapshot
                        # Record monotonic capture timestamp so det_age_s includes inference latency
                        self._latest_det_ts = f_mono if f_mono > 0.0 else time.monotonic()
                        self._det_frame_seq = frame_count

                    actual_fps = frame_count / max(0.1, time.time() - t_start)
                    inf_ms = float(getattr(self.detector, "last_inference_ms", 0.0))

                    primary_info: Optional[Dict[str, Any]] = None
                    aligned = False
                    with self._ctrl_lock:
                        recording = self.video_writer is not None
                        if self.detecting and (self.save_video or not self.headless):
                            if self.raw_video_writer is not None:
                                self.raw_video_writer.write(frame)

                            with self._overlay_lock:
                                ov_fresh = (
                                    self._latest_overlay is not None
                                    and (time.monotonic() - self._latest_overlay_ts) <= 1.0
                                )
                                ov = dict(self._latest_overlay) if ov_fresh else None
                            annotated = frame.copy() if (self.raw_video_writer is not None) else frame
                            primary_info, aligned = draw_delivery_overlay(
                                annotated,
                                det_snapshot,
                                self.head_y_ratio,
                                self.center_tol,
                                fps=actual_fps,
                                inf_ms=inf_ms,
                                recording=recording,
                                standby=False,
                                overlay=ov,
                            )

                            if self.video_writer is not None:
                                self.video_writer.write(annotated)

                            if not self.headless:
                                try:
                                    cv2.imshow(self.WINDOW_NAME, annotated)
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

                if not self.camera.is_video_file:
                    elapsed = time.time() - t0
                    sleep_needed = min_frame_time - elapsed
                    if sleep_needed > 0:
                        time.sleep(sleep_needed)

                if frame_count == 1 or frame_count % 30 == 0:
                    if primary_info is None:
                        tgt_txt = "none"
                    else:
                        tag = "ALIGNED" if aligned else "ADJUST"
                        tgt_txt = f"{tag} err=({primary_info['err_x']:+.2f},{primary_info['err_y']:+.2f})"
                    print(
                        f"  [DeliveryVision] Frames: {frame_count:04d} | "
                        f"{actual_fps:.1f} FPS (inf {inf_ms:.1f}ms) | "
                        f"Dets: {len(det_snapshot)} | Target: {tgt_txt}"
                    )
        except KeyboardInterrupt:
            _safe_print("\n[!] User interrupted delivery vision.")
        finally:
            self._shutting_down = True
            try:
                self.shutdown()
            finally:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)

    def shutdown(self) -> None:
        self._shutting_down = True
        _safe_print("\n" + "=" * 72)
        _safe_print(" SHUTTING DOWN DELIVERY VISION PIPELINE")
        _safe_print("=" * 72)

        if self._ctrl_sock is not None:
            try:
                self._ctrl_sock.close()
            except Exception:
                pass
            self._ctrl_sock = None

        # Finalize MP4 writers before stopping camera so videos are always valid.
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

        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception as exc:
                _safe_print(f"[WARN] Camera stop error: {exc}")

        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        if self.save_video and self.video_out_path:
            _safe_print(f"[+] Videos written to folder: {self.output_dir}")
            _safe_print(f"    - Annotated: {self.video_out_path}")
            _safe_print(f"    - Raw:       {self.raw_video_out_path}")
        _safe_print("=" * 72 + "\n")


def build_arg_parser(defaults: Dict[str, Any]) -> argparse.ArgumentParser:
    cam = defaults.get("camera", {})
    det = defaults.get("detection", {})
    out = defaults.get("output", {})

    p = argparse.ArgumentParser(
        description="Lightweight Payload Delivery Vision Runner (Crosshair + Video + --gui)"
    )
    p.add_argument("--config", default="config/scout_config.yaml", help="Optional YAML config for camera/model defaults")

    # Accepted & ignored so pi_cmd_bridge.py can reuse its existing _scout_base args seamlessly.
    p.add_argument("--port", default=None, help=argparse.SUPPRESS)
    p.add_argument("--baud", type=int, default=None, help=argparse.SUPPRESS)

    # Camera options
    p.add_argument("--source", default=str(cam.get("source", 0)), help="Camera index (0, 1), /dev/video0, or video file path")
    p.add_argument("--backend", default=det.get("backend", "auto"), choices=["auto", "ncnn", "onnx"], help="Detection backend")
    p.add_argument("--camera-backend", default=cam.get("backend", "auto"), choices=["auto", "opencv", "picamera2"], help="Camera backend")
    p.add_argument("--width", type=int, default=int(cam.get("width", 1280)), help="Camera capture width (px)")
    p.add_argument("--height", type=int, default=int(cam.get("height", 720)), help="Camera capture height (px)")
    p.add_argument("--shutter", type=int, default=int(cam.get("shutter_us", 0)), help="CSI shutter speed in us (0 = auto-sport)")
    p.add_argument("--gain", type=float, default=float(cam.get("analogue_gain", 0.0)), help="Analogue gain for fixed shutter")
    p.add_argument(
        "--invert-vertical",
        dest="invert_vertical",
        action="store_true",
        default=bool(cam.get("invert_vertical", False)),
        help="Flip camera frames vertically",
    )
    p.add_argument("--no-invert-vertical", dest="invert_vertical", action="store_false", help="Disable vertical camera flip")

    # Detection options
    p.add_argument("--model", default=det.get("model_path", "models/visdrone_yolo11n_640_ncnn_model"), help="YOLO NCNN dir or ONNX model path")
    p.add_argument("--imgsz", type=int, default=int(det.get("imgsz", 640)), help="NCNN input size (multiple of 32)")
    p.add_argument("--fps", type=float, default=float(det.get("target_fps", 6.0)), help="Target detection FPS")
    p.add_argument("--threads", type=int, default=int(det.get("cpu_threads", 4)), help="CPU threads for inference")
    p.add_argument("--conf", type=float, default=float(det.get("confidence_threshold", 0.25)), help="Person confidence threshold")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after processing N frames")

    # Visual centering overlay options (match payload_delivery.py defaults)
    p.add_argument("--head-y-ratio", type=float, default=0.5, help="BBox Y anchor for head (0=top, 0.5=center, default 0.5)")
    p.add_argument("--center-tol", type=float, default=0.12, help="Normalized center tolerance box (default 0.12)")

    # Output / preview / IPC options
    p.add_argument("--headless", action="store_true", default=bool(out.get("headless", True)), help="Run without live GUI window")
    p.add_argument("--gui", dest="headless", action="store_false", help="Show live preview window with (0.5, 0.5) crosshair")
    p.add_argument("--record", action="store_true", default=bool(out.get("record_video", True)), help="Record annotated & raw MP4 videos")
    p.add_argument("--no-record", dest="record", action="store_false", help="Disable video recording")
    p.add_argument("--out-video", default=out.get("video_filename") or None, help="Output video filename (default: <timestamp>.mp4)")
    p.add_argument("--standby", action="store_true", default=False, help="Start warm in standby until UDP 'start'")
    p.add_argument("--ctrl-port", type=int, default=14560, help="Localhost UDP control port (default: 14560)")
    return p


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    src = int(args.source) if str(args.source).isdigit() else args.source
    cam_cfg = cfg.setdefault("camera", {})
    cam_cfg["source"] = src
    cam_cfg["backend"] = args.camera_backend
    cam_cfg["width"] = args.width
    cam_cfg["height"] = args.height
    cam_cfg["shutter_us"] = args.shutter
    cam_cfg["analogue_gain"] = args.gain
    cam_cfg["invert_vertical"] = args.invert_vertical

    det_cfg = cfg.setdefault("detection", {})
    det_cfg["backend"] = args.backend
    det_cfg["model_path"] = args.model
    det_cfg["imgsz"] = args.imgsz
    det_cfg["target_fps"] = args.fps
    det_cfg["cpu_threads"] = args.threads
    det_cfg["confidence_threshold"] = args.conf

    cfg["head_y_ratio"] = max(0.0, min(1.0, float(args.head_y_ratio)))
    cfg["center_tol"] = max(0.0, min(1.0, float(args.center_tol)))
    if args.max_frames is not None:
        cfg["max_frames"] = args.max_frames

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

    pipeline = DeliveryVisionPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
