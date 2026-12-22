#!/usr/bin/env python3
"""
Single-Capture RPi Camera Human Detection, Grazing Angle & Ground Range Estimator.

Captures one frame from the Raspberry Pi camera (using defaults from
config/scout_config.yaml), runs the YOLO model, and prints each detected
human's grazing angle and perpendicular ground range at 20 m height / 45 deg tilt.

Usage (only --hfov required):
  python detect_image_range.py --hfov 94.4
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.camera.threaded_capture import ThreadedCamera
from src.core.types import Telemetry
from src.detection.ncnn_detector import NcnnPersonDetector
from src.detection.onnx_detector import OnnxPersonDetector
from src.geometry.camera import CameraModel
from src.geometry.raycast import RayCastEngine


BASE_DIR = Path(__file__).resolve().parent


def load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = BASE_DIR / path
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def resolve_path(p: str) -> str:
    path = Path(p)
    if not path.is_absolute() and not path.exists():
        return str(BASE_DIR / path)
    return str(path)


def create_detector(cfg: Dict[str, Any]):
    """Load NCNN detector (primary) with ONNX fallback, matching pi_scout_runner.py."""
    det = cfg.get("detection", {})
    backend = str(det.get("backend", "auto")).lower()
    model_path = resolve_path(det.get("model_path", "models/visdrone_yolo11n_640_ncnn_model"))
    fallback_onnx = resolve_path(det.get("fallback_onnx_path", "models/yolo11n_640.onnx"))
    conf = float(det.get("confidence_threshold", 0.25))
    nms = float(det.get("nms_threshold", 0.45))
    imgsz = int(det.get("imgsz", 640))
    threads = int(det.get("cpu_threads", 4))

    if backend == "onnx" or (backend == "auto" and model_path.lower().endswith(".onnx")):
        return OnnxPersonDetector(
            model_path=model_path,
            confidence_threshold=conf,
            nms_threshold=nms,
            num_threads=threads,
        )

    if backend in ("ncnn", "auto"):
        try:
            return NcnnPersonDetector(
                model_path=model_path,
                confidence_threshold=conf,
                nms_threshold=nms,
                imgsz=imgsz,
                num_threads=threads,
            )
        except Exception as exc:
            if backend == "ncnn":
                raise
            print(f"[WARN] NCNN unavailable ({exc}); falling back to ONNX: {fallback_onnx}")

    return OnnxPersonDetector(
        model_path=fallback_onnx,
        confidence_threshold=conf,
        nms_threshold=nms,
        num_threads=threads,
    )


def capture_one_frame(cfg: Dict[str, Any]):
    """Capture a single frame from the RPi camera using scout_config.yaml defaults."""
    cam_cfg = cfg.get("camera", {})
    cam = ThreadedCamera(
        source=cam_cfg.get("source", 0),
        width=int(cam_cfg.get("width", 1280)),
        height=int(cam_cfg.get("height", 720)),
        target_fps=float(cfg.get("detection", {}).get("target_fps", 6)),
        shutter_us=int(cam_cfg.get("shutter_us", 0)),
        exposure_mode=str(cam_cfg.get("exposure_mode", "sport")),
        analogue_gain=float(cam_cfg.get("analogue_gain", 0.0)),
        invert_vertical=bool(cam_cfg.get("invert_vertical", False)),
        backend=str(cam_cfg.get("backend", "auto")).lower(),
    )
    cam.start()
    try:
        # Wait up to 3s for first valid frame, then ~0.5s for auto-exposure to settle
        deadline = time.time() + 3.0
        frame = None
        while time.time() < deadline:
            has_frame, f, _, _ = cam.read_latest()
            if has_frame and f is not None:
                frame = f
                break
            time.sleep(0.05)

        if frame is not None:
            time.sleep(0.5)
            has_frame, f, _, _ = cam.read_latest()
            if has_frame and f is not None:
                frame = f
        return frame
    finally:
        cam.stop()


def main() -> int:
    p = argparse.ArgumentParser(
        description="Capture 1 frame from RPi camera, detect human(s), and print grazing angle & ground range."
    )
    p.add_argument("image", nargs="?", default=None, help="Optional image path (omit to capture from RPi camera)")
    p.add_argument("--hfov", type=float, required=True, help="Camera horizontal FOV in degrees (e.g. 94.4 or 62.2)")
    p.add_argument("--alt", type=float, default=20.0, help="Drone height AGL in meters (default: 20.0)")
    p.add_argument("--tilt", type=float, default=-45.0, help="Camera mount pitch in degrees (default: -45.0)")
    p.add_argument("--config", default="config/scout_config.yaml", help="Path to YAML config")
    args = p.parse_args()

    cfg = load_config(args.config)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Error: could not read image '{args.image}'")
            return 1
        source_label = args.image
    else:
        print("Capturing 1 frame from RPi camera...")
        frame = capture_one_frame(cfg)
        if frame is None:
            print("Error: failed to capture frame from RPi camera.")
            return 1
        source_label = "rpi_camera"

    height, width = frame.shape[:2]
    detector = create_detector(cfg)
    camera = CameraModel(width=width, height=height, hfov_deg=args.hfov)
    engine = RayCastEngine(
        camera=camera,
        mount_pitch_deg=args.tilt,
        max_usable_range_m=1000.0,
        min_grazing_angle_deg=0.0,
    )
    telem = Telemetry(
        timestamp=0.0,
        latitude=0.0,
        longitude=0.0,
        altitude_agl=args.alt,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
    )

    detections = detector.detect(frame, frame_idx=0, timestamp=0.0)
    print(f"Source: {source_label} ({width}x{height}) | HFOV={args.hfov:.2f} deg | Height={args.alt:.2f} m | Tilt={args.tilt:.1f} deg")

    annotated = frame.copy()
    if not detections:
        print("No human detected.")
    else:
        for idx, det in enumerate(detections, start=1):
            u, v = det.bbox.bottom_center
            geotag = engine.pixel_to_geotag(u, v, telem)
            x1, y1, x2, y2 = map(int, [det.bbox.xmin, det.bbox.ymin, det.bbox.xmax, det.bbox.ymax])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if geotag is None:
                print(f"[{idx}] conf={det.bbox.confidence:.3f} anchor=({u:.1f}, {v:.1f}) -> ray points above horizon")
                continue
            print(
                f"[{idx}] conf={det.bbox.confidence:.3f} | "
                f"anchor=({u:.1f}, {v:.1f}) | "
                f"grazing_angle={geotag.ray_grazing_angle_deg:.2f} deg | "
                f"ground_range (perpendicular)={geotag.distance_from_drone_m:.2f} m"
            )
            label = f"G:{geotag.ray_grazing_angle_deg:.1f}deg R:{geotag.distance_from_drone_m:.1f}m"
            cv2.putText(annotated, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    out_dir = BASE_DIR / cfg.get("output", {}).get("directory", "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    raw_path = out_dir / f"single_capture_{ts_str}_raw.jpg"
    out_path = out_dir / f"single_capture_{ts_str}.jpg"
    cv2.imwrite(str(raw_path), frame)
    cv2.imwrite(str(out_path), annotated)
    print(f"Saved raw image:       {raw_path}")
    print(f"Saved annotated image: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
