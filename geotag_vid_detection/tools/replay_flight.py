#!/usr/bin/env python3
"""
Offline Flight Replay & Geotagging Diagnostic Tool.

Replays a recorded flight folder (*_raw.mp4 + gps.jsonl + altitude.jsonl + attitude.jsonl)
through the detector, tracker, ray-caster, and deduplication table so you can
test tilt, HFOV/calibration, attitude gates, and dedup radius
in seconds without flying.

Example:
    python tools/replay_flight.py ^
        --flight-dir "..\\2026-12-21_07-30-56-20261222T002517Z-1-001\\2026-12-21_07-30-56" ^
        --tilt -45 --dedup-radius 6.0 --start-frame 440 --end-frame 840
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.types import Telemetry
from src.detection.ncnn_detector import NcnnPersonDetector
from src.detection.onnx_detector import OnnxPersonDetector
from src.geometry.camera import CameraModel
from src.geometry.raycast import RayCastEngine
from src.geotagging.dedup_table import GlobalSurvivorTable, haversine_m
from src.tracking.tracker import MultiObjectTracker


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_raw_video(flight_dir: Path) -> Path:
    raws = sorted(flight_dir.glob("*_raw.mp4"))
    if raws:
        return raws[0]
    mp4s = [p for p in sorted(flight_dir.glob("*.mp4")) if "replay" not in p.name]
    if mp4s:
        return mp4s[0]
    raise FileNotFoundError(f"No .mp4 video found in {flight_dir}")


def build_detector(conf: float, nms: float, imgsz: int, threads: int):
    ncnn_dir = ROOT / "models" / "yolo26n_ncnn_model"
    onnx_path = ROOT / "models" / "yolo26n_640.onnx"
    try:
        return NcnnPersonDetector(
            model_path=str(ncnn_dir),
            confidence_threshold=conf,
            nms_threshold=nms,
            imgsz=imgsz,
            num_threads=threads,
        )
    except (FileNotFoundError, ImportError, OSError):
        return OnnxPersonDetector(
            model_path=str(onnx_path),
            confidence_threshold=conf,
            nms_threshold=nms,
            num_threads=threads,
        )


def telemetry_for_frame(
    gps_rows: List[Dict[str, Any]],
    alt_rows: List[Dict[str, Any]],
    att_rows: List[Dict[str, Any]],
    frame_idx_1based: int,
    telem_offset: int,
    timestamp_s: float,
) -> Telemetry:
    # Logs have 1 initial entry before frame 1, so line index ~ frame_idx_1based
    idx = max(0, frame_idx_1based + telem_offset)
    g = gps_rows[min(idx, len(gps_rows) - 1)]
    al = alt_rows[min(idx, len(alt_rows) - 1)]
    at = att_rows[min(idx, len(att_rows) - 1)]
    return Telemetry(
        timestamp=timestamp_s,
        latitude=float(g.get("lat_deg", 0.0)),
        longitude=float(g.get("lon_deg", 0.0)),
        altitude_agl=float(al.get("altitude_agl_m", 0.0)),
        yaw_deg=float(at.get("yaw_deg", 0.0)),
        pitch_deg=float(at.get("pitch_deg", 0.0)),
        roll_deg=float(at.get("roll_deg", 0.0)),
        ground_speed=0.0,
        using_defaults=bool(
            g.get("using_defaults", False)
            or al.get("using_defaults", False)
            or at.get("using_defaults", False)
        ),
        gps_timestamp_utc=g.get("gps_timestamp_utc"),
        attitude_timestamp_utc=at.get("attitude_timestamp_utc"),
        gps_fix_type=g.get("fix_type"),
        gps_satellites=g.get("satellites"),
        gps_hdop=g.get("hdop"),
        altitude_source=al.get("altitude_source", "relative_alt"),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Offline flight replay for geotagging & dedup tuning")
    p.add_argument("--flight-dir", required=True, help="Path to flight folder with *_raw.mp4 and *.jsonl")
    p.add_argument("--tilt", type=float, default=-45.0, help="Camera mount pitch deg (default -45.0)")
    p.add_argument("--mount-roll", type=float, default=0.0, help="Camera mount roll deg")
    p.add_argument("--mount-yaw", type=float, default=0.0, help="Camera mount yaw deg")
    p.add_argument("--hfov", type=float, default=None, help="Override HFOV deg (ignores calibration file)")
    p.add_argument(
        "--calibration",
        default=str(ROOT / "camera_calibration.yaml"),
        help="Path to calibration YAML (ignored if --hfov is set)",
    )
    p.add_argument("--dedup-radius", type=float, default=6.0, help="Dedup radius in meters (default 6.0)")
    p.add_argument("--min-detections", type=int, default=3, help="Min detections to confirm (default 3)")
    p.add_argument("--max-bank", type=float, default=10.0, help="Max roll deg gate (default 10.0)")
    p.add_argument("--max-pitch", type=float, default=12.0, help="Max pitch deg gate (default 12.0)")
    p.add_argument("--min-grazing", type=float, default=30.0, help="Min grazing angle deg (default 30.0)")
    p.add_argument("--max-range", type=float, default=75.0, help="Max usable range m (default 75.0)")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold (default 0.25)")
    p.add_argument("--nms", type=float, default=0.45, help="NMS threshold (default 0.45)")
    p.add_argument("--imgsz", type=int, default=640, help="Detector input size (default 640)")
    p.add_argument("--threads", type=int, default=4, help="Inference threads (default 4)")
    p.add_argument("--telem-offset", type=int, default=0, help="Telemetry line offset (frames) for sync tuning")
    p.add_argument("--start-frame", type=int, default=1, help="1-based start frame (default 1)")
    p.add_argument("--end-frame", type=int, default=None, help="1-based end frame (default all)")
    p.add_argument("--save-video", action="store_true", help="Save replay_annotated.mp4 in flight folder")
    args = p.parse_args()

    flight_dir = Path(args.flight_dir)
    video_path = find_raw_video(flight_dir)
    gps_rows = load_jsonl(flight_dir / "gps.jsonl")
    alt_rows = load_jsonl(flight_dir / "altitude.jsonl")
    att_rows = load_jsonl(flight_dir / "attitude.jsonl")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 11.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame = min(total_frames, args.end_frame) if args.end_frame else total_frames

    if args.hfov is not None:
        cam_model = CameraModel(width=width, height=height, hfov_deg=args.hfov)
        cam_desc = f"hfov={args.hfov:.2f} deg"
    else:
        cam_model = CameraModel.from_calibration_file(args.calibration, width=width, height=height)
        cam_desc = f"cal={Path(args.calibration).name} (hfov={cam_model.hfov_deg:.2f} deg)"

    anchor_mode = "center" if args.tilt <= -75.0 else "bottom_center"
    detector = build_detector(args.conf, args.nms, args.imgsz, args.threads)
    engine = RayCastEngine(
        camera=cam_model,
        mount_pitch_deg=args.tilt,
        mount_roll_deg=args.mount_roll,
        mount_yaw_deg=args.mount_yaw,
        max_usable_range_m=args.max_range,
        min_grazing_angle_deg=args.min_grazing,
    )
    tracker = MultiObjectTracker(
        iou_threshold=0.25,
        min_hits_to_confirm=args.min_detections,
        anchor_mode=anchor_mode,
    )
    table = GlobalSurvivorTable(
        dedup_radius_m=args.dedup_radius,
        min_detections_to_confirm=args.min_detections,
    )

    writer: Optional[cv2.VideoWriter] = None
    out_vid_path = flight_dir / "replay_annotated.mp4"
    if args.save_video:
        writer = cv2.VideoWriter(
            str(out_vid_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    print(
        f"[replay] {video_path.name} ({width}x{height} @ {fps:.1f} fps, frames {args.start_frame}..{end_frame}) | "
        f"tilt={args.tilt} {cam_desc} dedup={args.dedup_radius}m "
        f"gates=({args.max_bank}/{args.max_pitch}) anchor={anchor_mode}"
    )

    if args.start_frame > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame - 1)

    skipped_attitude = 0
    for fidx in range(args.start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        ts = fidx / fps
        telem = telemetry_for_frame(gps_rows, alt_rows, att_rows, fidx, args.telem_offset, ts)
        detections = detector.detect(frame, frame_idx=fidx, timestamp=ts)
        active_tracks = tracker.update(detections, fidx)

        stable = abs(telem.roll_deg) <= args.max_bank and abs(telem.pitch_deg) <= args.max_pitch
        if not stable and active_tracks:
            skipped_attitude += 1

        if stable and not telem.using_defaults:
            for track in active_tracks:
                geotag = engine.pixel_to_geotag(
                    track.smooth_u,
                    track.smooth_v,
                    telem,
                    custom_mount_pitch_deg=args.tilt,
                )
                if geotag is not None:
                    det_conf = track.history[-1].bbox.confidence if track.history else geotag.confidence
                    surv = table.process_geotag(
                        geotag,
                        ts,
                        track.track_id,
                        track.total_frames,
                        frame_idx=fidx,
                        telemetry=telem,
                        detection_confidence=det_conf,
                    )
                    if writer is not None:
                        b = track.current_bbox
                        cv2.rectangle(frame, (int(b.xmin), int(b.ymin)), (int(b.xmax), int(b.ymax)), (0, 255, 0), 2)
                        cv2.circle(frame, (int(track.smooth_u), int(track.smooth_v)), 5, (0, 0, 255), -1)
                        label = f"S#{surv.survivor_id}" if surv else f"T#{track.track_id}"
                        cv2.putText(frame, label, (int(b.xmin), max(20, int(b.ymin) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        if writer is not None:
            cv2.putText(
                frame,
                f"f={fidx} alt={telem.altitude_agl:.1f}m P={telem.pitch_deg:.1f} R={telem.roll_deg:.1f} S={len(table.survivors)}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 215, 255),
                2,
            )
            writer.write(frame)

    cap.release()
    if writer is not None:
        writer.release()
        print(f"[replay] Saved annotated video: {out_vid_path}")

    survivors = table.get_confirmed_survivors()
    print(f"\n=== REPLAY SUMMARY: {len(survivors)} unique survivor(s) | attitude-skipped track frames={skipped_attitude} ===")
    for s in survivors:
        print(
            f"  ID #{s.survivor_id:02d}: ({s.latitude:.7f}, {s.longitude:.7f}) | "
            f"dets={s.detection_count} | t=[{s.first_detected_ts:.2f}s, {s.last_detected_ts:.2f}s] | "
            f"conf={s.confidence:.2f}"
        )
    if len(survivors) > 1:
        print("  Pairwise distances:")
        for i in range(len(survivors)):
            for j in range(i + 1, len(survivors)):
                d = haversine_m(
                    survivors[i].latitude, survivors[i].longitude,
                    survivors[j].latitude, survivors[j].longitude,
                )
                print(f"    ID #{survivors[i].survivor_id:02d} <-> ID #{survivors[j].survivor_id:02d}: {d:.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
