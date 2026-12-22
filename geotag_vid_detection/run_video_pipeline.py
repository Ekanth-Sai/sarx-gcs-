"""
Real Video Geotagging & Deduplication Pipeline Runner
Processes real drone/aerial video footage with DJI SRT telemetry or simulated flight stream:
1. Runs YOLO26n person detection on video frames
2. Tracks survivors across frames with MultiObjectTracker
3. Ray-casts foot contact points to ground coordinates (WGS84 Lat/Lon)
4. Deduplicates detections into unique survivor targets
5. Renders live annotated video with HUD telemetry and exports GeoJSON/CSV
"""

import os
import sys
import json
import csv
import argparse
import time
from typing import Optional, List
import cv2
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

from src.core.types import Telemetry, BoundingBox, Detection
from src.geometry.camera import CameraModel
from src.geometry.raycast import RayCastEngine
from src.telemetry.srt_parser import DjiSrtTelemetryReader
from src.telemetry.synthetic import SyntheticFlightSimulator
from src.detection.yolo_detector import Yolo26Detector
from src.tracking.tracker import MultiObjectTracker
from src.geotagging.dedup_table import GlobalSurvivorTable


def run_pipeline(
    video_path: str,
    telemetry_path: Optional[str] = None,
    output_video_path: Optional[str] = None,
    camera_tilt_deg: float = -45.0,
    hfov_deg: float = 62.2,
    default_altitude_m: float = 25.0,
    dedup_radius_m: float = 14.0,
    conf_thresh: float = 0.30,
    show_live: bool = False,
):
    if not os.path.exists(video_path):
        print(f"[-] Video file not found: {video_path}")
        return

    if output_video_path is None:
        run_timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = os.path.join("output", run_timestamp)
        output_video_path = os.path.join(run_dir, f"{run_timestamp}.mp4")
    else:
        run_dir = os.path.dirname(output_video_path) or "."
        run_timestamp = os.path.splitext(os.path.basename(output_video_path))[0]

    os.makedirs(run_dir, exist_ok=True)

    # 1. Open Video
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("\n" + "=" * 80)
    print(" NIDAR SCOUT DRONE VIDEO GEOTAGGING PIPELINE")
    print(f" Video: {video_path} ({width}x{height} @ {fps:.1f} FPS, {total_frames} frames)")
    print(f" Camera Tilt: {camera_tilt_deg}° | Altitude: {default_altitude_m}m | Dedup Radius: {dedup_radius_m}m")
    print("=" * 80)

    # 2. Setup Telemetry Source
    telem_reader = None
    if telemetry_path and os.path.exists(telemetry_path):
        print(f"[+] Loading DJI SRT telemetry log from: {telemetry_path}")
        telem_reader = DjiSrtTelemetryReader(telemetry_path)
    else:
        print("[i] No external telemetry file provided. Attaching simulated flight path at 25m AGL...")
        telem_reader = SyntheticFlightSimulator(
            origin_lat=17.385044,
            origin_lon=78.486671,
            altitude_agl_m=default_altitude_m,
            flight_speed_mps=6.0,
            fps=fps,
        )

    # 3. Setup Models
    camera = CameraModel(width=width, height=height, hfov_deg=hfov_deg)
    engine = RayCastEngine(
        camera=camera,
        mount_pitch_deg=camera_tilt_deg,
        max_usable_range_m=70.0,
        min_grazing_angle_deg=20.0,
    )
    detector = Yolo26Detector(model_name="yolo26n.pt", confidence_threshold=conf_thresh)
    tracker = MultiObjectTracker(iou_threshold=0.25, min_hits_to_confirm=4, anchor_mode="bottom_center")
    survivor_table = GlobalSurvivorTable(dedup_radius_m=dedup_radius_m, min_detections_to_confirm=4)

    # 4. Video Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_idx = 0
    t0 = time.time()

    print("[+] Processing video frames with YOLO26n and Ray-Casting...\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps
        telem = telem_reader.get_telemetry_for_frame(frame_idx, timestamp)
        if telem is None:
            telem = Telemetry(
                timestamp=timestamp,
                latitude=17.385044,
                longitude=78.486671,
                altitude_agl=default_altitude_m,
                yaw_deg=0.0,
                pitch_deg=-2.0,
                roll_deg=0.0,
                ground_speed=6.0,
            )

        # A. Detect Persons with YOLO26n
        detections = detector.detect(frame, frame_idx=frame_idx, timestamp=timestamp)

        # B. Multi-Object Tracking
        active_tracks = tracker.update(detections, frame_idx)

        # C. Ray-Casting & Deduplication
        frame_geotags = []
        for track in active_tracks:
            geotag = engine.pixel_to_geotag(track.smooth_u, track.smooth_v, telem, custom_mount_pitch_deg=camera_tilt_deg)
            if geotag:
                survivor = survivor_table.process_geotag(geotag, timestamp, track.track_id, track.total_frames)
                frame_geotags.append((track, geotag, survivor))

        # D. Render Visual Annotations on Frame
        # 1. Telemetry HUD Bar (Top)
        cv2.rectangle(frame, (0, 0), (width, 42), (18, 24, 34), -1)
        hud_text = (
            f"NIDAR SCOUT | TIME: {timestamp:05.1f}s | "
            f"GPS: ({telem.latitude:.6f}, {telem.longitude:.6f}) | "
            f"ALT: {telem.altitude_agl:.1f}m | HDG: {telem.yaw_deg:03.0f}' | "
            f"SURVIVORS: {len(survivor_table.get_confirmed_survivors())}"
        )
        cv2.putText(frame, hud_text, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (50, 240, 240), 2)

        # 2. Draw Detections & Estimated Coordinates
        for det in detections:
            b = det.bbox
            x1, y1, x2, y2 = int(b.xmin), int(b.ymin), int(b.xmax), int(b.ymax)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(frame, f"person {b.confidence:.2f}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

        # 3. Draw Tracked Foot Contact Points & Assigned Survivor IDs
        for track, geotag, survivor in frame_geotags:
            u, v = int(track.smooth_u), int(track.smooth_v)
            cv2.circle(frame, (u, v), 6, (0, 0, 255), -1)  # Red foot marker

            sid_label = f"Survivor #{survivor.survivor_id}" if survivor else f"Track #{track.track_id}"
            geo_label = f"{sid_label} | {geotag.latitude:.6f}, {geotag.longitude:.6f} (dist: {geotag.distance_from_drone_m:.1f}m)"

            cv2.rectangle(frame, (u - 10, v + 8), (u + 380, v + 28), (15, 20, 30), -1)
            cv2.putText(frame, geo_label, (u - 5, v + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 215, 50), 1)

        writer.write(frame)

        if show_live:
            cv2.imshow("NIDAR Real Video Geotagging", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if frame_idx % 25 == 0:
            print(f"  --> Processed frame {frame_idx}/{total_frames} ({frame_idx/total_frames*100:.1f}%) | Confirmed targets: {len(survivor_table.get_confirmed_survivors())}")

    cap.release()
    writer.release()
    if show_live:
        cv2.destroyAllWindows()

    elapsed = time.time() - t0
    fps_proc = frame_idx / max(0.01, elapsed)

    # 5. Output Summary Report
    confirmed = survivor_table.get_confirmed_survivors()
    print("\n" + "=" * 80)
    print(" VIDEO PIPELINE PROCESSING COMPLETE")
    print(f" Total Frames: {frame_idx} | Time: {elapsed:.2f}s | Speed: {fps_proc:.1f} FPS")
    print(f" Confirmed Unique Survivors Flagged: {len(confirmed)}")
    print("=" * 80)

    for c in confirmed:
        print(f"  Survivor #{c.survivor_id}: Lat={c.latitude:.6f}, Lon={c.longitude:.6f} | Confidence={c.confidence:.2f} | Detections={c.detection_count} frames")

    # Export GeoJSON, JSON, and CSV into the timestamped run directory
    geojson_path = os.path.join(run_dir, f"{run_timestamp}.geojson")
    with open(geojson_path, "w") as f:
        f.write(survivor_table.export_geojson())

    json_path = os.path.join(run_dir, f"{run_timestamp}.json")
    json_data = [
        {
            "survivor_id": c.survivor_id,
            "latitude": round(c.latitude, 7),
            "longitude": round(c.longitude, 7),
            "confidence": round(c.confidence, 3),
            "detection_count": c.detection_count,
            "first_seen": round(c.first_detected_ts, 2),
            "last_seen": round(c.last_detected_ts, 2),
        }
        for c in confirmed
    ]
    with open(json_path, "w") as f:
        json.dump({"survivors": json_data, "timestamp": time.time()}, f, indent=2)

    csv_path = os.path.join(run_dir, f"{run_timestamp}.csv")
    with open(csv_path, "w", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["id", "latitude", "longitude", "confidence", "detections", "first_seen", "last_seen"])
        for c in confirmed:
            csv_writer.writerow([
                c.survivor_id,
                f"{c.latitude:.7f}",
                f"{c.longitude:.7f}",
                f"{c.confidence:.2f}",
                c.detection_count,
                f"{c.first_detected_ts:.2f}",
                f"{c.last_detected_ts:.2f}",
            ])

    print(f"\n[+] Outputs saved in: {run_dir}")
    print(f"    - Video:   {output_video_path}")
    print(f"    - JSON:    {json_path}")
    print(f"    - CSV:     {csv_path}")
    print(f"    - GeoJSON: {geojson_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Geotagging Pipeline on Real Video")
    parser.add_argument("--video", type=str, default="data/people_sample.mp4", help="Path to video file")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to DJI .SRT telemetry file (optional)")
    parser.add_argument("--out", type=str, default=None, help="Output annotated video path (default: output/<timestamp>/<timestamp>.mp4)")
    parser.add_argument("--tilt", type=float, default=-45.0, help="Camera mount tilt angle in degrees")
    parser.add_argument("--hfov", type=float, default=62.2, help="Camera horizontal FOV in degrees (IMX219: 62.2)")
    parser.add_argument("--alt", type=float, default=25.0, help="Flight altitude AGL in meters")
    parser.add_argument("--dedup", type=float, default=14.0, help="Deduplication radius in meters")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window during processing")
    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        telemetry_path=args.telemetry,
        output_video_path=args.out,
        camera_tilt_deg=args.tilt,
        hfov_deg=args.hfov,
        default_altitude_m=args.alt,
        dedup_radius_m=args.dedup,
        show_live=args.show,
    )
