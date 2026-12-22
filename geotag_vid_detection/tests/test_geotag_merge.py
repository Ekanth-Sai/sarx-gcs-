"""Unit tests for features merged from the geotag branch."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from pi_scout_runner import PiScoutPipeline, apply_cli_overrides, build_arg_parser
from src.core.types import BoundingBox, Detection, Geotag, Telemetry
from src.detection.onnx_detector import OnnxPersonDetector
from src.geometry.camera import CameraModel
from src.geotagging.dedup_table import GlobalSurvivorTable
from src.telemetry.mavlink_reader import PixhawkMavlinkReader
from src.telemetry.param_logger import TelemetryParameterLogger
from src.tracking.tracker import MultiObjectTracker


class TestGeotagMerge(unittest.TestCase):
    def test_calibration_file_undistorts_rays(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cal_path = Path(tmpdir) / "calib.yaml"
            cal_data = {
                "K": [[800.0, 0.0, 820.0], [0.0, 800.0, 616.0], [0.0, 0.0, 1.0]],
                "D": [-0.25, 0.08, 0.0, 0.0, 0.0],
            }
            cal_path.write_text(yaml.safe_dump(cal_data), encoding="utf-8")

            cam_cal = CameraModel.from_calibration_file(cal_path, width=1640, height=1232)
            cam_pinhole = CameraModel(
                width=1640,
                height=1232,
                hfov_deg=None,
                camera_matrix=np.array(cal_data["K"], dtype=np.float64),
                distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
            )
            # Principal point should be unaffected by radial distortion
            np.testing.assert_allclose(cam_cal.pixel_to_ray(820.0, 616.0), [0.0, 0.0, 1.0], atol=1e-6)
            # Off-center pixel should differ from ideal pinhole due to undistortPoints
            ray_cal = cam_cal.pixel_to_ray(1500.0, 1100.0)
            ray_pin = cam_pinhole.pixel_to_ray(1500.0, 1100.0)
            self.assertGreater(np.linalg.norm(ray_cal - ray_pin), 1e-3)

    def test_nadir_vs_oblique_tracker_anchor(self):
        bbox = BoundingBox(xmin=100.0, ymin=200.0, xmax=140.0, ymax=300.0, confidence=0.9)
        det = Detection(bbox=bbox, frame_idx=1, timestamp=0.1)

        nadir_tracker = MultiObjectTracker(anchor_mode="center")
        nadir_tracker.update([det], frame_idx=1)
        nadir_track = next(iter(nadir_tracker.active_tracks.values()))
        self.assertEqual((nadir_track.smooth_u, nadir_track.smooth_v), (120.0, 250.0))

        oblique_tracker = MultiObjectTracker(anchor_mode="bottom_center")
        oblique_tracker.update([det], frame_idx=1)
        oblique_track = next(iter(oblique_tracker.active_tracks.values()))
        self.assertEqual((oblique_track.smooth_u, oblique_track.smooth_v), (120.0, 300.0))

    def test_pi_scout_pipeline_enforces_bottom_center(self):
        from pi_scout_runner import PiScoutPipeline

        # Default (even at nadir -90 deg) must enforce bottom_center
        p_default = PiScoutPipeline({"camera": {"mount_pitch_deg": -90.0}, "output": {"headless": True}})
        self.assertEqual(p_default._anchor_mode, "bottom_center")

        # Explicit auto falls back to center at <= -75 deg
        p_auto = PiScoutPipeline({
            "camera": {"mount_pitch_deg": -90.0},
            "geotagging": {"anchor_mode": "auto"},
            "output": {"headless": True},
        })
        self.assertEqual(p_auto._anchor_mode, "center")

    def test_min_grazing_angle_adapts_by_tilt(self):
        by_tilt = {-90: 45.0, -60: 30.0, -30: 25.0}
        for tilt, expected in ((-90.0, 45.0), (-60.0, 30.0), (-30.0, 25.0)):
            p = PiScoutPipeline({
                "camera": {"mount_pitch_deg": tilt},
                "geotagging": {"min_grazing_angle_by_tilt": by_tilt, "min_grazing_angle_deg": 20.0},
                "output": {"headless": True},
            })
            self.assertEqual(p.min_grazing_angle_deg, expected)

    def test_tracker_does_not_emit_missed_frames(self):
        from src.tracking.tracker import MultiObjectTracker
        tracker = MultiObjectTracker(iou_threshold=0.25, max_missed_frames=5, min_hits_to_confirm=2)
        det = Detection(
            bbox=BoundingBox(xmin=100, ymin=100, xmax=140, ymax=200, confidence=0.8),
            frame_idx=1,
            timestamp=0.1,
        )
        self.assertEqual(tracker.update([det], frame_idx=1), [])
        confirmed = tracker.update([det], frame_idx=2)
        self.assertEqual(len(confirmed), 1)
        tid = confirmed[0].track_id
        # Missed frame: must not emit stale track, but keep it alive for re-matching
        self.assertEqual(tracker.update([], frame_idx=3), [])
        self.assertIn(tid, tracker.active_tracks)
        # Re-detected before max_missed_frames: resumes same track_id
        resumed = tracker.update([det], frame_idx=4)
        self.assertEqual(len(resumed), 1)
        self.assertEqual(resumed[0].track_id, tid)

    def test_mavlink_relative_alt_and_staleness(self):
        reader = PixhawkMavlinkReader(
            default_altitude_m=20.0,
            origin_lat=17.0,
            origin_lon=78.0,
            stale_timeout_s=1.0,
            mock_if_missing=True,
        )
        now_mono = time.monotonic()
        with reader._lock:
            reader._lat = 17.385
            reader._lon = 78.486
            reader._relative_alt = 25.0
            reader._position_time = now_mono
            reader._gps_fix_type = 3
            reader._gps_fix_time = now_mono
            reader._roll_deg = 1.0
            reader._pitch_deg = -2.0
            reader._yaw_deg = 90.0
            reader._attitude_time = now_mono

            snap = reader._build_snapshot(time.time(), now_mono=now_mono)
            self.assertFalse(snap.using_defaults)
            self.assertEqual(snap.altitude_source, "relative_alt")
            self.assertAlmostEqual(snap.altitude_agl, 25.0)
            self.assertAlmostEqual(snap.latitude, 17.385)

            # Reject GPS if fix_type < 3
            reader._gps_fix_type = 2
            snap_nofix = reader._build_snapshot(time.time(), now_mono=now_mono)
            self.assertTrue(snap_nofix.using_defaults)
            self.assertAlmostEqual(snap_nofix.latitude, 17.0)

            # Enforce min_satellites and max_hdop gates when configured
            reader._gps_fix_type = 3
            reader.min_satellites = 10
            reader.max_hdop = 2.0
            reader._satellites = 8
            reader._gps_hdop = 1.2
            snap_low_sats = reader._build_snapshot(time.time(), now_mono=now_mono)
            self.assertTrue(snap_low_sats.using_defaults)
            self.assertEqual(snap_low_sats.gps_satellites, 8)
            self.assertAlmostEqual(snap_low_sats.gps_hdop, 1.2)

            reader._satellites = 12
            reader._gps_hdop = 2.5
            snap_high_hdop = reader._build_snapshot(time.time(), now_mono=now_mono)
            self.assertTrue(snap_high_hdop.using_defaults)

            reader._gps_hdop = 1.1
            snap_good = reader._build_snapshot(time.time(), now_mono=now_mono)
            self.assertFalse(snap_good.using_defaults)
            self.assertAlmostEqual(snap_good.latitude, 17.385)

            # Expire all streams past stale_timeout_s
            snap_stale = reader._build_snapshot(time.time(), now_mono=now_mono + 2.5)
            self.assertTrue(snap_stale.using_defaults)
            self.assertEqual(snap_stale.altitude_source, "default")
            self.assertAlmostEqual(snap_stale.altitude_agl, 20.0)

    def test_dedup_same_frame_guard_and_provenance(self):
        table = GlobalSurvivorTable(dedup_radius_m=15.0, min_detections_to_confirm=2)
        telem = Telemetry(
            timestamp=1.0,
            latitude=17.385,
            longitude=78.486,
            altitude_agl=15.0,
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            using_defaults=True,
            altitude_source="default",
            gps_timestamp_utc="2026-12-07T00:00:00.000+00:00",
            attitude_timestamp_utc="2026-12-07T00:00:00.010+00:00",
        )
        gt = Geotag(
            latitude=17.385,
            longitude=78.486,
            distance_from_drone_m=10.0,
            east_offset_m=0.0,
            north_offset_m=10.0,
            confidence=0.8,
            ray_grazing_angle_deg=53.1,
        )
        s1 = table.process_geotag(gt, 1.0, track_id=1, track_length=2, frame_idx=10, telemetry=telem, image_timestamp_utc="2026-12-07T00:00:00.000+00:00")
        self.assertIsNotNone(s1)
        self.assertEqual(s1.detection_count, 1)
        # Same frame_idx should not increment detection_count
        s1_dup = table.process_geotag(gt, 1.0, track_id=1, track_length=2, frame_idx=10, telemetry=telem)
        self.assertEqual(s1_dup.detection_count, 1)
        self.assertTrue(s1.using_defaults)
        self.assertEqual(len(s1.detection_records), 1)
        # Next frame appends in chronological order
        table.process_geotag(gt, 1.1, track_id=1, track_length=3, frame_idx=11, telemetry=telem)
        self.assertEqual([r["frame_id"] for r in s1.detection_records], [10, 11])

    def test_param_logger_writes_json_on_close(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = TelemetryParameterLogger(tmpdir, flush_interval=1)
            snap = Telemetry(
                timestamp=1.0,
                latitude=17.385,
                longitude=78.486,
                altitude_agl=12.5,
                yaw_deg=45.0,
                pitch_deg=-1.0,
                roll_deg=2.0,
                using_defaults=False,
                altitude_source="relative_alt",
                gps_timestamp_utc="2026-12-07T00:00:00.000+00:00",
                attitude_timestamp_utc="2026-12-07T00:00:00.010+00:00",
            )
            logger.log(snap)
            logger.close()

            for name in ("altitude", "attitude", "gps"):
                lines = (Path(tmpdir) / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 1)
                row = json.loads(lines[0])
                self.assertNotIn("frame_id", row)
                self.assertNotIn("time_boot_ms", row)
                self.assertNotIn("timestamp_utc", row)
                self.assertNotIn("gps_fix_type", row)
                self.assertIn("using_defaults", row)
            att_row = json.loads((Path(tmpdir) / "attitude.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(att_row["attitude_timestamp_utc"], "00:00:00.010 UTC")
            self.assertAlmostEqual(att_row["roll_deg"], 2.0)
            self.assertAlmostEqual(att_row["pitch_deg"], -1.0)
            self.assertAlmostEqual(att_row["yaw_deg"], 45.0)
            alt_row = json.loads((Path(tmpdir) / "altitude.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(alt_row["gps_timestamp_utc"], "00:00:00.000 UTC")
            self.assertNotIn("rangefinder_timestamp_utc", alt_row)

    def test_auto_detector_falls_back_to_onnx_when_ncnn_missing(self):
        pipeline = PiScoutPipeline({
            "detection": {
                "backend": "auto",
                "model_path": "models/nonexistent_ncnn_model",
                "fallback_onnx_path": "models/yolo11n_480.onnx",
                "imgsz": 640,
            }
        })
        detector = pipeline._create_detector()
        self.assertIsInstance(detector, OnnxPersonDetector)

    def test_mjpg_crash_safe_video_writer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = PiScoutPipeline({
                "output": {
                    "directory": tmpdir,
                    "record_video": True,
                    "video_codec": "MJPG",
                    "video_extension": ".mkv",
                }
            })
            pipeline._frame_width = 320
            pipeline._frame_height = 240
            pipeline.video_out_path = str(Path(tmpdir) / "test.mkv")
            writer = pipeline._open_video_writer()
            self.assertIsNotNone(writer)
            self.assertTrue(writer.isOpened())
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
            writer.release()
            self.assertTrue(Path(pipeline.video_out_path).exists())
            self.assertGreater(Path(pipeline.video_out_path).stat().st_size, 0)

    def test_onnx_detector_supports_yolo26_end2end_output(self):
        class _FakeSession:
            def run(self, _outputs, _feeds):
                preds = np.zeros((1, 300, 6), dtype=np.float32)
                # Person (class 0) above threshold inside 640x640 letterboxed 640x480 image (dw=0, dh=80, ratio=1.0)
                preds[0, 0] = [100.0, 180.0, 200.0, 380.0, 0.85, 0.0]
                # Non-person (class 2) above threshold -> must be filtered out
                preds[0, 1] = [10.0, 90.0, 50.0, 150.0, 0.95, 2.0]
                # Person below threshold -> must be filtered out
                preds[0, 2] = [300.0, 200.0, 350.0, 300.0, 0.10, 0.0]
                return [preds]

        detector = OnnxPersonDetector.__new__(OnnxPersonDetector)
        detector.model_path = "models/yolo26n_640.onnx"
        detector.confidence_threshold = 0.25
        detector.nms_threshold = 0.45
        detector.num_threads = 4
        detector.session = _FakeSession()
        detector.input_name = "images"
        detector.input_shape = (640, 640)
        detector.last_inference_ms = 0.0

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(image, frame_idx=5, timestamp=1.25)

        self.assertEqual(len(detections), 1)
        det = detections[0]
        self.assertEqual(det.bbox.class_id, 0)
        self.assertEqual(det.bbox.class_name, "person")
        self.assertAlmostEqual(det.bbox.confidence, 0.85, places=5)
        self.assertAlmostEqual(det.bbox.xmin, 100.0, places=2)
        self.assertAlmostEqual(det.bbox.ymin, 100.0, places=2)
        self.assertAlmostEqual(det.bbox.xmax, 200.0, places=2)
        self.assertAlmostEqual(det.bbox.ymax, 300.0, places=2)

    def test_cli_width_height_and_min_grazing_angle_overrides(self):
        base_cfg = {
            "camera": {"width": 1280, "height": 720, "mount_pitch_deg": -90.0},
            "geotagging": {
                "min_grazing_angle_deg": 45.0,
                "min_grazing_angle_by_tilt": {-90: 45.0, -60: 30.0, -30: 25.0},
            },
            "output": {"headless": True},
        }

        # 1. Explicit --width, --height, and --min-grazing-angle override YAML & per-tilt map
        cfg1 = json.loads(json.dumps(base_cfg))
        cfg1["geotagging"]["min_grazing_angle_by_tilt"] = {-90: 45.0, -60: 30.0, -30: 25.0}
        parser = build_arg_parser(cfg1)
        args = parser.parse_args(["--width", "1640", "--height", "1232", "--min-grazing-angle", "18.5"])
        apply_cli_overrides(cfg1, args)
        p1 = PiScoutPipeline(cfg1)
        self.assertEqual(p1.camera_width, 1640)
        self.assertEqual(p1.camera_height, 1232)
        self.assertAlmostEqual(p1.min_grazing_angle_deg, 18.5)

        # 2. When flags are omitted, --resolution works and per-tilt map remains active
        cfg2 = json.loads(json.dumps(base_cfg))
        cfg2["geotagging"]["min_grazing_angle_by_tilt"] = {-90: 45.0, -60: 30.0, -30: 25.0}
        parser2 = build_arg_parser(cfg2)
        args2 = parser2.parse_args(["--resolution", "1080", "--tilt", "-30"])
        apply_cli_overrides(cfg2, args2)
        p2 = PiScoutPipeline(cfg2)
        self.assertEqual(p2.camera_width, 1920)
        self.assertEqual(p2.camera_height, 1080)
        self.assertAlmostEqual(p2.min_grazing_angle_deg, 25.0)

        # 3. Single dimension --width overrides only width while keeping YAML height
        cfg3 = json.loads(json.dumps(base_cfg))
        parser3 = build_arg_parser(cfg3)
        args3 = parser3.parse_args(["--width", "1920"])
        apply_cli_overrides(cfg3, args3)
        p3 = PiScoutPipeline(cfg3)
        self.assertEqual(p3.camera_width, 1920)
        self.assertEqual(p3.camera_height, 720)

        # 4. Invalid flag bounds raise ValueError
        for bad_argv in (["--width", "0"], ["--height", "-10"], ["--min-grazing-angle", "-1"], ["--min-grazing-angle", "95"]):
            cfg_bad = json.loads(json.dumps(base_cfg))
            bad_args = build_arg_parser(cfg_bad).parse_args(bad_argv)
            with self.assertRaises(ValueError):
                apply_cli_overrides(cfg_bad, bad_args)

    def test_remote_codec_scout_flag_spec_includes_new_flags(self):
        import sys
        common_dir = str(Path(__file__).resolve().parents[2] / "common")
        if common_dir not in sys.path:
            sys.path.insert(0, common_dir)
        import remote_cmd_codec as rc

        spec_by_flag = {row[0]: row for row in rc.SCOUT_FLAG_SPEC}
        for flag in ("--width", "--height", "--min-grazing-angle"):
            self.assertIn(flag, spec_by_flag)
            self.assertFalse(spec_by_flag[flag][2])  # Unchecked by default

        # Default enabled flags omit unchecked new flags
        default_vals = {f: v for f, _k, en, v, _h in rc.SCOUT_FLAG_SPEC if en and v != ""}
        default_cli = rc.build_flag_args(rc.SCOUT_FLAG_SPEC, default_vals)
        self.assertNotIn("--width", default_cli)
        self.assertNotIn("--height", default_cli)
        self.assertNotIn("--min-grazing-angle", default_cli)

        # Checking/setting the new flags emits valid CLI args for pi_scout_runner.py
        custom_vals = dict(default_vals)
        custom_vals.update({"--width": "1640", "--height": "1232", "--min-grazing-angle": "22.5"})
        custom_cli = rc.build_flag_args(rc.SCOUT_FLAG_SPEC, custom_vals)
        self.assertIn("--width", custom_cli)
        self.assertEqual(custom_cli[custom_cli.index("--width") + 1], "1640")
        self.assertIn("--height", custom_cli)
        self.assertEqual(custom_cli[custom_cli.index("--height") + 1], "1232")
        self.assertIn("--min-grazing-angle", custom_cli)
        self.assertEqual(custom_cli[custom_cli.index("--min-grazing-angle") + 1], "22.5")

    def test_valid_geotag_hits_prevents_single_geotag_confirmation(self):
        """A track with skipped frames must accumulate min_detections valid geotags before confirming."""
        table = GlobalSurvivorTable(dedup_radius_m=6.0, min_detections_to_confirm=3)
        gt = Geotag(
            latitude=17.5192,
            longitude=78.3666,
            distance_from_drone_m=5.0,
            east_offset_m=0.0,
            north_offset_m=5.0,
            confidence=0.85,
            ray_grazing_angle_deg=60.0,
        )
        # Simulate track_total_frames=5 while valid geotag hits is 1, 2, then 3
        self.assertIsNone(table.process_geotag(gt, 1.0, track_id=1, track_length=1, frame_idx=10))
        self.assertIsNone(table.process_geotag(gt, 1.2, track_id=1, track_length=2, frame_idx=11))
        confirmed = table.process_geotag(gt, 1.4, track_id=1, track_length=3, frame_idx=12)
        self.assertIsNotNone(confirmed)
        self.assertEqual(confirmed.detection_count, 1)
        self.assertEqual(len(table.get_confirmed_survivors()), 1)


if __name__ == "__main__":
    unittest.main()
