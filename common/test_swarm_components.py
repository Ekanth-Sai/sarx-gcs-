#!/usr/bin/env python3
"""Unit tests for the multi-drone Scout + Payload Delivery components."""

import json
import os
import sys
import tempfile
import unittest
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "common"))
sys.path.insert(0, os.path.join(ROOT, "pi_scripts"))

import remote_cmd_codec as rc
from kml_coverage import generate_coverage_plan, parse_kml_boundary
from payload_delivery import compute_head_centering_velocity, load_targets, select_best_detection
from pi_cmd_bridge import TargetsReceiver


class TestSwarmComponents(unittest.TestCase):
    def test_survivor_codec_precision_and_ack(self):
        lat, lon = 17.5195261, 78.3665613
        raw = rc.make_survivor(survivor_id=7, lat=lat, lon=lon, conf=0.87, in_center=True, seq=12)
        frame = rc.unpack_frame(raw)
        self.assertIsNotNone(frame)
        self.assertEqual(frame["type"], rc.MSG_SURVIVOR)
        parsed = rc.parse_survivor(frame["body"], flags=frame["flags"])
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["id"], 7)
        self.assertAlmostEqual(parsed["lat"], lat, places=7)
        self.assertAlmostEqual(parsed["lon"], lon, places=7)
        self.assertAlmostEqual(parsed["conf"], 0.87, places=2)
        self.assertTrue(parsed["in_center"])

        ack_raw = rc.make_survivor_ack(7, seq=13)
        ack_frame = rc.unpack_frame(ack_raw)
        self.assertEqual(rc.parse_survivor_ack(ack_frame["body"]), 7)

    def test_status_and_flag_specs(self):
        raw = rc.make_status(True, None, False, 0, seq=3, survivor_count=4)
        frame = rc.unpack_frame(raw)
        st = rc.parse_status(frame["body"])
        self.assertEqual(st["survivor_count"], 4)
        self.assertTrue(st["scout_running"])
        self.assertFalse(st["mission_running"])

        sc_args = rc.build_flag_args(
            rc.SCOUT_SWEEP_FLAG_SPEC,
            {
                "--kml": "box.kml",
                "--alt": "20",
                "--delay": "5",
                "--speed": "4.0",
                "--corner-delay": "2.5",
                "--post-yaw-delay": "0.5",
                "--plan-grid": True,
                "--edge-margin": "1.0",
            },
        )
        self.assertEqual(
            sc_args,
            [
                "--kml", "box.kml",
                "--alt", "20.0",
                "--delay", "5",
                "--speed", "4.0",
                "--corner-delay", "2.5",
                "--post-yaw-delay", "0.5",
                "--plan-grid",
                "--edge-margin", "1.0",
            ],
        )

        self.assertIs(rc.get_scout_flag_spec("pi_scout_pixhawk_direct.py"), rc.SCOUT_DIRECT_FLAG_SPEC)
        self.assertIs(rc.get_scout_flag_spec("pi_scout_runner.py"), rc.SCOUT_FLAG_SPEC)
        direct_args = rc.build_flag_args(
            rc.get_scout_flag_spec("pi_scout_pixhawk_direct.py"),
            {"--model": "models/yolo26n_ncnn_model", "--fps": "6", "--dedup": "8.0", "--max-bank": "15.0"},
        )
        self.assertEqual(
            direct_args,
            ["--model", "models/yolo26n_ncnn_model", "--fps", "6.0", "--dedup", "8.0", "--max-bank", "15.0"],
        )

        pl_args = rc.build_flag_args(
            rc.PAYLOAD_DELIVERY_FLAG_SPEC,
            {
                "--targets": "staged_targets.json",
                "--alt": "12",
                "--drop-alt": "6",
                "--servo-channels": "9,10",
                "--cruise-circle-m": "0.8",
                "--drop-circle-m": "0.5",
                "--max-tilt-deg": "9.0",
                "--head-y-ratio": "0.5",
            },
        )
        self.assertIn("--drop-alt", pl_args)
        self.assertIn("6.0", pl_args)
        self.assertIn("--max-tilt-deg", pl_args)
        self.assertIn("--cruise-circle-m", pl_args)

    def test_targets_receiver_reassembly(self):
        targets = [{"id": 1, "lat": 17.5195, "lon": 78.3665}, {"id": 2, "lat": 17.5198, "lon": 78.3669}]
        raw = json.dumps({"targets": targets}, separators=(",", ":")).encode("utf-8")
        compressed = zlib.compress(raw)
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        chunks = [compressed[i : i + rc.MAX_BODY_SIZE] for i in range(0, len(compressed), rc.MAX_BODY_SIZE)]

        with tempfile.TemporaryDirectory() as tmpdir:
            rx = TargetsReceiver(tmpdir)
            meta_f = rc.unpack_frame(rc.make_targets_meta(len(chunks), crc))
            ok, _ = rx.on_meta(rc.parse_targets_meta(meta_f["body"]))
            self.assertTrue(ok)
            done = False
            for idx, ch in enumerate(chunks):
                cf = rc.unpack_frame(rc.make_targets_chunk(idx, ch))
                done, ok, _ = rx.on_chunk(rc.parse_targets_chunk(cf))
                self.assertTrue(ok)
            self.assertTrue(done)
            loaded = load_targets(os.path.join(tmpdir, "staged_targets.json"), None, default_alt=12.0)
            self.assertEqual(len(loaded), 2)
            self.assertAlmostEqual(loaded[1]["lat"], 17.5198, places=6)

    def test_kml_4point_coverage_plan(self):
        kml_content = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
  <Placemark><name>P1</name><Point><coordinates>78.3660,17.5190,0</coordinates></Point></Placemark>
  <Placemark><name>P3</name><Point><coordinates>78.3670,17.5198,0</coordinates></Point></Placemark>
  <Placemark><name>P2</name><Point><coordinates>78.3670,17.5190,0</coordinates></Point></Placemark>
  <Placemark><name>P4</name><Point><coordinates>78.3660,17.5198,0</coordinates></Point></Placemark>
</Document>
</kml>"""
        with tempfile.NamedTemporaryFile("w", suffix=".kml", delete=False) as tf:
            tf.write(kml_content)
            kml_path = tf.name
        try:
            pts = parse_kml_boundary(kml_path)
            self.assertEqual(len(pts), 4)
            plan = generate_coverage_plan(kml_path, alt_m=12.0, spacing_m=15.0)
            self.assertGreater(plan.area_m2, 5000.0)
            self.assertGreaterEqual(len(plan.waypoints_latlon), 6)
            self.assertGreater(plan.total_distance_m, 200.0)
        finally:
            os.remove(kml_path)

    def test_head_centering_velocity_directions(self):
        # Target directly above image center -> move forward (+vx), vy ~ 0
        det_above = {"xmin": 0.45, "xmax": 0.55, "ymin": 0.10, "ymax": 0.30}
        vx, vy, ex, ey = compute_head_centering_velocity(
            det_above, head_y_ratio=0.35, gain=1.0, max_speed=0.8, cam_yaw_deg=0.0
        )
        self.assertGreater(vx, 0.0)
        self.assertAlmostEqual(vy, 0.0, places=5)
        self.assertLess(ey, 0.0)

        # Target to the right of image center -> move right (+vy)
        det_right = {"xmin": 0.70, "xmax": 0.80, "ymin": 0.45, "ymax": 0.55}
        vx2, vy2, ex2, ey2 = compute_head_centering_velocity(
            det_right, head_y_ratio=0.5, gain=1.0, max_speed=0.8, cam_yaw_deg=0.0
        )
        self.assertAlmostEqual(vx2, 0.0, places=5)
        self.assertGreater(vy2, 0.0)

        # Select closest detection to center
        best = select_best_detection([det_above, det_right], head_y_ratio=0.5)
        self.assertEqual(best, det_right)


if __name__ == "__main__":
    unittest.main(verbosity=2)
