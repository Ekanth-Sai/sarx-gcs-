import json
import os
import socket
import tempfile
import unittest

from pi_scout_pixhawk_direct import (
    ClosestCenterDirectTagger,
    DEFAULT_20M_ALT_AGL_M,
    DEFAULT_20M_DEDUP_RADIUS_M,
    DEFAULT_20M_MIN_DETECTIONS,
    PiScoutDirectPipeline,
    normalized_center_distance,
)
from src.core.types import BoundingBox, Detection, Telemetry
from src.geotagging.dedup_table import GlobalSurvivorTable
from src.tracking.tracker import MultiObjectTracker


def _det_at(cx: float, cy: float, frame_idx: int, ts: float, conf: float = 0.85) -> Detection:
    return Detection(
        bbox=BoundingBox(cx - 25.0, cy - 40.0, cx + 25.0, cy + 40.0, confidence=conf),
        frame_idx=frame_idx,
        timestamp=ts,
    )


def _telem(
    lat: float,
    lon: float,
    ts: float,
    roll: float = 1.0,
    pitch: float = 5.0,
    using_defaults: bool = False,
) -> Telemetry:
    return Telemetry(
        timestamp=ts,
        latitude=lat,
        longitude=lon,
        altitude_agl=20.0,
        yaw_deg=0.0,
        pitch_deg=pitch,
        roll_deg=roll,
        using_defaults=using_defaults,
        altitude_source="relative_alt",
    )


class TestPixhawkDirectTagging(unittest.TestCase):
    def test_20m_defaults_ignore_raycast_yaml_values(self):
        cfg = {
            "flight": {"default_altitude_agl_m": 10.0},
            "geotagging": {"dedup_radius_m": 2.0, "min_detections_to_confirm": 2},
        }
        p = PiScoutDirectPipeline(cfg)
        self.assertEqual(p.default_alt_agl, DEFAULT_20M_ALT_AGL_M)
        self.assertEqual(p.dedup_radius_m, DEFAULT_20M_DEDUP_RADIUS_M)
        self.assertEqual(p.min_detections, DEFAULT_20M_MIN_DETECTIONS)

    def test_picks_exact_closest_to_center_frame_on_pass(self):
        tracker = MultiObjectTracker(iou_threshold=0.1, min_hits_to_confirm=3, anchor_mode="center")
        tagger = ClosestCenterDirectTagger(min_detections=3, center_hysteresis=0.06, recede_frames=2)
        table = GlobalSurvivorTable(dedup_radius_m=8.0, min_detections_to_confirm=3)

        # Person moves across center (640, 360) at realistic 20m-alt speed (~25-30 px/frame)
        frames = [
            (1, 0.0, 640.0, 300.0, 17.385000, 78.486000),
            (2, 0.2, 640.0, 330.0, 17.385050, 78.486000),
            (3, 0.4, 640.0, 358.0, 17.385100, 78.486000),  # Closest to (640, 360)
            (4, 0.6, 640.0, 388.0, 17.385150, 78.486000),  # Receding (+0.072)
            (5, 0.8, 640.0, 418.0, 17.385200, 78.486000),  # Receding frame 2 -> emit!
        ]
        emitted_all = []
        for fidx, ts, cx, cy, lat, lon in frames:
            tracker.update([_det_at(cx, cy, fidx, ts)], fidx)
            emitted = tagger.update(
                tracker.active_tracks,
                _telem(lat, lon, ts),
                1280,
                720,
                ts,
                fidx,
                "2026-12-19T07:00:00Z",
                table,
            )
            emitted_all.extend(emitted)

        self.assertEqual(len(emitted_all), 1)
        confirmed = table.get_confirmed_survivors()
        self.assertEqual(len(confirmed), 1)
        self.assertAlmostEqual(confirmed[0].latitude, 17.385100, places=7)
        self.assertAlmostEqual(confirmed[0].longitude, 78.486000, places=7)

    def test_flushes_on_track_exit_near_center(self):
        tracker = MultiObjectTracker(iou_threshold=0.1, min_hits_to_confirm=3, anchor_mode="center")
        tagger = ClosestCenterDirectTagger(min_detections=3, exit_missed_frames=2)
        table = GlobalSurvivorTable(dedup_radius_m=8.0, min_detections_to_confirm=3)

        # Person reaches closest-to-center on frame 3, then leaves view immediately
        for fidx, ts, cy, lat in [
            (1, 0.0, 300.0, 17.385000),
            (2, 0.2, 330.0, 17.385040),
            (3, 0.4, 358.0, 17.385090),
        ]:
            tracker.update([_det_at(640.0, cy, fidx, ts)], fidx)
            emitted = tagger.update(
                tracker.active_tracks, _telem(lat, 78.486000, ts), 1280, 720, ts, fidx, "", table
            )
            self.assertEqual(emitted, [])

        # Two missed frames -> flushed with frame 3's coordinate
        emitted_exit = []
        for fidx, ts in [(4, 0.6), (5, 0.8)]:
            tracker.update([], fidx)
            emitted_exit.extend(
                tagger.update(
                    tracker.active_tracks, _telem(17.385200, 78.486000, ts), 1280, 720, ts, fidx, "", table
                )
            )
        self.assertEqual(len(emitted_exit), 1)
        confirmed = table.get_confirmed_survivors()
        self.assertEqual(len(confirmed), 1)
        self.assertAlmostEqual(confirmed[0].latitude, 17.385090, places=7)

    def test_dwell_timeout_confirms_stationary_hover(self):
        tracker = MultiObjectTracker(iou_threshold=0.1, min_hits_to_confirm=3, anchor_mode="center")
        tagger = ClosestCenterDirectTagger(min_detections=3, dwell_confirm_s=1.0)
        table = GlobalSurvivorTable(dedup_radius_m=8.0, min_detections_to_confirm=3)

        emitted = []
        for fidx, ts in [(1, 0.0), (2, 0.4), (3, 0.8), (4, 1.2)]:
            tracker.update([_det_at(640.0, 360.0, fidx, ts)], fidx)
            emitted.extend(
                tagger.update(
                    tracker.active_tracks, _telem(17.385555, 78.486555, ts), 1280, 720, ts, fidx, "", table
                )
            )
        self.assertEqual(len(emitted), 1)
        self.assertAlmostEqual(table.get_confirmed_survivors()[0].latitude, 17.385555, places=7)

    def test_tilted_frame_skipped_and_live_gps_beats_defaults(self):
        tracker = MultiObjectTracker(iou_threshold=0.1, min_hits_to_confirm=2, anchor_mode="center")
        tagger = ClosestCenterDirectTagger(
            min_detections=2, max_bank_deg=15.0, max_pitch_deg=18.0
        )
        table = GlobalSurvivorTable(dedup_radius_m=8.0, min_detections_to_confirm=2)

        # Frame 1: exact center pixel but steep 22 deg bank -> must be ignored
        tracker.update([_det_at(640.0, 360.0, 1, 0.0)], 1)
        tagger.update(
            tracker.active_tracks,
            _telem(17.380000, 78.480000, 0.0, roll=22.0),
            1280,
            720,
            0.0,
            1,
            "",
            table,
        )
        # Frame 2: slightly off-center with default/fallback telemetry
        tracker.update([_det_at(640.0, 340.0, 2, 0.2)], 2)
        tagger.update(
            tracker.active_tracks,
            _telem(17.381111, 78.481111, 0.2, using_defaults=True),
            1280,
            720,
            0.2,
            2,
            "",
            table,
        )
        # Frame 3: slightly farther from center, but live GPS -> replaces default telemetry
        tracker.update([_det_at(640.0, 300.0, 3, 0.4)], 3)
        tagger.update(
            tracker.active_tracks,
            _telem(17.385222, 78.486222, 0.4, using_defaults=False),
            1280,
            720,
            0.4,
            3,
            "",
            table,
        )
        flushed = tagger.flush_all(table)
        self.assertEqual(len(flushed), 1)
        confirmed = table.get_confirmed_survivors()
        self.assertEqual(len(confirmed), 1)
        self.assertAlmostEqual(confirmed[0].latitude, 17.385222, places=7)
        self.assertFalse(confirmed[0].using_defaults)

    def test_udp_control_protocol_compatibility(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "standby": True,
                "ctrl_port": 0,
                "output": {
                    "directory": tmpdir,
                    "record_video": False,
                    "headless": True,
                },
            }
            p = PiScoutDirectPipeline(cfg)
            # Bind ephemeral UDP port to avoid collisions
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()
            p.ctrl_port = port
            p._start_ctrl_server()

            client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            client.settimeout(2.0)
            try:
                client.sendto(json.dumps({"cmd": "start"}).encode("utf-8"), ("127.0.0.1", port))
                reply = json.loads(client.recvfrom(4096)[0].decode("utf-8"))
                self.assertTrue(reply["active"])
                self.assertIn("all_survivors", reply)
                self.assertIn("detections", reply)

                client.sendto(json.dumps({"cmd": "stop"}).encode("utf-8"), ("127.0.0.1", port))
                reply2 = json.loads(client.recvfrom(4096)[0].decode("utf-8"))
                self.assertFalse(reply2["active"])
            finally:
                client.close()
                p.shutdown()

    def test_normalized_center_distance_bounds(self):
        self.assertAlmostEqual(normalized_center_distance(640.0, 360.0, 1280, 720), 0.0)
        self.assertAlmostEqual(normalized_center_distance(0.0, 0.0, 1280, 720), 2.0 ** 0.5)


if __name__ == "__main__":
    unittest.main()
