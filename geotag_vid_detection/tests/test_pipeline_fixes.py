import io
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.camera.threaded_capture import ThreadedCamera
from src.core.types import Telemetry
from src.telemetry.mavlink_reader import PixhawkMavlinkReader
from pi_scout_runner import PiScoutPipeline, load_yaml_config


class TestPipelineFixes(unittest.TestCase):
    def test_timestamped_output_subfolder_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "output": {
                    "directory": tmpdir,
                    "live_json_filename": "",
                    "live_csv_filename": "",
                    "record_video": False,
                    "video_filename": "",
                }
            }
            with patch("pi_scout_runner.time.strftime", side_effect=["2026-12-01_16-00-00", "2026-12-01_16-05-00"]):
                p1 = PiScoutPipeline(cfg)
                p1._start_session()
                p2 = PiScoutPipeline(cfg)
                p2._start_session()

            try:
                self.assertNotEqual(p1.output_dir, p2.output_dir)
                self.assertTrue(os.path.isdir(p1.output_dir))
                self.assertTrue(os.path.isdir(p2.output_dir))
                self.assertEqual(os.path.dirname(p1.live_json_path), p1.output_dir)
                self.assertEqual(os.path.dirname(p1.live_csv_path), p1.output_dir)
                self.assertEqual(os.path.dirname(p1.video_out_path), p1.output_dir)
                self.assertTrue(p1.live_json_path.endswith("2026-12-01_16-00-00.json"))
                self.assertTrue(p1.live_csv_path.endswith("2026-12-01_16-00-00.csv"))
                self.assertTrue(p1.video_out_path.endswith("2026-12-01_16-00-00.mp4"))
            finally:
                if p1.param_logger is not None:
                    p1.param_logger.close()
                if p2.param_logger is not None:
                    p2.param_logger.close()

    def test_mavlink_get_telemetry_at_closest_timestamp(self):
        reader = PixhawkMavlinkReader(mock_if_missing=True)
        t1 = Telemetry(timestamp=100.0, latitude=17.0, longitude=78.0, altitude_agl=20.0, yaw_deg=10.0, pitch_deg=0.0, roll_deg=0.0)
        t2 = Telemetry(timestamp=100.5, latitude=17.1, longitude=78.1, altitude_agl=22.0, yaw_deg=25.0, pitch_deg=2.0, roll_deg=-2.0)
        t3 = Telemetry(timestamp=101.0, latitude=17.2, longitude=78.2, altitude_agl=24.0, yaw_deg=40.0, pitch_deg=4.0, roll_deg=-4.0)
        reader._telemetry_history.extend([t1, t2, t3])
        reader._latest_telemetry = t3

        matched = reader.get_telemetry_at(100.48)
        self.assertIsNotNone(matched)
        # alpha = 0.48 / 0.50 = 0.96 -> yaw = 10 + 0.96 * 15 = 24.4
        self.assertAlmostEqual(matched.yaw_deg, 24.4, places=4)
        self.assertAlmostEqual(matched.latitude, 17.0 + 0.96 * 0.1, places=6)
        self.assertAlmostEqual(matched.altitude_agl, 20.0 + 0.96 * 2.0, places=4)

        # Verify 0/360 degree wrap-around interpolation
        w1 = Telemetry(timestamp=200.0, latitude=17.0, longitude=78.0, altitude_agl=20.0, yaw_deg=350.0, pitch_deg=0.0, roll_deg=0.0)
        w2 = Telemetry(timestamp=201.0, latitude=17.0, longitude=78.0, altitude_agl=20.0, yaw_deg=10.0, pitch_deg=0.0, roll_deg=0.0)
        reader._telemetry_history.clear()
        reader._telemetry_history.extend([w1, w2])
        wrapped = reader.get_telemetry_at(200.5)
        self.assertIsNotNone(wrapped)
        self.assertAlmostEqual(wrapped.yaw_deg, 0.0, places=4)

    def test_scout_config_imx219_defaults(self):
        cfg = load_yaml_config("config/scout_config.yaml")
        self.assertEqual(cfg["camera"]["width"], 1280)
        self.assertEqual(cfg["camera"]["height"], 720)
        self.assertEqual(cfg["detection"]["target_fps"], 6)
        self.assertAlmostEqual(cfg["camera"]["hfov_deg"], 94.4)
        self.assertEqual(cfg["camera"]["shutter_us"], 2000)
        self.assertEqual(cfg["camera"]["exposure_mode"], "sport")
        self.assertEqual(cfg["camera"]["analogue_gain"], 0.0)
        self.assertTrue(cfg["camera"]["invert_vertical"])
        self.assertTrue(cfg["output"]["record_video"])
        self.assertEqual(cfg["output"]["video_extension"], ".mp4")
        self.assertEqual(cfg["output"]["video_codec"], "mp4v")
        self.assertEqual(cfg["geotagging"]["min_grazing_angle_deg"], 45.0)
        self.assertEqual(cfg["geotagging"]["anchor_mode"], "bottom_center")

    def test_fixed_shutter_sets_analogue_gain(self):
        cam = ThreadedCamera.__new__(ThreadedCamera)
        cam.shutter_us = 2000
        cam.exposure_mode = "sport"
        cam.analogue_gain = 0.0
        picam2 = MagicMock()
        cam._apply_picamera2_controls(picam2)
        picam2.set_controls.assert_called_once_with({
            "AeEnable": False,
            "ExposureTime": 2000,
            "AnalogueGain": 4.0,
        })

        cam.analogue_gain = 6.5
        picam2.reset_mock()
        cam._apply_picamera2_controls(picam2)
        picam2.set_controls.assert_called_once_with({
            "AeEnable": False,
            "ExposureTime": 2000,
            "AnalogueGain": 6.5,
        })

    def test_mavlink_stop_flushes_and_closes_serial_port(self):
        reader = PixhawkMavlinkReader(mock_if_missing=True)
        mock_port = MagicMock()
        mock_master = MagicMock()
        mock_master.port = mock_port
        reader._master = mock_master
        reader.is_connected = True

        reader.stop()

        mock_port.reset_input_buffer.assert_called_once()
        mock_port.reset_output_buffer.assert_called_once()
        self.assertFalse(mock_port.dtr)
        self.assertFalse(mock_port.rts)
        mock_master.close.assert_called_once()
        self.assertIsNone(reader._master)
        self.assertFalse(reader.is_connected)

    def test_invert_vertical_frame_orientation(self):
        cam = ThreadedCamera.__new__(ThreadedCamera)
        frame = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], dtype=np.uint8)

        cam.invert_vertical = False
        np.testing.assert_array_equal(cam._orient_frame(frame), frame)

        cam.invert_vertical = True
        flipped = cam._orient_frame(frame)
        np.testing.assert_array_equal(flipped[0], frame[1])
        np.testing.assert_array_equal(flipped[1], frame[0])

    def test_pipeline_reads_invert_vertical_from_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p_true = PiScoutPipeline({"camera": {"invert_vertical": True}, "output": {"directory": tmpdir}})
            p_false = PiScoutPipeline({"camera": {"invert_vertical": False}, "output": {"directory": tmpdir}})
            self.assertTrue(p_true.invert_vertical)
            self.assertFalse(p_false.invert_vertical)

    def test_read_mjpeg_frame_handles_fragmented_and_multi_frame_stream(self):
        img1 = np.full((1232, 1640, 3), 40, dtype=np.uint8)
        img2 = np.full((1232, 1640, 3), 200, dtype=np.uint8)
        ok1, enc1 = cv2.imencode(".jpg", img1)
        ok2, enc2 = cv2.imencode(".jpg", img2)
        self.assertTrue(ok1 and ok2)

        # Prefix noise + split across SOI marker (0xFF | 0xD8) + back-to-back frames
        payload = b"\x00\x11\x22" + enc1.tobytes() + enc2.tobytes()
        stream = io.BytesIO(payload)
        buf = bytearray()

        f1 = ThreadedCamera._read_mjpeg_frame(stream, buf, chunk_size=4)
        self.assertIsNotNone(f1)
        self.assertEqual(f1.shape, (1232, 1640, 3))
        self.assertLess(float(f1.mean()), 80.0)

        f2 = ThreadedCamera._read_mjpeg_frame(stream, buf, chunk_size=1024)
        self.assertIsNotNone(f2)
        self.assertEqual(f2.shape, (1232, 1640, 3))
        self.assertGreater(float(f2.mean()), 160.0)

        self.assertIsNone(ThreadedCamera._read_mjpeg_frame(stream, buf, chunk_size=1024))

    def test_init_csi_camera_picamera2_failure_closes_and_falls_back_to_mjpeg(self):
        cam = ThreadedCamera.__new__(ThreadedCamera)
        cam.target_width = 1640
        cam.target_height = 1232
        cam.target_fps = 10.0
        cam.shutter_us = 0
        cam.exposure_mode = "sport"
        cam.analogue_gain = 0.0
        cam.invert_vertical = True
        cam._picam2 = None
        cam._rpicam_proc = None
        cam._rpicam_buf = bytearray()
        from collections import deque
        cam._rpicam_stderr_tail = deque(maxlen=25)

        mock_picam2 = MagicMock()
        mock_picam2.sensor_modes = [{"size": (1640, 1232)}]
        mock_picam2.start.side_effect = RuntimeError("ABI mismatch")
        fake_picam_mod = types.SimpleNamespace(Picamera2=MagicMock(return_value=mock_picam2))

        img = np.zeros((1232, 1640, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        mock_proc = MagicMock()
        mock_proc.stdout = io.BytesIO(enc.tobytes())
        mock_proc.stderr = None

        with patch.dict(sys.modules, {"picamera2": fake_picam_mod}), \
             patch("src.camera.threaded_capture.shutil.which", return_value="/usr/bin/rpicam-vid"), \
             patch("src.camera.threaded_capture.subprocess.Popen", return_value=mock_proc) as popen_mock:
            ok_init = cam._init_csi_camera()

        self.assertTrue(ok_init)
        mock_picam2.close.assert_called_once()
        self.assertEqual(cam._backend, "rpicam")
        self.assertEqual((cam.actual_width, cam.actual_height), (1640, 1232))
        called_cmd = popen_mock.call_args[0][0]
        self.assertIn("--codec", called_cmd)
        self.assertEqual(called_cmd[called_cmd.index("--codec") + 1], "mjpeg")
        self.assertNotIn("yuv420", called_cmd)

    def test_init_csi_camera_picamera2_selects_matching_sensor_mode(self):
        cam = ThreadedCamera.__new__(ThreadedCamera)
        cam.target_width = 1640
        cam.target_height = 1232
        cam.target_fps = 10.0
        cam.shutter_us = 0
        cam.exposure_mode = "auto"
        cam.analogue_gain = 0.0
        cam.invert_vertical = False
        cam._picam2 = None
        cam._rpicam_proc = None
        cam._rpicam_buf = bytearray()
        from collections import deque
        cam._rpicam_stderr_tail = deque(maxlen=25)
        cam._thread = None
        cam._running = False
        cam.cap = None

        mock_picam2 = MagicMock()
        mock_picam2.sensor_modes = [{"size": (1640, 1232)}, {"size": (3280, 2464)}]
        mock_picam2.capture_array.return_value = np.zeros((1232, 1640, 3), dtype=np.uint8)
        fake_picam_mod = types.SimpleNamespace(Picamera2=MagicMock(return_value=mock_picam2))

        with patch.dict(sys.modules, {"picamera2": fake_picam_mod}):
            ok_init = cam._init_csi_camera()

        self.assertTrue(ok_init)
        self.assertEqual(cam._backend, "picamera2")
        mock_picam2.create_preview_configuration.assert_called_once_with(
            main={"format": "RGB888", "size": (1640, 1232)},
            sensor={"output_size": (1640, 1232)},
        )
        cam.stop()
        mock_picam2.stop.assert_called_once()
        mock_picam2.close.assert_called_once()

    def test_shutdown_releases_video_writers_before_camera_and_mavlink_stop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = PiScoutPipeline({"output": {"directory": tmpdir, "record_video": True}})
            events = []

            vw = MagicMock()
            vw.release.side_effect = lambda: events.append("video_release")
            rvw = MagicMock()
            rvw.release.side_effect = lambda: events.append("raw_video_release")
            cam = MagicMock()
            cam.stop.side_effect = lambda: (_ for _ in ()).throw(RuntimeError("camera hang"))
            mav = MagicMock()
            mav.stop.side_effect = lambda: events.append("mav_stop")

            p.video_writer = vw
            p.raw_video_writer = rvw
            p.camera = cam
            p.mavlink = mav
            p.detecting = True

            with patch("builtins.print", side_effect=BrokenPipeError("broken stdout")):
                p.shutdown()

            self.assertEqual(events[:2], ["video_release", "raw_video_release"])
            self.assertIn("mav_stop", events)
            self.assertIsNone(p.video_writer)
            self.assertIsNone(p.raw_video_writer)
            self.assertFalse(p.detecting)
            self.assertTrue(p._shutting_down)

    def test_mavlink_ignores_comp0_and_gcs_heartbeats_until_autopilot(self):
        from pymavlink import mavutil

        def _make_hb(sys_id, comp_id, mav_type, autopilot):
            hb = MagicMock()
            hb.get_type.return_value = "HEARTBEAT"
            hb.get_srcSystem.return_value = sys_id
            hb.get_srcComponent.return_value = comp_id
            hb.type = mav_type
            hb.autopilot = autopilot
            return hb

        hb_comp0 = _make_hb(1, 0, mavutil.mavlink.MAV_TYPE_GENERIC, mavutil.mavlink.MAV_AUTOPILOT_GENERIC)
        hb_gcs = _make_hb(255, 190, mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID)
        hb_bridge = _make_hb(1, 192, mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER, mavutil.mavlink.MAV_AUTOPILOT_INVALID)
        hb_ap = _make_hb(1, 1, mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA)

        mock_master = MagicMock()
        mock_master.port = None
        mock_master.recv_match.side_effect = [hb_comp0, hb_gcs, hb_bridge, hb_ap]

        reader = PixhawkMavlinkReader(connection_string="udpin:127.0.0.1:14551", timeout_s=5.0)
        reader._running = True

        with patch("pymavlink.mavutil.mavlink_connection", return_value=mock_master) as conn_mock:
            ok = reader._attempt_connection_to_port("udpin:127.0.0.1:14551")

        self.assertTrue(ok)
        self.assertEqual(reader.target_sys, 1)
        self.assertEqual(reader.target_comp, 1)
        self.assertEqual(mock_master.target_system, 1)
        self.assertEqual(mock_master.target_component, 1)
        conn_mock.assert_called_once_with(
            "udpin:127.0.0.1:14551",
            baud=115200,
            source_system=1,
            source_component=193,
            dialect="ardupilotmega",
        )
        # Verify ATTITUDE interval was requested against autopilot comp=1 (not comp=0)
        cmd_calls = mock_master.mav.command_long_send.call_args_list
        requested_msg_ids = [c.args[4] for c in cmd_calls]
        self.assertIn(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, requested_msg_ids)
        self.assertTrue(all(c.args[0] == 1 and c.args[1] == 1 for c in cmd_calls))
        # Verify MAV_DATA_STREAM_EXTRA1 fallback was requested against comp=1
        ds_calls = mock_master.mav.request_data_stream_send.call_args_list
        requested_streams = [c.args[2] for c in ds_calls]
        self.assertIn(mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, requested_streams)
        self.assertTrue(all(c.args[0] == 1 and c.args[1] == 1 for c in ds_calls))

    def test_mavlink_preserves_hdg_fallback_and_defaulted_fields(self):
        import time as _time
        reader = PixhawkMavlinkReader(stale_timeout_s=2.0)
        now_mono = _time.monotonic()
        with reader._lock:
            reader._lat = 17.5225
            reader._lon = 78.3675
            reader._relative_alt = 18.8
            reader._position_time = now_mono
            reader._gps_fix_type = 4
            reader._gps_fix_time = now_mono
            reader._hdg_deg = 135.5
            # ATTITUDE missing -> yaw falls back to _hdg_deg, defaulted_fields == ["attitude"]
            snap_no_att = reader._build_snapshot(_time.time(), now_mono=now_mono)
            self.assertTrue(snap_no_att.using_defaults)
            self.assertAlmostEqual(snap_no_att.yaw_deg, 135.5)
            self.assertAlmostEqual(snap_no_att.roll_deg, 0.0)
            self.assertAlmostEqual(snap_no_att.pitch_deg, 0.0)
            self.assertEqual(reader.get_defaulted_fields(), ["attitude"])

            # ATTITUDE arrives -> ATTITUDE.yaw takes precedence over _hdg_deg, defaulted_fields == []
            reader._roll_deg = 2.0
            reader._pitch_deg = -3.0
            reader._yaw_deg = 142.25
            reader._attitude_time = now_mono
            snap_live = reader._build_snapshot(_time.time(), now_mono=now_mono)
            self.assertFalse(snap_live.using_defaults)
            self.assertAlmostEqual(snap_live.yaw_deg, 142.25)
            self.assertEqual(reader.get_defaulted_fields(), [])

    def test_mavlink_explicit_udp_port_retains_full_timeout(self):
        reader = PixhawkMavlinkReader(connection_string="udpin:127.0.0.1:14551", timeout_s=10.0)
        reader._running = True
        observed_timeouts = []

        def _fake_attempt(_port):
            observed_timeouts.append(reader.timeout_s)
            return True

        with patch("src.telemetry.mavlink_reader.find_available_serial_ports", return_value=[]), \
             patch.object(reader, "_attempt_connection_to_port", side_effect=_fake_attempt):
            self.assertTrue(reader._connect())

        self.assertEqual(observed_timeouts, [10.0])


if __name__ == "__main__":
    unittest.main()
