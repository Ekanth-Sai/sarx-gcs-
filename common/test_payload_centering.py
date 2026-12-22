#!/usr/bin/env python3
"""Unit tests for attitude-compensated head centering, nadir projection, and speed control."""

from __future__ import annotations

import math
import os
import sys
import unittest
from collections import deque
import threading

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PI_DIR = os.path.join(ROOT, "pi_scripts")
GEO_DIR = os.path.join(ROOT, "geotag_vid_detection")
for p in (PI_DIR, GEO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from payload_delivery import (  # noqa: E402
    GotoDeadband,
    RobustTargetEstimator,
    SlidingWindowLockGate,
    SpeedController,
    _send_goto,
    compute_bay_command_latlon,
    estimate_head_ground_position,
    evaluate_lock_conditions,
    project_nadir_pixel_norm,
    resolve_cruise_circle_m,
    select_best_detection_for_nadir,
)
from saketh_servo import MavClient, Telemetry, get_effective_agl_m, haversine_m  # noqa: E402
from src.core.types import Telemetry as GeoTelemetry  # noqa: E402
from src.geometry.camera import CameraModel  # noqa: E402
from src.geometry.raycast import RayCastEngine, latlon_to_metric_offsets, metric_offsets_to_latlon  # noqa: E402
from pi_delivery_vision import draw_delivery_overlay  # noqa: E402


class FakeMav:
    def __init__(self):
        self.speeds: list[float] = []
        self.gotos: list[tuple] = []

    def set_speed(self, speed_mps: float) -> None:
        self.speeds.append(speed_mps)

    def goto(self, lat: float, lon: float, alt_m: float) -> None:
        self.gotos.append(("goto", lat, lon, alt_m))

    def goto_with_yaw(self, lat: float, lon: float, alt_m: float, yaw_deg: float) -> None:
        self.gotos.append(("goto_with_yaw", lat, lon, alt_m, yaw_deg))


class TestPayloadCentering(unittest.TestCase):
    def setUp(self) -> None:
        self.cam = CameraModel(width=1280, height=720, hfov_deg=94.4)
        self.engine = RayCastEngine(
            camera=self.cam,
            mount_pitch_deg=-90.0,
            mount_roll_deg=0.0,
            mount_yaw_deg=0.0,
            max_usable_range_m=60.0,
            min_grazing_angle_deg=25.0,
        )
        self.drone_lat = 17.519500
        self.drone_lon = 78.366500
        self.alt_m = 12.0

    def test_nadir_pixel_moves_opposite_tilt(self):
        # Level -> true nadir sits at exact image center (0.5, 0.5)
        u0, v0 = project_nadir_pixel_norm(self.cam, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0)
        self.assertAlmostEqual(u0, 0.5, places=4)
        self.assertAlmostEqual(v0, 0.5, places=4)

        # Nose-down (pitch=-10 deg) tilts belly camera backward (-X) -> straight-down nadir appears in TOP half (v < 0.5)
        u_p, v_p = project_nadir_pixel_norm(self.cam, roll_deg=0.0, pitch_deg=-10.0, yaw_deg=0.0)
        self.assertAlmostEqual(u_p, 0.5, places=4)
        self.assertLess(v_p, 0.40)

        # Right-wing-down (roll=+10 deg) tilts belly camera left (-Y) -> straight-down nadir appears in RIGHT half (u > 0.5)
        u_r, v_r = project_nadir_pixel_norm(self.cam, roll_deg=10.0, pitch_deg=0.0, yaw_deg=0.0)
        self.assertGreater(u_r, 0.55)
        self.assertAlmostEqual(v_r, 0.5, places=4)

    def test_head_ground_position_invariant_to_pitch_and_roll(self):
        # Place a stationary person 2.5 m North, 1.0 m East of drone
        person_lat, person_lon = metric_offsets_to_latlon(self.drone_lat, self.drone_lon, 2.5, 1.0)

        estimates = []
        for roll_d, pitch_d, yaw_d in ((0.0, 0.0, 0.0), (0.0, -10.0, 0.0), (6.0, -8.0, 45.0), (-5.0, 7.0, 210.0)):
            tlm = GeoTelemetry(
                timestamp=0.0,
                latitude=self.drone_lat,
                longitude=self.drone_lon,
                altitude_agl=self.alt_m,
                yaw_deg=yaw_d,
                pitch_deg=pitch_d,
                roll_deg=roll_d,
            )
            uv = self.engine.ground_point_to_pixel(person_lat, person_lon, tlm)
            self.assertIsNotNone(uv)
            u_norm, v_norm = uv[0] / self.cam.width, uv[1] / self.cam.height
            # Synthetic tight bbox centered on (u_norm, v_norm)
            det = {
                "xmin": u_norm - 0.01,
                "xmax": u_norm + 0.01,
                "ymin": v_norm - 0.01,
                "ymax": v_norm + 0.01,
                "conf": 0.8,
            }
            est = estimate_head_ground_position(
                det=det,
                head_y_ratio=0.5,
                lat=self.drone_lat,
                lon=self.drone_lon,
                alt_agl_m=self.alt_m,
                roll_deg=roll_d,
                pitch_deg=pitch_d,
                yaw_deg=yaw_d,
                engine=self.engine,
            )
            self.assertIsNotNone(est)
            err_m = haversine_m(person_lat, person_lon, est["lat"], est["lon"])
            self.assertLess(err_m, 0.05)
            estimates.append(est)

        # Verify ground distance stays ~hypot(2.5, 1.0) = 2.69 m across all tilt angles
        for est in estimates:
            self.assertAlmostEqual(est["dist_m"], math.hypot(2.5, 1.0), delta=0.05)

    def test_select_best_detection_uses_dynamic_nadir(self):
        det_opt = {"xmin": 0.48, "xmax": 0.52, "ymin": 0.48, "ymax": 0.52}
        det_nadir = {"xmin": 0.48, "xmax": 0.52, "ymin": 0.68, "ymax": 0.72}
        picked = select_best_detection_for_nadir([det_opt, det_nadir], head_y_ratio=0.5, nadir_norm=(0.5, 0.70))
        self.assertIs(picked, det_nadir)

    def test_robust_estimator_rejects_single_outlier_and_accepts_persistent_shift(self):
        est = RobustTargetEstimator(window=5, outlier_jump_m=4.0)
        lat0, lon0 = 17.519500, 78.366500
        est.update(lat0, lon0)
        lat1, lon1 = metric_offsets_to_latlon(lat0, lon0, 0.2, 0.1)
        est.update(lat1, lon1)

        # Single shadow spike 8 m North -> rejected, holds previous estimate
        bad_lat, bad_lon = metric_offsets_to_latlon(lat0, lon0, 8.0, 0.0)
        got_lat, got_lon, accepted = est.update(bad_lat, bad_lon)
        self.assertFalse(accepted)
        self.assertLess(haversine_m(lat0, lon0, got_lat, got_lon), 0.5)

        # Return to valid target clears pending outlier
        _, _, ok_back = est.update(lat0, lon0)
        self.assertTrue(ok_back)

        # Two consecutive detections at a new genuine spot (6 m East) -> accepted
        new_lat, new_lon = metric_offsets_to_latlon(lat0, lon0, 0.0, 6.0)
        _, _, acc1 = est.update(new_lat, new_lon)
        self.assertFalse(acc1)
        new_lat2, new_lon2 = metric_offsets_to_latlon(lat0, lon0, 0.1, 6.1)
        got_lat2, got_lon2, acc2 = est.update(new_lat2, new_lon2)
        self.assertTrue(acc2)
        self.assertLess(haversine_m(new_lat, new_lon, got_lat2, got_lon2), 0.5)

    def test_speed_controller_tiers_and_restore(self):
        mav = FakeMav()
        sc = SpeedController(mav, outer_speed=1.0, fine_speed=0.5, cruise_speed=5.0)
        sc.set_tier("outer")
        sc.set_tier("outer")  # no duplicate send
        sc.set_tier("fine")
        sc.set_tier("fine")   # no duplicate send
        sc.restore_cruise()
        sc.restore_cruise()   # no duplicate send
        self.assertEqual(mav.speeds, [1.0, 0.5, 5.0])

    def test_speed_controller_hysteresis_and_dropout_hold(self):
        mav = FakeMav()
        sc = SpeedController(
            mav, outer_speed=1.0, fine_speed=0.5, cruise_speed=5.0,
            hysteresis_m=0.5, min_switch_s=1.0,
        )
        sc.update_for_distance(2.0, fine_radius_m=1.2, now_mono=10.0)   # -> outer
        sc.update_for_distance(None, fine_radius_m=1.2, now_mono=10.5)  # dropout -> hold outer
        sc.update_for_distance(1.0, fine_radius_m=1.2, now_mono=10.8)   # cooldown active -> hold outer
        sc.update_for_distance(1.0, fine_radius_m=1.2, now_mono=11.1)   # -> fine
        sc.update_for_distance(1.4, fine_radius_m=1.2, now_mono=12.5)   # inside hysteresis (<=1.7) -> hold fine
        sc.update_for_distance(None, fine_radius_m=1.2, now_mono=13.0)  # dropout -> hold fine
        sc.update_for_distance(1.8, fine_radius_m=1.2, now_mono=13.5)   # > 1.7 -> outer
        sc.restore_cruise()
        self.assertEqual(mav.speeds, [1.0, 0.5, 1.0, 5.0])

    def test_resolve_cruise_circle_m(self):
        self.assertEqual(resolve_cruise_circle_m(0.0, 10.0), 0.8)
        self.assertEqual(resolve_cruise_circle_m(0.0, 12.0), 0.96)
        self.assertEqual(resolve_cruise_circle_m(0.0, 20.0), 1.6)
        self.assertEqual(resolve_cruise_circle_m(1.25, 20.0), 1.25)

    def test_sliding_window_lock_gate_marginal_outside(self):
        gate = SlidingWindowLockGate(required_frames=3, window_frames=12, window_s=2.5)
        self.assertEqual(gate.record(1, 10.0, has_det=True, in_circle=True, conditions_ok=True), (False, 1))
        self.assertEqual(gate.record(2, 10.2, has_det=True, in_circle=True, conditions_ok=True), (False, 2))
        # Marginal outside edge frame (far_outside=False) records False without clearing history
        self.assertEqual(
            gate.record(3, 10.4, has_det=True, in_circle=False, conditions_ok=True, far_outside=False),
            (False, 2),
        )
        # Next valid frame completes the 3-frame lock
        self.assertEqual(gate.record(4, 10.6, has_det=True, in_circle=True, conditions_ok=True), (True, 3))
        # Far outside detection still clears immediately
        self.assertEqual(
            gate.record(5, 10.8, has_det=True, in_circle=False, conditions_ok=True, far_outside=True),
            (False, 0),
        )

    def test_send_goto_temporary_heading_lock(self):
        mav = FakeMav()
        _send_goto(mav, 17.5, 78.3, 20.0, hold_yaw_deg=123.4)
        _send_goto(mav, 17.5, 78.3, 20.0, hold_yaw_deg=None)
        self.assertEqual(mav.gotos, [
            ("goto_with_yaw", 17.5, 78.3, 20.0, 123.4),
            ("goto", 17.5, 78.3, 20.0),
        ])

    def test_mavclient_attitude_interpolation_yaw_wrap(self):
        # Construct minimal MavClient shell without opening a socket
        c = object.__new__(MavClient)
        c._att_lock = threading.Lock()
        c._att_history = deque(maxlen=10)
        c._att_history.append((10.0, -2.0, 4.0, 358.0))
        c._att_history.append((10.2, 2.0, -4.0, 2.0))

        mid = c.get_attitude_at(10.1)
        self.assertIsNotNone(mid)
        r, p, y = mid
        self.assertAlmostEqual(r, 0.0, places=5)
        self.assertAlmostEqual(p, 0.0, places=5)
        # Shortest arc between 358 and 2 deg is 0 deg (not 180 deg)
        self.assertAlmostEqual(y, 0.0, places=5)

    def test_delivery_vision_dynamic_overlay_renders(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        dets = [{"xmin": 0.48, "xmax": 0.54, "ymin": 0.60, "ymax": 0.68, "conf": 0.7}]
        ov = {
            "nadir_x": 0.5,
            "nadir_y": 0.64,
            "circle_r_norm": 0.08,
            "dist_m": 0.35,
            "roll_deg": 1.2,
            "pitch_deg": -2.4,
            "phase": "LOCK",
            "level_ok": True,
            "settled_ok": True,
            "locked": True,
        }
        info, aligned = draw_delivery_overlay(
            frame, dets, head_y_ratio=0.5, center_tol=0.12, fps=6.0, inf_ms=50.0, recording=False, overlay=ov
        )
        self.assertIsNotNone(info)
        self.assertTrue(aligned)
        self.assertGreater(int(frame.sum()), 0)

        # Fallback static overlay still works
        frame2 = np.zeros((720, 1280, 3), dtype=np.uint8)
        info2, aligned2 = draw_delivery_overlay(
            frame2, dets, head_y_ratio=0.5, center_tol=0.12, fps=6.0, inf_ms=50.0, recording=False, overlay=None
        )
        self.assertIsNotNone(info2)
        self.assertFalse(aligned2)

    def test_overlay_selects_nearest_to_dynamic_nadir(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        det_opt = {"xmin": 0.48, "xmax": 0.52, "ymin": 0.48, "ymax": 0.52, "conf": 0.9}
        det_nadir = {"xmin": 0.48, "xmax": 0.52, "ymin": 0.68, "ymax": 0.72, "conf": 0.7}
        ov = {"nadir_x": 0.5, "nadir_y": 0.70, "circle_r_norm": 0.08, "phase": "CENTER", "alt_src": "RF", "rate_ok": True}
        info, _ = draw_delivery_overlay(
            frame, [det_opt, det_nadir], head_y_ratio=0.5, center_tol=0.12, fps=6.0, inf_ms=42.0, recording=False, overlay=ov
        )
        self.assertIsNotNone(info)
        self.assertAlmostEqual(info["anchor_y"], 0.70, places=3)

    def test_sliding_window_lock_gate(self):
        gate = SlidingWindowLockGate(required_frames=3, window_frames=6, window_s=1.5)
        # Valid frame 1, then missed frame 2, valid frame 3, duplicate poll frame 3, missed 4, valid 5 -> LOCK
        self.assertEqual(gate.record(1, 10.0, has_det=True, in_circle=True, conditions_ok=True), (False, 1))
        self.assertEqual(gate.record(2, 10.2, has_det=False, in_circle=False, conditions_ok=True), (False, 1))
        self.assertEqual(gate.record(3, 10.4, has_det=True, in_circle=True, conditions_ok=True), (False, 2))
        self.assertEqual(gate.record(3, 10.5, has_det=True, in_circle=True, conditions_ok=True), (False, 2))  # dup seq
        self.assertEqual(gate.record(4, 10.6, has_det=False, in_circle=False, conditions_ok=True), (False, 2))
        self.assertEqual(gate.record(5, 10.8, has_det=True, in_circle=True, conditions_ok=True), (True, 3))

        # Genuine out-of-circle detection clears window immediately
        self.assertEqual(gate.record(6, 11.0, has_det=True, in_circle=False, conditions_ok=True), (False, 0))

        # Window time expiry prevents stale frames from locking
        gate2 = SlidingWindowLockGate(required_frames=3, window_frames=6, window_s=1.5)
        gate2.record(1, 20.0, has_det=True, in_circle=True, conditions_ok=True)
        gate2.record(2, 20.2, has_det=True, in_circle=True, conditions_ok=True)
        locked, cnt = gate2.record(3, 22.0, has_det=True, in_circle=True, conditions_ok=True)
        self.assertFalse(locked)
        self.assertEqual(cnt, 1)

    def test_wind_tilt_and_angular_rate_gate(self):
        # Steady 8 deg wind lean with low angular rate -> allowed
        c1 = evaluate_lock_conditions(8.0, -7.5, 2.0, -3.0, 0.2, max_tilt_deg=9.0, max_att_rate_dps=10.0, max_settle_speed=0.35)
        self.assertTrue(all(c1.values()))
        # Level but actively pitching quickly -> blocked by rate
        c2 = evaluate_lock_conditions(2.0, 1.5, 2.0, 15.0, 0.2, max_tilt_deg=9.0, max_att_rate_dps=10.0, max_settle_speed=0.35)
        self.assertTrue(c2["attitude_ok"])
        self.assertFalse(c2["rate_ok"])
        # Excessive wind tilt -> blocked by attitude
        c3 = evaluate_lock_conditions(11.0, 0.0, 1.0, 1.0, 0.2, max_tilt_deg=9.0, max_att_rate_dps=10.0, max_settle_speed=0.35)
        self.assertFalse(c3["attitude_ok"])
        self.assertTrue(c3["rate_ok"])

    def test_goto_deadband(self):
        db = GotoDeadband(deadband_m=0.15, refresh_s=0.5)
        lat0, lon0 = 17.519500, 78.366500
        self.assertTrue(db.should_send(lat0, lon0, 6.0, 10.0))
        db.record_sent(lat0, lon0, 6.0, 10.0)
        # Small 0.08 m jitter inside keepalive -> suppressed
        j_lat, j_lon = metric_offsets_to_latlon(lat0, lon0, 0.08, 0.0)
        self.assertFalse(db.should_send(j_lat, j_lon, 6.0, 10.2))
        # Shift >= 0.15 m -> sent
        s_lat, s_lon = metric_offsets_to_latlon(lat0, lon0, 0.20, 0.0)
        self.assertTrue(db.should_send(s_lat, s_lon, 6.0, 10.2))
        # Altitude change -> sent
        self.assertTrue(db.should_send(j_lat, j_lon, 5.8, 10.2))
        # Keepalive elapsed -> sent
        self.assertTrue(db.should_send(j_lat, j_lon, 6.0, 10.6))

    def test_lever_arm_offset_rotation(self):
        target_lat, target_lon = 17.519500, 78.366500
        bay_off = (0.20, 0.0)  # payload bay 20 cm forward of Pixhawk
        for yaw_d, exp_n, exp_e in ((0.0, -0.20, 0.0), (90.0, 0.0, -0.20), (180.0, 0.20, 0.0), (270.0, 0.0, 0.20)):
            cmd_lat, cmd_lon = compute_bay_command_latlon(
                target_lat, target_lon, yaw_deg=yaw_d, pitch_deg=0.0, roll_deg=0.0, bay_offset_xy_m=bay_off
            )
            dn, de = latlon_to_metric_offsets(target_lat, target_lon, cmd_lat, cmd_lon)
            self.assertAlmostEqual(dn, exp_n, delta=0.02)
            self.assertAlmostEqual(de, exp_e, delta=0.02)

        # If camera is at origin and target sits directly under payload bay (+0.20 m ahead, yaw=0), dist_m from bay == 0
        det = {"xmin": 0.49, "xmax": 0.51, "ymin": 0.49, "ymax": 0.51, "conf": 0.8}
        est_cam = estimate_head_ground_position(
            det, 0.5, target_lat, target_lon, alt_agl_m=6.0, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0,
            engine=self.engine, cam_offset_xy_m=(-0.20, 0.0), bay_offset_xy_m=(0.0, 0.0),
        )
        self.assertIsNotNone(est_cam)
        self.assertAlmostEqual(est_cam["dist_m"], 0.20, delta=0.02)

    def test_effective_agl_rangefinder_and_fallback(self):
        tlm = Telemetry(rel_alt=8.0, roll_deg=10.0, pitch_deg=0.0, rangefinder_m=6.0, rangefinder_ts=100.0)
        agl, src = get_effective_agl_m(tlm, fallback_alt_m=6.0, use_rangefinder=True, now_mono=100.2)
        self.assertEqual(src, "RF")
        self.assertAlmostEqual(agl, 6.0 * math.cos(math.radians(10.0)), places=4)

        # Stale RF falls back to EKF rel_alt
        agl2, src2 = get_effective_agl_m(tlm, fallback_alt_m=6.0, use_rangefinder=True, now_mono=101.0)
        self.assertEqual(src2, "EKF")
        self.assertAlmostEqual(agl2, 8.0, places=4)

        # Disabled RF falls back to EKF rel_alt
        agl3, src3 = get_effective_agl_m(tlm, fallback_alt_m=6.0, use_rangefinder=False, now_mono=100.1)
        self.assertEqual(src3, "EKF")
        self.assertAlmostEqual(agl3, 8.0, places=4)

    def test_calibrated_forward_projection_roundtrip(self):
        K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = [-0.18, 0.05, 0.001, -0.001, 0.0]
        cam = CameraModel(width=1280, height=720, hfov_deg=None, distortion_coeffs=D, camera_matrix=K)
        for u, v in ((200.0, 150.0), (640.0, 360.0), (1100.0, 580.0)):
            ray = cam.pixel_to_ray(u, v)
            uv_rt = cam.project_point_to_pixel(ray)
            self.assertIsNotNone(uv_rt)
            self.assertAlmostEqual(uv_rt[0], u, delta=0.5)
            self.assertAlmostEqual(uv_rt[1], v, delta=0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
