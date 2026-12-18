#!/usr/bin/env python3
"""Payload Delivery Drone Script — Target Navigation + Visual Head-Centering + Servo Drop.

Workflow:
  1. Load survivor target coordinates from --targets (JSON uploaded by Ground Station
     or .kml) and resolve active Pixhawk servo channels (--servo-channels / --ignore-servos).
  2. Pre-arm checks, close active servos (900 us), enter GUIDED, ARM, takeoff to --alt,
     and start vision (pi_scout_runner.py on --vision-port).
  3. For each target survivor coordinate:
       a. Navigate to (lat, lon) at cruise altitude --alt (using Pixhawk default speed).
       b. Hover and wait up to --search-wait seconds for downward (-90 deg) camera
          detection from pi_scout_runner.py.
       c. Visually center the drone over the person's head (--head-y-ratio inside bbox)
          using MAV_FRAME_BODY_OFFSET_NED velocity control until centered for
          --center-frames consecutive checks.
       d. If 0 < --drop-alt < --alt, descend to --drop-alt while maintaining centering.
       e. Release payload via next active Pixhawk servo channel (MAV_CMD_DO_SET_SERVO),
          hold --servo-hold seconds (and optionally --servo-reclose), then climb back to --alt.
  4. Return to stored takeoff/launch coordinate (or --land) and LAND.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from saketh_servo import (  # noqa: E402
    MavClient,
    Waypoint,
    check_guided_and_armed,
    haversine_m,
    mav_result_name,
    parse_kml,
    parse_lat_lon,
    parse_servo_channels,
    resolve_active_servos,
    run_servo_dry_run,
)


class DeliveryVisionClient:
    """Fast localhost UDP client for pi_scout_runner.py control and live bounding boxes."""

    def __init__(self, port: int = 14560):
        self.addr = ("127.0.0.1", port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.12)
        self.active: Optional[bool] = None
        self.detections: List[Dict[str, Any]] = []
        self.det_age_s: Optional[float] = None
        self.frame_seq: int = 0
        self._last_ok: float = 0.0
        self._lock = threading.Lock()

    def send_cmd_sync(self, cmd: str) -> bool:
        with self._lock:
            try:
                self.sock.sendto(json.dumps({"cmd": cmd}).encode("utf-8"), self.addr)
                data, _ = self.sock.recvfrom(16384)
                reply = json.loads(data.decode("utf-8"))
                self.active = bool(reply.get("active", False))
                raw_dets = reply.get("detections")
                self.detections = [dict(d) for d in raw_dets] if isinstance(raw_dets, list) else []
                self.det_age_s = reply.get("det_age_s")
                self.frame_seq = int(reply.get("frame_seq", 0))
                self._last_ok = time.time()
                return True
            except Exception:
                if self._last_ok == 0.0 or (time.time() - self._last_ok) > 3.0:
                    self.active = None
                    self.detections = []
                    self.det_age_s = None
                return False

    def start(self) -> None:
        threading.Thread(target=self.send_cmd_sync, args=("start",), daemon=True).start()

    def stop(self) -> None:
        self.send_cmd_sync("stop")

    def poll_detections(self) -> Tuple[List[Dict[str, Any]], Optional[float], int]:
        self.send_cmd_sync("status")
        with self._lock:
            return list(self.detections), self.det_age_s, self.frame_seq


def send_body_velocity(
    mav: MavClient,
    vx_fwd: float,
    vy_right: float,
    vz_down: float = 0.0,
) -> None:
    """Send body-frame velocity command in ArduPilot GUIDED mode."""
    with mav._mav_lock:
        mav.master.mav.set_position_target_local_ned_send(
            0,
            mav._target_sys,
            mav._target_comp,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            0b0000111111000111,  # vx, vy, vz active
            0, 0, 0,
            float(vx_fwd), float(vy_right), float(vz_down),
            0, 0, 0,
            0, 0,
        )


def compute_head_centering_velocity(
    det: Dict[str, Any],
    head_y_ratio: float,
    gain: float,
    max_speed: float,
    cam_yaw_deg: float,
) -> Tuple[float, float, float, float]:
    """Compute (vx_fwd, vy_right, err_x, err_y) to center drone on person's head.

    Image coords are normalized [0..1] for bbox edges, with (0.5, 0.5) as frame center.
    err_x, err_y are normalized [-1..+1] offsets from center (+x right, +y down).
    For a downward (-90 deg) camera with top=drone nose (cam_yaw_deg=0):
      - target above center (err_y < 0) => fly forward (vx > 0)
      - target right of center (err_x > 0) => fly right (vy > 0)
    """
    xmin = float(det.get("xmin", 0.5))
    xmax = float(det.get("xmax", 0.5))
    ymin = float(det.get("ymin", 0.5))
    ymax = float(det.get("ymax", 0.5))

    anchor_x = 0.5 * (xmin + xmax)
    anchor_y = ymin + max(0.0, min(1.0, float(head_y_ratio))) * max(0.0, ymax - ymin)

    err_x = (anchor_x - 0.5) * 2.0
    err_y = (anchor_y - 0.5) * 2.0

    vx_cam = -err_y * gain
    vy_cam = err_x * gain

    theta = math.radians(cam_yaw_deg)
    ca = math.cos(theta)
    sa = math.sin(theta)
    vx = vx_cam * ca - vy_cam * sa
    vy = vx_cam * sa + vy_cam * ca

    speed = math.hypot(vx, vy)
    if speed > max_speed > 0.0:
        scale = max_speed / speed
        vx *= scale
        vy *= scale

    return vx, vy, err_x, err_y


def select_best_detection(dets: List[Dict[str, Any]], head_y_ratio: float) -> Optional[Dict[str, Any]]:
    """Pick the detection whose head anchor is closest to the image center."""
    if not dets:
        return None
    best = None
    best_dist = float("inf")
    for d in dets:
        xmin = float(d.get("xmin", 0.5))
        xmax = float(d.get("xmax", 0.5))
        ymin = float(d.get("ymin", 0.5))
        ymax = float(d.get("ymax", 0.5))
        ax = 0.5 * (xmin + xmax) - 0.5
        ay = (ymin + head_y_ratio * max(0.0, ymax - ymin)) - 0.5
        dist = math.hypot(ax, ay)
        if dist < best_dist:
            best_dist = dist
            best = d
    return best


def load_targets(targets_path: Optional[str], kml_path: Optional[str], default_alt: float) -> List[Dict[str, Any]]:
    """Load delivery target list from JSON or KML."""
    src = targets_path or kml_path
    if not src:
        raise ValueError("Provide --targets <json/kml> or --kml <kml>")
    if not os.path.isabs(src) and not os.path.exists(src):
        candidate = os.path.join(SCRIPT_DIR, src)
        if os.path.exists(candidate):
            src = candidate
    if not os.path.exists(src):
        raise FileNotFoundError(f"Targets file not found: {src}")

    if src.lower().endswith(".kml"):
        wps = parse_kml(src, default_alt, use_kml_alt=False)
        return [
            {"id": idx, "lat": wp.lat, "lon": wp.lon, "alt": wp.alt}
            for idx, wp in enumerate(wps, 1)
        ]

    with open(src, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        items = raw.get("targets") if isinstance(raw.get("targets"), list) else raw.get("survivors", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unsupported JSON target structure in {src}")

    targets: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue
        lat = float(item.get("lat", item.get("latitude")))
        lon = float(item.get("lon", item.get("longitude")))
        alt = float(item.get("alt", default_alt))
        if alt <= 0:
            alt = default_alt
        tid = int(item.get("id", item.get("survivor_id", idx)))
        targets.append({"id": tid, "lat": lat, "lon": lon, "alt": alt})
    return targets


def center_on_head(
    mav: MavClient,
    vision: DeliveryVisionClient,
    hold_lat: float,
    hold_lon: float,
    alt_m: float,
    args: argparse.Namespace,
    guided_lost: int,
    timeout_s: float,
) -> Tuple[bool, bool, int]:
    """Run closed-loop visual centering on person's head.

    Returns (abort_ok, centered_ok, updated_guided_lost).
    """
    start_ts = time.time()
    centered_streak = 0
    last_log = 0.0
    last_seq = -1

    while True:
        tlm = mav.snapshot()
        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
        if not ok:
            return False, False, guided_lost

        elapsed = time.time() - start_ts
        if elapsed > timeout_s:
            send_body_velocity(mav, 0.0, 0.0, 0.0)
            return True, False, guided_lost

        dets, det_age, fseq = vision.poll_detections()
        fresh = bool(dets) and (det_age is None or det_age <= 0.7)
        det = select_best_detection(dets, args.head_y_ratio) if fresh else None

        if det is None:
            centered_streak = 0
            # Hold GPS spot while waiting for detection
            mav.goto(hold_lat, hold_lon, alt_m)
            if time.time() - last_log >= 1.5:
                last_log = time.time()
                print(f"[center] Waiting for person in bottom camera ({elapsed:.1f}/{timeout_s:.1f}s)...")
            time.sleep(0.1)
            continue

        vx, vy, ex, ey = compute_head_centering_velocity(
            det,
            head_y_ratio=args.head_y_ratio,
            gain=args.center_gain,
            max_speed=args.max_center_speed,
            cam_yaw_deg=args.cam_yaw_deg,
        )

        in_tol = abs(ex) <= args.center_tol and abs(ey) <= args.center_tol
        if in_tol:
            send_body_velocity(mav, 0.0, 0.0, 0.0)
            if fseq != last_seq or last_seq == 0:
                centered_streak += 1
                last_seq = fseq
            if time.time() - last_log >= 0.8:
                last_log = time.time()
                print(
                    f"[center] Aligned ({centered_streak}/{args.center_frames}) "
                    f"err=({ex:+.2f}, {ey:+.2f})"
                )
            if centered_streak >= args.center_frames:
                return True, True, guided_lost
        else:
            centered_streak = 0
            last_seq = fseq
            send_body_velocity(mav, vx, vy, 0.0)
            if time.time() - last_log >= 1.0:
                last_log = time.time()
                print(
                    f"[center] Repositioning -> vx={vx:+.2f} vy={vy:+.2f} m/s | "
                    f"head_err=({ex:+.2f}, {ey:+.2f})"
                )

        time.sleep(0.1)


def hover_and_drop_servo(
    mav: MavClient,
    lat: float,
    lon: float,
    alt_m: float,
    target_id: int,
    drop_num: int,
    ch: int,
    current_pwm: int,
    open_pwm: int,
    close_pwm: int,
    hold_s: float,
    reclose: bool,
    guided_lost: int,
) -> Tuple[bool, int, int]:
    """Hold current centered coordinate and actuate the payload release servo."""
    target_pwm = open_pwm if current_pwm == close_pwm else close_pwm
    action_label = "OPEN" if target_pwm == open_pwm else "CLOSE"
    print(
        f"[drop] Target #{target_id} (drop #{drop_num}): "
        f"ch {ch} ({current_pwm} -> {target_pwm} us, {action_label}) at ({lat:.7f}, {lon:.7f})..."
    )
    ack_ok, ack_res = mav.set_servo(ch, target_pwm, wait_ack=True, timeout=1.5)
    print(f"[drop] Target #{target_id}: ch {ch} ACK={mav_result_name(ack_res)} (ok={ack_ok})")

    hold_end = time.time() + max(0.0, hold_s)
    while time.time() < hold_end:
        tlm = mav.snapshot()
        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
        if not ok:
            return False, guided_lost, target_pwm
        mav.goto(lat, lon, alt_m)
        time.sleep(0.1)

    final_pwm = target_pwm
    if reclose and target_pwm != close_pwm:
        print(f"[drop] Target #{target_id}: re-closing ch {ch} -> {close_pwm} us")
        mav.set_servo(ch, close_pwm, wait_ack=True, timeout=1.5)
        final_pwm = close_pwm
        reclose_end = time.time() + 0.4
        while time.time() < reclose_end:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return False, guided_lost, final_pwm
            mav.goto(lat, lon, alt_m)
            time.sleep(0.1)

    return True, guided_lost, final_pwm


def run_mission(args: argparse.Namespace) -> int:
    try:
        all_channels = parse_servo_channels(args.servo_channels, allow_empty=False)
    except ValueError as exc:
        print(f"[error] Invalid --servo-channels: {exc}")
        return 1

    ignore_channels: List[int] = []
    if args.ignore_servos.strip():
        try:
            ignore_channels = parse_servo_channels(args.ignore_servos, allow_empty=True)
        except ValueError as exc:
            print(f"[error] Invalid --ignore-servos: {exc}")
            return 1

    servo_channels = resolve_active_servos(all_channels, ignore_channels)
    if not servo_channels:
        print("[error] No active servo channels remain after applying --ignore-servos.")
        return 1

    try:
        targets = load_targets(args.targets, args.kml, args.alt)
    except Exception as exc:
        print(f"[error] Failed loading targets: {exc}")
        return 1

    if not targets:
        print("[error] Target list is empty. Upload or assign survivor coordinates first.")
        return 1

    launch_pt: Optional[Tuple[float, float]] = parse_lat_lon(args.launch) if args.launch else None
    land_pt: Optional[Tuple[float, float]] = parse_lat_lon(args.land) if args.land else None
    if args.land_at_launch and land_pt is None:
        if launch_pt is None:
            print("[error] --land-at-launch requires --launch LAT,LON")
            return 1
        land_pt = launch_pt

    drop_alt = args.drop_alt if args.drop_alt > 0.0 else args.alt

    print("=" * 64)
    print("  PAYLOAD DELIVERY DRONE — HEAD-CENTERING + SERVO DROP")
    print("=" * 64)
    print(f"  Targets        : {len(targets)}")
    print(f"  Cruise Alt     : {args.alt:.1f} m | Drop Alt: {drop_alt:.1f} m")
    print(f"  Active Servos  : {servo_channels} (open={args.servo_open_pwm}us, close={args.servo_close_pwm}us)")
    print(f"  Centering      : tol={args.center_tol:.2f}, head_y={args.head_y_ratio:.2f}, frames={args.center_frames}")
    for i, t in enumerate(targets, 1):
        ch = servo_channels[(i - 1) % len(servo_channels)]
        print(f"    Target #{t['id']:2d}: ({t['lat']:.7f}, {t['lon']:.7f}) -> Servo ch {ch}")
    print("=" * 64)

    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    mav = MavClient(args.conn, baud=args.baud)
    vision: Optional[DeliveryVisionClient] = None

    try:
        if not mav.wait_heartbeat(timeout=30.0):
            print("[error] No MAVLink heartbeat received.")
            return 1
        mav.start()

        vision = DeliveryVisionClient(args.vision_port)
        if vision.send_cmd_sync("status"):
            print(f"[vision] Connected to pi_scout_runner on UDP 127.0.0.1:{args.vision_port}")
        else:
            print(f"[warn] pi_scout_runner not responding on UDP 127.0.0.1:{args.vision_port}")

        time.sleep(1.0)
        tlm = mav.snapshot()
        print(
            f"[tlm] GPS fix={tlm.fix_type}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}, "
            f"batt={tlm.battery_remaining}%, mode={tlm.mode}, armed={tlm.armed}"
        )

        if args.dry_run:
            return run_servo_dry_run(
                mav=mav,
                servo_channels=servo_channels,
                open_pwm=args.servo_open_pwm,
                close_pwm=args.servo_close_pwm,
                dwell_s=args.dry_run_dwell,
            )

        if args.delay > 0:
            print(f"\n[countdown] Starting Payload Delivery in {args.delay} seconds (Ctrl+C to abort)...")
            try:
                for sec in range(args.delay, 0, -1):
                    print(f"  T-{sec:2d}s ...", flush=True)
                    time.sleep(1.0)
            except KeyboardInterrupt:
                print("\n[abort] Countdown cancelled.")
                return 0

        # Pre-arm checks
        print("\n[prearm] Waiting for valid GPS 3D fix...")
        last_stream_req = time.time()
        while True:
            tlm = mav.snapshot()
            if tlm.last_heartbeat > 0 and (time.time() - tlm.last_heartbeat) > 5.0:
                print("[error] FC heartbeat lost. Aborting.")
                return 1
            if (
                tlm.fix_type >= 3
                and tlm.satellites >= args.min_sats
                and tlm.hdop <= args.max_hdop
                and tlm.lat != 0.0
                and tlm.lon != 0.0
            ):
                break
            if (not tlm.gps_seen or not tlm.global_pos_seen) and time.time() - last_stream_req >= 4.0:
                last_stream_req = time.time()
                mav.request_streams()
            time.sleep(1.0)

        if 0 <= tlm.battery_remaining <= 15:
            print(f"[error] Battery too low ({tlm.battery_remaining}%). Aborting.")
            return 1

        samples: List[Tuple[float, float]] = []
        for _ in range(5):
            s = mav.snapshot()
            if s.lat != 0.0 and s.lon != 0.0:
                samples.append((s.lat, s.lon))
            time.sleep(0.2)
        if not samples:
            samples = [(tlm.lat, tlm.lon)]
        takeoff_lat = sum(p[0] for p in samples) / len(samples)
        takeoff_lon = sum(p[1] for p in samples) / len(samples)
        print(f"[takeoff] Stored takeoff coordinate: lat={takeoff_lat:.7f}, lon={takeoff_lon:.7f}")

        land_wp = (
            Waypoint(land_pt[0], land_pt[1], args.alt)
            if land_pt is not None
            else Waypoint(takeoff_lat, takeoff_lon, args.alt)
        )

        # Safety checks
        if args.alt <= 0.0 or args.alt > args.max_alt:
            print(f"[error] Cruise alt {args.alt:.1f}m out of range.")
            return 1
        for i, t in enumerate(targets, 1):
            d = haversine_m(takeoff_lat, takeoff_lon, t["lat"], t["lon"])
            if d > args.max_wp_dist:
                print(f"[error] Target {i} is {d:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting.")
                return 1

        # Close active servos before arming
        servo_state: Dict[int, int] = {ch: args.servo_close_pwm for ch in servo_channels}
        if not args.no_servo_init_close:
            print(f"[servo] Setting active servos {servo_channels} -> CLOSED ({args.servo_close_pwm} us)...")
            for ch in servo_channels:
                mav.set_servo(ch, args.servo_close_pwm, wait_ack=True, timeout=1.5)
                time.sleep(0.1)

        # GUIDED + ARM + Takeoff
        if tlm.mode.upper() != "GUIDED":
            mav.set_mode("GUIDED")
            deadline = time.time() + 6.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.mode.upper() == "GUIDED":
                    break
                time.sleep(0.2)
            if tlm.mode.upper() != "GUIDED":
                print(f"[error] Failed to enter GUIDED (current={tlm.mode}).")
                return 1

        if not tlm.armed:
            mav.arm()
            deadline = time.time() + 8.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.armed:
                    break
                if tlm.last_arm_ack_result not in (None, 0, 5):
                    print(f"[error] Arm rejected ({mav_result_name(tlm.last_arm_ack_result)}).")
                    return 1
                time.sleep(0.2)
            if not tlm.armed:
                print("[error] Arm timeout.")
                return 1

        print(f"[takeoff] Commanding takeoff to {args.alt:.1f} m...")
        vision.start()
        mav.takeoff(args.alt)
        takeoff_start = time.time()
        guided_lost = 0

        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
            if tlm.last_takeoff_ack_result not in (None, 0, 5):
                print(f"[error] Takeoff rejected -> LAND.")
                mav.land()
                return 1
            if tlm.rel_alt >= 0.95 * args.alt:
                print(f"[takeoff] Reached {tlm.rel_alt:.1f} m.")
                break
            elapsed = time.time() - takeoff_start
            if (elapsed > 35.0 and tlm.rel_alt < 0.5 * args.alt) or elapsed > 60.0:
                print("[error] Takeoff timeout -> LAND.")
                mav.land()
                return 1
            time.sleep(0.1)

        if launch_pt is not None:
            tlm = mav.snapshot()
            if haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1]) > args.accept_radius:
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(launch_pt[0], launch_pt[1], args.alt)
                    if haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1]) <= args.accept_radius:
                        break
                    time.sleep(0.1)

        # Deliver payload to each survivor target
        drops_done = 0
        for idx, tgt in enumerate(targets):
            tid = int(tgt["id"])
            t_lat = float(tgt["lat"])
            t_lon = float(tgt["lon"])
            ch = servo_channels[idx % len(servo_channels)]
            drop_num = idx + 1

            print(f"\n[transit] Flying to Survivor #{tid} ({t_lat:.7f}, {t_lon:.7f}) at alt={args.alt:.1f}m...")
            last_log = 0.0
            while True:
                tlm = mav.snapshot()
                ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                if not ok:
                    return 1
                mav.goto(t_lat, t_lon, args.alt)
                dist = haversine_m(tlm.lat, tlm.lon, t_lat, t_lon)
                alt_ok = abs(tlm.rel_alt - args.alt) <= max(2.0, args.accept_radius)
                if time.time() - last_log >= 1.5:
                    last_log = time.time()
                    print(f"[transit] Target #{tid}: dist={dist:.1f}m | alt={tlm.rel_alt:.1f}m")
                if dist <= args.accept_radius and alt_ok:
                    break
                time.sleep(0.1)

            # Visual centering over person's head at cruise alt
            print(f"[center] Arrived at Target #{tid} -> starting head-centering...")
            ok, centered, guided_lost = center_on_head(
                mav=mav,
                vision=vision,
                hold_lat=t_lat,
                hold_lon=t_lon,
                alt_m=args.alt,
                args=args,
                guided_lost=guided_lost,
                timeout_s=max(args.center_timeout, args.search_wait),
            )
            if not ok:
                return 1

            if not centered and not args.drop_on_timeout:
                print(f"[warn] Target #{tid}: could not visually center on head (timeout). Skipping drop.")
                continue

            # Descend to drop_alt if lower than cruise alt (while keeping centered)
            tlm = mav.snapshot()
            drop_lat = tlm.lat if tlm.lat != 0.0 else t_lat
            drop_lon = tlm.lon if tlm.lon != 0.0 else t_lon

            if drop_alt < args.alt - 0.5:
                print(f"[descend] Descending to drop altitude {drop_alt:.1f}m while maintaining center...")
                desc_start = time.time()
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    if tlm.rel_alt <= drop_alt + 0.6:
                        break
                    if time.time() - desc_start > 25.0:
                        print("[descend] Descent timeout, proceeding at current altitude.")
                        break
                    dets, det_age, _ = vision.poll_detections()
                    fresh = bool(dets) and (det_age is None or det_age <= 0.7)
                    det = select_best_detection(dets, args.head_y_ratio) if fresh else None
                    if det is not None:
                        vx, vy, _, _ = compute_head_centering_velocity(
                            det,
                            head_y_ratio=args.head_y_ratio,
                            gain=args.center_gain * 0.7,
                            max_speed=min(0.5, args.max_center_speed),
                            cam_yaw_deg=args.cam_yaw_deg,
                        )
                        send_body_velocity(mav, vx, vy, 0.7)
                    else:
                        mav.goto(drop_lat, drop_lon, drop_alt)
                    time.sleep(0.1)

                send_body_velocity(mav, 0.0, 0.0, 0.0)
                tlm = mav.snapshot()
                drop_lat = tlm.lat if tlm.lat != 0.0 else drop_lat
                drop_lon = tlm.lon if tlm.lon != 0.0 else drop_lon

                # Quick re-center at drop altitude
                ok, recentered, guided_lost = center_on_head(
                    mav=mav,
                    vision=vision,
                    hold_lat=drop_lat,
                    hold_lon=drop_lon,
                    alt_m=drop_alt,
                    args=args,
                    guided_lost=guided_lost,
                    timeout_s=5.0,
                )
                if not ok:
                    return 1
                if recentered:
                    tlm = mav.snapshot()
                    drop_lat = tlm.lat if tlm.lat != 0.0 else drop_lat
                    drop_lon = tlm.lon if tlm.lon != 0.0 else drop_lon

            # Execute servo payload release
            ok, guided_lost, new_pwm = hover_and_drop_servo(
                mav=mav,
                lat=drop_lat,
                lon=drop_lon,
                alt_m=drop_alt,
                target_id=tid,
                drop_num=drop_num,
                ch=ch,
                current_pwm=servo_state[ch],
                open_pwm=args.servo_open_pwm,
                close_pwm=args.servo_close_pwm,
                hold_s=args.servo_hold,
                reclose=args.servo_reclose,
                guided_lost=guided_lost,
            )
            servo_state[ch] = new_pwm
            if not ok:
                return 1
            drops_done += 1

            # Climb back to cruise alt before transiting to next target
            if drop_alt < args.alt - 0.5:
                print(f"[climb] Climbing back to cruise alt {args.alt:.1f}m...")
                climb_start = time.time()
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(drop_lat, drop_lon, args.alt)
                    if tlm.rel_alt >= args.alt - 0.7 or (time.time() - climb_start) > 20.0:
                        break
                    time.sleep(0.1)

        # Return to launch/land and LAND
        print(f"\n[rtl] Delivery sequence complete (drops={drops_done}/{len(targets)}) -> returning to land point...")
        settle_until = 0.0
        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
            mav.goto(land_wp.lat, land_wp.lon, land_wp.alt)
            d_land = haversine_m(tlm.lat, tlm.lon, land_wp.lat, land_wp.lon)
            if d_land <= args.accept_radius:
                if settle_until == 0.0:
                    settle_until = time.time() + 2.0
                elif time.time() >= settle_until:
                    break
            elif settle_until > 0.0 and d_land > args.accept_radius * 1.5:
                settle_until = 0.0
            time.sleep(0.1)

        print("[land] Commanding LAND...")
        mav.land()
        saw_land = False
        land_start = time.time()
        land_timeout_s = max(90.0, land_wp.alt / 0.3 + 30.0)
        while True:
            tlm = mav.snapshot()
            now = time.time()
            mode_upper = tlm.mode.upper()
            if mode_upper == "LAND":
                saw_land = True
            elif (saw_land and mode_upper) or (
                mode_upper and mode_upper not in ("GUIDED", "LAND") and (now - land_start) >= 1.0
            ):
                break
            if not tlm.armed:
                print("[land] Touchdown & disarmed! Payload delivery mission complete.")
                break
            if tlm.last_heartbeat > 0 and (now - tlm.last_heartbeat) > 5.0:
                break
            if (now - land_start) >= land_timeout_s:
                break
            time.sleep(0.3)

        return 0

    except KeyboardInterrupt:
        print("\n[abort] Ctrl+C / stop received!")
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if vision is not None:
            vision.stop()
        mav.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Payload Delivery Drone with Head-Centering + Servo Drop")
    p.add_argument("--targets", default="staged_targets.json", help="Path to survivor targets JSON or KML")
    p.add_argument("--kml", default=None, help="Optional fallback KML path for targets")
    p.add_argument("--alt", type=float, default=12.0, help="Cruise transit altitude in meters (default 12)")
    p.add_argument("--drop-alt", type=float, default=6.0, help="Delivery altitude in meters (0 = same as --alt)")
    p.add_argument("--launch", default=None, help="Optional launch coordinate 'lat,lon'")
    p.add_argument("--land", default=None, help="Optional land coordinate 'lat,lon'")
    p.add_argument("--land-at-launch", action="store_true", help="Land at --launch coordinate")
    p.add_argument("--conn", default="udpin:127.0.0.1:14552", help="MAVLink connection string")
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate if not UDP")
    p.add_argument("--delay", type=int, default=10, help="Countdown seconds before launch")
    p.add_argument("--accept-radius", type=float, default=2.5, help="Target GPS arrival radius in m")
    p.add_argument("--vision-port", type=int, default=14560, help="pi_scout_runner UDP control port")
    p.add_argument("--servo-channels", default="9,10,11,12,13", help="Servo channels in drop order")
    p.add_argument("--ignore-servos", default="", help="Comma-separated servo channels to skip")
    p.add_argument("--servo-open-pwm", type=int, default=1600, help="PWM to OPEN/drop payload (us)")
    p.add_argument("--servo-close-pwm", type=int, default=900, help="PWM for CLOSED/locked state (us)")
    p.add_argument("--servo-hold", type=float, default=2.0, help="Hover hold after servo toggle (s)")
    p.add_argument("--servo-reclose", action="store_true", help="Re-close servo after drop hold")
    p.add_argument("--no-servo-init-close", action="store_true", help="Skip closing servos before arming")
    p.add_argument("--dry-run-dwell", type=float, default=1.5, help="Dwell per dry-run servo step (s)")
    p.add_argument("--center-tol", type=float, default=0.12, help="Normalized center tolerance (0..1)")
    p.add_argument("--head-y-ratio", type=float, default=0.35, help="BBox Y anchor for head (0=top, 0.5=center)")
    p.add_argument("--center-frames", type=int, default=3, help="Consecutive centered frames required")
    p.add_argument("--center-gain", type=float, default=1.2, help="Proportional velocity gain (m/s)")
    p.add_argument("--max-center-speed", type=float, default=0.8, help="Max centering horizontal speed (m/s)")
    p.add_argument("--cam-yaw-deg", type=float, default=0.0, help="Camera rotation relative to drone nose (deg)")
    p.add_argument("--search-wait", type=float, default=4.0, help="Min wait for detection at target (s)")
    p.add_argument("--center-timeout", type=float, default=20.0, help="Max seconds for visual centering")
    p.add_argument("--drop-on-timeout", action="store_true", help="Drop at GPS if visual centering times out")
    p.add_argument("--min-sats", type=int, default=8, help="Min GPS satellites for prearm")
    p.add_argument("--max-hdop", type=float, default=2.0, help="Max GPS HDOP for prearm")
    p.add_argument("--max-wp-dist", type=float, default=2000.0, help="Max target distance in m")
    p.add_argument("--max-alt", type=float, default=120.0, help="Max allowed altitude in m")
    p.add_argument("--dry-run", action="store_true", help="Check targets, links, and cycle-test servos")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_mission(parse_args()))
