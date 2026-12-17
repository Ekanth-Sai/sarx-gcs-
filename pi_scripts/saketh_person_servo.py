#!/usr/bin/env python3
"""Standalone Raspberry Pi Person-Detect + Servo-Drop Mission Script.

Combines waypoint navigation + human detection diversion from pi_scripts/saketh.py
with the sequential servo drop logic from pi_scripts/saketh_servo.py:

  1. Pre-arm checks (GPS 3D fix, satellites, HDOP, battery) -> store takeoff GPS
  2. Set active servos to CLOSED (default 900 us) -> GUIDED -> ARM -> Takeoff
     & start vision (pi_scout_runner.py)
  3. Navigate through all KML waypoints in order (NO servo drop at waypoints)
  4. Whenever a new human survivor is detected by pi_scout_runner.py:
       - Divert to that person's detected GPS coordinate at current waypoint alt
       - Stabilize over the person (--dwell)
       - Trigger the next active servo in sequence (default 9,10,11,12,13 minus
         any --ignore-servos, wrapping round-robin if needed) instead of yawing
       - Hold over the person (--servo-hold) and optionally --servo-reclose
       - Resume remaining waypoints (or divert to next detected human if queued)
  5. Return to the stored takeoff (launch) coordinate (or --land if given) and LAND

Dry-run mode (--dry-run):
  - Parses KML and prints the waypoint + active servo sequence plan
  - Connects to Pixhawk over MAVLink and checks GPS/battery/mode/armed state
  - Checks pi_scout_runner.py UDP status on --vision-port
  - Audits SERVO<ch>_FUNCTION/MIN/MAX/TRIM and cycle-tests each active servo
    (close -> open -> close) if disarmed

Safety:
  - Pilot RC mode switch always wins: leaving GUIDED immediately aborts
    setpoint streaming and exits cleanly.
  - Ctrl+C during countdown aborts before arming; Ctrl+C in flight stops
    setpoint streaming (leaving vehicle hovering in GUIDED) and stops vision.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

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


class VisionClient:
    """Non-blocking localhost UDP client for pi_scout_runner.py control & survivor polling."""

    def __init__(self, port: int = 14560):
        self.addr = ("127.0.0.1", port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.1)
        self.active: Optional[bool] = None
        self.survivors: int = 0
        self.first_survivor: Optional[dict] = None
        self.all_survivors: List[dict] = []
        self._last_ok: float = 0.0
        self._last_poll: float = 0.0
        self._lock = threading.Lock()

    def send_cmd_sync(self, cmd: str) -> bool:
        with self._lock:
            try:
                self.sock.sendto(json.dumps({"cmd": cmd}).encode("utf-8"), self.addr)
                data, _ = self.sock.recvfrom(8192)
                reply = json.loads(data.decode("utf-8"))
                self.active = bool(reply.get("active", False))
                self.survivors = int(reply.get("survivors", 0))
                first_s = reply.get("first_survivor")
                raw_all = reply.get("all_survivors")
                self.first_survivor = dict(first_s) if isinstance(first_s, dict) else None
                if isinstance(raw_all, list):
                    self.all_survivors = [dict(s) for s in raw_all if isinstance(s, dict)]
                elif self.first_survivor is not None:
                    self.all_survivors = [self.first_survivor]
                else:
                    self.all_survivors = []
                self._last_ok = time.time()
                return True
            except Exception:
                if self._last_ok == 0.0 or (time.time() - self._last_ok) > 3.5:
                    self.active = None
                    self.first_survivor = None
                    self.all_survivors = []
                return False

    def get_confirmed_survivors(self) -> List[dict]:
        """Return a thread-safe snapshot of confirmed survivor dicts."""
        with self._lock:
            return [dict(s) for s in self.all_survivors]

    def start(self) -> None:
        with self._lock:
            self.first_survivor = None
            self.all_survivors = []
        threading.Thread(target=self.send_cmd_sync, args=("start",), daemon=True).start()

    def stop(self) -> None:
        self.send_cmd_sync("stop")

    def poll_if_due(self, interval_s: float = 0.5) -> None:
        now = time.time()
        if now - self._last_poll >= interval_s:
            self._last_poll = now
            threading.Thread(target=self.send_cmd_sync, args=("status",), daemon=True).start()


def hover_and_drop_servo(
    mav: MavClient,
    target: Waypoint,
    person_id: int,
    drop_num: int,
    ch: int,
    current_pwm: int,
    open_pwm: int,
    close_pwm: int,
    hold_s: float,
    reclose: bool,
    guided_lost: int,
) -> Tuple[bool, int, int]:
    """Toggle servo channel `ch` while holding position at detected person `target`.

    Returns (ok, updated_guided_lost, resulting_pwm).
    """
    target_pwm = open_pwm if current_pwm == close_pwm else close_pwm
    action_label = "OPEN" if target_pwm == open_pwm else "CLOSE"
    print(
        f"[servo] Person #{person_id} (drop #{drop_num}): "
        f"toggling ch {ch} ({current_pwm} -> {target_pwm} us, {action_label})..."
    )
    ack_ok, ack_res = mav.set_servo(ch, target_pwm, wait_ack=True, timeout=1.0)
    if ack_ok:
        print(f"[servo] Person #{person_id}: ch {ch} ACK={mav_result_name(ack_res)}")
    else:
        print(f"[servo][warn] Person #{person_id}: ch {ch} ACK={mav_result_name(ack_res)}")

    # Hold position over detected person while payload releases
    hold_end = time.time() + max(0.0, hold_s)
    while time.time() < hold_end:
        tlm = mav.snapshot()
        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
        if not ok:
            return False, guided_lost, target_pwm
        mav.goto(target.lat, target.lon, target.alt)
        time.sleep(0.1)

    snap = mav.snapshot()
    raw = snap.servo_raw.get(ch)
    if raw is not None:
        print(f"[servo] Person #{person_id}: ch {ch} SERVO_OUTPUT_RAW={raw} us")

    final_pwm = target_pwm
    if reclose and target_pwm != close_pwm:
        print(f"[servo] Person #{person_id}: re-closing ch {ch} -> CLOSE ({close_pwm} us)")
        mav.set_servo(ch, close_pwm, wait_ack=True, timeout=1.0)
        final_pwm = close_pwm
        reclose_end = time.time() + 0.4
        while time.time() < reclose_end:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return False, guided_lost, final_pwm
            mav.goto(target.lat, target.lon, target.alt)
            time.sleep(0.1)

    return True, guided_lost, final_pwm


def run_mission(args: argparse.Namespace) -> int:
    # 1. Parse KML waypoints and servo channel mapping
    if not os.path.exists(args.kml):
        print(f"[error] KML file not found: {args.kml}")
        return 1

    try:
        all_channels = parse_servo_channels(args.servo_channels, allow_empty=False)
    except ValueError as exc:
        print(f"[error] Invalid --servo-channels: {exc}")
        return 1

    try:
        ignore_channels = parse_servo_channels(args.ignore_servos, allow_empty=True)
    except ValueError as exc:
        print(f"[error] Invalid --ignore-servos: {exc}")
        return 1

    servo_channels = resolve_active_servos(all_channels, ignore_channels)
    if not servo_channels:
        print(
            f"[error] No active servo channels left after ignoring {ignore_channels} "
            f"from {all_channels}."
        )
        return 1

    for name, pwm in (("--servo-open-pwm", args.servo_open_pwm), ("--servo-close-pwm", args.servo_close_pwm)):
        if not (500 <= pwm <= 2500):
            print(f"[error] {name}={pwm} out of safe PWM range [500..2500] us")
            return 1

    waypoints = parse_kml(args.kml, args.alt, use_kml_alt=args.use_kml_alt)
    if not waypoints:
        print(f"[error] No valid waypoints found in {args.kml}")
        return 1

    launch_pt: Optional[Tuple[float, float]] = (
        parse_lat_lon(args.launch) if args.launch else None
    )
    land_pt: Optional[Tuple[float, float]] = (
        parse_lat_lon(args.land) if args.land else None
    )

    if args.land_at_launch and land_pt is None:
        if launch_pt is None:
            print("[error] --land-at-launch requires --launch LAT,LON")
            return 1
        land_pt = launch_pt

    explore_wps = list(waypoints)
    init_close = not args.no_servo_init_close

    # Print mission summary
    print("=" * 60)
    print("  STANDALONE PERSON-DETECT + SERVO-DROP MISSION")
    print("=" * 60)
    print(f"  KML file       : {args.kml}")
    print(f"  Cruise alt     : {args.alt:.1f} m")
    print(f"  Accept radius  : {args.accept_radius:.1f} m")
    print(f"  Vision UDP port: 127.0.0.1:{args.vision_port}")
    print(f"  Launch coord   : {launch_pt if launch_pt else 'Current GPS position (captured at takeoff)'}")
    print(f"  All servos     : {all_channels}")
    print(f"  Ignored servos : {ignore_channels if ignore_channels else 'None'}")
    print(f"  Active servos  : {servo_channels} (sequential on human detection)")
    print(f"  Servo Close PWM: {args.servo_close_pwm} us | Open PWM : {args.servo_open_pwm} us")
    print(f"  Servo Hold     : {args.servo_hold:.1f} s | InitClose={init_close} | Reclose={args.servo_reclose}")
    print(f"  Explore WPs    : {len(explore_wps)}")
    for i, wp in enumerate(explore_wps, 1):
        print(f"    WP {i:2d}: lat={wp.lat:.7f}, lon={wp.lon:.7f}, alt={wp.alt:.1f}m")
    if land_pt is not None:
        print(f"  Land coord     : lat={land_pt[0]:.7f}, lon={land_pt[1]:.7f} (--land)")
    else:
        print("  Land coord     : Return to stored takeoff/launch coordinate")
    print("=" * 60)

    # 2. Connect to flight controller & check vision service
    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    mav = MavClient(args.conn, baud=args.baud)
    vision: Optional[VisionClient] = None
    try:
        if not mav.wait_heartbeat(timeout=30.0):
            print("[error] No MAVLink heartbeat received. Check connection and try again.")
            return 1
        mav.start()

        vision = VisionClient(args.vision_port)
        if vision.send_cmd_sync("status"):
            print(f"[vision] Connected to pi_scout_runner on UDP 127.0.0.1:{args.vision_port}")
        else:
            print(
                f"[warn] pi_scout_runner not responding on UDP 127.0.0.1:{args.vision_port}. "
                "Make sure pi_scout_runner.py is running if you want human detection!"
            )

        time.sleep(1.0)
        tlm = mav.snapshot()
        print(
            f"[tlm] GPS fix={tlm.fix_type}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}, "
            f"batt={tlm.battery_remaining}%, mode={tlm.mode}, armed={tlm.armed}"
        )

        if args.dry_run:
            if ignore_channels:
                print(f"[dry-run] Ignoring servo channel(s): {ignore_channels}")
            return run_servo_dry_run(mav, args, servo_channels)

        # 3. Pre-launch countdown (Ctrl+C aborts safely)
        if args.delay > 0:
            print(f"\n[countdown] Starting sequence in {args.delay} seconds (Ctrl+C to abort)...")
            try:
                for sec in range(args.delay, 0, -1):
                    print(f"  T-{sec:2d}s ...", flush=True)
                    time.sleep(1.0)
            except KeyboardInterrupt:
                print("\n[abort] Countdown cancelled by operator.")
                return 0

        print("\n[launch] LAUNCH SEQUENCE STARTED")

        # 4. Pre-arm checks
        print("[prearm] Waiting for valid GPS 3D fix...")
        last_stream_req = time.time()
        while True:
            tlm = mav.snapshot()
            if tlm.last_heartbeat > 0 and (time.time() - tlm.last_heartbeat) > 5.0:
                print("[error] FC heartbeat lost while waiting for GPS. Aborting.")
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
            print(
                f"[prearm] Waiting GPS: fix={tlm.fix_type}, sats={tlm.satellites}/{args.min_sats}, "
                f"hdop={tlm.hdop:.2f}/{args.max_hdop:.2f} "
                f"(gps_msg={tlm.gps_seen}, global_pos={tlm.global_pos_seen}, "
                f"latlon_ok={tlm.lat != 0.0 and tlm.lon != 0.0}, rx={tlm.rx_count})"
            )
            time.sleep(1.0)

        if 0 <= tlm.battery_remaining <= 15:
            print(f"[error] Battery too low ({tlm.battery_remaining}%). Aborting.")
            return 1

        # Capture stationary takeoff GPS coordinate (average 5 samples over ~0.8s)
        samples = []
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

        # Determine final landing waypoint: explicit --land, or --launch, or stored takeoff spot
        return_alt = max(args.alt, explore_wps[-1].alt)
        if land_pt is not None:
            land_wp = Waypoint(land_pt[0], land_pt[1], return_alt)
        elif launch_pt is not None:
            land_wp = Waypoint(launch_pt[0], launch_pt[1], return_alt)
        else:
            land_wp = Waypoint(takeoff_lat, takeoff_lon, return_alt)

        # Safety distance & altitude checks on all waypoints + launch/land
        if args.alt <= 0.0 or args.alt > args.max_alt:
            print(f"[error] Takeoff/cruise alt {args.alt:.1f}m out of range (0, {args.max_alt:.1f}m]. Aborting.")
            return 1

        if launch_pt is not None:
            d_launch = haversine_m(takeoff_lat, takeoff_lon, launch_pt[0], launch_pt[1])
            if d_launch > args.max_wp_dist:
                print(f"[error] Launch coord is {d_launch:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting.")
                return 1

        for i, wp in enumerate(explore_wps + [land_wp], 1):
            if wp.alt <= 0.0 or wp.alt > args.max_alt:
                print(
                    f"[error] Waypoint {i} altitude {wp.alt:.1f}m exceeds safety cap "
                    f"(0, {args.max_alt:.1f}m]. Aborting."
                )
                return 1
            d = haversine_m(takeoff_lat, takeoff_lon, wp.lat, wp.lon)
            if d > args.max_wp_dist:
                print(f"[error] Waypoint {i} is {d:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting.")
                return 1

        # Pre-arm servo lock (active servos start at --servo-close-pwm, default 900us)
        if init_close:
            print(f"[servo] Closing active servo channels {servo_channels} to {args.servo_close_pwm} us...")
            for ch in servo_channels:
                ok, res = mav.set_servo(ch, args.servo_close_pwm, wait_ack=True, timeout=1.0)
                print(f"  ch {ch} -> {args.servo_close_pwm}us (ACK={mav_result_name(res)})")
                if not ok:
                    print(f"[error] Failed to close servo ch {ch} before flight. Aborting.")
                    return 1
                time.sleep(0.2)

        # 5. Switch to GUIDED and ARM
        if tlm.mode.upper() != "GUIDED":
            print("[prearm] Switching to GUIDED mode...")
            mav.set_mode("GUIDED")
            deadline = time.time() + 6.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.mode.upper() == "GUIDED":
                    break
                time.sleep(0.2)
            if tlm.mode.upper() != "GUIDED":
                print(f"[error] Failed to enter GUIDED mode (current={tlm.mode}). Aborting.")
                return 1

        if not tlm.armed:
            print("[prearm] Arming motors...")
            mav.arm()
            deadline = time.time() + 8.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.armed:
                    break
                if tlm.last_arm_ack_result not in (
                    None,
                    mavutil.mavlink.MAV_RESULT_ACCEPTED,
                    mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
                ):
                    time.sleep(0.3)
                    print(f"[error] Arm rejected (ACK result={tlm.last_arm_ack_result}). Aborting.")
                    return 1
                time.sleep(0.2)
            if not tlm.armed:
                print("[error] Arm timeout (check [fc] PreArm messages above). Aborting.")
                return 1

        # 6. Takeoff & Start Vision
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
            if tlm.last_takeoff_ack_result not in (
                None,
                mavutil.mavlink.MAV_RESULT_ACCEPTED,
                mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
            ):
                time.sleep(0.3)
                print(f"[error] Takeoff rejected (ACK result={tlm.last_takeoff_ack_result}) -> commanding LAND.")
                mav.land()
                return 1
            if tlm.rel_alt >= 0.95 * args.alt:
                print(f"[takeoff] Reached {tlm.rel_alt:.1f} m.")
                break
            elapsed_takeoff = time.time() - takeoff_start
            if (elapsed_takeoff > 35.0 and tlm.rel_alt < 0.5 * args.alt) or elapsed_takeoff > 60.0:
                print("[error] Takeoff timeout without reaching target altitude -> commanding LAND.")
                mav.land()
                return 1
            time.sleep(0.1)

        # Optional: fly to explicit --launch coordinate if specified and > accept_radius away
        if launch_pt is not None:
            tlm = mav.snapshot()
            d_launch = haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1])
            if d_launch > args.accept_radius:
                print(f"[launch-wp] Moving to specified launch coordinate ({d_launch:.1f}m)...")
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(launch_pt[0], launch_pt[1], args.alt)
                    if haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1]) <= args.accept_radius:
                        break
                    time.sleep(0.1)

        # 7. Navigate waypoints; divert and drop next servo sequentially on each human detected
        servo_state: Dict[int, int] = {ch: args.servo_close_pwm for ch in servo_channels}
        handled_survivor_ids: Set[int] = set()
        drop_idx = 0
        wp_idx = 0
        dwell_until = 0.0
        last_log = 0.0

        while wp_idx < len(explore_wps):
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1

            vision.poll_if_due(0.5)
            wp = explore_wps[wp_idx]

            # Check for next unhandled human detection
            next_person: Optional[Tuple[int, dict]] = None
            for idx_s, s in enumerate(vision.get_confirmed_survivors()):
                raw_id = s.get("id", idx_s + 1)
                try:
                    sid = int(raw_id)
                except (TypeError, ValueError):
                    sid = idx_s + 1
                if sid not in handled_survivor_ids:
                    next_person = (sid, s)
                    break

            if next_person is not None:
                p_id, fs = next_person
                try:
                    p_lat = float(fs["lat"])
                    p_lon = float(fs["lon"])
                except (KeyError, TypeError, ValueError):
                    handled_survivor_ids.add(p_id)
                    continue

                d_from_home = haversine_m(takeoff_lat, takeoff_lon, p_lat, p_lon)
                if d_from_home > args.max_wp_dist:
                    print(
                        f"[warn] Person #{p_id} coord ({p_lat:.7f}, {p_lon:.7f}) is "
                        f"{d_from_home:.0f}m from takeoff (> max {args.max_wp_dist:.0f}m); skipping."
                    )
                    handled_survivor_ids.add(p_id)
                    continue

                p_alt = wp.alt
                ch = servo_channels[drop_idx % len(servo_channels)]
                drop_num = drop_idx + 1
                print(
                    f"\n[PERSON DETECTED] ID={p_id} marked at "
                    f"({p_lat:.7f}, {p_lon:.7f}) -> diverting at alt={p_alt:.1f}m "
                    f"for drop #{drop_num} (servo ch {ch})!"
                )

                # Divert to detected person coordinate
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(p_lat, p_lon, p_alt)
                    d_person = haversine_m(tlm.lat, tlm.lon, p_lat, p_lon)
                    alt_ok = abs(tlm.rel_alt - p_alt) <= max(2.0, args.accept_radius)
                    if time.time() - last_log >= 1.0:
                        last_log = time.time()
                        print(f"[person-nav] Person #{p_id} distance: {d_person:.1f} m | alt={tlm.rel_alt:.1f}m")
                    if d_person <= args.accept_radius and alt_ok:
                        break
                    time.sleep(0.1)

                # Stabilize over person before servo drop
                if args.dwell > 0:
                    print(f"[person-nav] Arrived over Person #{p_id} -> stabilizing {args.dwell:.1f}s before drop")
                    stab_until = time.time() + args.dwell
                    while time.time() < stab_until:
                        tlm = mav.snapshot()
                        ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                        if not ok:
                            return 1
                        mav.goto(p_lat, p_lon, p_alt)
                        time.sleep(0.1)

                # Execute sequential servo drop over detected person
                ok, guided_lost, new_pwm = hover_and_drop_servo(
                    mav=mav,
                    target=Waypoint(lat=p_lat, lon=p_lon, alt=p_alt),
                    person_id=p_id,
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

                handled_survivor_ids.add(p_id)
                drop_idx += 1
                dwell_until = 0.0
                print(f"[person-drop] Drop #{drop_num} complete (Person #{p_id}, ch {ch}) -> resuming waypoints!\n")
                continue

            # Normal waypoint navigation (no servo drop at waypoints)
            mav.goto(wp.lat, wp.lon, wp.alt)
            d = haversine_m(tlm.lat, tlm.lon, wp.lat, wp.lon)
            alt_ok = abs(tlm.rel_alt - wp.alt) <= max(2.0, args.accept_radius)

            if time.time() - last_log >= 1.0:
                last_log = time.time()
                print(
                    f"[explore] WP {wp_idx + 1}/{len(explore_wps)} | "
                    f"d={d:.1f}m | alt={tlm.rel_alt:.1f}m | drops={drop_idx}"
                )

            if d <= args.accept_radius and alt_ok:
                if dwell_until == 0.0:
                    if args.dwell > 0:
                        dwell_until = time.time() + args.dwell
                        print(f"[explore] Reached WP {wp_idx + 1} -> dwelling {args.dwell:.1f}s")
                    else:
                        wp_idx += 1
                elif time.time() >= dwell_until:
                    dwell_until = 0.0
                    wp_idx += 1
            else:
                if dwell_until > 0.0 and d > args.accept_radius * 1.5:
                    dwell_until = 0.0

            time.sleep(0.1)

        # 8. Return to stored takeoff/launch coordinate (or --land) and LAND
        print(
            f"[rtl] All waypoints complete (total drops={drop_idx}) -> returning to launch/land point "
            f"({land_wp.lat:.7f}, {land_wp.lon:.7f}) at alt={land_wp.alt:.1f}m..."
        )
        settle_until = 0.0
        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
            mav.goto(land_wp.lat, land_wp.lon, land_wp.alt)
            d_land = haversine_m(tlm.lat, tlm.lon, land_wp.lat, land_wp.lon)
            if time.time() - last_log >= 1.0:
                last_log = time.time()
                print(f"[rtl] Distance to launch/land point: {d_land:.1f} m")
            if d_land <= args.accept_radius:
                if settle_until == 0.0:
                    settle_until = time.time() + 2.0
                    print("[rtl] Arrived over landing point -> stabilizing for 2.0s before LAND...")
                elif time.time() >= settle_until:
                    break
            else:
                if settle_until > 0.0 and d_land > args.accept_radius * 1.5:
                    settle_until = 0.0
            time.sleep(0.1)

        print("[land] Arrived at landing point -> commanding LAND")
        mav.land()
        saw_land = False
        land_start = time.time()
        land_timeout_s = max(90.0, land_wp.alt / 0.3 + 30.0)
        last_land_log = 0.0
        while True:
            tlm = mav.snapshot()
            now = time.time()
            mode_upper = tlm.mode.upper()
            if mode_upper == "LAND":
                saw_land = True
            elif saw_land and mode_upper:
                print(f"[land] Mode changed to {tlm.mode} (pilot override); exiting.")
                break
            elif mode_upper and mode_upper not in ("GUIDED", "LAND") and (now - land_start) >= 1.0:
                print(f"[land] Mode is {tlm.mode} (pilot override); exiting.")
                break
            if not tlm.armed:
                print("[land] Touchdown & disarmed! Mission complete.")
                break
            if tlm.last_heartbeat > 0 and (now - tlm.last_heartbeat) > 5.0:
                print("[land] FC heartbeat lost during landing; exiting cleanly.")
                break
            if (now - land_start) >= land_timeout_s:
                print(f"[land] Landing wait timeout ({land_timeout_s:.0f}s) reached; exiting cleanly.")
                break
            if now - last_land_log >= 2.0:
                last_land_log = now
                print(
                    f"[land] Landing: alt={tlm.rel_alt:.1f}m | "
                    f"mode={tlm.mode or '?'} | armed={tlm.armed}"
                )
            time.sleep(0.3)

        return 0

    except KeyboardInterrupt:
        print("\n[abort] Ctrl+C / stop received! Stopping setpoint streaming (vehicle stays in current mode).")
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if vision is not None:
            vision.stop()
        mav.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone Pi Person-Detect + Sequential Servo-Drop mission runner"
    )
    p.add_argument("--kml", required=True, help="Path to .kml waypoint file on the Pi")
    p.add_argument("--launch", default=None, help="Optional launch coordinate 'lat,lon'")
    p.add_argument("--land", default=None, help="Optional land coordinate 'lat,lon'")
    p.add_argument(
        "--land-at-launch",
        action="store_true",
        help="Land at --launch coordinate after completing waypoints",
    )
    p.add_argument("--alt", type=float, default=15.0, help="Takeoff/cruise alt in meters (default 15)")
    p.add_argument(
        "--use-kml-alt",
        action="store_true",
        help="Use altitude values from KML instead of --alt (only if KML altitudes are relative AGL)",
    )
    p.add_argument(
        "--conn",
        default="udpin:127.0.0.1:14552",
        help="MAVLink connection (e.g. udpin:127.0.0.1:14552 or /dev/ttyACM0)",
    )
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate if using USB/UART")
    p.add_argument("--delay", type=int, default=10, help="Countdown seconds before launch (default 10)")
    p.add_argument("--accept-radius", type=float, default=2.5, help="Waypoint/person acceptance radius in m")
    p.add_argument("--dwell", type=float, default=1.0, help="Dwell at WP / stabilize over person before drop (s)")
    p.add_argument("--vision-port", type=int, default=14560, help="pi_scout_runner UDP control port")
    p.add_argument(
        "--servo-channels",
        default="9,10,11,12,13",
        help="Comma-separated servo output channels in drop order (default 9,10,11,12,13)",
    )
    p.add_argument(
        "--ignore-servos",
        default="",
        help="Comma-separated servo channels to ignore/skip (e.g. 12,13)",
    )
    p.add_argument(
        "--servo-open-pwm",
        type=int,
        default=1600,
        help="PWM in microseconds to OPEN/drop payload (default 1600)",
    )
    p.add_argument(
        "--servo-close-pwm",
        type=int,
        default=900,
        help="PWM in microseconds for CLOSED/locked position (default 900)",
    )
    p.add_argument(
        "--servo-hold",
        type=float,
        default=2.0,
        help="Seconds to hover over person after toggling servo (default 2.0)",
    )
    p.add_argument(
        "--no-servo-init-close",
        action="store_true",
        help="Skip setting active servos to --servo-close-pwm (900us) before arming",
    )
    p.add_argument(
        "--servo-reclose",
        action="store_true",
        help="Return servo to --servo-close-pwm after --servo-hold at each drop",
    )
    p.add_argument(
        "--dry-run-dwell",
        type=float,
        default=1.5,
        help="Seconds per step (close/open/close) during --dry-run servo test (default 1.5)",
    )
    p.add_argument("--min-sats", type=int, default=8, help="Minimum GPS satellites for prearm")
    p.add_argument("--max-hdop", type=float, default=2.0, help="Maximum GPS HDOP for prearm")
    p.add_argument("--max-wp-dist", type=float, default=2000.0, help="Max waypoint/target distance (m)")
    p.add_argument("--max-alt", type=float, default=120.0, help="Max allowed altitude (m)")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check KML, vision/FC links, SERVO params, and cycle-test servos without arming/flying",
    )
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_mission(parse_args()))
