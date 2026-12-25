#!/usr/bin/env python3
"""Scout Drone Area-Sweep Mission Script.

Flies an ordered waypoint .kml path (or auto-plans a coverage grid when
--plan-grid is passed, the KML contains a <Polygon>, or the KML has >=3
boundary points without --raw-waypoints) in GUIDED mode.

At every corner/turn waypoint (or final strip endpoint), the Scout executes:
  1. Reach waypoint within --accept-radius and decelerate (<= --settle-speed)
  2. Hold in place for --corner-delay seconds
  3. Yaw in place toward the next waypoint until heading aligns (<= --yaw-tol)
  4. Pause briefly (--post-yaw-delay) and then fly forward along the next leg

While flying, it runs/polls pi_scout_runner.py on --vision-port (14560).
Confirmed survivor coordinates are logged and saved to scout_survivors.json
without interrupting the sweep.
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
from typing import List, Optional, Set, Tuple

os.environ.setdefault("MAVLINK20", "1")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from kml_coverage import (  # noqa: E402
    default_hfov_deg,
    generate_coverage_plan,
    parse_kml_boundary_with_kind,
)
from saketh_servo import (  # noqa: E402
    MavClient,
    Waypoint,
    check_guided_and_armed,
    haversine_m,
    mav_result_name,
    parse_kml,
    parse_lat_lon,
)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing in degrees [0, 360) clockwise from North."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def angle_diff_deg(from_deg: float, to_deg: float) -> float:
    """Signed shortest angular difference (to_deg - from_deg) in (-180, 180]."""
    diff = (to_deg - from_deg + 180.0) % 360.0 - 180.0
    return 180.0 if diff == -180.0 else diff


def classify_corner_transition(
    wps: List[Waypoint],
    idx: int,
    turn_angle_deg: float = 15.0,
    entry_latlon: Optional[Tuple[float, float]] = None,
) -> Tuple[bool, Optional[float]]:
    """Determine whether waypoint `idx` requires a corner stop+yaw and return next bearing.

    Returns:
        (is_corner, next_bearing_deg)
    """
    if idx >= len(wps) - 1:
        return True, None

    cur = wps[idx]
    nxt = wps[idx + 1]
    if haversine_m(cur.lat, cur.lon, nxt.lat, nxt.lon) < 0.2:
        return False, None

    out_brg = bearing_deg(cur.lat, cur.lon, nxt.lat, nxt.lon)

    if idx == 0:
        if (
            entry_latlon is not None
            and haversine_m(entry_latlon[0], entry_latlon[1], cur.lat, cur.lon) > 0.5
        ):
            in_brg = bearing_deg(entry_latlon[0], entry_latlon[1], cur.lat, cur.lon)
            return abs(angle_diff_deg(in_brg, out_brg)) >= turn_angle_deg, out_brg
        return True, out_brg

    prev = wps[idx - 1]
    if haversine_m(prev.lat, prev.lon, cur.lat, cur.lon) < 0.2:
        return True, out_brg

    in_brg = bearing_deg(prev.lat, prev.lon, cur.lat, cur.lon)
    turn = abs(angle_diff_deg(in_brg, out_brg))
    return turn >= turn_angle_deg, out_brg


class ScoutVisionClient:
    """Non-blocking localhost UDP client for pi_scout_runner.py."""

    def __init__(self, port: int = 14560):
        self.addr = ("127.0.0.1", port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.15)
        self.active: Optional[bool] = None
        self.all_survivors: List[dict] = []
        self._last_ok: float = 0.0
        self._last_poll: float = 0.0
        self._lock = threading.Lock()

    def send_cmd_sync(self, cmd: str) -> bool:
        with self._lock:
            try:
                self.sock.sendto(json.dumps({"cmd": cmd}).encode("utf-8"), self.addr)
                data, _ = self.sock.recvfrom(16384)
                reply = json.loads(data.decode("utf-8"))
                self.active = bool(reply.get("active", False))
                raw_all = reply.get("all_survivors")
                if isinstance(raw_all, list):
                    self.all_survivors = [
                        dict(s) for s in raw_all if isinstance(s, dict)
                    ]
                self._last_ok = time.time()
                return True
            except Exception:
                if self._last_ok == 0.0 or (time.time() - self._last_ok) > 3.5:
                    self.active = None
                return False

    def get_confirmed_survivors(self) -> List[dict]:
        with self._lock:
            return [dict(s) for s in self.all_survivors]

    def start(self) -> None:
        with self._lock:
            self.all_survivors = []
        threading.Thread(
            target=self.send_cmd_sync, args=("start",), daemon=True
        ).start()

    def stop(self) -> None:
        self.send_cmd_sync("stop")

    def poll_if_due(self, interval_s: float = 0.5) -> None:
        now = time.time()
        if now - self._last_poll >= interval_s:
            self._last_poll = now
            threading.Thread(
                target=self.send_cmd_sync, args=("status",), daemon=True
            ).start()


def _save_survivors_snapshot(out_path: str, survivors: List[dict]) -> None:
    """Atomically save confirmed survivors to JSON on the Pi."""
    tmp = out_path + ".tmp"
    payload = {
        "updated_at": time.time(),
        "count": len(survivors),
        "survivors": survivors,
    }
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, out_path)


def _load_sweep_waypoints(
    args: argparse.Namespace, launch_pt: Optional[Tuple[float, float]]
) -> Tuple[List[Waypoint], str]:
    """Load ordered sweep waypoints directly or plan coverage from a boundary KML."""
    raw_pts, is_polygon = parse_kml_boundary_with_kind(args.kml)
    use_planner = bool(args.plan_grid) or (
        not args.raw_waypoints and (is_polygon or len(raw_pts) >= 3)
    )

    if use_planner:
        sweep_angle: Optional[float] = None
        if str(args.sweep_angle).strip().lower() not in ("", "auto"):
            sweep_angle = float(args.sweep_angle)
        hfov, hfov_source = args.hfov, "--hfov"
        if hfov is None and args.sweep_spacing <= 0:
            hfov, hfov_source = default_hfov_deg()
        plan = generate_coverage_plan(
            kml_path=args.kml,
            alt_m=args.alt,
            spacing_m=args.sweep_spacing,
            hfov_deg=hfov,
            overlap=args.overlap,
            sweep_angle_deg=sweep_angle,
            wp_spacing_m=args.wp_spacing,
            start_latlon=launch_pt,
            edge_margin_m=args.edge_margin,
        )
        wps = [
            Waypoint(lat=lat, lon=lon, alt=args.alt)
            for lat, lon in plan.waypoints_latlon
        ]
        summary = (
            f"Generated coverage grid ({plan.strip_count} strips, "
            f"area={plan.area_m2:.1f} m^2, spacing={plan.spacing_m:.2f} m, "
            f"angle={plan.sweep_angle_deg:.1f} deg, dist={plan.total_distance_m:.1f} m)"
        )
        if args.sweep_spacing <= 0:
            summary += f" HFOV {hfov:.2f} deg ({hfov_source})"
        return wps, summary

    wps = parse_kml(args.kml, args.alt, use_kml_alt=args.use_kml_alt)
    if not wps:
        raise ValueError(f"No waypoints found in KML '{args.kml}'")
    total_dist = sum(
        haversine_m(wps[i - 1].lat, wps[i - 1].lon, wps[i].lat, wps[i].lon)
        for i in range(1, len(wps))
    )
    summary = f"Ordered waypoint KML ({len(wps)} waypoints, dist={total_dist:.1f} m)"
    return wps, summary


def run_mission(args: argparse.Namespace) -> int:
    if not os.path.exists(args.kml):
        print(f"[error] KML file not found: {args.kml}")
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

    corner_delay = (
        float(args.dwell) if args.dwell is not None else float(args.corner_delay)
    )

    try:
        sweep_wps, plan_summary = _load_sweep_waypoints(args, launch_pt)
    except Exception as exc:
        print(f"[error] Failed to load sweep waypoints from {args.kml}: {exc}")
        return 1

    print("=" * 64)
    print("  SCOUT DRONE — CORNER-YAW SWEEP MISSION")
    print("=" * 64)
    print(f"  KML File       : {args.kml}")
    print(f"  Plan Source    : {plan_summary}")
    print(
        f"  Cruise Alt     : {args.alt:.1f} m | Speed: "
        f"{f'{args.speed:.1f} m/s' if args.speed > 0 else 'Pixhawk WPNAV default'}"
    )
    print(
        f"  Corner Rule    : r<={args.accept_radius:.1f}m | v<={args.settle_speed:.1f}m/s | "
        f"delay={corner_delay:.1f}s -> yaw (tol {args.yaw_tol:.0f} deg) -> +{args.post_yaw_delay:.1f}s"
    )
    for i, wp in enumerate(sweep_wps, 1):
        extra = ""
        if i > 1:
            p = sweep_wps[i - 2]
            d = haversine_m(p.lat, p.lon, wp.lat, wp.lon)
            b = bearing_deg(p.lat, p.lon, wp.lat, wp.lon)
            extra = f" | leg={d:5.1f}m @ {b:5.1f} deg"
        print(
            f"    WP {i:2d}: lat={wp.lat:.7f}, lon={wp.lon:.7f}, alt={wp.alt:.1f}m{extra}"
        )
    if land_pt is not None:
        print(f"  Land Coord     : lat={land_pt[0]:.7f}, lon={land_pt[1]:.7f}")
    else:
        print("  Land Coord     : Return to stored takeoff coordinate")
    print("=" * 64)

    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    mav = MavClient(args.conn, baud=args.baud)
    vision: Optional[ScoutVisionClient] = None
    survivors_out_path = os.path.join(SCRIPT_DIR, "scout_survivors.json")

    try:
        if not mav.wait_heartbeat(timeout=30.0):
            print("[error] No MAVLink heartbeat received. Check connection.")
            return 1
        mav.start()

        vision = ScoutVisionClient(args.vision_port)
        if vision.send_cmd_sync("status"):
            print(
                f"[vision] Connected to pi_scout_runner on UDP 127.0.0.1:{args.vision_port}"
            )
        else:
            print(
                f"[warn] pi_scout_runner not responding on UDP 127.0.0.1:{args.vision_port}. "
                "Start Vision if you want live survivor detection!"
            )

        time.sleep(1.0)
        tlm = mav.snapshot()
        print(
            f"[tlm] GPS fix={tlm.fix_type}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}, "
            f"hdg={f'{tlm.hdg_deg:.1f}' if tlm.hdg_deg is not None else 'N/A'}, "
            f"batt={tlm.battery_remaining}%, mode={tlm.mode}, armed={tlm.armed}"
        )

        if args.dry_run:
            print("[dry-run] Waypoints & links verified. Exiting without arming.")
            return 0

        if args.delay > 0:
            print(
                f"\n[countdown] Starting Scout Sweep in {args.delay} seconds (Ctrl+C to abort)..."
            )
            try:
                for sec in range(args.delay, 0, -1):
                    print(f"  T-{sec:2d}s ...", flush=True)
                    time.sleep(1.0)
            except KeyboardInterrupt:
                print("\n[abort] Countdown cancelled by operator.")
                return 0

        print("\n[scout] PRE-ARM CHECKS")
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
            if (
                not tlm.gps_seen or not tlm.global_pos_seen
            ) and time.time() - last_stream_req >= 4.0:
                last_stream_req = time.time()
                mav.request_streams()
            print(
                f"[prearm] Waiting GPS: fix={tlm.fix_type}, sats={tlm.satellites}/{args.min_sats}, "
                f"hdop={tlm.hdop:.2f}/{args.max_hdop:.2f}"
            )
            time.sleep(1.0)

        if 0 <= tlm.battery_remaining <= 15:
            print(f"[error] Battery too low ({tlm.battery_remaining}%). Aborting.")
            return 1

        # Average stationary takeoff position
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
        print(
            f"[takeoff] Stored takeoff coordinate: lat={takeoff_lat:.7f}, lon={takeoff_lon:.7f}"
        )

        land_wp = (
            Waypoint(land_pt[0], land_pt[1], args.alt)
            if land_pt is not None
            else Waypoint(takeoff_lat, takeoff_lon, args.alt)
        )

        # Safety distance & altitude checks
        if args.alt <= 0.0 or args.alt > args.max_alt:
            print(
                f"[error] Cruise alt {args.alt:.1f}m out of range (0, {args.max_alt:.1f}m]."
            )
            return 1
        for i, wp in enumerate(sweep_wps + [land_wp], 1):
            d = haversine_m(takeoff_lat, takeoff_lon, wp.lat, wp.lon)
            if d > args.max_wp_dist:
                print(
                    f"[error] Waypoint {i} is {d:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting."
                )
                return 1

        # Switch to GUIDED and ARM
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
                print(
                    f"[error] Failed to enter GUIDED (current={tlm.mode}). Aborting."
                )
                return 1

        if not tlm.armed:
            print("[prearm] Arming motors...")
            mav.arm()
            deadline = time.time() + 8.0
            while time.time() < deadline:
                tlm = mav.snapshot()
                if tlm.armed:
                    break
                if tlm.last_arm_ack_result not in (None, 0, 5):
                    time.sleep(0.3)
                    print(
                        f"[error] Arm rejected ({mav_result_name(tlm.last_arm_ack_result)})."
                    )
                    return 1
                time.sleep(0.2)
            if not tlm.armed:
                print("[error] Arm timeout. Aborting.")
                return 1

        # Takeoff & start vision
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
                time.sleep(0.3)
                print(
                    f"[error] Takeoff rejected ({mav_result_name(tlm.last_takeoff_ack_result)}) -> LAND."
                )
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

        if args.speed > 0.0:
            print(f"[sweep] Setting groundspeed to {args.speed:.1f} m/s...")
            mav.set_speed(args.speed)

        if launch_pt is not None:
            tlm = mav.snapshot()
            if (
                haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1])
                > args.accept_radius
            ):
                print("[launch-wp] Moving to --launch coordinate...")
                launch_brg = bearing_deg(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1])
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto_with_yaw(launch_pt[0], launch_pt[1], args.alt, launch_brg)
                    if (
                        haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1])
                        <= args.accept_radius
                    ):
                        break
                    time.sleep(0.1)

        # Sweep loop: MOVING -> SETTLING -> DWELL -> YAWING -> POST_YAW -> MOVING
        seen_ids: Set[int] = set()
        _save_survivors_snapshot(survivors_out_path, [])

        tlm = mav.snapshot()
        entry_latlon = (tlm.lat, tlm.lon)
        if haversine_m(tlm.lat, tlm.lon, sweep_wps[0].lat, sweep_wps[0].lon) > 0.5:
            active_yaw_deg: Optional[float] = bearing_deg(
                tlm.lat, tlm.lon, sweep_wps[0].lat, sweep_wps[0].lon
            )
        elif len(sweep_wps) >= 2:
            active_yaw_deg = bearing_deg(
                sweep_wps[0].lat,
                sweep_wps[0].lon,
                sweep_wps[1].lat,
                sweep_wps[1].lon,
            )
        else:
            active_yaw_deg = tlm.hdg_deg

        wp_idx = 0
        state = "MOVING"
        locked_yaw = active_yaw_deg if active_yaw_deg is not None else 0.0
        target_yaw = locked_yaw
        next_yaw: Optional[float] = None
        state_ts = time.time()
        dwell_until = 0.0
        yaw_ok_streak = 0
        last_log = 0.0

        print(f"[sweep] Proceeding to WP 1/{len(sweep_wps)}...")

        while wp_idx < len(sweep_wps):
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1

            vision.poll_if_due(0.4)
            confirmed = vision.get_confirmed_survivors()
            new_found = False
            for s in confirmed:
                try:
                    sid = int(s["id"])
                except (KeyError, TypeError, ValueError):
                    continue
                if sid not in seen_ids:
                    seen_ids.add(sid)
                    new_found = True
                    print(
                        f"\033[92m[SURVIVOR MARKED] ID=#{sid} | "
                        f"Lat={float(s['lat']):.7f}, Lon={float(s['lon']):.7f} "
                        f"(continuing sweep)\033[0m"
                    )
            if new_found:
                _save_survivors_snapshot(survivors_out_path, confirmed)

            wp = sweep_wps[wp_idx]
            now = time.time()
            d = haversine_m(tlm.lat, tlm.lon, wp.lat, wp.lon)
            alt_ok = abs(tlm.rel_alt - wp.alt) <= max(1.5, args.accept_radius)

            if state == "MOVING":
                if active_yaw_deg is not None:
                    mav.goto_with_yaw(wp.lat, wp.lon, wp.alt, active_yaw_deg)
                else:
                    mav.goto(wp.lat, wp.lon, wp.alt)

                if d <= args.accept_radius and alt_ok:
                    is_corner, nxt_brg = classify_corner_transition(
                        sweep_wps,
                        wp_idx,
                        turn_angle_deg=args.turn_angle_deg,
                        entry_latlon=entry_latlon,
                    )
                    if not is_corner and wp_idx < len(sweep_wps) - 1:
                        wp_idx += 1
                        if nxt_brg is not None:
                            active_yaw_deg = nxt_brg
                    else:
                        locked_yaw = (
                            active_yaw_deg
                            if active_yaw_deg is not None
                            else (tlm.hdg_deg if tlm.hdg_deg is not None else 0.0)
                        )
                        next_yaw = nxt_brg
                        state = "SETTLING"
                        state_ts = now
                        print(
                            f"[sweep] Reached WP {wp_idx + 1}/{len(sweep_wps)} "
                            f"(d={d:.2f}m, v={tlm.groundspeed_ms:.2f}m/s) -> settling"
                        )

            elif state == "SETTLING":
                mav.goto_with_yaw(wp.lat, wp.lon, wp.alt, locked_yaw)
                if (
                    tlm.groundspeed_ms <= args.settle_speed
                    or (now - state_ts) >= args.settle_timeout
                ):
                    if corner_delay > 0.0:
                        state = "DWELL"
                        dwell_until = now + corner_delay
                        print(
                            f"[sweep] Settled at WP {wp_idx + 1}/{len(sweep_wps)} "
                            f"(v={tlm.groundspeed_ms:.2f}m/s) -> holding {corner_delay:.1f}s"
                        )
                    elif wp_idx >= len(sweep_wps) - 1 or next_yaw is None:
                        wp_idx += 1
                        state = "MOVING"
                    else:
                        target_yaw = next_yaw
                        yaw_ok_streak = 0
                        state = "YAWING"
                        state_ts = now
                        print(
                            f"[sweep] Yawing at WP {wp_idx + 1}/{len(sweep_wps)} -> "
                            f"{target_yaw:.1f} deg (towards WP {wp_idx + 2})"
                        )

            elif state == "DWELL":
                mav.goto_with_yaw(wp.lat, wp.lon, wp.alt, locked_yaw)
                if now >= dwell_until:
                    if wp_idx >= len(sweep_wps) - 1 or next_yaw is None:
                        wp_idx += 1
                        state = "MOVING"
                    else:
                        target_yaw = next_yaw
                        yaw_ok_streak = 0
                        state = "YAWING"
                        state_ts = now
                        print(
                            f"[sweep] Yawing at WP {wp_idx + 1}/{len(sweep_wps)} -> "
                            f"{target_yaw:.1f} deg (towards WP {wp_idx + 2})"
                        )

            elif state == "YAWING":
                mav.goto_with_yaw(wp.lat, wp.lon, wp.alt, target_yaw)
                if tlm.hdg_deg is not None:
                    yaw_err = abs(angle_diff_deg(tlm.hdg_deg, target_yaw))
                    yaw_ok_streak = yaw_ok_streak + 1 if yaw_err <= args.yaw_tol else 0
                    aligned = (yaw_ok_streak >= 3) or (
                        (now - state_ts) >= args.yaw_timeout
                    )
                else:
                    aligned = (now - state_ts) >= min(2.0, args.yaw_timeout)

                if aligned:
                    if args.post_yaw_delay > 0.0:
                        state = "POST_YAW"
                        dwell_until = now + args.post_yaw_delay
                    else:
                        active_yaw_deg = target_yaw
                        wp_idx += 1
                        state = "MOVING"
                        print(
                            f"[sweep] Moving to WP {wp_idx + 1}/{len(sweep_wps)} "
                            f"(hdg={target_yaw:.1f} deg)"
                        )

            elif state == "POST_YAW":
                mav.goto_with_yaw(wp.lat, wp.lon, wp.alt, target_yaw)
                if now >= dwell_until:
                    active_yaw_deg = target_yaw
                    wp_idx += 1
                    state = "MOVING"
                    print(
                        f"[sweep] Moving to WP {wp_idx + 1}/{len(sweep_wps)} "
                        f"(hdg={target_yaw:.1f} deg)"
                    )

            if now - last_log >= 1.5 and wp_idx < len(sweep_wps):
                last_log = now
                hdg_txt = f"{tlm.hdg_deg:.0f}" if tlm.hdg_deg is not None else "N/A"
                print(
                    f"[sweep] [{state:8s}] WP {wp_idx + 1}/{len(sweep_wps)} | "
                    f"d={d:.1f}m | v={tlm.groundspeed_ms:.1f}m/s | hdg={hdg_txt} | "
                    f"alt={tlm.rel_alt:.1f}m | survivors={len(seen_ids)}"
                )

            time.sleep(0.1)

        # Final survivor sync before RTL
        vision.send_cmd_sync("status")
        final_survivors = vision.get_confirmed_survivors()
        _save_survivors_snapshot(survivors_out_path, final_survivors)
        print(
            f"\n[sweep] Area coverage complete! Total survivors marked: {len(final_survivors)}"
        )

        # Return to launch/land and LAND
        print(f"[rtl] Returning to ({land_wp.lat:.7f}, {land_wp.lon:.7f})...")
        tlm = mav.snapshot()
        rtl_yaw = (
            bearing_deg(tlm.lat, tlm.lon, land_wp.lat, land_wp.lon)
            if haversine_m(tlm.lat, tlm.lon, land_wp.lat, land_wp.lon) > 0.5
            else active_yaw_deg
        )
        settle_until = 0.0
        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
            if rtl_yaw is not None:
                mav.goto_with_yaw(land_wp.lat, land_wp.lon, land_wp.alt, rtl_yaw)
            else:
                mav.goto(land_wp.lat, land_wp.lon, land_wp.alt)
            d_land = haversine_m(tlm.lat, tlm.lon, land_wp.lat, land_wp.lon)
            if time.time() - last_log >= 1.5:
                last_log = time.time()
                print(f"[rtl] Distance to land point: {d_land:.1f} m")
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
                mode_upper
                and mode_upper not in ("GUIDED", "LAND")
                and (now - land_start) >= 1.0
            ):
                print(f"[land] Mode changed to {tlm.mode}; exiting.")
                break
            if not tlm.armed:
                print("[land] Touchdown & disarmed! Scout sweep mission complete.")
                break
            if tlm.last_heartbeat > 0 and (now - tlm.last_heartbeat) > 5.0:
                print("[land] Heartbeat lost during landing; exiting.")
                break
            if (now - land_start) >= land_timeout_s:
                print("[land] Landing wait timeout; exiting.")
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
    p = argparse.ArgumentParser(
        description="Scout Drone Area-Sweep Runner (with Corner Delay & Explicit Yaw)"
    )
    p.add_argument(
        "--kml",
        required=True,
        help="Boundary .kml file (>=3 points auto-plans sweep unless --raw-waypoints)",
    )
    p.add_argument("--alt", type=float, default=15.0, help="Survey altitude in meters")
    p.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="Optional survey groundspeed in m/s (0 = Pixhawk WPNAV default)",
    )
    p.add_argument(
        "--accept-radius",
        type=float,
        default=1.5,
        help="Waypoint arrival radius in meters (default 1.5)",
    )
    p.add_argument(
        "--corner-delay",
        type=float,
        default=2.5,
        help="Hover delay at corner waypoints before yawing in s (default 2.5)",
    )
    p.add_argument(
        "--post-yaw-delay",
        type=float,
        default=0.5,
        help="Brief settle after yaw alignment before moving forward in s (default 0.5)",
    )
    p.add_argument(
        "--settle-speed",
        type=float,
        default=0.5,
        help="Max groundspeed (m/s) considered stopped at a corner (default 0.5)",
    )
    p.add_argument(
        "--settle-timeout",
        type=float,
        default=4.0,
        help="Max wait for deceleration at a corner in s (default 4.0)",
    )
    p.add_argument(
        "--yaw-tol",
        type=float,
        default=8.0,
        help="Heading alignment tolerance in degrees (default 8.0)",
    )
    p.add_argument(
        "--yaw-timeout",
        type=float,
        default=8.0,
        help="Max wait for yaw alignment at a corner in s (default 8.0)",
    )
    p.add_argument(
        "--turn-angle-deg",
        type=float,
        default=15.0,
        help="Minimum heading change (deg) treated as a corner turn (default 15.0)",
    )
    p.add_argument(
        "--dwell",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--plan-grid",
        action="store_true",
        help="Force generating lawnmower coverage grid from a boundary .kml",
    )
    p.add_argument(
        "--raw-waypoints",
        action="store_true",
        help="Force treating KML coordinates as raw ordered waypoints",
    )
    p.add_argument(
        "--use-kml-alt",
        action="store_true",
        help="Honor positive waypoint altitudes in KML instead of --alt",
    )
    p.add_argument(
        "--sweep-spacing",
        type=float,
        default=0.0,
        help="(With --plan-grid) Meters between sweep lines (0 = auto)",
    )
    p.add_argument(
        "--hfov",
        type=float,
        default=None,
        help="(With --plan-grid) Camera HFOV in degrees (default: from the camera calibration)",
    )
    p.add_argument(
        "--overlap",
        type=float,
        default=0.30,
        help="(With --plan-grid) Swath overlap fraction 0..0.75",
    )
    p.add_argument(
        "--sweep-angle",
        default="auto",
        help="(With --plan-grid) Sweep direction in deg or 'auto'",
    )
    p.add_argument(
        "--wp-spacing",
        type=float,
        default=0.0,
        help="(With --plan-grid) Intermediate WP spacing along legs in m",
    )
    p.add_argument(
        "--edge-margin",
        type=float,
        default=0.0,
        help="(With --plan-grid) Inward edge margin in m (default 0)",
    )
    p.add_argument("--launch", default=None, help="Optional launch coordinate 'lat,lon'")
    p.add_argument("--land", default=None, help="Optional land coordinate 'lat,lon'")
    p.add_argument(
        "--land-at-launch", action="store_true", help="Land at --launch coordinate"
    )
    p.add_argument("--conn", default="udpin:127.0.0.1:14552", help="MAVLink connection")
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate if not UDP")
    p.add_argument(
        "--delay",
        type=int,
        default=10,
        help="Countdown seconds before launch (default 10)",
    )
    p.add_argument(
        "--vision-port", type=int, default=14560, help="pi_scout_runner UDP port"
    )
    p.add_argument("--min-sats", type=int, default=8, help="Min GPS satellites")
    p.add_argument("--max-hdop", type=float, default=2.0, help="Max GPS HDOP")
    p.add_argument(
        "--max-wp-dist", type=float, default=2000.0, help="Max waypoint distance in m"
    )
    p.add_argument("--max-alt", type=float, default=120.0, help="Max allowed alt in m")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify waypoints and MAVLink/vision links without arming",
    )
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_mission(parse_args()))
