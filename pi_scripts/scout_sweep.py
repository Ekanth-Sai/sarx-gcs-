#!/usr/bin/env python3
"""Scout Drone Area-Sweep Mission Script.

Takes a 4-point (or N-point) boundary .kml file defining an enclosed region,
generates a lawnmower coverage grid inside that region, and flies the entire
sweep continuously in GUIDED mode using Pixhawk's configured cruise speed.

While flying, it runs/polls pi_scout_runner.py on --vision-port (14560).
Whenever a person is confirmed by vision, the survivor coordinate is logged
and saved to scout_survivors.json (and relayed reliably to the Ground Station
by pi_cmd_bridge.py) without interrupting or stopping the Scout drone's sweep.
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from kml_coverage import generate_coverage_plan  # noqa: E402
from saketh_servo import (  # noqa: E402
    MavClient,
    Waypoint,
    check_guided_and_armed,
    haversine_m,
    mav_result_name,
    parse_lat_lon,
)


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
                    self.all_survivors = [dict(s) for s in raw_all if isinstance(s, dict)]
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
        threading.Thread(target=self.send_cmd_sync, args=("start",), daemon=True).start()

    def stop(self) -> None:
        self.send_cmd_sync("stop")

    def poll_if_due(self, interval_s: float = 0.5) -> None:
        now = time.time()
        if now - self._last_poll >= interval_s:
            self._last_poll = now
            threading.Thread(target=self.send_cmd_sync, args=("status",), daemon=True).start()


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


def run_mission(args: argparse.Namespace) -> int:
    if not os.path.exists(args.kml):
        print(f"[error] KML file not found: {args.kml}")
        return 1

    launch_pt: Optional[Tuple[float, float]] = parse_lat_lon(args.launch) if args.launch else None
    land_pt: Optional[Tuple[float, float]] = parse_lat_lon(args.land) if args.land else None
    if args.land_at_launch and land_pt is None:
        if launch_pt is None:
            print("[error] --land-at-launch requires --launch LAT,LON")
            return 1
        land_pt = launch_pt

    sweep_angle: Optional[float] = None
    if str(args.sweep_angle).strip().lower() not in ("", "auto"):
        sweep_angle = float(args.sweep_angle)

    try:
        plan = generate_coverage_plan(
            kml_path=args.kml,
            alt_m=args.alt,
            spacing_m=args.sweep_spacing,
            hfov_deg=args.hfov,
            overlap=args.overlap,
            sweep_angle_deg=sweep_angle,
            wp_spacing_m=args.wp_spacing,
            start_latlon=launch_pt,
        )
    except Exception as exc:
        print(f"[error] Failed to generate coverage grid from {args.kml}: {exc}")
        return 1

    sweep_wps = [Waypoint(lat=lat, lon=lon, alt=args.alt) for lat, lon in plan.waypoints_latlon]

    print("=" * 64)
    print("  SCOUT DRONE — ENCLOSED REGION COVERAGE SWEEP")
    print("=" * 64)
    print(f"  KML Boundary   : {args.kml} ({len(plan.boundary_latlon)} vertices)")
    print(f"  Enclosed Area  : {plan.area_m2:.1f} m^2")
    print(f"  Sweep Angle    : {plan.sweep_angle_deg:.1f} deg")
    print(f"  Sweep Spacing  : {plan.spacing_m:.2f} m")
    print(f"  Path Length    : {plan.total_distance_m:.1f} m ({len(sweep_wps)} waypoints)")
    print(f"  Cruise Alt     : {args.alt:.1f} m (speed: Pixhawk WPNAV/GUIDED default)")
    print(f"  Accept Radius  : {args.accept_radius:.1f} m")
    for i, wp in enumerate(sweep_wps, 1):
        print(f"    WP {i:2d}: lat={wp.lat:.7f}, lon={wp.lon:.7f}, alt={wp.alt:.1f}m")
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
            print(f"[vision] Connected to pi_scout_runner on UDP 127.0.0.1:{args.vision_port}")
        else:
            print(
                f"[warn] pi_scout_runner not responding on UDP 127.0.0.1:{args.vision_port}. "
                "Start Vision if you want live survivor detection!"
            )

        time.sleep(1.0)
        tlm = mav.snapshot()
        print(
            f"[tlm] GPS fix={tlm.fix_type}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}, "
            f"batt={tlm.battery_remaining}%, mode={tlm.mode}, armed={tlm.armed}"
        )

        if args.dry_run:
            print("[dry-run] Coverage grid & links verified. Exiting without arming.")
            return 0

        if args.delay > 0:
            print(f"\n[countdown] Starting Scout Sweep in {args.delay} seconds (Ctrl+C to abort)...")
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
            if (not tlm.gps_seen or not tlm.global_pos_seen) and time.time() - last_stream_req >= 4.0:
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
        print(f"[takeoff] Stored takeoff coordinate: lat={takeoff_lat:.7f}, lon={takeoff_lon:.7f}")

        land_wp = (
            Waypoint(land_pt[0], land_pt[1], args.alt)
            if land_pt is not None
            else Waypoint(takeoff_lat, takeoff_lon, args.alt)
        )

        # Safety distance & altitude checks
        if args.alt <= 0.0 or args.alt > args.max_alt:
            print(f"[error] Cruise alt {args.alt:.1f}m out of range (0, {args.max_alt:.1f}m].")
            return 1
        for i, wp in enumerate(sweep_wps + [land_wp], 1):
            d = haversine_m(takeoff_lat, takeoff_lon, wp.lat, wp.lon)
            if d > args.max_wp_dist:
                print(f"[error] Waypoint {i} is {d:.0f}m away (> max {args.max_wp_dist:.0f}m). Aborting.")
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
                print(f"[error] Failed to enter GUIDED (current={tlm.mode}). Aborting.")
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
                    print(f"[error] Arm rejected ({mav_result_name(tlm.last_arm_ack_result)}).")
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
                print(f"[error] Takeoff rejected ({mav_result_name(tlm.last_takeoff_ack_result)}) -> LAND.")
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
                print("[launch-wp] Moving to --launch coordinate...")
                while True:
                    tlm = mav.snapshot()
                    ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
                    if not ok:
                        return 1
                    mav.goto(launch_pt[0], launch_pt[1], args.alt)
                    if haversine_m(tlm.lat, tlm.lon, launch_pt[0], launch_pt[1]) <= args.accept_radius:
                        break
                    time.sleep(0.1)

        # Continuous region sweep — mark survivors without stopping
        seen_ids: Set[int] = set()
        _save_survivors_snapshot(survivors_out_path, [])
        wp_idx = 0
        dwell_until = 0.0
        last_log = 0.0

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
            mav.goto(wp.lat, wp.lon, wp.alt)
            d = haversine_m(tlm.lat, tlm.lon, wp.lat, wp.lon)
            alt_ok = abs(tlm.rel_alt - wp.alt) <= max(2.0, args.accept_radius)

            if time.time() - last_log >= 1.5:
                last_log = time.time()
                print(
                    f"[sweep] WP {wp_idx + 1}/{len(sweep_wps)} | d={d:.1f}m | "
                    f"alt={tlm.rel_alt:.1f}m | survivors={len(seen_ids)}"
                )

            if d <= args.accept_radius and alt_ok:
                if dwell_until == 0.0:
                    if args.dwell > 0:
                        dwell_until = time.time() + args.dwell
                    else:
                        wp_idx += 1
                elif time.time() >= dwell_until:
                    dwell_until = 0.0
                    wp_idx += 1
            elif dwell_until > 0.0 and d > args.accept_radius * 1.5:
                dwell_until = 0.0

            time.sleep(0.1)

        # Final survivor sync before RTL
        vision.send_cmd_sync("status")
        final_survivors = vision.get_confirmed_survivors()
        _save_survivors_snapshot(survivors_out_path, final_survivors)
        print(f"\n[sweep] Area coverage complete! Total survivors marked: {len(final_survivors)}")

        # Return to launch/land and LAND
        print(f"[rtl] Returning to ({land_wp.lat:.7f}, {land_wp.lon:.7f})...")
        settle_until = 0.0
        while True:
            tlm = mav.snapshot()
            ok, guided_lost = check_guided_and_armed(tlm, guided_lost)
            if not ok:
                return 1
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
                mode_upper and mode_upper not in ("GUIDED", "LAND") and (now - land_start) >= 1.0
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
    p = argparse.ArgumentParser(description="Scout Drone 4-Point KML Area-Coverage Sweep Runner")
    p.add_argument("--kml", required=True, help="Path to 4-point enclosed region .kml file")
    p.add_argument("--alt", type=float, default=12.0, help="Survey altitude in meters (default 12)")
    p.add_argument(
        "--sweep-spacing",
        type=float,
        default=0.0,
        help="Meters between sweep lines (0 = auto-compute from --alt and --hfov)",
    )
    p.add_argument("--hfov", type=float, default=94.4, help="Camera HFOV in degrees for auto spacing")
    p.add_argument("--overlap", type=float, default=0.30, help="Swath overlap fraction 0..0.75 (default 0.30)")
    p.add_argument("--sweep-angle", default="auto", help="Sweep direction in deg or 'auto' (longest edge)")
    p.add_argument(
        "--wp-spacing",
        type=float,
        default=0.0,
        help="Optional intermediate waypoint spacing along legs in meters (0 = corners only)",
    )
    p.add_argument("--launch", default=None, help="Optional launch coordinate 'lat,lon'")
    p.add_argument("--land", default=None, help="Optional land coordinate 'lat,lon'")
    p.add_argument("--land-at-launch", action="store_true", help="Land at --launch coordinate")
    p.add_argument("--conn", default="udpin:127.0.0.1:14552", help="MAVLink connection string")
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate if not UDP")
    p.add_argument("--delay", type=int, default=10, help="Countdown seconds before launch (default 10)")
    p.add_argument("--accept-radius", type=float, default=2.5, help="Waypoint acceptance radius in m")
    p.add_argument("--dwell", type=float, default=0.5, help="Pause at sweep corners in s")
    p.add_argument("--vision-port", type=int, default=14560, help="pi_scout_runner UDP control port")
    p.add_argument("--min-sats", type=int, default=8, help="Min GPS satellites for prearm")
    p.add_argument("--max-hdop", type=float, default=2.0, help="Max GPS HDOP for prearm")
    p.add_argument("--max-wp-dist", type=float, default=2000.0, help="Max waypoint distance in m")
    p.add_argument("--max-alt", type=float, default=120.0, help="Max allowed altitude in m")
    p.add_argument("--dry-run", action="store_true", help="Plan coverage grid and check links without flying")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_mission(parse_args()))
