#!/usr/bin/env python3
"""Interactive Pixhawk GPS Target Recorder for Payload Delivery.

Walk the Pixhawk (or drone) to each survivor/test location, press ENTER in the
SSH terminal to record the live GPS (lat, lon) coordinate, and save directly to
pi_scripts/staged_targets.json (overwrite) for pi_scripts/payload_delivery.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MAVLINK20", "1")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from saketh_servo import MavClient, haversine_m  # noqa: E402


def save_targets_json(out_path: str, targets: List[Dict[str, Any]]) -> None:
    """Atomically write targets JSON in payload_delivery.py format."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {"targets": targets}
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, out_path)


def capture_averaged_lat_lon(
    mav: MavClient,
    samples: int = 5,
    interval_s: float = 0.15,
) -> Optional[Tuple[float, float, int, float]]:
    """Sample live Pixhawk GPS `samples` times and return (lat, lon, sats, hdop)."""
    pts: List[Tuple[float, float]] = []
    last_sats = 0
    last_hdop = 99.9
    count = max(1, int(samples))
    for idx in range(count):
        tlm = mav.snapshot()
        last_sats = tlm.satellites
        last_hdop = tlm.hdop
        if tlm.fix_type >= 3 and tlm.lat != 0.0 and tlm.lon != 0.0:
            pts.append((tlm.lat, tlm.lon))
        if idx < count - 1:
            time.sleep(interval_s)
    if not pts:
        return None
    avg_lat = sum(p[0] for p in pts) / len(pts)
    avg_lon = sum(p[1] for p in pts) / len(pts)
    return avg_lat, avg_lon, last_sats, last_hdop


def wait_for_gps_fix(mav: MavClient, min_sats: int, max_hdop: float) -> bool:
    """Wait until Pixhawk has a valid 3D GPS fix."""
    print(f"[gps] Waiting for 3D fix (sats >= {min_sats}, hdop <= {max_hdop:.1f})...")
    last_req = time.time()
    while True:
        tlm = mav.snapshot()
        if tlm.last_heartbeat > 0 and (time.time() - tlm.last_heartbeat) > 5.0:
            print("[error] Pixhawk heartbeat lost.")
            return False
        if (
            tlm.fix_type >= 3
            and tlm.satellites >= min_sats
            and tlm.hdop <= max_hdop
            and tlm.lat != 0.0
            and tlm.lon != 0.0
        ):
            print(
                f"[gps] 3D Fix ready: lat={tlm.lat:.7f}, lon={tlm.lon:.7f} "
                f"(sats={tlm.satellites}, hdop={tlm.hdop:.2f})"
            )
            return True
        if (not tlm.gps_seen or not tlm.global_pos_seen) and (time.time() - last_req) >= 4.0:
            last_req = time.time()
            mav.request_streams()
        print(
            f"[gps] Waiting... fix={tlm.fix_type}, sats={tlm.satellites}/{min_sats}, "
            f"hdop={tlm.hdop:.2f}/{max_hdop:.2f}"
        )
        time.sleep(1.0)


def print_targets(targets: List[Dict[str, Any]]) -> None:
    if not targets:
        print("  (no targets recorded yet)")
        return
    for i, t in enumerate(targets):
        extra = ""
        if i > 0:
            prev = targets[i - 1]
            d = haversine_m(prev["lat"], prev["lon"], t["lat"], t["lon"])
            extra = f"  (+{d:.1f} m from #{prev['id']})"
        print(f"  #{t['id']:2d}: lat={t['lat']:.7f}, lon={t['lon']:.7f}{extra}")


def parse_args() -> argparse.Namespace:
    default_out = os.path.join(SCRIPT_DIR, "staged_targets.json")
    p = argparse.ArgumentParser(
        description="Record Pixhawk GPS coordinates interactively to staged_targets.json"
    )
    p.add_argument(
        "--conn",
        default="udpin:127.0.0.1:14552",
        help="MAVLink connection string (default: udpin:127.0.0.1:14552)",
    )
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate if not UDP")
    p.add_argument(
        "--out",
        default=default_out,
        help=f"Output JSON file (default: {default_out})",
    )
    p.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of GPS samples to average per point (default: 5)",
    )
    p.add_argument("--min-sats", type=int, default=6, help="Min GPS satellites (default: 6)")
    p.add_argument("--max-hdop", type=float, default=3.0, help="Max GPS HDOP (default: 3.0)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_path = os.path.abspath(args.out)

    print("=" * 60)
    print("  PIXHAWK TARGET RECORDER -> PAYLOAD DELIVERY JSON")
    print("=" * 60)
    print(f"  MAVLink Conn : {args.conn}")
    print(f"  Output File  : {out_path} (will overwrite)")
    print(f"  Avg Samples  : {args.samples}")
    print("=" * 60)

    mav = MavClient(args.conn, baud=args.baud)
    targets: List[Dict[str, Any]] = []

    try:
        if not mav.wait_heartbeat(timeout=30.0):
            print("[error] No Pixhawk heartbeat received.")
            return 1
        mav.start()
        time.sleep(0.8)

        if not wait_for_gps_fix(mav, args.min_sats, args.max_hdop):
            return 1

        # Initialize/overwrite output file cleanly once ready
        save_targets_json(out_path, targets)
        print("\nControls: [ENTER] record point | [u] undo last | [l] list | [q] save & quit\n")

        while True:
            tlm = mav.snapshot()
            next_id = len(targets) + 1
            live_txt = (
                f"lat={tlm.lat:.7f}, lon={tlm.lon:.7f}, sats={tlm.satellites}, hdop={tlm.hdop:.2f}"
                if tlm.fix_type >= 3
                else f"NO 3D FIX (fix={tlm.fix_type}, sats={tlm.satellites})"
            )
            print(f"[Live GPS] {live_txt}")
            try:
                cmd = input(f"[Target #{next_id}] ENTER=record, u=undo, l=list, q=quit > ").strip().lower()
            except EOFError:
                break

            if cmd == "":
                cap = capture_averaged_lat_lon(mav, samples=args.samples)
                if cap is None:
                    print("[warn] No valid 3D GPS fix during capture — move to open sky and try again.")
                    continue
                lat, lon, sats, hdop = cap
                entry = {
                    "id": next_id,
                    "lat": round(lat, 7),
                    "lon": round(lon, 7),
                }
                targets.append(entry)
                save_targets_json(out_path, targets)
                print(
                    f"[recorded] Target #{entry['id']}: ({entry['lat']:.7f}, {entry['lon']:.7f}) "
                    f"[sats={sats}, hdop={hdop:.2f}] -> saved to {os.path.basename(out_path)}\n"
                )
            elif cmd in ("u", "undo"):
                if not targets:
                    print("[undo] No targets to remove.\n")
                else:
                    removed = targets.pop()
                    save_targets_json(out_path, targets)
                    print(f"[undo] Removed Target #{removed['id']} ({removed['lat']:.7f}, {removed['lon']:.7f})\n")
            elif cmd in ("l", "list"):
                print("\n[Recorded Targets]")
                print_targets(targets)
                print()
            elif cmd in ("q", "quit", "done", "exit"):
                break
            else:
                print(f"[help] Unknown input {cmd!r}. Use ENTER, 'u', 'l', or 'q'.\n")

    except KeyboardInterrupt:
        print("\n[interrupt] Saving recorded targets and exiting...")
    finally:
        save_targets_json(out_path, targets)
        mav.stop()

    print("\n" + "=" * 60)
    print(f"  Saved {len(targets)} target(s) -> {out_path}")
    print_targets(targets)
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
