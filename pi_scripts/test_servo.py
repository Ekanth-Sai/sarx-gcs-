#!/usr/bin/env python3
"""Standalone single-servo test script for Raspberry Pi (VNC / SSH).

Connects to Pixhawk (via mavlink-router on udpin:127.0.0.1:14552 by default,
or directly via --conn /dev/ttyACM0) and tests ONLY the single servo channel
specified with --servo.

Examples:
    # Cycle servo 9: CLOSE (900us) -> OPEN (1600us) -> CLOSE (900us)
    python3 test_servo.py --servo 9

    # Set servo 9 to a specific PWM value (e.g. 1600us)
    python3 test_servo.py --servo 9 --pwm 1600

    # Connect directly over USB if mavlink-router is not running
    python3 test_servo.py --servo 9 --conn /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from typing import List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from saketh_servo import (  # noqa: E402
    MavClient,
    audit_servo_params,
    mav_result_name,
)


def detect_serial_port() -> str:
    """Find the most likely ArduPilot USB or UART device on Raspberry Pi."""
    for pattern in (
        "/dev/serial/by-id/usb-ArduPilot*",
        "/dev/serial/by-id/*Cube*",
        "/dev/serial/by-id/*Pixhawk*",
        "/dev/ttyACM*",
        "/dev/serial0",
        "/dev/ttyAMA*",
    ):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[0]
    return "/dev/ttyACM0"


def run_single_servo(
    mav: MavClient,
    ch: int,
    pwm: Optional[int],
    open_pwm: int,
    close_pwm: int,
    dwell_s: float,
    cycles: int,
    skip_param_check: bool = False,
) -> int:
    """Audit and actuate a single servo channel."""
    tlm = mav.snapshot()
    if tlm.armed:
        print("[error] Vehicle is ARMED! Disarm (and remove props) before testing servo.")
        return 1

    if ch < 9:
        print(
            f"[warn] Channel {ch} is in MAIN1-8. On multirotors, channels 1-8 are usually motors!"
        )

    low_pwm = pwm if pwm is not None else min(open_pwm, close_pwm)
    high_pwm = pwm if pwm is not None else max(open_pwm, close_pwm)

    params_ok = True
    param_warnings: List[str] = []
    if not skip_param_check:
        params_ok, param_warnings = audit_servo_params(mav, [ch], low_pwm, high_pwm)

    if pwm is not None:
        steps: List[Tuple[str, int]] = [(f"SET", pwm)]
    else:
        steps = [
            ("CLOSE", close_pwm),
            ("OPEN", open_pwm),
            ("CLOSE", close_pwm),
        ] * max(1, cycles)

    aux_label = f"AUX{ch - 8}" if ch >= 9 else f"MAIN{ch}"
    print(f"\n[test-servo] Testing ONLY servo ch {ch} ({aux_label})...")

    all_ok = True
    for idx, (label, target_pwm) in enumerate(steps):
        ack_ok, ack_res = mav.set_servo(ch, target_pwm, wait_ack=True, timeout=1.5)
        time.sleep(0.2)
        snap = mav.snapshot()
        raw = snap.servo_raw.get(ch)
        raw_txt = f"{raw}us" if raw is not None else "n/a"
        clamp_warn = ""
        if raw is not None and abs(raw - target_pwm) > 15:
            clamp_warn = f" [MISMATCH/CLAMPED: expected {target_pwm}us]"
            all_ok = False
        if not ack_ok:
            all_ok = False
        print(
            f"  -> {label:5s} ({target_pwm:4d}us) | ACK={mav_result_name(ack_res)} | "
            f"SERVO_OUTPUT_RAW={raw_txt}{clamp_warn}"
        )
        if idx < len(steps) - 1:
            time.sleep(max(0.1, dwell_s))

    if params_ok and all_ok:
        print(f"\n[test-servo] Servo ch {ch} check PASSED.")
        return 0

    print(f"\n[test-servo] Servo ch {ch} completed with warnings/issues:")
    for w in param_warnings:
        print(f"  - {w}")
    if not all_ok:
        print("  - Command ACK failed or SERVO_OUTPUT_RAW did not match target PWM.")
        print("  - Check external 5V-6V BEC power on AUX rail, safety switch, and SERVO*_FUNCTION=0.")
    return 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone single-servo test script (run directly via VNC/SSH)"
    )
    p.add_argument(
        "--servo",
        type=int,
        required=True,
        help="Single servo channel number to test (e.g. 9 for AUX1)",
    )
    p.add_argument(
        "--pwm",
        type=int,
        default=None,
        help="Optional single PWM in us (e.g. 900 or 1600). If omitted, cycles close -> open -> close.",
    )
    p.add_argument(
        "--close-pwm",
        type=int,
        default=900,
        help="Closed PWM in microseconds when cycling (default 900)",
    )
    p.add_argument(
        "--open-pwm",
        type=int,
        default=1600,
        help="Open PWM in microseconds when cycling (default 1600)",
    )
    p.add_argument(
        "--dwell",
        type=float,
        default=1.5,
        help="Seconds to wait between steps when cycling (default 1.5)",
    )
    p.add_argument(
        "--cycles",
        type=int,
        default=1,
        help="Number of close->open->close cycles when --pwm is omitted (default 1)",
    )
    p.add_argument(
        "--conn",
        default="udpin:127.0.0.1:14552",
        help="MAVLink connection (default udpin:127.0.0.1:14552; use /dev/ttyACM0 or 'auto' if mavlink-router is stopped)",
    )
    p.add_argument("--baud", type=int, default=115200, help="Serial baudrate (default 115200)")
    p.add_argument(
        "--no-param-check",
        action="store_true",
        help="Skip querying SERVO<ch>_FUNCTION/MIN/MAX/TRIM parameters",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not (1 <= args.servo <= 16):
        print(f"[error] --servo {args.servo} out of valid MAVLink range [1..16]")
        return 1

    for name, val in (
        ("--pwm", args.pwm),
        ("--close-pwm", args.close_pwm),
        ("--open-pwm", args.open_pwm),
    ):
        if val is not None and not (500 <= val <= 2500):
            print(f"[error] {name}={val} out of safe PWM range [500..2500] us")
            return 1

    conn_str = detect_serial_port() if args.conn.strip().lower() == "auto" else args.conn
    mav = MavClient(conn_str, baud=args.baud)
    try:
        if not mav.wait_heartbeat(timeout=15.0):
            print(
                "[error] No MAVLink heartbeat received. "
                "If mavlink-router is not running, try --conn /dev/ttyACM0 (or --conn auto)."
            )
            return 1
        mav.start()
        time.sleep(0.5)
        return run_single_servo(
            mav=mav,
            ch=args.servo,
            pwm=args.pwm,
            open_pwm=args.open_pwm,
            close_pwm=args.close_pwm,
            dwell_s=args.dwell,
            cycles=args.cycles,
            skip_param_check=args.no_param_check,
        )
    except KeyboardInterrupt:
        print("\n[abort] Cancelled by user.")
        return 130
    finally:
        mav.stop()


if __name__ == "__main__":
    sys.exit(main())
