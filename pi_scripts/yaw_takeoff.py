#!/usr/bin/env python3
"""Standalone Raspberry Pi flight script: takeoff, loiter, 360 yaw, and land.
THIS IS AN UPDATED VERSION RA BETA
Designed to be run directly on the Raspberry Pi over SSH with no GCS or
mavlink-router required (though it can also connect to mavlink-router or SITL
via --conn).

Sequence:
  1. Connect to Cube Orange+ / Pixhawk over USB/UART and wait for heartbeat.
  2. Wait for 3D GPS fix and record the launch (home) lat/lon.
  3. 5-second launch countdown.
  4. Switch to GUIDED mode, arm, and takeoff to 7.0 m relative altitude.
  5. Loiter (hold launch position) at 7.0 m for 5 seconds.
  6. Perform a 360-degree yaw rotation in place (45 deg/s for 8 seconds).
  7. Land at the launch position and wait for auto-disarm.

Safety:
  - If the pilot changes flight mode via RC (e.g., to LOITER/RTL/LAND/STABILIZE),
    the script immediately exits and yields control to the pilot.
  - Ctrl+C during flight commands LAND before exiting.

Usage on Raspberry Pi:
  python3 onboard_pi/simple_takeoff_yaw_land.py
  python3 onboard_pi/simple_takeoff_yaw_land.py --conn /dev/ttyACM0 --baud 921600
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil

TARGET_ALT_M = 15.0
COUNTDOWN_S = 5
LOITER_S = 5.0
YAW_RATE_DEG_S = 45.0
YAW_DURATION_S = 360.0 / YAW_RATE_DEG_S  # 8.0 seconds for 360 deg
MIN_SATELLITES = 8
MAX_HDOP = 2.0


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


def is_autopilot_msg(master, msg) -> bool:
    """Return True if msg is a valid MAVLink message from the target autopilot."""
    if msg is None or msg.get_type() == "BAD_DATA":
        return False
    if msg.get_srcSystem() != master.target_system:
        return False
    if msg.get_srcComponent() not in (master.target_component, 1):
        return False
    if msg.get_type() == "HEARTBEAT" and getattr(msg, "type", None) == mavutil.mavlink.MAV_TYPE_GCS:
        return False
    return True


def wait_autopilot_heartbeat(master, timeout: float = 30.0):
    """Wait for a non-GCS heartbeat and return it."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        hb = master.wait_heartbeat(timeout=1.0)
        if (
            hb is not None
            and hb.get_type() == "HEARTBEAT"
            and getattr(hb, "type", None) != mavutil.mavlink.MAV_TYPE_GCS
        ):
            master.target_system = hb.get_srcSystem() or 1
            master.target_component = hb.get_srcComponent() or 1
            return hb
    raise TimeoutError("Timed out waiting for autopilot heartbeat.")


def set_message_interval(master, msg_id: int, rate_hz: float) -> None:
    """Request a specific MAVLink message at rate_hz (0 to disable)."""
    interval_us = int(1e6 / rate_hz) if rate_hz > 0 else -1
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
        0,
        msg_id,
        interval_us,
        0, 0, 0, 0, 0,
    )


def request_telemetry_streams(master) -> None:
    """Request GPS and global position streams on the active MAVLink link."""
    set_message_interval(master, mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, 2.0)
    set_message_interval(master, mavutil.mavlink.MAVLINK_MSG_ID_GPS2_RAW, 2.0)
    set_message_interval(master, mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 5.0)
    # Fallback for links/firmware relying on legacy stream rate requests
    master.mav.request_data_stream_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_EXTENDED_STATUS,
        2,
        1,
    )
    master.mav.request_data_stream_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_POSITION,
        5,
        1,
    )


def get_mode_and_armed(hb) -> tuple[str, bool]:
    mode = mavutil.mode_string_v10(hb)
    armed = bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
    return mode, armed


def print_statustext(msg) -> None:
    """Print an autopilot STATUSTEXT message cleanly."""
    raw = msg.text
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)
    print(f"      [FC] {text.rstrip(chr(0))}")


def drain_statustext(master, duration_s: float = 0.3) -> None:
    """Print any pending STATUSTEXT messages from the autopilot."""
    deadline = time.time() + duration_s
    while time.time() < deadline:
        msg = master.recv_match(type="STATUSTEXT", blocking=True, timeout=0.05)
        if is_autopilot_msg(master, msg):
            print_statustext(msg)


def set_mode(master, mode_name: str, timeout: float = 5.0) -> None:
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id,
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        hb = master.recv_match(type="HEARTBEAT", blocking=True, timeout=0.5)
        if not is_autopilot_msg(master, hb):
            continue
        mode, _ = get_mode_and_armed(hb)
        if mode == mode_name:
            return
    raise TimeoutError(f"Timed out switching to {mode_name} mode.")


def arm_vehicle(master, timeout: float = 10.0) -> None:
    """Arm motors with timeout while surfacing COMMAND_ACK and STATUSTEXT errors."""
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0,
        1, 0, 0, 0, 0, 0, 0,
    )
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = master.recv_match(
            type=["HEARTBEAT", "COMMAND_ACK", "STATUSTEXT"],
            blocking=True,
            timeout=0.5,
        )
        if not is_autopilot_msg(master, msg):
            continue
        mtype = msg.get_type()
        if mtype == "STATUSTEXT":
            print_statustext(msg)
        elif mtype == "COMMAND_ACK" and msg.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM:
            if msg.result not in (
                mavutil.mavlink.MAV_RESULT_ACCEPTED,
                mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
            ):
                drain_statustext(master, duration_s=0.4)
                raise RuntimeError(f"Arm command rejected by autopilot (ACK result={msg.result}).")
        elif mtype == "HEARTBEAT":
            _, armed = get_mode_and_armed(msg)
            if armed:
                return
    drain_statustext(master, duration_s=0.3)
    raise TimeoutError("Timed out waiting for motors to arm (check PreArm messages above).")


def send_position_target(
    master,
    lat: float,
    lon: float,
    alt_m: float,
    yaw_rate_deg_s: float | None = None,
) -> None:
    """Send GUIDED global position setpoint, optionally with yaw rate."""
    if yaw_rate_deg_s is None:
        # Position only (bits 0,1,2 = 0; vel/accel/force/yaw/yaw_rate ignored)
        type_mask = 0b0000110111111000
        yaw_rate_rad = 0.0
    else:
        # Position + yaw_rate (bits 0,1,2 and bit 11 = 0; vel/accel/force/yaw ignored)
        type_mask = 0b0000010111111000
        yaw_rate_rad = math.radians(yaw_rate_deg_s)

    master.mav.set_position_target_global_int_send(
        0,
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        type_mask,
        int(lat * 1e7),
        int(lon * 1e7),
        alt_m,
        0, 0, 0,
        0, 0, 0,
        0, yaw_rate_rad,
    )


def poll_state(master, expected_mode: str | None = None) -> tuple[float | None, bool | None, str | None]:
    """Drain pending MAVLink messages and return latest (rel_alt, armed, mode)."""
    rel_alt = None
    armed = None
    mode = None

    while True:
        msg = master.recv_match(blocking=False)
        if msg is None:
            break
        if not is_autopilot_msg(master, msg):
            continue
        mtype = msg.get_type()
        if mtype == "HEARTBEAT":
            mode, armed = get_mode_and_armed(msg)
        elif mtype == "GLOBAL_POSITION_INT":
            rel_alt = msg.relative_alt / 1000.0
        elif mtype == "STATUSTEXT":
            print_statustext(msg)

    if expected_mode is not None and mode is not None and mode != expected_mode:
        raise RuntimeError(f"Flight mode changed to {mode} (pilot override). Aborting script.")

    return rel_alt, armed, mode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Standalone Pi flight test: wait 5s, takeoff 7m, loiter 5s, yaw 360, land."
    )
    parser.add_argument(
        "--conn",
        default=None,
        help="MAVLink connection string (default: auto-detect Cube/Pixhawk USB or UART)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=921600,
        help="Serial baud rate (default: 921600)",
    )
    args = parser.parse_args()

    conn_str = args.conn or detect_serial_port()
    print(f"[1/7] Connecting to flight controller: {conn_str} (baud={args.baud})")
    master = mavutil.mavlink_connection(
        conn_str,
        baud=args.baud,
        source_system=1,
        source_component=191,
        dialect="ardupilotmega",
    )

    in_flight = False
    try:
        hb = wait_autopilot_heartbeat(master, timeout=30.0)
        mode, armed = get_mode_and_armed(hb)
        print(
            f"      Heartbeat OK (sys={master.target_system}, comp={master.target_component}, "
            f"mode={mode}, armed={armed})"
        )
        request_telemetry_streams(master)
        print("      Requested GPS_RAW_INT (2 Hz) and GLOBAL_POSITION_INT (5 Hz)")

        # Wait for 3D GPS fix and valid launch position
        print("[2/7] Waiting for 3D GPS lock and launch position...")
        home_lat = None
        home_lon = None
        gps_ok = False
        gps1_seen = False
        gps2_seen = False
        gpi_seen = False
        last_status_t = time.time()
        last_stream_req_t = time.time()
        while not (gps_ok and home_lat is not None):
            msg = master.recv_match(
                type=["GPS_RAW_INT", "GPS2_RAW", "GLOBAL_POSITION_INT", "STATUSTEXT"],
                blocking=True,
                timeout=1.0,
            )
            now = time.time()
            if is_autopilot_msg(master, msg):
                mtype = msg.get_type()
                if mtype == "STATUSTEXT":
                    print_statustext(msg)
                elif mtype in ("GPS_RAW_INT", "GPS2_RAW"):
                    if mtype == "GPS_RAW_INT":
                        gps1_seen = True
                    else:
                        gps2_seen = True
                    # Prefer GPS_RAW_INT if GPS1 has reported; use GPS2_RAW as fallback
                    if mtype == "GPS_RAW_INT" or not gps1_seen or not gps_ok:
                        hdop = (msg.eph / 100.0) if msg.eph != 65535 else 99.9
                        sats = msg.satellites_visible if msg.satellites_visible != 255 else 0
                        prev_ok = gps_ok
                        gps_ok = msg.fix_type >= 3 and sats >= MIN_SATELLITES and hdop <= MAX_HDOP
                        if gps_ok and not prev_ok:
                            src_label = "GPS2" if mtype == "GPS2_RAW" else "GPS"
                            print(f"      {src_label} 3D fix OK (sats={sats}, HDOP={hdop:.2f})")
                        elif not gps_ok and now - last_status_t >= 2.0:
                            last_status_t = now
                            print(
                                f"      Waiting for {mtype}: fix={msg.fix_type}, "
                                f"sats={sats}/{MIN_SATELLITES}, HDOP={hdop:.2f}/{MAX_HDOP:.1f}"
                            )
                elif mtype == "GLOBAL_POSITION_INT":
                    gpi_seen = True
                    lat = msg.lat / 1e7
                    lon = msg.lon / 1e7
                    if lat != 0.0 and lon != 0.0:
                        home_lat = lat
                        home_lon = lon

            if now - last_status_t >= 3.0 and not (gps_ok and home_lat is not None):
                last_status_t = now
                print(
                    f"      Still waiting (gps_msg={gps1_seen or gps2_seen}, "
                    f"gps_ok={gps_ok}, global_pos={gpi_seen}, home_locked={home_lat is not None})"
                )
            if (not (gps1_seen or gps2_seen) or not gpi_seen) and now - last_stream_req_t >= 4.0:
                last_stream_req_t = now
                request_telemetry_streams(master)

        print(f"      Launch position locked: lat={home_lat:.7f}, lon={home_lon:.7f}")

        # 5-second launch countdown (drain buffer each second)
        print(f"[3/7] Launching in {COUNTDOWN_S} seconds...")
        for remaining in range(COUNTDOWN_S, 0, -1):
            print(f"      T-{remaining}s...")
            tick_end = time.time() + 1.0
            while time.time() < tick_end:
                poll_state(master, expected_mode=None)
                time.sleep(0.1)

        # Switch to GUIDED and arm
        print("[4/7] Switching to GUIDED mode and arming...")
        set_mode(master, "GUIDED")
        print("      Mode: GUIDED")

        arm_vehicle(master, timeout=10.0)
        in_flight = True
        print("      Motors ARMED")

        # Takeoff to 7 meters
        print(f"[5/7] Taking off to {TARGET_ALT_M:.1f} m...")
        master.mav.command_long_send(
            master.target_system,
            master.target_component,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            0,
            0, 0, 0, 0, 0, 0, TARGET_ALT_M,
        )

        # Briefly check for NAV_TAKEOFF COMMAND_ACK so rejections fail immediately
        ack_deadline = time.time() + 1.5
        while time.time() < ack_deadline:
            ack = master.recv_match(type=["COMMAND_ACK", "STATUSTEXT"], blocking=True, timeout=0.2)
            if not is_autopilot_msg(master, ack):
                continue
            if ack.get_type() == "STATUSTEXT":
                print_statustext(ack)
            elif ack.command == mavutil.mavlink.MAV_CMD_NAV_TAKEOFF:
                if ack.result not in (
                    mavutil.mavlink.MAV_RESULT_ACCEPTED,
                    mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
                ):
                    drain_statustext(master, duration_s=0.3)
                    raise RuntimeError(f"NAV_TAKEOFF rejected by autopilot (ACK result={ack.result}).")
                break

        takeoff_deadline = time.time() + 30.0
        while True:
            rel_alt, armed, _ = poll_state(master, expected_mode="GUIDED")
            if armed is False:
                in_flight = False
                raise RuntimeError("Vehicle disarmed during takeoff.")
            if rel_alt is not None:
                print(f"      Altitude: {rel_alt:.2f} m / {TARGET_ALT_M:.1f} m")
                if rel_alt >= TARGET_ALT_M * 0.95:
                    print(f"      Reached target altitude ({rel_alt:.2f} m)")
                    break
            if time.time() > takeoff_deadline:
                raise TimeoutError("Timed out waiting to reach takeoff altitude.")
            time.sleep(0.2)

        # Loiter at launch spot for 5 seconds
        print(f"[6/7] Loitering at {TARGET_ALT_M:.1f} m for {LOITER_S:.0f} seconds...")
        loiter_end = time.time() + LOITER_S
        while time.time() < loiter_end:
            poll_state(master, expected_mode="GUIDED")
            send_position_target(master, home_lat, home_lon, TARGET_ALT_M, yaw_rate_deg_s=None)
            time.sleep(0.2)

        # Perform 360-degree yaw rotation in place
        print(f"[6/7] Performing 360-degree yaw rotation ({YAW_RATE_DEG_S:.0f} deg/s for {YAW_DURATION_S:.1f}s)...")
        yaw_end = time.time() + YAW_DURATION_S
        while time.time() < yaw_end:
            poll_state(master, expected_mode="GUIDED")
            send_position_target(master, home_lat, home_lon, TARGET_ALT_M, yaw_rate_deg_s=YAW_RATE_DEG_S)
            time.sleep(0.2)

        # Stop yaw rotation cleanly at launch position before landing
        for _ in range(5):
            poll_state(master, expected_mode="GUIDED")
            send_position_target(master, home_lat, home_lon, TARGET_ALT_M, yaw_rate_deg_s=None)
            time.sleep(0.2)

        # Land in that exact place
        print("[7/7] Landing at launch position...")
        set_mode(master, "LAND")
        in_flight = False
        print("      Mode: LAND (waiting for touchdown and auto-disarm)")

        while True:
            rel_alt, armed, mode = poll_state(master, expected_mode=None)
            if mode is not None and mode != "LAND":
                print(f"      Mode changed to {mode}; exiting.")
                break
            if armed is False:
                print("      Touchdown confirmed (DISARMED). Flight complete.")
                break
            if rel_alt is not None:
                print(f"      Descending: {rel_alt:.2f} m")
            time.sleep(0.5)

        return 0

    except KeyboardInterrupt:
        print("\n[ABORT] Ctrl+C pressed!")
        if in_flight:
            print("[ABORT] Commanding LAND...")
            try:
                set_mode(master, "LAND")
            except Exception as e:
                print(f"[ABORT] Failed to set LAND mode: {e}")
        return 1
    except Exception as e:
        print(f"\n[ERROR] {e}")
        if in_flight:
            print("[SAFETY] Commanding LAND...")
            try:
                set_mode(master, "LAND")
            except Exception:
                pass
        return 1
    finally:
        master.close()


if __name__ == "__main__":
    sys.exit(main())
