import time
from pymavlink import mavutil

# 1. Connect to Pixhawk over USB
connection_string = '/dev/ttyACM0'
print(f"Connecting to Pixhawk on {connection_string}...")
master = mavutil.mavlink_connection(connection_string, baud=115200)

# 2. Check for Heartbeat
print("Waiting for Pixhawk heartbeat...")
hb = master.wait_heartbeat(timeout=15)
if hb is None:
    print("ERROR: No heartbeat received! Check USB cable and /dev/ttyACM0.")
    exit(1)

print(f"Heartbeat OK! (System ID: {master.target_system}, Component ID: {master.target_component})")

# Request all telemetry streams at 5 Hz so altitude messages are sent over USB
master.mav.request_data_stream_send(
    master.target_system,
    master.target_component,
    mavutil.mavlink.MAV_DATA_STREAM_ALL,
    5,  # 5 Hz
    1   # Start streaming
)

def is_armed():
    msg = master.recv_match(type='HEARTBEAT', blocking=True, timeout=2)
    if msg:
        return bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
    return False

def set_mode(mode_name):
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )

# 3. Wait for DISARMED state
print("Waiting for drone to be DISARMED with kill switch inactive...")
while is_armed():
    print("Currently ARMED — flip your RC switch to DISARM now...")
    time.sleep(0.5)

print("Disarmed state confirmed! Starting 5-second countdown before autonomous takeoff...")
for sec in range(5, 0, -1):
    print(f"Takeoff in {sec}s...")
    time.sleep(1)

# 4. Switch to GUIDED mode and Arm
print("Switching to GUIDED mode...")
set_mode("GUIDED")
time.sleep(1)

print("Arming motors via MAVLink...")
master.arducopter_arm()
master.motors_armed_wait()
print("Motors armed!")

# 5. Takeoff to 5 meters
target_alt = 15.0
print(f"Taking off to {target_alt}m...")
master.mav.command_long_send(
    master.target_system,
    master.target_component,
    mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
    0,
    0, 0, 0, 0, 0, 0,
    target_alt
)

# Monitor climb with timeout + 15s failsafe so it never hangs at 5m
climb_start = time.time()
while True:
    msg = master.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=1.0)
    if msg is not None:
        current_alt = msg.relative_alt / 1000.0  # Convert mm to meters
        print(f"Altitude: {current_alt:.2f}m / {target_alt}m")
        if current_alt >= target_alt * 0.90:
            print("5m target altitude reached!")
            break
    else:
        print("Waiting for altitude packet...")

    if time.time() - climb_start > 15:
        print("Climb timeout reached — proceeding to hover and land.")
        break

# Stabilize hover at 5m for 3 seconds
time.sleep(3)

# 6. Land at the exact same spot
print("Initiating LAND mode...")
land_mode_id = master.mode_mapping()["LAND"]
while True:
    set_mode("LAND")
    hb = master.recv_match(type='HEARTBEAT', blocking=True, timeout=1.0)
    if hb and hb.custom_mode == land_mode_id:
        print("Confirmed: Pixhawk switched to LAND mode.")
        break
    time.sleep(0.3)

master.motors_disarmed_wait()
print("Touchdown complete. Motors disarmed safely.")
