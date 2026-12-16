# Remote Ground Station Launcher — Architecture & Changes Summary

This document summarizes the architecture, protocol, and file changes implemented to remotely launch and monitor the Raspberry Pi vision and mission scripts over the **DroneBridge ESP32 (ESP-NOW)** telemetry link without requiring SSH or breaking the Mission Planner connection.

---

## 1. System Topology

```text
[Mission Planner]  <═══ UDP 127.0.0.1:14550 ═══╗
                                               ▼
[Ground Launcher UI] ──(COMx @ 115200)──> [Ground ESP32 (DroneBridge)]
                                               ║
                                            ESP-NOW
                                               ║
                                               ▼
                                          [Air ESP32 (DroneBridge)]
                                               │
                                        (TELEM1/2 UART)
                                               ▼
                                           [Pixhawk]
                                               │
                                          (USB Cable)
                                               ▼
                                    [mavlink-router on Pi]
                                      ├── :14551 ──> pi_scout_runner.py
                                      ├── :14552 ──> saketh.py
                                      └── :14553 ──> pi_cmd_bridge.py (comp 192)
```

### Key Design Properties
- **Mission Planner Coexistence:** Windows only allows one application to open a `COM` port at a time. `ground_launcher.py` opens the Ground ESP32 `COM` port once and forwards the raw MAVLink stream to `127.0.0.1:14550`, allowing Mission Planner to connect via **UDP (`14550`)** simultaneously.
- **Pixhawk MAVLink Routing:** `pi_cmd_bridge.py` connects to `mavlink-router` on `127.0.0.1:14553` with `source_system=1, source_component=192` (`MAV_COMP_ID_ONBOARD_COMPUTER2`) and emits a 1 Hz `HEARTBEAT`. This teaches the Pixhawk's internal MAVLink router that component `192` is on the USB port, so `TUNNEL` messages from `TELEM` (ESP32) are automatically routed to the Pi.
- **No Interference with Flight Scripts:** `pi_cmd_bridge.py` uses port `14553` and component `192`, leaving `14551` (`pi_scout_runner.py`) and `14552` (`saketh.py`) untouched.

---

## 2. Files Created & Modified

### 1. `common/remote_cmd_codec.py` (Created)
Shared MAVLink 2 `TUNNEL` (msg ID `385`, `payload_type = 0x5243`) binary/JSON codec with a 4-byte header (`<BBH`: `msg_type`, `seq`, `flags`) and up to 124 bytes of body:
- `MSG_CMD` (`1`): Ground → Pi commands (`CMD_START_SCOUT`, `CMD_STOP_SCOUT`, `CMD_START_MISSION`, `CMD_STOP_MISSION`, `CMD_GET_STATUS`).
- `MSG_STATUS` (`2`): Pi → Ground compact JSON (`{"s": ..., "sc": ..., "m": ..., "mc": ...}`) reporting running state and last exit code for both processes.
- `MSG_LOG` (`3`): Pi → Ground stdout/stderr line prefixed with `target` (`TARGET_SCOUT = 1` or `TARGET_MISSION = 2`).
- `MSG_ACK` (`4`): Pi → Ground command acknowledgement (`cmd_id`, `ok`, `note`).

### 2. `pi_scripts/pi_cmd_bridge.py` (Created & Updated)
Raspberry Pi daemon that:
- Connects to `udpin:127.0.0.1:14553` (`source_system=1, source_component=192`).
- Broadcasts a 1 Hz `HEARTBEAT` (`MAV_TYPE_ONBOARD_CONTROLLER`) and `MSG_STATUS`.
- Deduplicates retransmitted `MSG_CMD` frames by `(cmd_id, seq)` within a 3-second window.
- Manages two subprocesses (`ManagedProcess`):
  - **Vision (`pi_scout_runner`):** runs in `geotag_vid_detection/` with:
    `python -u pi_scout_runner.py --port udpin:127.0.0.1:14551 --ctrl-port 14560 --model models/yolo26n_640_ncnn_model --fps 6`
  - **Mission (`saketh`):** runs in `pi_scripts/` with:
    `python3 -u saketh.py --kml cricket_ground.kml --conn udpin:127.0.0.1:14552 --vision-port 14560 --alt 10`
- Sends `SIGINT` (`Ctrl+C`) on stop so `saketh.py` exits safely without leaving stale setpoints.
- Rate-limits outgoing `MSG_LOG` `TUNNEL` frames (~12 lines/sec, 200-line bounded queue) so ESP-NOW is not saturated.
- **`--tmux` Log Streaming Fix:** Updated `ManagedProcess.start()` in `use_tmux=True` mode to pipe output via `PYTHONUNBUFFERED=1 ... 2>&1 | tee /tmp/sarx_<session>.log` and added `_tmux_tail_loop()` so live console output still streams to the Ground UI even when `--tmux` is enabled.

### 3. `ground_station/ground_launcher.py` (Created & Updated)
Tkinter Ground Station GUI (`GroundLauncherApp`) + `SerialMavlinkBridge`:
- **COM-to-UDP Splitter:** Opens `COMx` @ `115200` baud and bridges raw MAVLink bytes bidirectionally with Mission Planner on UDP `127.0.0.1:14550`.
- **Reliable Command Sending:** Sends `TUNNEL` commands to `(sys=1, comp=192)` with up to 3 automatic retries (0.6s timeout) until `MSG_ACK` is received.
- **Telemetry Strip (from standard Pixhawk MAVLink):**
  - `Altitude (m)` (`GLOBAL_POSITION_INT.relative_alt`, fallback `VFR_HUD.alt`)
  - `GroundSpeed (m/s)` (`VFR_HUD.groundspeed`)
  - `Dist to WP (m)` (`NAV_CONTROLLER_OUTPUT.wp_dist`)
  - `Yaw (deg)` (`ATTITUDE.yaw` normalized `0–360°`, fallback `VFR_HUD.heading`)
  - `Vertical Speed (m/s)` (`VFR_HUD.climb`)
  - `DisttoMAV (m)` (Haversine distance from `HOME_POSITION` to `GLOBAL_POSITION_INT`)
- **Control Cards:** `Start Vision` / `Stop Vision` and `Start Mission` / `Stop Mission` with live `RUNNING` / `STOPPED` status badges.
- **Two Separate Terminals:**
  - Left: **Vision Detection Output (`pi_scout_runner.py`)**
  - Right: **Person-Detect Mission Output (`saketh.py`)**
- **Messages Panel:** Parses Pixhawk `STATUSTEXT` messages and displays them newest-first in Mission Planner format (`DD-MM-YYYY HH:MM:SS : <message>`).
- **Live Video Telemetry Panel (5.8 GHz FPV / USB Capture):**
  - Captures analog 5.8 GHz FPV video on the laptop via a **USB UVC 5.8 GHz Receiver** (e.g., Skydroid/ROTG01/ROTG02) or an **analog 5.8 GHz VRX + USB AV-to-USB capture card (EasyCap)** using OpenCV (`CAP_DSHOW` on Windows) + Pillow.
  - Provides **Scan**, **Source**, **Backend**, **Resolution** (`Auto`, `640x480 NTSC`, `720x480 NTSC`, `720x576 PAL`, `1280x720`), **Start/Stop Video**, **Pop Out**, **Snapshot**, and an optional **Telemetry HUD** overlay (`ALT`, `GS`, `YAW`, `DIST`).
  - To display `pi_scout_runner.py`'s annotated detection window on the Pi's composite VTX output instead of headless mode, enable `--gui` in **Edit Flags...** (`pi_cmd_bridge.py` automatically supplies `DISPLAY=:0` / Wayland runtime vars when launched via `systemd`).

### 4. `pi_scripts/config/pi-cmd-bridge.service` (Created)
Systemd service template to autostart `pi_cmd_bridge.py` on the Pi after `mavlink-router.service`.

---

## 3. Setup & Usage

### Raspberry Pi (One-Time Setup)
1. Add the `14553` endpoint to `/etc/mavlink-router/main.conf` and restart `mavlink-router`:
   ```ini
   [UdpEndpoint cmd_bridge]
   Mode = Normal
   Address = 127.0.0.1
   Port = 14553
   ```
2. Install and enable `pi_scripts/config/pi-cmd-bridge.service`:
   ```bash
   sudo cp pi_scripts/config/pi-cmd-bridge.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now pi-cmd-bridge.service
   ```

### Ground Station (Windows)
1. Install Ground Station dependencies (including `opencv-python` and `pillow` for live video preview):
   ```powershell
   .venv\Scripts\pip.exe install -r ground_station\requirements.txt
   ```
2. Launch the UI:
   ```powershell
   .venv\Scripts\python.exe ground_station\ground_launcher.py
   ```
3. Select the Ground ESP32 **COM Port** (`115200` baud) and click **Connect**.
4. In **Mission Planner**, connect via **UDP** on port **14550**.
5. Once `Pi Bridge (192): Online` turns green, use **Start Vision** and **Start Mission** (check `--gui` in Vision **Edit Flags...** if you want `pi_scout_runner.py` to output annotated video to the Pi's composite VTX).
6. Plug in your **5.8 GHz USB FPV Receiver** (or **5.8 GHz VRX + USB AV Capture Card**), click **Scan** in the **Live Video Telemetry** panel, select the USB receiver index (usually `1` if the laptop has a built-in webcam at `0`), and click **Start Video**.
