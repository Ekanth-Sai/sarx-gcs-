# SARX Multi-Drone Swarm Approach — Architecture & Implementation Summary

This document summarizes the two-sequence **Scout + Payload Delivery** architecture implemented across the Ground Station, Raspberry Pi companion scripts, MAVLink TUNNEL protocol, and vision pipeline, and explains how it differs from the previous single-drone raycast/diversion workflow.

---

## 1. High-Level Overview of the New Approach

The mission is split into two distinct sequences coordinated through a **Point-to-Multipoint Ground Station** (`ground_station/swarm_launcher.py`) over a single Ground ESP32 (ESP-NOW) link:

1. **Sequence 1 — Scout Drone (`pi_scripts/scout_sweep.py` + `pi_scout_runner.py` or `pi_scout_pixhawk_direct.py`):**
   * Accepts either a pre-generated ordered waypoint `.kml` (exported beforehand by `pi_scripts/kml_coverage.py`) or an `N >= 3` point boundary `.kml` (convex or concave `<Polygon>` / `<Point>` pins, e.g. `pi_scripts/boundary_cricket_ground.kml` when `--plan-grid` is used or a `<Polygon>` is present).
   * `pi_scripts/kml_coverage.py` generates an edge-to-edge **lawnmower (boustrophedon) coverage path** across the entire enclosed region, splitting concave regions into connected sub-arms and exporting an inspectable ordered waypoint `.kml`.
   * `pi_scripts/scout_sweep.py` flies the sweep in `GUIDED` mode (at Pixhawk `WPNAV_SPEED` or optional `--speed`), executing an explicit **Reach → Settle → Corner Delay → Yaw in Place → Move Forward** state machine at turn waypoints without interrupting or diverting when people are spotted.
   * Continuously runs the downward-facing (`-90°`) vision pipeline (`pi_scout_pixhawk_direct.py` by default in `swarm_launcher.py` for direct Pixhawk GPS sampling at each person's closest-to-center frame, or `pi_scout_runner.py` for raycasting), marks unique survivors, saves a local backup (`pi_scripts/scout_survivors.json`), and streams every confirmed survivor coordinate in real time back to the Ground Station with **zero-loss ACK + gap recovery**.
   * Returns to the stored launch/takeoff coordinate (or `--land`) and lands automatically.

2. **Sequence 2 — Payload Delivery Drone (`pi_scripts/payload_delivery.py` + `geotag_vid_detection/pi_delivery_vision.py`):**
   * Receives assigned survivor coordinates from the Ground Station Survivor Table (uploaded over MAVLink `TUNNEL` as `pi_scripts/staged_targets.json`), **or** reads `pi_scripts/scout_survivors.json` / any custom JSON or `.kml` directly via `--targets`.
   * Takes off to cruise altitude (`--alt`, default `12.0 m`) with active Pixhawk AUX payload servos closed (`900 µs`).
   * Flies to each survivor GPS coordinate, then switches to **closed-loop visual centering** using live person bounding boxes streamed by `pi_delivery_vision.py` over local UDP (`127.0.0.1:14560`) — with zero raycasting, tracking, dedup, or MAVLink overhead in the vision process.
   * Uses `MAV_FRAME_BODY_OFFSET_NED` velocity commands to align the drone over the person's head (`--head-y-ratio`, default `0.35` from top of bounding box), descends to `--drop-alt` (`6.0 m`) while maintaining alignment, re-centers briefly at `--drop-alt`, triggers the next servo in `--servo-channels` (`9,10,11,12,13` minus `--ignore-servos`), climbs back to cruise altitude, and proceeds to the next survivor before returning to land.

---

## 2. How the New Approach Differs from the Previous Raycast Approach

| Aspect | Previous Approach (`saketh*.py` + `geotag_vid_detection`) | New Swarm Approach (`scout_sweep.py` + `payload_delivery.py` + `swarm_launcher.py`) |
| :--- | :--- | :--- |
| **Role Split** | Single drone detects and either yaws 360° (`saketh.py`) or drops immediately (`saketh_person_servo.py`). | Dedicated **Scout** (area sweep + mapping) and **Payload Delivery** drones (1 or 2 drones, or emulated sequentially on 1 drone). |
| **KML Path Planning** | `parse_kml` flies raw Placemark points in exact order; no area coverage generator. | `kml_coverage.py` converts any `N >= 3` boundary (convex or concave `<Polygon>` or `<Point>` pins) into an edge-to-edge lawnmower sweep path and exports an ordered waypoint `.kml` for `scout_sweep.py`. |
| **Scout Behavior on Detection** | Interrupts waypoint navigation and diverts immediately to each detected person. | Never stops or diverts; continues sweeping the entire region while marking and streaming unique survivors. |
| **Target Localization & Centering** | `saketh_person_servo.py` flies to the Scout's raycast GPS coordinate and drops blindly using GPS hold. | `payload_delivery.py` flies to the marked GPS coordinate and then uses **visual feedback** from the `-90°` camera to center over the person's head before dropping. |
| **Raycasting vs. Direct Pixhawk GPS** | Full-frame `RayCastEngine.pixel_to_geotag()` projects pixels using `--tilt`, `--hfov`, attitude, and AGL altitude. | `pi_scout_runner.py` adds `--center-circle-ratio` (`0.35`) + `--center-only` while keeping `RayCastEngine`. Additionally, `pi_scout_pixhawk_direct.py` provides a dedicated **no-raycast** mode for `-90°` `20 m` sweeps that tags the Pixhawk's live GPS at each track's **closest-to-center** frame. |
| **Ground-to-Pi Comms** | `ground_launcher.py` hardcoded for 1 vehicle (`SysID 1`) with no survivor table or target upload. | `swarm_launcher.py` supports multipoint SysID routing (`Scout=1`, `Payload 1=2`, `Payload 2=3`), live **Survivor Table** with `MSG_SURVIVOR_ACK` + `CMD_SYNC_SURVIVORS` gap recovery, and chunked `staged_targets.json` upload. |

---

## 3. System Topology & Zero-Loss Data Flow

```text
[Mission Planner]  <═══ UDP 127.0.0.1:14550 ═══╗
                                               ▼
[swarm_launcher.py] ──(COMx @ 115200)──> [Ground ESP32 (DroneBridge)]
                                               ║
                                      ESP-NOW (Multipoint)
                                    ╔══════════╩══════════╗
                                    ▼                     ▼
                        [Scout Air ESP32]     [Payload 1/2 Air ESP32]
                           (SysID 1)               (SysID 2 / 3)
                                │                         │
                          [Pixhawk FC]              [Pixhawk FC]
                                │                         │
                        [mavlink-router]          [mavlink-router]
                         ├── :14551 -> pi_scout_pixhawk_direct.py / pi_scout_runner.py (comp 193) <──> UDP :14560
                         ├── :14552 -> scout_sweep.py / payload_delivery.py (comp 191)
                         └── :14553 -> pi_cmd_bridge.py (comp 192)
                        (Sequence 2 vision: pi_delivery_vision.py uses no MAVLink port; UDP :14560 only)
```

### Guaranteeing Zero Survivor Coordinate Loss Over ESP-NOW
1. **Immediate Push + Per-ID ACK:** `pi_cmd_bridge.py` polls `pi_scout_runner.py` (`127.0.0.1:14560`) every `0.4s`. Any unacknowledged survivor is sent via `MSG_SURVIVOR` (`<Hddff`, preserving full double-precision `lat`/`lon`) every `1.0s` until the Ground Station returns `MSG_SURVIVOR_ACK(id)`.
2. **Automatic Gap Recovery:** `pi_cmd_bridge.py` includes `sv` (total confirmed survivor count) in every `1 Hz` `MSG_STATUS` heartbeat. If `swarm_launcher.py` detects `sv > len(local_table)`, it automatically sends `CMD_SYNC_SURVIVORS` to request any missed IDs.
3. **Persistent Local Backup:** Confirmed coordinates are simultaneously stored in `pi_scripts/scout_survivors.json` and `geotag_vid_detection/output/<timestamp>/`.

---

## 4. Files Created & Modified

### 1. `common/remote_cmd_codec.py` (Modified)
* **New TUNNEL frame types:**
  * `MSG_SURVIVOR` (`9`) & `MSG_SURVIVOR_ACK` (`10`) — double-precision survivor coordinate push + Ground ACK.
  * `MSG_TARGETS_META` (`11`) & `MSG_TARGETS_CHUNK` (`12`) — zlib-compressed, CRC32-verified target list upload (`CMD_TARGETS_UPLOAD = 9`).
  * `CMD_SYNC_SURVIVORS` (`8`) — gap-recovery sync request (`since_id`).
* **Extended status:** `make_status` / `parse_status` now include `survivor_count` (`sv`).
* **New & updated flag specs:** `SCOUT_DIRECT_FLAG_SPEC` and `DELIVERY_VISION_FLAG_SPEC` (`get_scout_flag_spec()`, `SCOUT_SCRIPTS`), updated `SCOUT_SWEEP_FLAG_SPEC` (covering `--speed`, `--corner-delay`, `--post-yaw-delay`, `--settle-speed`, `--settle-timeout`, `--yaw-tol`, `--yaw-timeout`, `--turn-angle-deg`, `--plan-grid`, `--raw-waypoints`, `--use-kml-alt`, `--edge-margin`), and `PAYLOAD_DELIVERY_FLAG_SPEC`, registered in `MISSION_SCRIPTS` and `get_mission_flag_spec()`.

### 2. `geotag_vid_detection/pi_scout_runner.py` (Modified)
* Added `--center-circle-ratio` (default `0.35`) to draw a center target circle + crosshair on annotated video, and `--center-only` (default `False`) to optionally restrict survivor confirmation to the center circle.
* Extended the `127.0.0.1:14560` UDP `status` response with `conf` on each survivor plus live normalized bounding boxes (`detections`, `det_age_s`, `frame_seq`, `frame_w`, `frame_h`) so `payload_delivery.py` shares the same NCNN detector without opening a second camera stream.

### 3. `pi_scripts/kml_coverage.py` (Updated)
* Pure-Python KML boundary parser (`parse_kml_boundary_with_kind`, `parse_kml_boundary`) supporting both ordered `<Polygon>` rings (preserving concave/N-gon vertex order) and `<Placemark><Point>` entries (preserving simple perimeter order or repairing scrambled pins via `order_polygon_ccw`).
* Edge-to-edge lawnmower planner (`generate_coverage_plan`) supporting convex and concave `N >= 3` polygons (`_scanline_intervals` + `_build_boustrophedon_legs`), turn-minimizing edge orientation (`_choose_best_sweep_angle_rad`), configurable `--edge-margin` (default `0.0`), and `--center-circle-ratio` auto-spacing scaling (`compute_auto_spacing_m`).
* Includes `export_waypoints_kml()` and a standalone CLI (`--out`) to export ordered `<Placemark><Point>` waypoints compatible with `parse_kml()`, Google Earth, and Mission Planner.

### 4. `pi_scripts/scout_sweep.py` & `pi_scripts/saketh_servo.py` (Updated)
* `saketh_servo.py`: Added `vx_ms`, `vy_ms`, `groundspeed_ms`, and `hdg_deg` parsing (`GLOBAL_POSITION_INT` with `VFR_HUD` fallback) in `Telemetry`, plus `MavClient.goto_with_yaw()` (`SET_POSITION_TARGET_GLOBAL_INT` with yaw active) and `MavClient.set_speed()` (`MAV_CMD_DO_CHANGE_SPEED`).
* `scout_sweep.py`: Flies ordered waypoint `.kml` files directly (or generates the grid via `--plan-grid` / `<Polygon>`), detects turn waypoints via `classify_corner_transition()` (`--turn-angle-deg`, default `15°`), and executes `MOVING → SETTLING → DWELL → YAWING → POST_YAW` at corners (`--accept-radius 1.5m`, `--settle-speed 0.5m/s`, `--corner-delay 2.5s`, `--yaw-tol 8°`, `--post-yaw-delay 0.5s`, optional `--speed`).
* Logs `[SURVIVOR MARKED]` as `pi_scout_runner.py` confirms detections, saves `pi_scripts/scout_survivors.json`, and returns to launch/land coordinate to `LAND`.

### 5. `pi_scripts/payload_delivery.py` (Created)
* Loads survivor targets from `--targets` (`staged_targets.json` or `.kml`) and resolves Pixhawk AUX servo channels (`--servo-channels`, `--ignore-servos`, `--servo-open-pwm`, `--servo-close-pwm`, `--servo-hold`, `--servo-reclose`) using the `MavClient` / servo helpers from `saketh_servo.py`.
* At each survivor GPS coordinate:
  1. Polls live bounding boxes from `pi_scout_runner.py` (`DeliveryVisionClient`).
  2. Computes head-centering error at `ymin + head_y_ratio * (ymax - ymin)` and commands body-frame velocities via `MAV_FRAME_BODY_OFFSET_NED` (`compute_head_centering_velocity`, accounting for `--cam-yaw-deg`, `--center-gain`, `--max-center-speed`).
  3. Once aligned within `--center-tol` for `--center-frames` frames, descends to `--drop-alt` while keeping centered, re-confirms alignment, actuates the next servo channel, climbs back to `--alt`, and repeats before RTL + `LAND`.

### 6. `pi_scripts/pi_cmd_bridge.py` (Modified)
* Added `--sysid` (`auto` by default): reads `HEARTBEAT` from the local Pixhawk (`comp=1`) to set `self.sysid` and filters incoming `TUNNEL` messages by `target_system`.
* Added `TargetsReceiver` (reassembles `MSG_TARGETS_META` / `MSG_TARGETS_CHUNK` into `pi_scripts/staged_targets.json`).
* Added `_survivor_relay_loop` and `_poll_local_survivors` for zero-loss `MSG_SURVIVOR` streaming and `CMD_SYNC_SURVIVORS` handling.
* Added `CMD_START_SCOUT` script selection (`rc.SCOUT_SCRIPTS` + `rc.get_scout_flag_spec`) so `swarm_launcher.py` can launch either `pi_scout_pixhawk_direct.py` or `pi_scout_runner.py`.
* Added `scout_sweep.py` and `payload_delivery.py` to `STALE_FLIGHT_SCRIPTS`.

### 7. `ground_station/swarm_launcher.py` (Created)
* Dedicated multi-drone Ground Station GUI built on the `SerialMavlinkBridge` / `VideoCaptureWorker` patterns of `ground_launcher.py`:
  * Single COM port -> Mission Planner UDP splitter (`14550`, UDP or UDPCI) with per-SysID heartbeat/telemetry tracking (`Scout`, `Payload 1`, `Payload 2`).
  * **Detected Survivors Table** with real-time zero-loss updates, manual coordinate entry, CSV/JSON import/export, and assignment buttons (`Assign -> Payload 1/2`, `Assign All -> Active`).
  * Sequence 1 (**Scout Drone**) and Sequence 2 (**Payload Delivery Drone**) control cards, Scout Vision script selector (`pi_scout_pixhawk_direct.py` default / `pi_scout_runner.py`), Payload Vision defaulted to `pi_delivery_vision.py`, quick sweep controls (`KML`, `Alt`, `Speed`, `Corner(s)`, `Delay`, `Plan Grid`, `Dry Run`), Flag Editors, tabbed per-drone consoles, `STATUSTEXT` log, and 5.8 GHz FPV Live Video panel.

### 8. `common/test_swarm_components.py` (Created)
* Unit tests covering `MSG_SURVIVOR` double-precision packing & ACK, `MSG_STATUS` & flag specs, `TargetsReceiver` chunk reassembly, 4-point KML coverage generation, and head-centering velocity signs.

### 9. `geotag_vid_detection/pi_scout_pixhawk_direct.py` (Created)
* Dedicated **Direct Pixhawk GPS + Closest-to-Center** Scout vision runner (no `RayCastEngine` or camera-plane projection), keeping full CLI and `127.0.0.1:14560` UDP JSON (`start` / `stop` / `status`, `all_survivors`, `detections`) compatibility with `scout_sweep.py`, `payload_delivery.py`, and `pi_cmd_bridge.py`.
* **`ClosestCenterDirectTagger` & `PiScoutDirectPipeline`:**
  * Pairs each frame with capture-timestamp-synced Pixhawk telemetry (`get_telemetry_at(f_time)`), tracks people via `MultiObjectTracker` (`anchor_mode="center"`, `iou_threshold=0.15`), and measures normalized center distance (`normalized_center_distance`) from each frame's raw bounding-box center to avoid EMA lag.
  * Skips tilted frames (`|roll| > 15.0°` or `|pitch| > 18.0°`) and always prefers live telemetry over `using_defaults=True` fallback telemetry.
  * Locks and confirms each track's closest-to-center Pixhawk GPS into `GlobalSurvivorTable` once `total_frames >= 3` and either: (a) center distance rises by `> 0.06` (`--center-hysteresis`) for `2` consecutive frames (`--recede-frames`), (b) the track leaves view (`--exit-missed-frames 3` or evicted), (c) `--dwell-confirm 2.5 s` elapses without improvement, or (d) `flush_all()` runs on stop/shutdown.
  * **20 m AGL defaults** (isolated from raycast `scout_config.yaml` values unless `direct_geotagging` / `direct_flight` or CLI flags are provided): `--alt 20.0`, `--dedup 8.0`, `--min-det 3`, `--max-bank 15.0`, `--max-pitch 18.0`, `--center-circle-ratio 0.35`, `--center-only` `False` (uses best-of-track so strip-edge people are not missed), and logs `best_center_dist_norm` to JSON/CSV.

### 10. `geotag_vid_detection/tests/test_pixhawk_direct.py` (Created)
* Unit tests covering 20 m default isolation from raycast YAML settings, exact closest-to-center local-minimum selection, track-exit flush, hover dwell flush, attitude tilt gating + live-GPS preference over defaults, UDP `:14560` control protocol compatibility, and normalized center-distance bounds.

### 11. `geotag_vid_detection/pi_delivery_vision.py` (Created)
* Dedicated lightweight **Payload Delivery Vision Runner** (no raycasting, no camera-angle/HFOV math, no tracker, no dedup table, no MAVLink dependency).
* Reuses `ThreadedCamera` and `NcnnPersonDetector` (with `OnnxPersonDetector` fallback) and serves the exact same `127.0.0.1:14560` UDP JSON control protocol (`start` / `stop` / `status`, `detections`, `det_age_s`, `frame_seq`, `frame_w`, `frame_h`; returns empty `all_survivors: []`). Accepts and ignores `--port`/`--baud` so `pi_cmd_bridge.py` launches it cleanly without changes.
* Records both annotated (`<timestamp>.mp4`) and raw (`<timestamp>_raw.mp4`) videos into `output/YYYY-MM-DD_HH-MM-SS_delivery/` (unless `--no-record`), finalizing MP4 writers before stopping the camera on shutdown.
* Renders a **`(0.5, 0.5)` crosshair**, center tolerance rectangle (`--center-tol`, default `0.12`), primary target bbox, head-anchor dot (`--head-y-ratio`, default `0.35`), and connecting arrow (orange `ADJUSTING` -> green `ALIGNED`), plus an optional **`--gui`** live preview window (with safe headless fallback and live standby crosshair view).
* Wired into `common/remote_cmd_codec.py` (`DELIVERY_VISION_FLAG_SPEC`, `SCOUT_SCRIPTS`, `get_scout_flag_spec()`) and `ground_station/swarm_launcher.py` (Sequence 2 Payload Vision).

---

## 5. Configuration Notes & Findings to Keep in Mind

1. **Single-Drone Emulation vs. Multi-Drone Swarm (`SYSID_THISMAV`):**
   * **Single drone right now (`SYSID_THISMAV = 1`):** In `swarm_launcher.py`, set `P1:` to `1` (same as `Scout: 1`), run Sequence 1 (`Start Vision` -> `Start Scout Sweep`), wait for landing, click `Assign All -> Active` -> `Send Assigned Targets`, then run Sequence 2 (`Start Delivery`).
   * **Multi-drone later:** Set `SYSID_THISMAV` on each Pixhawk to `1` (Scout), `2` (Payload 1), `3` (Payload 2) and keep `Scout: 1`, `P1: 2`, `P2: 3` in `swarm_launcher.py`.
2. **YOLO Model Path:**
   * `geotag_vid_detection/models/` contains `yolo26n_ncnn_model/` (and `yolo26n_640.onnx`). `common/remote_cmd_codec.py`, `pi_scripts/pi_cmd_bridge.py`, and `geotag_vid_detection/config/scout_config.yaml` all default `--model` to `models/yolo26n_ncnn_model`.
3. **GPS Satellite Gate (`10` vs `8`):**
   * `geotag_vid_detection/config/scout_config.yaml` uses `min_satellites: 10` while `scout_sweep.py` / `payload_delivery.py` use `--min-sats 8`. Ensure at least 10 satellites (or adjust `scout_config.yaml`) so Scout vision scripts do not fall back to default coordinates when flying at 8–9 satellites. (`pi_delivery_vision.py` does not connect to MAVLink and has no satellite gate.)
4. **Pi `mavlink-router` Endpoints:**
   * Ensure `/etc/mavlink-router/main.conf` on each Pi defines UDP endpoints for `14551` (Scout vision), `14552` (`scout_sweep.py` / `payload_delivery.py`), and `14553` (`pi_cmd_bridge.py`). The repo's sample `pi_scripts/config/mavlink-router.conf` only lists `14552`.
5. **Raycasting (`pi_scout_runner.py`) vs. Direct Live Pixhawk GPS (`pi_scout_pixhawk_direct.py`) vs. Delivery Vision (`pi_delivery_vision.py`):**
   * `pi_scout_runner.py` uses `RayCastEngine.pixel_to_geotag()` to project pixel coordinates onto the ground plane.
   * For `-90°` nadir `20 m` Scout sweeps, use `geotag_vid_detection/pi_scout_pixhawk_direct.py` — it records the Pixhawk's live GPS at each track's closest-to-center frame with zero raycast math.
   * For Sequence 2 payload delivery, `swarm_launcher.py` now uses `geotag_vid_detection/pi_delivery_vision.py` — pure person bbox detection, `(0.5, 0.5)` crosshair + head-anchor vector overlay, video recording, and optional `--gui` live preview with no raycasting or MAVLink.
6. **Known Bug — `payload_delivery.py --dry-run`:**
   * `payload_delivery.py` currently calls `run_servo_dry_run(mav=..., servo_channels=..., open_pwm=..., close_pwm=..., dwell_s=...)`, whereas `saketh_servo.py` defines `run_servo_dry_run(mav, args, channels)`. Fix that call before relying on `payload_delivery.py --dry-run`.

---

## 6. How to Run & Verification Status

* **Launch Swarm Ground Station (Windows):**
  ```powershell
  .venv\Scripts\python.exe ground_station\swarm_launcher.py
  ```
* **Run Direct Pixhawk GPS Scout Vision Standalone (Pi / Local):**
  ```powershell
  .venv\Scripts\python.exe geotag_vid_detection\pi_scout_pixhawk_direct.py --standby
  ```
* **Run Delivery Vision Standalone (Pi / Local, with live crosshair preview):**
  ```powershell
  .venv\Scripts\python.exe geotag_vid_detection\pi_delivery_vision.py --gui
  ```
* **Standalone SSH Testing on Pi (without Ground Station / `pi_cmd_bridge.py`):**
  1. Sequence 1 (two terminals): run `pi_scout_pixhawk_direct.py --standby --port udpin:127.0.0.1:14551` and `scout_sweep.py --kml <file.kml> --alt 20 --conn udpin:127.0.0.1:14552`. Confirmed coordinates are saved locally to `pi_scripts/scout_survivors.json`.
  2. Sequence 2 (two terminals): run `pi_delivery_vision.py --standby` (add `--gui` if a display is attached) and `payload_delivery.py --targets pi_scripts/scout_survivors.json --alt 12 --drop-alt 6 --conn udpin:127.0.0.1:14552`.
  3. Custom target JSON: `payload_delivery.py --targets` accepts `{"targets": [...]}`, `{"survivors": [...]}`, a bare list `[...]`, or a `.kml` file (with `lat`/`latitude`, `lon`/`longitude`, and optional `id`/`survivor_id` and `alt`).
* **Verified Checks:**
  * `py_compile` passed on `pi_scripts/saketh_servo.py`, `pi_scripts/scout_sweep.py`, `pi_scripts/kml_coverage.py`, `geotag_vid_detection/pi_scout_pixhawk_direct.py`, `geotag_vid_detection/tests/test_pixhawk_direct.py`, `geotag_vid_detection/pi_delivery_vision.py`, `common/remote_cmd_codec.py`, and `ground_station/swarm_launcher.py`.
  * `common/test_swarm_components.py`: **5/5 unit tests passed**.
  * `geotag_vid_detection/tests/test_pixhawk_direct.py`: **7/7 unit tests passed**; `pi_scout_pixhawk_direct.py --help` and `pi_delivery_vision.py --help` exited `0`.
  * Smoke test passed for `DELIVERY_VISION_FLAG_SPEC`, `compute_head_error`, and `draw_delivery_overlay`.
  * Verified `pi_scripts/boundary_cricket_ground.kml` with `kml_coverage.py` (`4` vertices, `354.4 m²`, `5` strips / `10` waypoints, `129.0 m` at `--alt 12 --spacing 5`), and verified an 8-vertex concave U-shape `<Polygon>` (`3878.3 m²`, `11` strips / `22` waypoints) round-tripping through `export_waypoints_kml()` and `saketh_servo.parse_kml()`.
