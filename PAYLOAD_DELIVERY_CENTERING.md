# Payload Delivery Centering & Drop Approach

This document explains the current architecture and step-by-step flight logic used by the Payload Delivery drone to locate a survivor's head from the downward (`-90°`) camera, center itself accurately over the person, and release a payload.

**Primary files:**
- Flight & centering controller: [payload_delivery.py](pi_scripts/payload_delivery.py)
- MAVLink client & `ATTITUDE` ring buffer: [saketh_servo.py](pi_scripts/saketh_servo.py)
- Lightweight vision & dynamic HUD runner: [pi_delivery_vision.py](geotag_vid_detection/pi_delivery_vision.py)
- NCNN detector (VisDrone multi-class human support): [ncnn_detector.py](geotag_vid_detection/src/detection/ncnn_detector.py)
- 3D camera & raycast geometry: [camera.py](geotag_vid_detection/src/geometry/camera.py), [transform.py](geotag_vid_detection/src/geometry/transform.py), [raycast.py](geotag_vid_detection/src/geometry/raycast.py)
- Runtime camera & model config: [scout_config.yaml](geotag_vid_detection/config/scout_config.yaml)

---

## 1. High-Level Workflow

```mermaid
flowchart TD
    A["Pre-arm checks & close servos (900 us)"] --> B["Save Pixhawk WPNAV_SPEED & takeoff to --alt (12 m)"]
    B --> C["Transit to Scout survivor GPS at cruise speed"]
    C --> D["Start slow attitude-compensated head centering (CENTER)"]
    D --> E{"Fresh det + r <= 0.8 m + level + settled\nfor 3 consecutive frames?"}
    E -- "No (hold last smoothed head GPS)" --> D
    E -- "Yes" --> F["Descend vertically to --drop-alt (6 m)\nat --fine-speed while refining head GPS"]
    F --> G["Tight drop-circle re-lock (LOCK)"]
    G --> H{"r <= 0.5 m + |roll|,|pitch| <= 4 deg\n+ gs <= 0.35 m/s for 3 frames?"}
    H -- "No (within recenter timeout)" --> G
    H -- "Yes (or best estimate on timeout)" --> I["Hold locked GPS & actuate servo (1600 us)\nfor --servo-hold (2.0 s)"]
    I --> J["Restore cruise speed (finally) & climb back to --alt"]
    J --> K{"More targets?"}
    K -- "Yes" --> C
    K -- "No" --> L["Return to launch/land point & LAND"]
```

---

## 2. System Data Flow & Vision Model

```text
[Pixhawk FC]
   ├── MAVLink (14552) ──> payload_delivery.py (MavClient, comp 191)
   │     • GLOBAL_POSITION_INT (lat, lon, rel_alt, groundspeed)
   │     • ATTITUDE @ 25 Hz -> timestamped ring buffer (roll, pitch, yaw)
   │     • WPNAV_SPEED param (saved & restored after each target)
   │
   └── UDP 127.0.0.1:14560 <──> pi_delivery_vision.py (no MAVLink / no raycast)
         • Vision -> Controller: status reply (normalized bboxes, det_age_s, frame_seq, frame_w, frame_h)
         • Controller -> Vision: overlay packet (dynamic true-nadir pixel, drop circle radius, r, R, P, phase)
```

### Active Detection Model
- **Default model:** `geotag_vid_detection/models/visdrone_yolo11n_640_ncnn_model` (`imgsz=640`, exported from `dronefreak/visdrone-yolo11n`).
- **Fallback ONNX:** `models/yolo11n_640.onnx`.
- **VisDrone human-class handling:** Unlike COCO (where only class `0` is `person`), VisDrone has 11 classes where humans are **`0: pedestrian`** and **`1: people`**. `NcnnPersonDetector` automatically reads `metadata.yaml` and collapses all matching human classes (`person`, `pedestrian`, `people`, `human`) via max score per anchor before NMS.
- Benchmark on `geotag_vid_detection/testfolder/test_vid.mp4` (`75` sampled frames, `conf=0.25`):
  - `COCO yolo11n (640)`: `3/75` frames with detections (`max_conf=0.462`, `46.0 ms`)
  - **`VisDrone yolo11n (640)`**: **`18/75`** frames (`max_conf=0.652`, **`42.5 ms`**)
  - `VisDrone yolo11n (1280)`: `20/75` frames (`max_conf=0.853`, `191.7 ms`)

---

## 3. Flight-Test Observations & Changes Made

After the initial real-world flight test of `payload_delivery.py`, three core problems (plus a follow-up speed consideration and two hidden config bugs) were identified and addressed:

### Observation 1: Static camera center becomes wrong whenever the drone pitches or rolls
- **What was observed:** Treating the center of the camera frame `(0.5, 0.5)` as directly beneath the drone/Pixhawk broke down whenever the drone pitched or rolled — the optical center no longer pointed straight down at the ground directly under the drone.
- **Root cause:** With a hard-mounted (non-gimbaled) `-90°` camera, tilt angle $\theta$ at altitude $h$ displaces the optical center on the ground by $h \cdot \tan(|\theta|)$ (e.g., `~1.7 m` at `12 m` AGL and `8°` tilt). Neither `payload_delivery.py` nor `saketh_servo.py` was reading live `ATTITUDE` (`roll`, `pitch`, `yaw`).
- **Changes made:**
  - Added `MAVLINK_MSG_ID_ATTITUDE` streaming (`25 Hz`), attitude fields on `Telemetry`, and a timestamped interpolation buffer (`MavClient.get_attitude_at()`) in [saketh_servo.py](pi_scripts/saketh_servo.py).
  - Reused [CameraModel](geotag_vid_detection/src/geometry/camera.py), [transform.py](geotag_vid_detection/src/geometry/transform.py), and [RayCastEngine](geotag_vid_detection/src/geometry/raycast.py) in [payload_delivery.py](pi_scripts/payload_delivery.py) to project the **moving true-nadir pixel** (`project_nadir_pixel_norm()`) and raycast the person's head anchor using latency-synced attitude (`frame_time - capture_latency_s`).
  - Added UDP `"overlay"` streaming to [pi_delivery_vision.py](geotag_vid_detection/pi_delivery_vision.py) so the recorded video and `--gui` preview draw both the static `OPT` center and the moving `NADIR` crosshair + connecting line.

### Observation 2: Human detection failed at `-90°` nadir and detected shadows instead
- **What was observed:** With the camera facing straight down (`-90°`), the detector missed real humans and fired on elongated shadows instead (initially suspected to be a `yolo26` issue).
- **Root cause:** It was a **training-data domain mismatch**, not a YOLO architecture bug — both `yolo26n` and `yolo11n` in `models/` were pretrained on **COCO** (eye-level side/front views). From straight down, a person looks like a small oval while their ground shadow forms a head–torso–legs silhouette closer to a COCO `person`.
- **Changes made:**
  - Updated [export_ncnn.py](geotag_vid_detection/tools/export_ncnn.py) to support downloading Hugging Face weights (`--hf-repo`, `--hf-filename`, `--name`) and exported `dronefreak/visdrone-yolo11n` (`best.pt`) to NCNN at both `640` and `1280`.
  - Updated [ncnn_detector.py](geotag_vid_detection/src/detection/ncnn_detector.py) to read `metadata.yaml` class names automatically and collapse **both** VisDrone human classes (**`0: pedestrian`** and **`1: people`**) via max score per anchor before NMS.
  - Verified on `geotag_vid_detection/testfolder/test_vid.mp4` (`75` sampled frames, `conf=0.25`): detections jumped from **`3/75`** (`COCO yolo11n`) to **`18/75`** (`VisDrone yolo11n 640`, `42.5 ms`) and **`20/75`** (`VisDrone yolo11n 1280`, `191.7 ms`).
  - Promoted **`models/visdrone_yolo11n_640_ncnn_model`** as the default model across [scout_config.yaml](geotag_vid_detection/config/scout_config.yaml), [remote_cmd_codec.py](common/remote_cmd_codec.py), [pi_cmd_bridge.py](pi_scripts/pi_cmd_bridge.py), [pi_delivery_vision.py](geotag_vid_detection/pi_delivery_vision.py), [pi_scout_pixhawk_direct.py](geotag_vid_detection/pi_scout_pixhawk_direct.py), [pi_scout_runner.py](geotag_vid_detection/pi_scout_runner.py), [ncnn_detector.py](geotag_vid_detection/src/detection/ncnn_detector.py), and [detect_image_range.py](geotag_vid_detection/detect_image_range.py).
  - Added single-frame jump rejection in `RobustTargetEstimator` (`--outlier-jump-m 4.0`) so any brief shadow false positive cannot pull the target coordinate away.

### Observation 3: Drone appeared to adjust/tilt in place instead of moving horizontally to a circle over the person
- **What was observed:** In real life, the drone looked like it was rocking/adjusting in place without actually translating horizontally over the area to bring the person near the center of the Pixhawk (inside a drop circle) before releasing the servo.
- **Root cause:** Four interacting issues in the old `center_on_head()` loop:
  1. **Tilt-vs-vision coupling:** Pitching nose-down/up swung the fixed camera beam and fooled raw pixel-error velocity control into braking prematurely or nodding in place.
  2. **GPS pullback on dropouts:** Whenever a detection missed or aged past `0.7 s`, the script called `mav.goto(hold_lat, hold_lon, alt_m)` — snapping the drone *back* to the original Scout GPS pin.
  3. **Tiny/jerky velocity commands:** Low proportional velocity commands (`~0.2 m/s`) mixed with abrupt `send_body_velocity(0, 0, 0)` stops and `goto()` resets.
  4. **Altitude-dependent rectangle instead of a circle:** `abs(ex) <= 0.12` and `abs(ey) <= 0.12` on a `16:9` frame created a rectangle that shrunk with altitude rather than a fixed meter-radius circle beneath the Pixhawk.
- **Changes made:**
  - Replaced raw pixel-to-velocity pulsing with **Earth-fixed head GPS control** (`estimate_head_ground_position()` → `RobustTargetEstimator` rolling median → smooth `mav.goto(est_lat, est_lon, alt)`). Brief dropouts now hold the last smoothed head coordinate instead of snapping back.
  - Replaced the rectangular pixel tolerance with **concentric metric drop circles**: `0.8 m` at cruise alt (`--cruise-circle-m`), `0.5 m` at drop alt (`--drop-circle-m`).
  - Added a **level + settled drop-lock gate**: requires `r <= circle`, `|roll|, |pitch| <= 4.0°`, and `groundspeed <= 0.35 m/s` for `3` consecutive fresh frames before descending/dropping.

### Additional Design Consideration: Slowing down after arriving at the survivor
- **Question raised:** Should speed be reduced after reaching the survivor to minimize pitch angle?
- **Takeaway & change made:** Yes, slowing down reduces **acceleration tilt** ($a \approx g \cdot \tan\theta$) and motion blur — though it cannot eliminate **wind hover tilt** (which is why attitude compensation is still required). Added `SpeedController` in [payload_delivery.py](pi_scripts/payload_delivery.py) to switch from cruise speed (`WPNAV_SPEED`) to **`1.0 m/s`** (`--center-speed`) on outer approach, **`0.5 m/s`** (`--fine-speed`) within **`1.2 m`** (`--fine-radius-m`) and during descent, and **always restore cruise speed** in a `finally:` block afterward.

### Additional Bugs Caught & Fixed Along the Way
- **Silent YAML parse failure in [scout_config.yaml](geotag_vid_detection/config/scout_config.yaml):** A stray tab + zero-width space on line 138 made `yaml.safe_load()` fail, causing vision scripts to silently ignore config values (including `model_path`, `hfov_deg`, and `invert_vertical`). Removed the stray line.
- **`payload_delivery.py --dry-run` signature mismatch:** Fixed the call to `run_servo_dry_run(mav, args, servo_channels)` to match [saketh_servo.py](pi_scripts/saketh_servo.py).

### Summary Comparison

| Previous Issue | Cause | Current Fix |
| :--- | :--- | :--- |
| Static `(0.5, 0.5)` camera center drifted during tilt | Hard-mounted `-90°` camera swings whenever the drone pitches/rolls (including wind hover tilt) | Live `ATTITUDE`-compensated true-nadir projection (`project_nadir_pixel_norm`) + 3D raycast to Earth frame |
| Missed top-down humans & detected shadows | Standard COCO model trained on eye-level views | Fine-tuned **VisDrone YOLO11n (`640`)** NCNN model with both `pedestrian` and `people` classes |
| Drone rocked/pitched in place without translating | Tilt fooled pixel-velocity control; dropouts called `goto(hold_lat, hold_lon)` and snapped back | Controls in **Earth-fixed GPS coordinates** via smooth `mav.goto(est_lat, est_lon, alt)`; holds last smoothed head GPS |
| Rectangular pixel tolerance changed with altitude | `abs(ex) <= 0.12` and `abs(ey) <= 0.12` on `16:9` shrunk with altitude | **Concentric metric drop circles** in meters (`0.8 m` cruise, `0.5 m` drop) |
| Abrupt speed jumps / zeroing | Velocity pulses (`0.8 -> 0`) caused oscillation and tilt | Tiered slow speeds via `SpeedController` (`1.0 m/s` outer, `0.5 m/s` fine), cruise speed restored after each drop |
| Dropped while still moving or tilted | Only checked raw image error | Lock gate requires **in circle + level (`|R|,|P| <= 4°`) + settled (`gs <= 0.35 m/s`)** for `3` consecutive frames |

---

## 4. Detailed Centering & Drop Pipeline

### Step 1: Attitude Synchronization (`MavClient`)
- `saketh_servo.py` requests `MAVLINK_MSG_ID_ATTITUDE` at **25 Hz** and stores `(monotonic_ts, roll_deg, pitch_deg, yaw_deg)` in a bounded ring buffer (`maxlen=200`).
- When `payload_delivery.py` receives detections from `pi_delivery_vision.py`, it estimates the frame capture timestamp:
  $$\text{capture\_mono} = t_{\text{now}} - \text{det\_age\_s} - \text{capture\_latency\_s}$$
  (default `capture_latency_s = 0.04 s` from `scout_config.yaml`).
- `mav.get_attitude_at(capture_mono)` linearly interpolates `roll` and `pitch` and uses shortest-arc wraparound interpolation for `yaw`.

### Step 2: Dynamic True-Nadir Projection
- `project_nadir_pixel_norm()` transforms the true straight-down vector `[0, 0, 1]` (NED) into the camera frame via `R_ned_c.T` and projects it into normalized image coordinates `(nadir_x, nadir_y)`.
- **Rigid-body sign convention** (`-90°` belly mount, top of image = drone nose, right of image = drone right):
  - Level (`roll=0, pitch=0`) → `(0.5, 0.5)`.
  - Nose-down pitch (`pitch < 0`) tilts the belly camera backward (`-X`) → straight-down nadir shifts into the **top half** (`v_nadir < 0.5`).
  - Right-wing-down roll (`roll > 0`) tilts the belly camera left (`-Y`) → straight-down nadir shifts into the **right half** (`u_nadir > 0.5`).
- Detection selection (`select_best_detection_for_nadir`) picks the person whose head anchor is closest to `(nadir_x, nadir_y)` rather than static `(0.5, 0.5)`.

### Step 3: Earth-Fixed Head GPS Raycasting
- The head anchor pixel inside the selected bounding box is:
  $$a_x = \frac{x_{\min} + x_{\max}}{2}, \qquad a_y = y_{\min} + r_{\text{head}} \cdot (y_{\max} - y_{\min})$$
  where $r_{\text{head}}$ is `--head-y-ratio` (`0.35` default; `0.5` recommended for pure `-90°` top-down standing people).
- `estimate_head_ground_position()` passes `(u_head, v_head)` through `CameraModel.pixel_to_ray()` (which applies `cv2.undistortPoints` when a calibration file is active) and `RayCastEngine.pixel_to_geotag()` using the synced attitude and `rel_alt`.
- Output: Earth-fixed `(lat, lon)` of the person's head plus true horizontal ground distance $r = \sqrt{\text{north\_m}^2 + \text{east\_m}^2}$ from directly beneath the Pixhawk.
- Frames with extreme attitude (`|roll|` or `|pitch| > --max-att-deg`, default `25°`) are excluded from raycast updates.

### Step 4: Smoothing, Outlier Rejection & Dropout Hold (`RobustTargetEstimator`)
- Maintains a rolling median over the last `--smooth-window` (`5`) valid `(lat, lon)` estimates.
- **Outlier rejection:** Single-frame jumps greater than `--outlier-jump-m` (`4.0 m`, e.g., a brief shadow false positive) are rejected and ignored.
- **Persistent shift adaptation:** If **two consecutive** outlier detections agree closely (within `0.6 × outlier_jump_m`), the window resets to follow the genuinely new location.
- **Dropout hold:** If detection temporarily disappears, the drone keeps holding the **last smoothed head GPS** (`estimator.lat, estimator.lon`) — it never snaps back to the original Scout GPS pin.

### Step 5: Smooth Horizontal Translation & Tiered Speeds (`SpeedController`)
- Commands ArduPilot in `GUIDED` mode with `mav.goto(est_lat, est_lon, alt)` so the flight controller handles acceleration, braking, and wind rejection smoothly.
- Speed tiers (sent only on tier change to avoid MAVLink spam):
  - **Transit between targets:** Pixhawk `WPNAV_SPEED` (read at startup, or `--cruise-speed`).
  - **Outer centering (`r > --fine-radius-m`, default `1.2 m`):** `--center-speed` (`1.0 m/s`) — calm enough to limit tilt and blur, fast enough to overcome wind.
  - **Fine settle (`r <= 1.2 m`) & descent:** `--fine-speed` (`0.5 m/s`).
  - **Restore cruise speed:** Guaranteed inside a `finally:` block right after each target's drop/abort, before climbing or transiting to the next target / RTL.

### Step 6: Concentric Metric Circles, Descent & Drop-Lock Gate
A frame counts toward `--center-frames` (`3` consecutive new `frame_seq` frames) **only when all three conditions hold simultaneously**:
1. **In circle:** Vision-measured horizontal distance $r$ is inside the current phase's circle:
   - Cruise alt (`12 m`, phase `CENTER`): **`r <= 0.8 m`** (`--cruise-circle-m`)
   - Drop alt (`6 m`, phase `LOCK`): **`r <= 0.5 m`** (`--drop-circle-m`)
2. **Level:** `|roll_deg| <= --max-tilt-deg` and `|pitch_deg| <= --max-tilt-deg` (`4.0°`)
3. **Settled:** `groundspeed_ms <= --max-settle-speed` (`0.35 m/s`)

Once locked at cruise altitude:
- The drone descends vertically to `--drop-alt` (`6 m`) at `--fine-speed` (`0.5 m/s`) while continuously refining `(est_lat, est_lon)` from the camera (phase `DESCEND`).
- At drop altitude, it runs a tight re-lock (`LOCK`) for up to `--recenter-timeout` (`10.0 s`) to confirm `r <= 0.5 m` + level + settled.
- `hover_and_drop_servo()` holds the locked `(drop_lat, drop_lon)` and triggers `MAV_CMD_DO_SET_SERVO` on the next active channel (`--servo-channels`, default `9,10,11,12,13` minus `--ignore-servos`) to `--servo-open-pwm` (`1600 µs`), holds for `--servo-hold` (`2.0 s`), optionally re-closes (`--servo-reclose`), restores cruise speed, and climbs back to `--alt`.

---

## 5. Live Dynamic Nadir Overlay (`pi_delivery_vision.py`)

When `payload_delivery.py` is running alongside `pi_delivery_vision.py`, it streams lightweight UDP `"overlay"` packets so both the live `--gui` window and recorded `<timestamp>.mp4` show:
- Dim static `OPT` crosshair at `(0.5, 0.5)` (raw camera optical center).
- Grey line connecting `OPT` → moving **`NADIR`** crosshair (showing live pitch/roll shift compensation).
- Projected **metric drop circle** (`0.8 m` or `0.5 m` scaled to current `rel_alt` and lens `fx`).
- Head-anchor dot with vector arrow pointing directly to `NADIR`.
- Top HUD status: `<PHASE> r=<dist>m R=<roll> P=<pitch> [LVL|TILT / HOLD|MOV]` (turns green when locked).

When `pi_delivery_vision.py` runs standalone (offline video test without `payload_delivery.py`), it falls back cleanly to the static `(0.5, 0.5)` crosshair.

---

## 6. Key CLI Parameters (`payload_delivery.py`)

| Flag | Default | Purpose |
| :--- | :---: | :--- |
| `--alt` | `12.0` | Cruise transit altitude (m) |
| `--drop-alt` | `6.0` | Delivery altitude (m; `0` = drop at `--alt`) |
| `--cruise-circle-m` | `0.8` | Horizontal lock radius at cruise altitude (m) |
| `--drop-circle-m` | `0.5` | Tight horizontal lock radius at drop altitude (m) |
| `--fine-radius-m` | `1.2` | Switch from `--center-speed` to `--fine-speed` inside this radius (m) |
| `--center-speed` | `1.0` | Approach speed during visual centering (m/s) |
| `--fine-speed` | `0.5` | Slow settle and descent speed near the drop circle (m/s) |
| `--cruise-speed` | `0.0` | Cruise speed to restore (m/s; `0` = auto-read `WPNAV_SPEED`) |
| `--max-tilt-deg` | `4.0` | Max `|roll|` and `|pitch|` allowed for drop lock (deg) |
| `--max-att-deg` | `25.0` | Max `|roll|` and `|pitch|` allowed for raycast estimation (deg) |
| `--max-settle-speed` | `0.35` | Max groundspeed allowed for drop lock (m/s) |
| `--center-frames` | `3` | Consecutive locked, level, settled fresh frames required |
| `--head-y-ratio` | `0.35` | BBox Y anchor (`0`=top, `0.5`=center; consider `0.5` at pure `-90°`) |
| `--smooth-window` | `5` | Rolling median filter window for head GPS |
| `--outlier-jump-m` | `4.0` | Single-frame GPS jump rejection threshold (m) |
| `--recenter-timeout` | `10.0` | Max seconds for final drop-alt re-lock |
| `--hfov` / `--no-calibration` | from YAML | Override HFOV or bypass `camera_calibration.yaml` |
| `--cam-yaw-deg` | `0.0` | Camera rotation relative to drone nose (deg) |
| `--capture-latency` | `0.04` | Latency subtracted from frame time for attitude sync (s) |

---

## 7. Pre-Flight Notes & Verification

1. **Lens calibration HFOV mismatch:**
   - [camera_calibration.yaml](geotag_vid_detection/camera_calibration.yaml) is calibrated for `62.4°` HFOV, while [scout_config.yaml](geotag_vid_detection/config/scout_config.yaml) specifies `94.4°` HFOV.
   - `payload_delivery.py` logs a warning if they differ by more than `5°`. If flying the wide-angle `94.4°` lens, pass `--no-calibration --hfov 94.4` (or recalibrate `camera_calibration.yaml` for that lens).
2. **10-second bench sign check:**
   - Run `pi_delivery_vision.py --gui` + `payload_delivery.py`, hold the drone over a floor mark, and tilt nose-down / nose-up / left / right. Confirm the moving `NADIR` crosshair stays glued on the floor mark.
3. **Raspberry Pi deployment:**
   - Copy both `geotag_vid_detection/models/visdrone_yolo11n_640_ncnn_model/` and the updated [ncnn_detector.py](geotag_vid_detection/src/detection/ncnn_detector.py) (for VisDrone `pedestrian` + `people` class support) to the Pi.
4. **Offline video testing:**
   - Use `--no-invert-vertical` when testing already-upright recorded `*_raw.mp4` videos because `scout_config.yaml` sets `invert_vertical: true` for the live upside-down CSI camera.
5. **Unit tests:**
   ```powershell
   .venv\Scripts\python.exe common\test_payload_centering.py
   .venv\Scripts\python.exe common\test_swarm_components.py
   ```
   - `test_payload_centering.py` (7/7): nadir shift signs, pitch/roll invariance (`< 0.05 m`), nadir-relative selection, outlier rejection & persistent shift, speed tiering/restore, yaw-wrap attitude interpolation, dynamic & fallback HUD overlay.
   - `test_swarm_components.py` (5/5): TUNNEL codec, target upload reassembly, KML coverage plan, legacy velocity helper directions.
