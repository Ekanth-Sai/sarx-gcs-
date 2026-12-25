# SARX: scout and payload delivery drones

Code for the NIDAR RescueSwarm problem: a scout drone surveys a flooded area and geotags survivors, then delivery drones fly to those points and drop kits. Each drone has a Pixhawk / Cube Orange flight controller and a Raspberry Pi companion computer. The ground station talks to the drones over ESP32 (DroneBridge) radios.

## What runs where

The multi-drone ground station, `ground_station/swarm_launcher.py`, uses these by default:

| Where | Vision script (`geotag_vid_detection/`) | Flight script (`pi_scripts/`) |
|---|---|---|
| Scout drone (SysID 1) | `pi_scout_pixhawk_direct.py` (`pi_scout_runner.py` is the ray-casting alternative) | `scout_sweep.py` |
| Delivery drones (SysID 2 and 3) | `pi_delivery_vision.py` | `payload_delivery.py` |

Each Pi also runs `pi_scripts/pi_cmd_bridge.py` as a service. It starts and stops the scripts above when the ground station asks, and relays logs, KML files, survivor coordinates and target lists.

With a single drone, set every SysID in the launcher to 1, fly the scout sequence, land, assign the survivors, then fly the delivery sequence.

### Ports

| Port | Used by |
|---|---|
| UDP 14550 (ground station) | Mission Planner |
| UDP 14551 (Pi) | Vision script, MAVLink telemetry |
| UDP 14552 (Pi) | Flight script, MAVLink |
| UDP 14553 (Pi) | `pi_cmd_bridge.py`, MAVLink |
| UDP 14560 (Pi) | Flight script talking to the vision script |

### Single-drone scripts

`ground_station/ground_launcher.py` controls one drone. It runs `pi_scout_runner.py` for vision. Its mission list has the two swarm flight scripts above and these:

| Script | What it does |
|---|---|
| `saketh.py` | Flies waypoints and reacts to each detected person |
| `saketh2.py` | A variant of `saketh.py` |
| `saketh_detect_land.py` | Lands at the first confirmed person |
| `saketh_servo.py` | Drops one payload per waypoint, without vision. Also holds the MAVLink and servo code that other scripts import, so don't delete or rename it |
| `saketh_person_servo.py` | Drops a payload at each detected person |

`ground_station/ground_cli_web.py` is a web and command-line alternative to the launcher.

## Folders

| Path | Contents |
|---|---|
| `common/` | The command protocol shared by the ground station and the Pi, including the list of flags each script accepts. Also tests |
| `ground_station/` | Launchers that run on the laptop |
| `pi_scripts/` | Flight scripts, the command bridge, bench tools, KML files |
| `pi_scripts/config/` | systemd services and a `mavlink-router` sample |
| `pi_scripts/autonomy/` | An earlier autonomy daemon. It imports `mission_codec`, which is not in the repo |
| `geotag_vid_detection/` | Vision scripts, detection and geotagging library (`src/`), models, desktop tools, tests |
| `geotag_vid_detection/config/` | `scout_config.yaml`: camera, detection, GPS and output settings |

## Setup

### Raspberry Pi

Open `guide.html` in a browser and follow it. It covers flashing the OS, the virtual environment, `mavlink-router`, the bridge service and the flight controller parameters.

- The bridge service expects the repo at `/home/sarx/Desktop/sgc`, with a virtual environment in `.venv` inside it. Edit `pi_scripts/config/pi-cmd-bridge.service` if yours differs.
- `geotag_vid_detection/setup_pi.sh` creates `~/drone_env` instead of `.venv`.
- Don't copy `pi_scripts/config/mavlink-router.conf` as it is. It lists only port 14552, and it adds an ESP32 UART endpoint that applies only if the radio is wired to the Pi. Use the config generated in `guide.html`.
- Leave `geotag_vid_detection/nidar_scout.service` and `pi_scripts/config/autonomy.service` disabled. They take the camera and ports that the bridge's scripts need.

### Ground station

```bash
pip install -r ground_station/requirements.txt
python ground_station/swarm_launcher.py
```

## Planning a sweep

`scout_sweep.py` plans a lawnmower pattern when the KML has a polygon or at least three points. Pass `--raw-waypoints` to fly the points as given.

To preview a plan before flying:

```bash
python3 pi_scripts/kml_coverage.py --kml pi_scripts/boundary_cricket_ground.kml --alt 20 --hfov <camera angle> --out sweep.kml
```

The line spacing depends on the camera's horizontal field of view. `scout_sweep.py` and `kml_coverage.py` default to 94.4 degrees, while `scout_config.yaml` and `camera_calibration.yaml` describe a 62.65 degree camera. Set `--hfov` to match the camera on the drone in both places:

- the preview command above
- the real sweep: `scout_sweep.py --hfov`, or **Sweep Flags...** in the swarm launcher

A value larger than the camera's can leave unsearched strips.

## Tests

From the repo root:

```bash
pip install pytest numpy opencv-python-headless pyyaml pymavlink pyserial onnxruntime
python -m pytest common geotag_vid_detection/tests
```

One test currently fails: `test_scout_config_imx219_defaults` expects a 94.4 degree camera, but the config says 62.65.

## More detail

- `SWARM_DELIVERY_ARCHITECTURE.md`: the scout and delivery design
- `REMOTE_LAUNCHER_ARCHITECTURE.md`: the ground station to Pi protocol
- `PAYLOAD_DELIVERY_CENTERING.md`: how a delivery drone centres over a person
- `geotag_vid_detection/PI_DEPLOYMENT_GUIDE.md`: scout-only setup notes, written for an earlier version
