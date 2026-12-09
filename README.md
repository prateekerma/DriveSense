# DriveSense: real-time driver assistance on a Raspberry Pi 5

Three cameras, one Raspberry Pi 5, running live in a car: forward object detection with lane finding,
rear vehicle detection, and driver distraction/drowsiness monitoring, shown on a 7" in-car dashboard.

Capstone project, Embedded Systems Development, Conestoga College.

<!-- Demo: open this README in GitHub's web editor and drag DriveSense_highlight.mp4 onto this line.
     GitHub uploads it and replaces it with an embedded player. -->

<!-- TODO: link the full 5-minute narrated demo (e.g. YouTube, unlisted) -->
[Changes since the capstone](CHANGES.md)

---

## What it does

| Camera | Pipeline | Output |
|---|---|---|
| **Front** (Pi Camera 3, CSI) | YOLOv8n (stock COCO weights) for people, vehicles, traffic lights and stop signs; HSV colour check for traffic-light state; classical OpenCV lane finding | Lane overlay; warning when an object is in the driving path, a light is red, or a stop sign is detected |
| **Rear** (USB camera) | YOLOv8n on every 3rd frame for people and vehicles | Boxes turn red when an object is close behind |
| **Driver** (USB camera) | MediaPipe Holistic (face mesh + pose): eye aspect ratio, head yaw/tilt, nodding, wrist position | Warnings for looking away > 3 s, face not visible > 3 s, eyes closed > 2 s, low blink rate, head nodding, hands off the wheel > 4 s |

All three run in parallel threads and feed a PyQt5 dashboard (three live panels, full-screen view per camera,
and a map screen).

### Built vs. planned

| | Status |
|---|---|
| Front detection + lane finding, rear detection, driver monitoring | **Built, ran live in the car** |
| Integrated three-camera dashboard on the Pi's touchscreen | **Built, ran live in the car** |
| OBD-II data (ELM327) | Read and logged separately during testing; **not wired into the dashboard** |
| GPS / live map position | GNSS receiver was in the hardware kit; **not integrated** (map position is simulated with `--simulate-telemetry`) |
| Hailo-8L AI accelerator | Fitted on the Pi; **inference ran on the CPU**. Moving YOLO to the Hailo is the main next step |
| Cloud backend, connected-vehicle features | **Not built** (proposed in the original capstone scope) |

## Architecture

```mermaid
flowchart LR
    subgraph Pi[Raspberry Pi 5]
        F[Pi Camera 3] --> FT[Front thread<br/>YOLOv8n + lane finding]
        R[USB camera] --> RT[Rear thread<br/>YOLOv8n every 3rd frame]
        D[USB camera] --> DT[Driver thread<br/>MediaPipe Holistic]
        FT --> UI[PyQt5 dashboard]
        RT --> UI
        DT --> UI
    end
    UI --> S[7-inch touchscreen]
```

Lane finding (no neural network): Sobel gradient + HLS colour threshold → bird's-eye perspective warp →
sliding-window search → 2nd-order polynomial per lane line → average of the last 8 fits, with a lane-width
sanity check and fallback to the previous good fit.

## Performance

| Setup | Front | Rear | Driver |
|---|---|---|---|
| Raspberry Pi 5, CPU only, all three live at once (in-car run) | **~2–2.5 FPS** (on-screen counter in the demo video) | not recorded | not recorded |
| Windows laptop, CPU only, all three at once (dashboard, replay) | ~3.8 FPS | ~13.6 FPS | ~8.3 FPS |
| Windows laptop, CPU only, one pipeline at a time (`benchmark.py`, 300 frames) | 6.4 FPS | 43.9 FPS | 14.5 FPS |

The gap between the last two rows is the cost of running three pipelines in one Python process.

This is too slow for a production safety system, and the reason is clear: three CPU-bound pipelines share
the Pi's four cores inside a single Python process, and the front thread runs YOLO plus the lane pipeline on
every frame. The fixes, in order of impact:

1. Run YOLOv8n on the Hailo-8L accelerator (compile to HEF) instead of the CPU.
2. Split the pipelines into separate processes so they stop competing for Python's GIL.
3. Run detection on every Nth front frame and track in between, as the rear pipeline already does.

`benchmark.py` measures any single pipeline on any machine. Add `--show` to watch the annotated video with live
stats (space pauses, `q` quits):

```bash
python benchmark.py front videos/front.mp4
python benchmark.py front videos/front.mp4 --show --start 60
```

## Known limitations

- **No formal accuracy evaluation.** The system was tested on real drives and the behaviour is visible in the
  demo, but we did not build a labelled test set, so there are no precision/recall figures.
- **Classical lane finding** depends on visible lane paint and contrast. It struggles with snow, worn markings,
  glare and night driving. Its window parameters (`MARGIN`, `MINPIX`) come from a 1280×720 pipeline and were
  not retuned for the 320×240 frames used here.
- **The forward hazard warning over-fires.** Measured in replay on 30-second segments of a 24-minute test drive,
  the warning was active on 35% of city frames, 100% of highway frames and 83% of frames under overpass shadows.
  The hazard zone is a fixed screen region (box bottom in the lower 40% of the frame, centre 50%). On this
  camera mount the horizon sits near 60% of the frame height, so distant cars and cars in other lanes count as
  "in path", and it also fires while stopped. Planned fix: only objects in the ego lane, time-to-collision from
  box growth, and speed gating from OBD.
- **The lane "found" rate is overstated.** After one accepted fit, the pipeline reuses it as a fallback
  indefinitely, so frames with no lanes at all (e.g. parked) still count as found. Fresh fits drop to 27% under
  overpass shadows.
- **Driver-monitoring thresholds are in pixels** (e.g. 28 px nose offset), so they depend on camera
  resolution and seating position. Normalising by face size would fix this.
- **MediaPipe loses the face when the head turns far**. This now raises a distraction warning after 3 s;
  the capstone version only showed "NO FACE".
- **Telemetry and GPS are not integrated**, see above.
- **The map screen needs internet**: Leaflet, a marker plugin and OpenStreetMap tiles load from CDNs, so
  the map is blank without a connection. Bundling Leaflet and caching tiles would make it work offline.

## Running it

Requires **Python 3.11**: the pinned MediaPipe, PyTorch and NumPy versions have no builds for newer Pythons.

```bash
# Linux / macOS
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Replay mode** (no hardware needed; tested on Linux and Windows). Put recorded footage in `videos/`
(`front.mp4`, `rear.mp4`, `driver.mp4`, not committed to the repo), then:

```bash
python main.py --mode replay
python main.py --mode replay --simulate-telemetry   # show clearly labelled simulated speed/RPM/map
```

**Live mode** (Raspberry Pi 5 with the cameras attached):

```bash
sudo apt install python3-picamera2
python main.py --mode live --rear-usb 2 --driver-usb 0
```

On first run MediaPipe downloads its lite pose model, so the Pi needs internet access once.

## Hardware

| Item | Cost (CAD) |
|---|---|
| Raspberry Pi 5 | 137 |
| Raspberry Pi AI HAT+ (Hailo, 13 TOPS) | 102 |
| Pi Camera (front) | 40 |
| USB camera (driver) | 20 |
| Eway backup camera (rear) | 60 |
| Waveshare 7" touchscreen | 55 |
| ELM327 OBD-II scanner | 23 |
| GNSS/GPS receiver | 47 |
| Power inverter (5 V USB-C supply for the Pi, per the block diagram) | 70 |
| **Total** | **554** |

## Repository layout

```
main.py             dashboard (PyQt5)
processors.py       one QThread per camera
config.py           live/replay mode and camera sources
sources.py          Pi Camera / USB camera / looping video file
LaneDetection.py    front pipeline: YOLOv8n + lane finding
RearCam.py          rear pipeline
DriverMonitoring.py driver pipeline (MediaPipe Holistic)
benchmark.py        headless per-pipeline benchmark
map.html            Leaflet map for the dashboard's second screen
```

## Team

Built jointly by **Victor Tomoloju**(https://github.com/da-vics) and **Prateek Verma** as our capstone project, supervised by
Prof. Alan Smith, Conestoga College. Original capstone repository:
[da-vics/DriveSense](https://github.com/da-vics/DriveSense).
