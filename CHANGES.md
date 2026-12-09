# Changes since the capstone demo

The capstone version is the original repository, [da-vics/DriveSense](https://github.com/da-vics/DriveSense),
which is what ran in the car. The changes below clean it up for a public repo and fix bugs found while
reviewing it. The processing logic (models, thresholds, alert rules) is unchanged unless listed here.

## Bug fixes

| # | Problem | Fix |
|---|---------|-----|
| 1 | **Lane mask polluted by YOLO boxes.** Lane thresholding ran on the frame *after* detection boxes were drawn on it, so box edges were picked up as lane edges. | Threshold the clean frame; draw boxes and lanes onto a separate copy. |
| 2 | **Lane sanity check used the wrong frame height.** It evaluated the lane polynomials over 720 rows (from a 1280×720 pipeline), but frames are 320×240, so it judged lane width from points extrapolated far below the image, which made the check unreliable. | Evaluate over the real frame height; lane width limits are now fractions of frame width (same limits as before at 1280 px). |
| 3 | **Head turned away = no alert.** When the driver's head turned far enough that MediaPipe lost the face, the screen showed "NO FACE" and the distraction timer reset, so looking fully away never triggered a warning. | Face missing for more than 3 s now raises a distraction warning. |
| 4 | **One YOLO model shared by two threads.** The front and rear threads called the same Ultralytics model concurrently, which is not thread-safe. | Each camera thread loads its own model instance. |
| 5 | **Busy loop at end of a video.** In replay, the front thread spun forever on `continue` after the file ended (100% CPU, frozen panel). The rear thread tried to "reconnect" a file as a USB camera. | Replay sources loop the clip and are paced to its frame rate. |
| 6 | **Thread shutdown race.** `stop()` released the camera while `run()` could still be reading from it. | `stop()` only signals; the thread releases its own source when the loop exits. |
| 7 | **Driver camera ignored its `video_source` argument** and always opened device 0. | Sources come from `config.py`. |
| 8 | **Expanded-view clock never ran.** Two separate `QTimer`s were created; the one connected to the clock was never started. | Single timer. |
| 9 | **Qt plugin crash on desktop Linux.** `opencv-contrib-python` (pulled in by MediaPipe) points Qt at its own plugins, which breaks PyQt5. | Clear `QT_QPA_PLATFORM_PLUGIN_PATH` before creating the app. |
| 10 | **Driver panel failed on Windows** with `DLL load failed while importing _framework_bindings`. MediaPipe was first imported inside the driver thread, after Qt had loaded its own DLLs. | Import MediaPipe in the main thread at the top of `main.py`, before PyQt5. |

## Honesty / clarity

- **Vehicle telemetry was simulated.** Speed, RPM and temperature were random-walk numbers and the map
  marker was a random walk around Toronto. The dashboard now says "OBD not connected" / "GPS not
  integrated" by default; `--simulate-telemetry` brings the simulation back, clearly labelled.
- Hard-coded "Fuel: 62%" and "AI Warnings: 2" replaced with real counts of forward-hazard and
  driver-warning events from the pipelines.
- Camera panels show `LIVE` or `REPLAY` and each pipeline's FPS (smoothed over recent frames; previously only the front panel showed an instantaneous per-frame value).

## Structure

- `config.py` (live/replay, sources), `sources.py` (Pi Camera / USB / video file behind one interface),
  `processors.py` (Qt threads). Pipelines (`LaneDetection.py`, `RearCam.py`, `DriverMonitoring.py`)
  no longer import Qt, so they can be run and tested headless.
- Replaced the chain of `from X import *` imports with explicit imports.
- Removed unused code (curvature and lane-offset functions that were never called, placeholder drawing).
- `benchmark.py`: run any pipeline over a video and report ms/frame, headless or with `--show` to watch the annotated output with live stats.
- `requirements.txt`: replaced the full UTF-16 `pip freeze` of the Pi with the packages actually used.

## Not changed (known limitations, see README)

- Inference still runs on the CPU.
- Lane `MARGIN`/`MINPIX` are still the 1280×720 values.
- The forward hazard rule is still a fixed screen region (measured over-firing: see README).
- Driver-monitoring thresholds are still in pixels.
