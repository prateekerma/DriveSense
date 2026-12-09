"""Benchmark one pipeline over a video file and report throughput, headless or in a live window.

    python benchmark.py front  videos/front.mp4
    python benchmark.py front  videos/front.mp4 --show --start 60     # watch it, skipping the first minute
    python benchmark.py rear   videos/rear.mp4 --max-frames 300
    python benchmark.py driver videos/driver.mp4 --save out.mp4

In the --show window: space pauses or resumes, q or Esc stops. The summary prints either way.

Frames are processed as fast as the machine allows, not at the clip's real-time rate. Numbers depend on
the machine. The FPS quoted in the README for the Pi 5 comes from the live in-car run (all three
pipelines at once), not from this script.
"""
import argparse
import statistics
import time
from collections import deque

import cv2
import numpy as np

WINDOW = "DriveSense benchmark"
DISPLAY_WIDTH = 960          # the --show window is scaled to this width


def build(kind):
    if kind == "driver":
        from DriverMonitoring import DriverMonitor
        return DriverMonitor(), lambda f: cv2.flip(f, 1)
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    model.to("cpu")
    if kind == "front":
        from LaneDetection import FrontPipeline
        return FrontPipeline(model), lambda f: cv2.resize(f, (320, 240))
    from RearCam import RearPipeline
    return RearPipeline(model), lambda f: f


def is_event(status):
    return any(status.values()) if isinstance(status, dict) else bool(status)


def stats_panel(width, lines):
    """A dark strip of text drawn under the video."""
    line_h = 26
    panel = np.full((line_h * len(lines) + 12, width, 3), 20, np.uint8)
    for i, (text, color) in enumerate(lines):
        cv2.putText(panel, text, (12, 26 + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return panel


def main():
    ap = argparse.ArgumentParser(description="Benchmark a DriveSense pipeline on a video file")
    ap.add_argument("kind", choices=["front", "rear", "driver"])
    ap.add_argument("video")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = whole clip)")
    ap.add_argument("--start", type=float, default=0.0, help="skip to this many seconds into the clip")
    ap.add_argument("--show", action="store_true", help="show the annotated video with live stats")
    ap.add_argument("--save", help="write the annotated output to this .mp4")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {a.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if a.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)

    pipeline, prepare = build(a.kind)
    writer = None
    times, events, frames, lanes = [], 0, 0, 0
    recent = deque(maxlen=30)                        # last 30 frame times, for the live FPS
    paused = False

    try:
        while True:
            if paused:
                key = cv2.waitKey(50) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), 27):
                    break
                continue

            ok, frame = cap.read()
            if not ok or (a.max_frames and frames >= a.max_frames):
                break
            video_pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            t0 = time.perf_counter()
            out, status = pipeline.process(prepare(frame))
            dt = time.perf_counter() - t0
            times.append(dt)
            recent.append(dt)
            frames += 1
            event = is_event(status)
            events += int(event)
            lane = bool(getattr(pipeline, "lane_found", False))
            lanes += int(lane)

            if a.save:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                writer.write(out)

            if a.show:
                scale = DISPLAY_WIDTH / out.shape[1]
                view = cv2.resize(out, (DISPLAY_WIDTH, int(out.shape[0] * scale)))
                live_fps = len(recent) / sum(recent)
                lines = [
                    (f"{a.kind.upper()}  |  frame {frames}  |  video {int(video_pos // 60)}:{video_pos % 60:05.2f}"
                     f"  |  {1000 * dt:.0f} ms  |  {live_fps:.1f} FPS (last {len(recent)})", (220, 220, 220)),
                    (f"warning now: {'YES' if event else 'no'}  |  frames with warning so far: "
                     f"{100 * events / frames:.0f}%", (80, 80, 255) if event else (120, 220, 120)),
                ]
                if a.kind == "front":
                    lines.append((f"lane fit now: {'yes' if lane else 'no'}  |  frames with a lane fit so far: "
                                  f"{100 * lanes / frames:.0f}%", (220, 220, 220)))
                if isinstance(status, dict) and event:
                    active = ", ".join(k.replace("_", " ") for k, v in status.items() if v)
                    lines.append((f"active: {active}", (80, 80, 255)))
                lines.append(("space: pause / resume    q or Esc: stop", (150, 150, 150)))
                cv2.imshow(WINDOW, np.vstack([view, stats_panel(DISPLAY_WIDTH, lines)]))
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    paused = True
                elif key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # window closed with X
                    break
    except KeyboardInterrupt:
        print("Stopped early (Ctrl+C).")
    finally:
        cap.release()
        if writer:
            writer.release()
        if a.show:
            cv2.destroyAllWindows()

    if not times:
        raise SystemExit("No frames read")
    warm = times[5:] or times                         # skip model warm-up
    mean = statistics.mean(warm)
    print(f"{a.kind}: {frames} frames from {a.start:.0f}s | mean {1000 * mean:.1f} ms/frame ({1 / mean:.1f} FPS)"
          f" | p95 {1000 * sorted(warm)[max(int(0.95 * len(warm)) - 1, 0)]:.1f} ms | clip is {src_fps:.0f} fps")
    print(f"  frames with hazard/warning: {events} ({100 * events / frames:.0f}%)")
    if a.kind == "front":
        print(f"  frames with a lane fit: {lanes} ({100 * lanes / frames:.0f}%)")


if __name__ == "__main__":
    main()
