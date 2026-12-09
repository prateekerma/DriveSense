"""One QThread per camera: read a frame, run its pipeline, emit the annotated frame to the dashboard.

Each thread owns its own YOLO model instance. The original code shared one Ultralytics model
between the front and rear threads, which is not thread-safe.
"""
import time

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from config import CONFIG
from sources import PiCameraSource, UsbCameraSource, VideoFileSource


def load_yolo():
    from ultralytics import YOLO
    model = YOLO(CONFIG.model_path)
    model.to("cpu")     # the Hailo AI HAT was on the Pi but inference ran on the CPU
    return model


def open_source(kind):
    if CONFIG.mode == "replay":
        return VideoFileSource({"front": CONFIG.front_video,
                                "rear": CONFIG.rear_video,
                                "driver": CONFIG.driver_video}[kind])
    if kind == "front":
        return PiCameraSource(CONFIG.front_picam_index)
    if kind == "rear":
        return UsbCameraSource(CONFIG.rear_usb_index)
    return UsbCameraSource(CONFIG.driver_usb_index)


class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    status = pyqtSignal(object)          # pipeline-specific status (hazard flag / warnings dict)

    kind = None

    def __init__(self):
        super().__init__()
        self.running = True
        self.fps = 0.0

    def build_pipeline(self):
        raise NotImplementedError

    def prepare(self, frame):
        return frame

    def run(self):
        source = None
        try:
            source = open_source(self.kind)
            pipeline = self.build_pipeline()
            last, avg_dt = time.time(), None
            while self.running:
                frame = source.read()
                if frame is None:
                    self.msleep(10)
                    continue
                annotated, status = pipeline.process(self.prepare(frame))
                now = time.time()
                # Smooth the frame interval, not the instantaneous rate: averaging rates lets one
                # very short interval (a cheap frame right after a YOLO frame) inflate the FPS.
                dt = now - last
                avg_dt = dt if avg_dt is None else 0.9 * avg_dt + 0.1 * dt
                self.fps = 1.0 / max(avg_dt, 1e-6)
                last = now
                self.frame_ready.emit(annotated)
                self.status.emit(status)
        except Exception as exc:                     # show the error in the panel instead of dying silently
            print(f"[{self.kind}] {exc}")
            self.frame_ready.emit(_error_frame(f"{self.kind}: {exc}"))
        finally:
            if source is not None:
                source.release()

    def stop(self):
        self.running = False
        self.wait()


class FrontThread(CameraThread):
    kind = "front"

    def build_pipeline(self):
        from LaneDetection import FrontPipeline
        return FrontPipeline(load_yolo())

    def prepare(self, frame):
        return cv2.resize(frame, (320, 240))


class RearThread(CameraThread):
    kind = "rear"

    def build_pipeline(self):
        from RearCam import RearPipeline
        return RearPipeline(load_yolo())


class DriverThread(CameraThread):
    kind = "driver"

    def build_pipeline(self):
        from DriverMonitoring import DriverMonitor
        return DriverMonitor()

    def prepare(self, frame):
        return cv2.flip(frame, 1)


def _error_frame(text):
    img = np.full((240, 320, 3), 30, np.uint8)
    for i, line in enumerate([text[j:j + 32] for j in range(0, len(text), 32)][:6]):
        cv2.putText(img, line, (8, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)
    return img
