"""Frame sources: Pi Camera (Picamera2), USB camera (OpenCV/V4L2) or a looping video file.

Every source returns BGR numpy frames, so the processing pipelines do not care where frames come from.
"""
import os
import time

import cv2


class FrameSource:
    is_live = False

    def read(self):
        raise NotImplementedError

    def release(self):
        pass


class VideoFileSource(FrameSource):
    """Replays a recorded clip in a loop, paced to roughly the clip's own frame rate."""

    def __init__(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Replay video not found: {path}")
        self.path = path
        self.cap = cv2.VideoCapture(path)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_interval = 1.0 / fps
        self._last = 0.0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:                                   # end of clip: loop instead of spinning forever
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                return None
        # Do not run faster than real time when processing is quicker than the source.
        wait = self.frame_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        return frame

    def release(self):
        self.cap.release()


class UsbCameraSource(FrameSource):
    is_live = True

    def __init__(self, index):
        self.index = index
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open USB camera /dev/video{index}")

    def read(self):
        ok, frame = self.cap.read()
        if not ok:                                   # cable glitch: reopen once and carry on
            self.cap.release()
            self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
            return None
        return frame

    def release(self):
        self.cap.release()


class PiCameraSource(FrameSource):
    is_live = True

    def __init__(self, index=0):
        from picamera2 import Picamera2              # only available on the Pi
        self.cam = Picamera2(index)
        # Picamera2's "RGB888" is stored B,G,R in memory, i.e. what OpenCV expects.
        self.cam.configure(self.cam.create_preview_configuration(main={"format": "RGB888"}))
        self.cam.start()

    def read(self):
        return self.cam.capture_array()

    def release(self):
        self.cam.close()
