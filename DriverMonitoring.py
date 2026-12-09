"""Driver monitoring pipeline using MediaPipe Holistic (face mesh + body pose).

Signals
  Gaze / looking away  nose offset from the midpoint of the eye corners (yaw) and the nose-to-chin
                       line angle (head tilt). Looking away for > 3 s raises a distraction warning.
  Face not visible     if no face is found for > 3 s (e.g. head fully turned), that is also a
                       distraction warning. The original code only showed "NO FACE" and never alerted.
  Blinks / eyes closed Eye Aspect Ratio (EAR) from six landmarks per eye. EAR < 0.225 = closed.
                       Eyes closed > 2 s, or < 8 blinks/min after the first minute, count as drowsiness.
  Head nodding         chin far below the nose for ~45 consecutive frames.
  Hands on wheel       a wrist landmark in the lower part of the frame; none for > 4 s raises a warning.

NOTE: the yaw (28 px) and nodding (185 px) thresholds are in pixels, so they depend on camera
resolution and how far the driver sits from the camera (see README, "Known limitations").
"""
import math
import time

import cv2
import mediapipe as mp
import numpy as np

EAR_CLOSED = 0.225
EYES_CLOSED_ALERT_S = 2.0
LOOK_AWAY_ALERT_S = 3.0
FACE_LOST_ALERT_S = 3.0
HANDS_OFF_ALERT_S = 4.0
MIN_BLINKS_PER_MIN = 8
YAW_OFFSET_PX = 28
TILT_MAX_DEG = 10
NOD_CHIN_NOSE_PX = 185
NOD_FRAMES = 45
WHEEL_ZONE_MIN_Y = 0.55
# 0 = lite pose model (fastest; MediaPipe downloads it on first run), 1 = full (bundled)
POSE_MODEL_COMPLEXITY = 0

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]
NOSE, CHIN, LEFT_EYE_CORNER, RIGHT_EYE_CORNER = 1, 152, 33, 263
WRISTS = [15, 16]


def eye_aspect_ratio(pts, w, h):
    p = [np.array([pt.x * w, pt.y * h]) for pt in pts]
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])
    return vertical / (2.0 * horizontal) if horizontal > 0 else 1.0


def is_looking_straight(lm, frame, w, h):
    nose = (int(lm[NOSE].x * w), int(lm[NOSE].y * h))
    left = (int(lm[LEFT_EYE_CORNER].x * w), int(lm[LEFT_EYE_CORNER].y * h))
    right = (int(lm[RIGHT_EYE_CORNER].x * w), int(lm[RIGHT_EYE_CORNER].y * h))
    eye_mid_x = (left[0] + right[0]) / 2
    yaw_offset = abs(nose[0] - eye_mid_x)

    # Angle of the nose->chin line from vertical: head tilted sideways (roll)
    dx = (lm[CHIN].x - lm[NOSE].x) * w
    dy = (lm[CHIN].y - lm[NOSE].y) * h
    head_tilt_deg = math.degrees(math.atan2(dx, dy))

    cv2.circle(frame, nose, 6, (0, 255, 255), -1)
    cv2.circle(frame, left, 6, (0, 255, 0), -1)
    cv2.circle(frame, right, 6, (0, 255, 0), -1)
    cv2.line(frame, nose, (int(eye_mid_x), nose[1]), (255, 150, 150), 3)
    return yaw_offset < YAW_OFFSET_PX and abs(head_tilt_deg) < TILT_MAX_DEG


class DriverMonitor:
    def __init__(self):
        self.holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=POSE_MODEL_COMPLEXITY, refine_face_landmarks=False,
            enable_segmentation=False, min_detection_confidence=0.6, min_tracking_confidence=0.6)
        now = time.time()
        self.start_time = now
        self.looking_away_start = None
        self.face_lost_start = None
        self.eyes_closed_start = None
        self.was_closed = False
        self.last_blink_time = 0.0
        self.blink_times = []
        self.last_hand_time = now
        self.head_down_frames = 0
        self.warnings = {}

    def _reset(self):
        self.warnings = {k: False for k in (
            "distraction", "face_not_visible", "drowsy", "eyes_closed_long",
            "low_blink_rate", "head_nodding", "hands_off_wheel")}

    def process(self, frame):
        h, w = frame.shape[:2]
        results = self.holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self._reset()
        now = time.time()
        self.blink_times = [t for t in self.blink_times if now - t < 60]

        if results.face_landmarks:
            self.face_lost_start = None
            lm = results.face_landmarks.landmark
            self._gaze(lm, frame, w, h, now)
            self._eyes(lm, w, h, now)
            self._hands(results.pose_landmarks, frame, w, h, now)
            self._nodding(lm, h)
            if now - self.start_time > 60 and len(self.blink_times) < MIN_BLINKS_PER_MIN:
                self.warnings["low_blink_rate"] = True
            cv2.putText(frame, f"Blinks/min: {len(self.blink_times)}", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        else:
            # No face usually means the head is turned well away from the road.
            if self.face_lost_start is None:
                self.face_lost_start = now
            elif now - self.face_lost_start > FACE_LOST_ALERT_S:
                self.warnings["face_not_visible"] = True
                self.warnings["distraction"] = True
            cv2.putText(frame, "NO FACE", (100, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 255), 6)

        if any(self.warnings[k] for k in ("eyes_closed_long", "low_blink_rate", "head_nodding")):
            self.warnings["drowsy"] = True
        self._draw_status(frame)
        return frame, dict(self.warnings)

    def _gaze(self, lm, frame, w, h, now):
        straight = is_looking_straight(lm, frame, w, h)
        cv2.putText(frame, "LOOKING STRAIGHT" if straight else "LOOKING AWAY", (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0) if straight else (0, 0, 255), 4)
        if straight:
            self.looking_away_start = None
        elif self.looking_away_start is None:
            self.looking_away_start = now
        elif now - self.looking_away_start > LOOK_AWAY_ALERT_S:
            self.warnings["distraction"] = True

    def _eyes(self, lm, w, h, now):
        ear = (eye_aspect_ratio([lm[i] for i in LEFT_EYE], w, h) +
               eye_aspect_ratio([lm[i] for i in RIGHT_EYE], w, h)) / 2
        closed = ear < EAR_CLOSED
        if closed and not self.was_closed:
            self.eyes_closed_start = now
        elif not closed and self.was_closed and now - self.last_blink_time > 0.3:
            self.blink_times.append(now)
            self.last_blink_time = now
        self.was_closed = closed
        if closed and self.eyes_closed_start and now - self.eyes_closed_start > EYES_CLOSED_ALERT_S:
            self.warnings["eyes_closed_long"] = True

    def _hands(self, pose, frame, w, h, now):
        if not pose:
            return
        hand_seen = False
        for i in WRISTS:
            wrist = pose.landmark[i]
            if wrist.visibility > 0.5 and wrist.y * h > h * WHEEL_ZONE_MIN_Y:
                cv2.circle(frame, (int(wrist.x * w), int(wrist.y * h)), 25, (0, 255, 0), -1)
                hand_seen = True
        if hand_seen:
            self.last_hand_time = now
        elif now - self.last_hand_time > HANDS_OFF_ALERT_S:
            self.warnings["hands_off_wheel"] = True

    def _nodding(self, lm, h):
        if (lm[CHIN].y - lm[NOSE].y) * h > NOD_CHIN_NOSE_PX:
            self.head_down_frames += 1
            if self.head_down_frames > NOD_FRAMES:
                self.warnings["head_nodding"] = True
        else:
            self.head_down_frames = max(0, self.head_down_frames - 6)

    def _draw_status(self, frame):
        active = [k for k, v in self.warnings.items() if v]
        status = "WARNING!" if active else "ATTENTIVE"
        cv2.putText(frame, status, (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 2.5,
                    (0, 0, 255) if active else (0, 255, 0), 7)
        for i, k in enumerate(active):
            cv2.putText(frame, k.upper().replace("_", " "), (10, 240 + 60 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    def close(self):
        self.holistic.close()
