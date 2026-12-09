"""Front camera pipeline: YOLOv8n object detection + classical (non-ML) lane finding.

Object detection
  Stock YOLOv8n COCO weights, filtered to people, vehicles, traffic lights and stop signs.
  An object is flagged as a hazard when its box reaches the lower part of the frame near the
  centre (i.e. in our driving path), for a red traffic light, or for a stop sign.
  Traffic-light state is read with an HSV colour check on the detected box.

Lane finding (OpenCV, no neural network)
  Sobel gradient + HLS colour threshold -> bird's-eye perspective warp -> sliding-window
  search -> 2nd-order polynomial fit per lane line -> smoothing over the last 8 frames,
  with a lane-width sanity check and fallback to the previous good fit.
"""
from collections import deque

import cv2
import numpy as np

# COCO class ids
PEDESTRIAN = 0
VEHICLES = [2, 3, 5, 7]          # car, motorcycle, bus, truck
TRAFFIC_LIGHT = 9
STOP_SIGN = 11
FRONT_CLASSES = [PEDESTRIAN, *VEHICLES, TRAFFIC_LIGHT, STOP_SIGN]

YOLO_IMGSZ = 480
YOLO_CONF = 0.45

# Hazard zone: box bottom in the lower 40% of the frame and centre within 25% of frame centre
HAZARD_MIN_Y = 0.6
HAZARD_HALF_WIDTH = 0.25

RED_LOW1, RED_HIGH1 = np.array([0, 100, 100]), np.array([10, 255, 255])
RED_LOW2, RED_HIGH2 = np.array([160, 100, 100]), np.array([180, 255, 255])
YELLOW_LOW, YELLOW_HIGH = np.array([20, 100, 100]), np.array([40, 255, 255])
GREEN_LOW, GREEN_HIGH = np.array([40, 100, 100]), np.array([80, 255, 255])
MIN_LIGHT_PIXELS = 60


def detect_traffic_light_color(crop):
    if crop.size == 0:
        return "UNKNOWN", (200, 200, 200)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    r = cv2.countNonZero(cv2.inRange(hsv, RED_LOW1, RED_HIGH1) + cv2.inRange(hsv, RED_LOW2, RED_HIGH2))
    y = cv2.countNonZero(cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH))
    g = cv2.countNonZero(cv2.inRange(hsv, GREEN_LOW, GREEN_HIGH))
    if r > max(y, g, MIN_LIGHT_PIXELS):
        return "RED", (0, 0, 255)
    if y > max(r, g, MIN_LIGHT_PIXELS):
        return "YELLOW", (0, 255, 255)
    if g > MIN_LIGHT_PIXELS:
        return "GREEN", (0, 255, 0)
    return "UNKNOWN", (200, 200, 200)


def detect_objects(model, frame, out):
    """Run YOLO on `frame`, draw boxes on `out`. Returns True if any hazard was found."""
    h, w = frame.shape[:2]
    danger = False
    results = model(frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, classes=FRONT_CLASSES, verbose=False)[0]

    for box in results.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if cls == PEDESTRIAN:
            color = (0, 140, 255)
        elif cls in VEHICLES:
            color = (255, 120, 120)
        elif cls == TRAFFIC_LIGHT:
            state, color = detect_traffic_light_color(frame[max(y1, 0):y2, max(x1, 0):x2])
            if state == "RED":
                danger = True
        elif cls == STOP_SIGN:
            color = (0, 255, 255)
            danger = True
        else:
            continue

        in_path = y2 > h * HAZARD_MIN_Y and abs((x1 + x2) // 2 - w // 2) < w * HAZARD_HALF_WIDTH
        if in_path:
            danger = True
            color = (0, 0, 255)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

    if danger:
        cv2.putText(out, "!", (60, 110), cv2.FONT_HERSHEY_DUPLEX, 2.8, (0, 0, 255), 8)
        cv2.putText(out, "!", (64, 114), cv2.FONT_HERSHEY_DUPLEX, 2.8, (255, 255, 255), 3)
    return danger


# --------------------------- Lane finding ---------------------------
SMOOTHING_FRAMES = 8
NWINDOWS = 9
# NOTE: MARGIN and MINPIX come from a 1280x720 pipeline; the dashboard feeds 320x240 frames.
# They work but are not tuned for this resolution (see README, "Known limitations").
MARGIN = 80
MINPIX = 50
SOBEL_KERNEL = 3
SOBEL_THRESH = (20, 100)
S_THRESH = (170, 255)
L_THRESH = (40, 255)
# Plausible lane width in the warped image, as a fraction of frame width
MIN_LANE_WIDTH_FRAC = 0.16
MAX_LANE_WIDTH_FRAC = 0.94

# Perspective warp: road trapezoid (SRC) -> rectangle (DST), as fractions of width/height
SRC = np.float32([[0.43, 0.65], [0.58, 0.65], [0.1, 0.95], [0.95, 0.95]])
DST = np.float32([[0.2, 0.0], [0.8, 0.0], [0.2, 1.0], [0.8, 1.0]])


def _scaled_binary(values, lo, hi):
    peak = np.max(values)
    scaled = np.uint8(255 * values / peak) if peak != 0 else np.zeros_like(values, dtype=np.uint8)
    return ((scaled >= lo) & (scaled <= hi)).astype(np.uint8)


def combined_threshold(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sobx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=SOBEL_KERNEL)
    soby = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=SOBEL_KERNEL)
    gradx = _scaled_binary(np.absolute(sobx), *SOBEL_THRESH)
    mag = _scaled_binary(np.sqrt(sobx ** 2 + soby ** 2), *SOBEL_THRESH)

    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    l, s = hls[:, :, 1], hls[:, :, 2]
    color = (s >= S_THRESH[0]) & (s <= S_THRESH[1]) & (l >= L_THRESH[0]) & (l <= L_THRESH[1])

    combined = np.zeros_like(gray)
    combined[((gradx == 1) & (mag == 1)) | color] = 255
    return combined


def get_perspective_matrices(img_shape):
    h, w = img_shape[:2]
    src_pts = np.float32([[x * w, y * h] for x, y in SRC])
    dst_pts = np.float32([[x * w, y * h] for x, y in DST])
    return cv2.getPerspectiveTransform(src_pts, dst_pts), cv2.getPerspectiveTransform(dst_pts, src_pts)


def find_lane_pixels_sliding(binary_warped):
    empty = (np.array([]),) * 4
    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2:, :], axis=0)
    midpoint = histogram.shape[0] // 2
    leftx_current = int(np.argmax(histogram[:midpoint]))
    rightx_current = int(np.argmax(histogram[midpoint:]) + midpoint)
    window_height = binary_warped.shape[0] // NWINDOWS
    nonzeroy, nonzerox = binary_warped.nonzero()
    left_inds, right_inds = [], []

    for window in range(NWINDOWS):
        y_low = binary_warped.shape[0] - (window + 1) * window_height
        y_high = binary_warped.shape[0] - window * window_height
        in_rows = (nonzeroy >= y_low) & (nonzeroy < y_high)
        good_left = (in_rows & (nonzerox >= leftx_current - MARGIN) & (nonzerox < leftx_current + MARGIN)).nonzero()[0]
        good_right = (in_rows & (nonzerox >= rightx_current - MARGIN) & (nonzerox < rightx_current + MARGIN)).nonzero()[0]
        left_inds.append(good_left)
        right_inds.append(good_right)
        if len(good_left) > MINPIX:
            leftx_current = int(np.mean(nonzerox[good_left]))
        if len(good_right) > MINPIX:
            rightx_current = int(np.mean(nonzerox[good_right]))

    left_inds, right_inds = np.concatenate(left_inds), np.concatenate(right_inds)
    if left_inds.size == 0 or right_inds.size == 0:
        return empty
    return nonzerox[left_inds], nonzeroy[left_inds], nonzerox[right_inds], nonzeroy[right_inds]


def fit_polynomial(leftx, lefty, rightx, righty):
    if leftx.size == 0 or rightx.size == 0:
        return None, None
    try:
        return np.polyfit(lefty, leftx, 2), np.polyfit(righty, rightx, 2)
    except (np.linalg.LinAlgError, ValueError):
        return None, None


def search_around_poly(binary_warped, left_fit, right_fit):
    nonzeroy, nonzerox = binary_warped.nonzero()
    left_x = np.polyval(left_fit, nonzeroy)
    right_x = np.polyval(right_fit, nonzeroy)
    left = (nonzerox > left_x - MARGIN) & (nonzerox < left_x + MARGIN)
    right = (nonzerox > right_x - MARGIN) & (nonzerox < right_x + MARGIN)
    return nonzerox[left], nonzeroy[left], nonzerox[right], nonzeroy[right]


def lane_fit_is_plausible(left_fit, right_fit, frame_shape):
    """Reject fits whose lane width is implausible. Evaluated over the real frame height
    (the original hard-coded 720 rows, which extrapolated far past a 240-row frame)."""
    if left_fit is None or right_fit is None:
        return False
    h, w = frame_shape[:2]
    ploty = np.linspace(0, h - 1, num=5)
    width = np.mean(np.polyval(right_fit, ploty) - np.polyval(left_fit, ploty))
    return MIN_LANE_WIDTH_FRAC * w < width < MAX_LANE_WIDTH_FRAC * w


def draw_lane(img, left_fit, right_fit, Minv):
    h, w = img.shape[:2]
    ploty = np.linspace(0, h - 1, h)
    leftx = np.polyval(left_fit, ploty).astype(np.int32)
    rightx = np.polyval(right_fit, ploty).astype(np.int32)

    color_warp = np.zeros((h, w, 3), dtype=np.uint8)
    pts = np.vstack([np.column_stack([leftx, ploty]), np.column_stack([rightx, ploty])[::-1]])
    cv2.fillPoly(color_warp, [pts.astype(np.int32)], (0, 255, 0))
    center_x = int((leftx[-1] + rightx[-1]) * 0.5)
    cv2.line(color_warp, (center_x, h - 1), (center_x, int(h * 0.25)), (0, 0, 255), 5)

    return cv2.addWeighted(img, 1, cv2.warpPerspective(color_warp, Minv, (w, h)), 0.3, 0)


class FrontPipeline:
    def __init__(self, model):
        self.model = model
        self.M = self.Minv = None
        self.prev_left = self.prev_right = None
        self.left_fits = deque(maxlen=SMOOTHING_FRAMES)
        self.right_fits = deque(maxlen=SMOOTHING_FRAMES)
        self.lane_found = False

    def find_lanes(self, frame):
        binary = combined_threshold(frame)
        warped = cv2.warpPerspective(binary, self.M, (frame.shape[1], frame.shape[0]), flags=cv2.INTER_LINEAR)

        left_fit, right_fit = fit_polynomial(*find_lane_pixels_sliding(warped))
        if (left_fit is None) and self.prev_left is not None:
            left_fit, right_fit = fit_polynomial(*search_around_poly(warped, self.prev_left, self.prev_right))

        if not lane_fit_is_plausible(left_fit, right_fit, frame.shape):
            if self.prev_left is None:
                return None
            left_fit, right_fit = self.prev_left, self.prev_right

        self.left_fits.append(left_fit)
        self.right_fits.append(right_fit)
        self.prev_left, self.prev_right = left_fit, right_fit
        return np.mean(self.left_fits, axis=0), np.mean(self.right_fits, axis=0)

    def process(self, frame):
        if self.M is None:
            self.M, self.Minv = get_perspective_matrices(frame.shape)

        annotated = frame.copy()
        # Lane thresholding runs on the clean frame. The original ran it on the frame
        # after YOLO boxes were drawn, so box edges leaked into the lane edge mask.
        lanes = self.find_lanes(frame)
        self.lane_found = lanes is not None
        danger = detect_objects(self.model, frame, annotated)
        if lanes is not None:
            annotated = draw_lane(annotated, lanes[0], lanes[1], self.Minv)
        return annotated, danger
