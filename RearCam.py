"""Rear camera pipeline: YOLOv8n detection of people and vehicles behind the car.

To save CPU, YOLO runs on every 3rd frame and the last result is reused in between.
An object whose box reaches the lower 40% of the frame is treated as close and drawn in red.
"""
import cv2

REAR_CLASSES = [0, 2, 3, 5, 7]   # person, car, motorcycle, bus, truck
DETECT_EVERY_N_FRAMES = 3
YOLO_IMGSZ = 320
YOLO_CONF = 0.4
CLOSE_MIN_Y = 0.6
DISPLAY_SIZE = (480, 360)


class RearPipeline:
    def __init__(self, model):
        self.model = model
        self.frame_counter = 0
        self.last_results = None

    def process(self, frame):
        display = cv2.resize(frame, DISPLAY_SIZE)
        self.frame_counter += 1
        if self.frame_counter % DETECT_EVERY_N_FRAMES == 0 or self.last_results is None:
            self.last_results = self.model(display, imgsz=YOLO_IMGSZ, conf=YOLO_CONF,
                                           classes=REAR_CLASSES, verbose=False)[0]

        h = display.shape[0]
        close_object = False
        for box in self.last_results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            is_person = int(box.cls[0]) == 0
            color = (0, 0, 255) if is_person else (0, 140, 255)
            if y2 > h * CLOSE_MIN_Y:
                close_object = True
                color = (0, 0, 255)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
            cv2.putText(display, "Person" if is_person else "Vehicle", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Darkened header strip for the "REAR VIEW" label drawn by the dashboard
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (display.shape[1], 70), (10, 10, 30), -1)
        cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
        return display, close_object
