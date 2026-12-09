"""DriveSense dashboard (PyQt5).

Screen 1: front / rear / driver camera panels, each with its own processing thread.
Screen 2: map view plus a live count of hazards and driver warnings.

Run:  python main.py --mode replay      # recorded in-car footage (default)
      python main.py --mode live        # cameras on the Raspberry Pi
"""
import math
import os
import random
import sys
from datetime import datetime

# On Windows, MediaPipe must load its DLLs in the main thread before Qt loads its own,
# or the driver thread fails with "DLL load failed while importing _framework_bindings".
import mediapipe  # noqa: F401

from PyQt5.QtCore import QUrl, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWebEngineWidgets import QWebEngineSettings, QWebEngineView
from PyQt5.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                             QSpacerItem, QStackedWidget, QVBoxLayout, QWidget)

from config import parse_args
from processors import DriverThread, FrontThread, RearThread

THREADS = {}          # kind -> CameraThread, one per camera for the whole app
CONFIG = None


def current_time_str():
    return datetime.now().strftime("%I:%M %p")


def get_thread(kind):
    if kind not in THREADS:
        THREADS[kind] = {"front": FrontThread, "rear": RearThread, "driver": DriverThread}[kind]()
        THREADS[kind].start()
    return THREADS[kind]


class CameraPreview(QWidget):
    LABELS = {"front": ("FRONT", QColor(0, 255, 0)),
              "rear": ("REAR VIEW", QColor(255, 165, 0)),
              "driver": ("DRIVER MONITOR", QColor(34, 197, 94))}

    def __init__(self, kind, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setMinimumSize(250, 220)
        self.setStyleSheet("background:#1A1A1A; border-radius:12px;")
        self.pixmap = QPixmap()
        self.thread = get_thread(kind)
        self.thread.frame_ready.connect(self.update_frame)

    def update_frame(self, frame_bgr):
        h, w, ch = frame_bgr.shape
        img = QImage(frame_bgr.data, w, h, ch * w, QImage.Format_BGR888)
        self.pixmap = QPixmap.fromImage(img).scaled(self.width(), self.height(),
                                                    Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.pixmap.isNull():
            p.fillRect(0, 0, self.width(), self.height(), QColor(25, 25, 28))
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter, "Starting camera...")
            return
        p.drawPixmap(0, 0, self.pixmap)
        label, color = self.LABELS[self.kind]
        mode = "LIVE" if CONFIG.mode == "live" else "REPLAY"
        p.setPen(QPen(color, 3))
        p.setFont(QFont("Arial", 10, QFont.Bold))
        p.drawText(12, 22, f"{label}  ·  {mode}  ·  {self.thread.fps:.1f} FPS")


class EmbeddedCameraView(QWidget):
    """Full-window view of one camera; shares that camera's processing thread."""

    def __init__(self, kind, back_callback):
        super().__init__()
        self.setStyleSheet("background: black;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        top = QFrame()
        top.setFixedHeight(70)
        top.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #111, stop:1 #000);"
                          "border-bottom: 1px solid #333;")
        top_layout = QHBoxLayout(top)
        back_btn = QPushButton("Back to Dashboard")
        back_btn.setFixedSize(300, 52)
        back_btn.setStyleSheet("""
            QPushButton { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #333, stop:1 #222);
                          color: white; font-size: 19px; font-weight: bold;
                          border-radius: 16px; border: 2px solid #555; }
            QPushButton:hover { background: #444; }
            QPushButton:pressed { background: #111; }""")
        back_btn.clicked.connect(back_callback)
        top_layout.addWidget(back_btn, alignment=Qt.AlignCenter)

        self.time_label = QLabel(current_time_str())
        self.time_label.setStyleSheet("color: #aaa; font-size: 20px; font-weight: bold;")
        top_layout.addStretch()
        top_layout.addWidget(self.time_label)
        top_layout.addStretch()
        layout.addWidget(top)

        self.preview = CameraPreview(kind)
        layout.addWidget(self.preview, 1)

        self.clock = QTimer(self)
        self.clock.timeout.connect(lambda: self.time_label.setText(current_time_str()))
        self.clock.start(500)


class Telemetry:
    """Placeholder vehicle data. OBD-II was read separately during testing (ELM327) but never wired
    into this dashboard, so values are either 'not connected' or explicitly labelled simulated."""

    def __init__(self, simulate):
        self.simulate = simulate
        self.speed, self.rpm, self.temp_f = 65.0, 3200.0, 195.0
        self.lat, self.lon, self.heading = 43.6532, -79.3832, 90.0   # map.html's default view

    def step(self):
        if not self.simulate:
            return
        self.speed = max(0.0, self.speed + random.uniform(-1.5, 1.5))
        self.rpm = max(700.0, self.rpm + random.uniform(-200, 200))
        self.temp_f += random.uniform(-1.4, 1.4)
        self.heading += random.uniform(-5, 5)
        self.lat += 0.00005 * math.cos(math.radians(self.heading))
        self.lon += 0.00005 * math.sin(math.radians(self.heading))

    def text(self):
        if not self.simulate:
            return "--", "RPM\n-- (OBD not connected)", "Engine Temp\n-- (OBD not connected)"
        return (f"{self.speed:.0f} km/h (sim)", f"RPM (simulated)\n{self.rpm:.0f}",
                f"Engine Temp (simulated)\n{self.temp_f:.0f}°F")


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DriveSense – AI Dashboard")
        self.setFixedSize(1010, 550)
        self.setStyleSheet("""
            QWidget { background-color: #0B0B0D; color: white; font-family: Arial; }
            QLabel { font-size: 14px; }
            QPushButton { background-color: #1A1A1A; border: 1px solid #2D2D2D; padding: 8px 14px;
                          border-radius: 8px; color: #D0D0D0; }
            QPushButton:hover { background-color: #262626; }""")

        self.telemetry = Telemetry(CONFIG.simulate_telemetry)
        self.front_hazard_events = 0
        self.driver_warning_events = 0
        self._front_hazard = False
        self._driver_warning = False
        self.embedded_view = None

        self.stack = QStackedWidget()
        layout = QVBoxLayout()
        layout.addWidget(self._make_topbar())
        layout.addWidget(self.stack)
        self.screen1, self.screen2 = self._make_screen1(), self._make_screen2()
        self.stack.addWidget(self.screen1)
        self.stack.addWidget(self.screen2)
        self.setLayout(layout)

        get_thread("front").status.connect(self._on_front_status)
        get_thread("driver").status.connect(self._on_driver_status)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(1000)

    # ---- status counters (rising edges only, so one event is not counted every frame) ----
    def _on_front_status(self, hazard):
        if hazard and not self._front_hazard:
            self.front_hazard_events += 1
        self._front_hazard = bool(hazard)

    def _on_driver_status(self, warnings):
        active = bool(warnings) and any(warnings.values())
        if active and not self._driver_warning:
            self.driver_warning_events += 1
        self._driver_warning = active

    # ---- layout ----
    def _make_topbar(self):
        top = QFrame()
        top.setStyleSheet("background-color:#141416; padding:14px; border-bottom:1px solid #222;")
        row = QHBoxLayout()
        self.speed_label = QLabel("--")
        self.speed_label.setStyleSheet("font-size:28px; color:#3B82F6;")
        row.addWidget(self.speed_label)
        row.addSpacerItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        title = QLabel("DriveSense — AI Vision System")
        title.setStyleSheet("font-size:18px; color:#5EA0FF;")
        row.addWidget(title)
        row.addSpacerItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        self.time_label = QLabel(current_time_str())
        self.time_label.setStyleSheet("font-size:16px; color:#aaa; margin-right:20px;")
        row.addWidget(self.time_label)
        self.screen_toggle_btn = QPushButton("Screen 2 →")
        self.screen_toggle_btn.clicked.connect(self._toggle_screen)
        row.addWidget(self.screen_toggle_btn)
        top.setLayout(row)
        return top

    def _make_screen1(self):
        page = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)
        cams = QHBoxLayout()
        for title, kind in (("Front Camera", "front"), ("Rear Camera", "rear"), ("Driver Camera", "driver")):
            cams.addLayout(self._make_cam_block(title, kind))
        layout.addLayout(cams)

        metrics = QHBoxLayout()
        self.rpm_label = QLabel()
        self.temp_label = QLabel()
        for lbl in (self.rpm_label, self.temp_label):
            lbl.setStyleSheet("font-size:14px; color:#bdbdbd;")
        metrics.addWidget(self.rpm_label)
        metrics.addSpacerItem(QSpacerItem(40, 20, QSizePolicy.Expanding, QSizePolicy.Minimum))
        metrics.addWidget(self.temp_label)
        layout.addLayout(metrics)
        page.setLayout(layout)
        return page

    def _make_cam_block(self, title_text, kind):
        block = QVBoxLayout()
        title = QLabel(title_text)
        title.setStyleSheet("font-size:15px; color:#D1D1D1; margin-bottom:6px;")
        block.addWidget(title)
        block.addWidget(CameraPreview(kind))
        btn = QPushButton("Expand")
        btn.setStyleSheet("QPushButton { background-color: #1F1F1F; color: white; font-size: 14px;"
                          " font-weight: bold; padding: 8px; border-radius: 8px; border: 1px solid #333; }"
                          "QPushButton:hover { background-color: #292929; }")
        btn.clicked.connect(lambda checked, k=kind: self._open_fullscreen(k))
        block.addWidget(btn)
        return block

    def _make_screen2(self):
        page = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        self.map_widget = QWebEngineView()
        s = self.map_widget.settings()
        s.setAttribute(QWebEngineSettings.JavascriptEnabled, True)
        s.setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, True)
        self.map_widget.load(QUrl.fromLocalFile(os.path.abspath(os.path.join(os.path.dirname(__file__), "map.html"))))
        self.map_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.map_widget, 3)

        self.trip_label = QLabel()
        self.trip_label.setStyleSheet("color:#ccc; padding:20px; font-size:15px")
        self.trip_label.setAlignment(Qt.AlignTop)
        self.trip_label.setWordWrap(True)
        layout.addWidget(self.trip_label, 1)
        page.setLayout(layout)
        return page

    # ---- updates ----
    def _tick(self):
        self.time_label.setText(current_time_str())
        self.telemetry.step()
        speed, rpm, temp = self.telemetry.text()
        self.speed_label.setText(speed)
        self.rpm_label.setText(rpm)
        self.temp_label.setText(temp)

        position = ("Position: simulated (GPS not integrated)" if self.telemetry.simulate
                    else "Position: GPS not integrated")
        self.trip_label.setText(f"Trip information\n\nForward hazard events: {self.front_hazard_events}\n"
                                f"Driver warning events: {self.driver_warning_events}\n\n{position}")
        if self.telemetry.simulate and self.stack.currentWidget() == self.screen2:
            t = self.telemetry
            self.map_widget.page().runJavaScript(f"updateCarPosition({t.lat}, {t.lon}, {t.heading});")

    def _toggle_screen(self):
        on_first = self.stack.currentWidget() == self.screen1
        self.stack.setCurrentWidget(self.screen2 if on_first else self.screen1)
        self.screen_toggle_btn.setText("← Screen 1" if on_first else "Screen 2 →")

    def _open_fullscreen(self, kind):
        self.setVisible(False)
        self.embedded_view = EmbeddedCameraView(kind, self._close_fullscreen)
        self.embedded_view.setFixedSize(1010, 550)
        self.embedded_view.show()
        self.embedded_view.raise_()

    def _close_fullscreen(self):
        if self.embedded_view:
            self.embedded_view.deleteLater()
            self.embedded_view = None
        self.setVisible(True)
        self.raise_()


def main():
    global CONFIG
    CONFIG = parse_args()
    # opencv-contrib-python (required by MediaPipe) points Qt at its own bundled plugins,
    # which crashes PyQt5 on desktop Linux ("Could not load the Qt platform plugin xcb").
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()

    def cleanup():
        for t in THREADS.values():
            t.stop()

    app.aboutToQuit.connect(cleanup)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
