"""Runtime configuration for DriveSense.

Two modes:
  live   - cameras attached to the Raspberry Pi 5 (Pi Camera via Picamera2, USB cameras via V4L2)
  replay - footage recorded during the in-vehicle test, so the system can be demoed without hardware
"""
import argparse
from dataclasses import dataclass


@dataclass
class Config:
    mode: str = "replay"                       # "live" or "replay"

    # Live sources
    front_picam_index: int = 0                 # Pi Camera 3 on the CSI port
    rear_usb_index: int = 2                    # USB camera 2 (/dev/video2)
    driver_usb_index: int = 0                  # USB camera 1 (/dev/video0)

    # Replay sources (recorded in-car footage, not committed to the repo)
    front_video: str = "videos/front.mp4"
    rear_video: str = "videos/rear.mp4"
    driver_video: str = "videos/driver.mp4"

    # Vehicle telemetry was never wired into the dashboard. When this is False the
    # dashboard shows "not connected" instead of made-up numbers.
    simulate_telemetry: bool = False

    model_path: str = "yolov8n.pt"


CONFIG = Config()


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description="DriveSense real-time driver assistance dashboard")
    p.add_argument("--mode", choices=["live", "replay"], default=CONFIG.mode)
    p.add_argument("--front-video", default=CONFIG.front_video)
    p.add_argument("--rear-video", default=CONFIG.rear_video)
    p.add_argument("--driver-video", default=CONFIG.driver_video)
    p.add_argument("--rear-usb", type=int, default=CONFIG.rear_usb_index)
    p.add_argument("--driver-usb", type=int, default=CONFIG.driver_usb_index)
    p.add_argument("--simulate-telemetry", action="store_true",
                   help="show simulated speed/RPM/temperature (clearly labelled) instead of 'not connected'")
    a = p.parse_args(argv)

    CONFIG.mode = a.mode
    CONFIG.front_video, CONFIG.rear_video, CONFIG.driver_video = a.front_video, a.rear_video, a.driver_video
    CONFIG.rear_usb_index, CONFIG.driver_usb_index = a.rear_usb, a.driver_usb
    CONFIG.simulate_telemetry = a.simulate_telemetry
    return CONFIG
