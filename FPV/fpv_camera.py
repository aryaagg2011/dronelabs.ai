#!/usr/bin/env python3
"""
fpv_camera.py - OAK-D Lite colour camera as a drone's-eye view while you fly manually.

Shows the colour camera in a window. Run it through remote_view.py to watch it in
the browser on your laptop/phone while you fly with the RC:

    python3 remote_view.py fpv_camera.py                 # watch live
    python3 remote_view.py fpv_camera.py --record        # watch live + save video
    python3 fpv_camera.py --no-display --record          # just record, no live view

It never talks to the Pixhawk - it only reads the camera.

KEYS (click the browser page first):  r = start/stop recording   q / Esc = quit

NOTES
  * Fly by line of sight. The browser picture runs a few hundred ms behind and can
    freeze on weak Wi-Fi - use it to watch and record, not to steer by.
  * Only one program can use the OAK-D at a time: stop obstacle_stop_v2 first.
  * Recordings go to logs/ next to this script, without the on-screen text, split
    into 1-minute files (fpv_<date>_<time>_part01.mp4, part02 ...). If the power is cut,
    only the file being written is lost.

Requires: python3 -m pip install -U depthai opencv-python numpy
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
SIZE = (960, 540)        # picture size (width, height). 640x360 for weak Wi-Fi
FPS = 30                 # camera frames per second (also the recording rate)
SEGMENT_S = 60           # start a new recording file every this many seconds
NO_SIGNAL_S = 1.5        # no frame for this long -> "NO SIGNAL" on screen
WINDOW = "OAK-D FPV  (r = record, q = quit)"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- camera
def oak_color_frames(size, fps, focus: Optional[int]) -> Iterator[Optional[np.ndarray]]:
    """Yield BGR frames from the OAK-D colour camera; yields None while waiting."""
    import depthai as dai
    if int(dai.__version__.split(".")[0]) < 3:
        raise RuntimeError("needs DepthAI v3: python3 -m pip install -U depthai")
    with dai.Pipeline() as pipeline:
        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        if focus is not None:
            cam.initialControl.setManualFocus(int(focus))      # stop focus hunting from vibration
        q = cam.requestOutput(size, dai.ImgFrame.Type.BGR888i, fps=fps) \
               .createOutputQueue(maxSize=1, blocking=False)
        pipeline.start()
        log(f"Colour camera running {size[0]}x{size[1]} @ {fps} fps"
            + (f", focus locked at {focus}" if focus is not None else ", autofocus"))
        while pipeline.isRunning():
            msg = q.tryGet()
            yield None if msg is None else msg.getCvFrame()
            if msg is None:
                time.sleep(0.003)


# ---------------------------------------------------------------- recording
class Recorder:
    """Writes the video in SEGMENT_S-long files, so a power cut only loses the last one."""

    def __init__(self, fps: float):
        self.fps = fps
        self.writer = None
        self.path = ""
        self.frames = 0            # frames in the whole recording
        self.t0 = 0.0              # start of the whole recording
        self.seg_t0 = 0.0
        self.part = 0
        self.stamp = ""
        self.size = None

    @property
    def on(self) -> bool:
        return self.writer is not None

    def _open_part(self) -> bool:
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(folder, exist_ok=True)
        self.part += 1
        self.path = os.path.join(folder, f"fpv_{self.stamp}_part{self.part:02d}.mp4")
        w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not w.isOpened():
            log(f"Could not open {self.path} for recording (disk full?)")
            self.writer = None
            return False
        self.writer, self.seg_t0 = w, time.monotonic()
        return True

    def start(self, frame_size):
        self.stamp = time.strftime('%Y%m%d_%H%M%S')
        self.size, self.part, self.frames = frame_size, 0, 0
        if self._open_part():
            self.t0 = time.monotonic()
            log(f"RECORDING -> {self.path}")

    def write(self, frame):
        if self.writer is None:
            return
        if time.monotonic() - self.seg_t0 >= SEGMENT_S:
            self.writer.release()
            log(f"   saved {os.path.basename(self.path)}")
            if not self._open_part():
                return
        self.writer.write(frame)
        self.frames += 1

    def stop(self):
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        log(f"Recording saved: {self.part} file(s) fpv_{self.stamp}_part*.mp4 in logs/  "
            f"({self.frames} frames, {time.monotonic() - self.t0:.0f} s)")


# ---------------------------------------------------------------- overlay
def put_text(img, text, org, scale=0.6, thickness=2, color=(255, 255, 255)):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 3)
    cv2.putText(img, text, org, FONT, scale, color, thickness)


def overlay(frame, rec: Recorder, fps_now: float, no_signal_s: float):
    img = frame.copy()                       # recording stays clean
    h, w = img.shape[:2]
    put_text(img, f"FPV  {time.strftime('%H:%M:%S')}  {fps_now:4.1f} fps", (10, 28))
    if rec.on:
        if int(time.monotonic() * 2) % 2 == 0:                  # blinking dot
            cv2.circle(img, (w - 140, 20), 9, (0, 0, 255), -1)
        put_text(img, f"REC {time.monotonic() - rec.t0:4.0f}s", (w - 125, 28), color=(80, 80, 255))
    if no_signal_s > NO_SIGNAL_S:
        put_text(img, f"NO SIGNAL ({no_signal_s:.0f} s)", (w // 2 - 150, h // 2), 1.1, 3,
                 (0, 0, 255))
    return img


# ---------------------------------------------------------------- main loop
def run(args, source: Optional[Callable[[], Iterator]] = None) -> int:
    show = (not args.no_display) and bool(os.environ.get("DISPLAY"))
    if not show and not args.record:
        log("No display and no --record: nothing to do. Run it through remote_view.py, "
            "or add --record.")
        return 2
    if not show:
        log("No live view - recording only. Ctrl+C to stop.")

    def on_term(signum, _frame):           # kill / shutdown: finish the file properly
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_term)
    except (ValueError, OSError):
        pass

    size = tuple(args.size)
    try:
        frames = source() if source else oak_color_frames(size, args.fps, args.focus)
    except Exception as e:
        log(f"Camera error: {e}")
        return 1
    rec = Recorder(args.fps)
    last = None
    last_t = time.monotonic()
    fps_now = 0.0
    want_record = args.record
    blank = np.zeros((size[1], size[0], 3), np.uint8)
    last_print = 0.0
    try:
        for frame in frames:
            now = time.monotonic()
            if frame is not None:
                if last is not None:
                    dt = now - last_t
                    if dt > 0:
                        fps_now = 0.9 * fps_now + 0.1 / dt
                last, last_t = frame, now
                if want_record and not rec.on:
                    rec.start((frame.shape[1], frame.shape[0]))
                    if not rec.on:
                        want_record = False
                rec.write(frame)
            if show:
                if frame is not None or now - last_t > 0.2:     # redraw new frames / no-signal
                    base = last if last is not None else blank
                    cv2.imshow(WINDOW, overlay(base, rec, fps_now, now - last_t))
                k = cv2.waitKey(1)
                k = -1 if k is None else k & 0xFF
                if k in (ord("q"), 27):
                    log("Quit")
                    break
                if k == ord("r"):
                    want_record = not rec.on
                    if not want_record:
                        rec.stop()
            elif now - last_print > 2.0:
                last_print = now
                state = f"REC {rec.frames} frames" if rec.on else "not recording"
                print(f"   {fps_now:4.1f} fps | {state}"
                      + (f" | NO SIGNAL {now - last_t:.0f} s" if now - last_t > NO_SIGNAL_S else ""),
                      flush=True)
            if frame is None and now - last_t > 0.2:
                time.sleep(0.01)
    except KeyboardInterrupt:
        log("Stopping")
    except RuntimeError as e:
        msg = str(e)
        if "X_LINK" in msg or "device" in msg.lower():
            log(f"Camera error: {msg}\n   Is another script (obstacle_stop_v2...) using the "
                f"camera? Is it plugged into a USB 3 port?")
        else:
            log(f"Error: {msg}")
        return 1
    finally:
        rec.stop()
        if show:
            cv2.destroyAllWindows()
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="OAK-D Lite colour camera FPV view / recorder.")
    p.add_argument("--record", action="store_true", help="start recording right away")
    p.add_argument("--size", type=int, nargs=2, default=list(SIZE), metavar=("W", "H"),
                   help=f"picture size, default {SIZE[0]} {SIZE[1]} (try 640 360 on weak Wi-Fi)")
    p.add_argument("--fps", type=int, default=FPS, help=f"camera frame rate, default {FPS}")
    p.add_argument("--focus", type=int, default=None, metavar="0-255",
                   help="lock focus (e.g. 130) instead of autofocus; stops vibration focus-hunting")
    p.add_argument("--no-display", action="store_true", help="no live view (use with --record)")
    a = p.parse_args(argv)
    if not (160 <= a.size[0] <= 1920 and 120 <= a.size[1] <= 1080):
        p.error("--size must be between 160x120 and 1920x1080")
    if not 1 <= a.fps <= 60:
        p.error("--fps must be 1-60")
    if a.focus is not None and not 0 <= a.focus <= 255:
        p.error("--focus must be 0-255")
    return a


if __name__ == "__main__":
    sys.exit(run(parse_args()))