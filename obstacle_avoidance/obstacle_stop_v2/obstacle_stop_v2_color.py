#!/usr/bin/env python3
"""
obstacle_stop_v2_color.py - OAK-D Lite depth camera + PX4 (MAVSDK) obstacle-stop test.

COLOUR VERSION: same as obstacle_stop_v2.py, plus the OAK-D Lite's colour camera
shown next to the depth view (side by side in the window / browser page).
The colour picture is for watching only - obstacle detection still uses depth.
    --no-color   depth view only (same as obstacle_stop_v2.py)
    --record     also save the colour video to logs/ (.mp4)

THREE MODES
  selftest  No hardware. Runs the obstacle detector on made-up depth pictures
            and checks the flight settings.
                python3 obstacle_stop_v2_color.py selftest

  bench     Indoors, propellers OFF. Camera only: shows what the detector sees
            and prints what the drone WOULD do (hover -> forward -> STOP).
            NEVER arms or commands the drone. Press r to reset after a stop.
                python3 obstacle_stop_v2_color.py bench
            Add --fc to also READ the Pixhawk (heading, altitude, GPS, mode,
            battery). Turn the drone by hand and compare the heading with a
            phone compass: this is how you check the compass.
                python3 obstacle_stop_v2_color.py bench --fc

  flight    Outdoors, propellers ON, safety pilot holding the RC transmitter.
            Shows the plan and a checklist, then asks you to type FLY.
                python3 obstacle_stop_v2_color.py flight

  With the browser viewer:   python3 remote_view.py obstacle_stop_v2_color.py flight

WHAT FLIGHT MODE DOES
  1. Checks: depth frames, Pixhawk link, position/GPS, RC link, battery.
  2. Records the heading the drone points at on the ground.
  3. Arms and climbs in OFFBOARD mode to TAKEOFF_ALT_M at CLIMB_RATE_M_S.
     (It does not use PX4's Takeoff mode, whose height comes from MIS_TAKEOFF_ALT.)
  4. Hovers, holding that heading, until the camera reports clear space.
  5. Flies forward along that heading at FORWARD_SPEED_M_S, holding height.
  6. STOPS when something is closer than STOP_DIST_M, or a limit is reached.
  7. Holds HOLD_AFTER_STOP_S, then lands with PX4 Land mode.

SAFETY BEHAVIOUR
  * q, SPACE or ESC in the window/page, or Ctrl+C: stop and land.
  * Higher than MAX_ALT_M, outside FENCE_RADIUS_M, heading wrong for too long,
    camera stalled, position lost or battery low for 5 s: stop and land.
  * If the safety pilot changes flight mode on the RC, the script stops sending
    commands at once and leaves the drone to the pilot.
  * A stop is final: after an obstacle stop the drone does not move forward again.
  * Every run writes a CSV log to logs/ next to this script (height, heading,
    mode, what the camera saw) - look at it after a flight.

Requires:  python3 -m pip install -U depthai opencv-python numpy "mavsdk<4"
           (mavsdk 4.x changed its Python API. "mavsdk-grpc" also works.)
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

# =============================================================================
#  FLIGHT LIMITS - change these. Start small and raise one thing at a time.
# =============================================================================
TAKEOFF_ALT_M = 1.2          # hover height above the takeoff spot (m)
MAX_ALT_M = 2.0              # hard ceiling: higher than this -> abort and land (m)
CLIMB_RATE_M_S = 0.4         # climb speed during takeoff (m/s)
FORWARD_SPEED_M_S = 0.3      # forward speed (m/s)
MAX_SPEED_M_S = 0.7          # --speed is refused above this (m/s)
STOP_DIST_M = 1.5            # stop when an obstacle is closer than this (m)
MAX_FORWARD_DIST_M = 4.0     # never fly further forward than this (m)
MAX_FORWARD_TIME_S = 25.0    # ... or for longer than this (s)
FENCE_RADIUS_M = 6.0         # further than this from the takeoff spot -> land (m)
HOVER_SETTLE_S = 3.0         # hover at least this long before moving forward (s)
HOVER_CLEAR_TIMEOUT_S = 12.0 # land if the camera never reports clear space (s)
HOLD_AFTER_STOP_S = 3.0      # hover after the stop, before landing (s)
MAX_YAW_ERROR_DEG = 30.0     # heading off target by more than this ...
YAW_ERROR_GRACE_S = 2.0      # ... for longer than this -> land
MIN_BATTERY_PCT = 50.0       # refuse to arm below this (if a percentage is reported)
LAND_BATTERY_PCT = 30.0      # land if it stays below this in the air ...
LOW_BATTERY_HOLD_S = 5.0     # ... for this long (so a short voltage sag is ignored)
REQUIRE_RC = True            # refuse to fly unless the RC transmitter is connected

# ---- timing and safety plumbing (normally leave alone)
SETPOINT_HZ = 20             # offboard setpoint rate (PX4 needs > 2 Hz)
REACH_ALT_TOLERANCE_M = 0.25 # "at altitude" when within this of TAKEOFF_ALT_M
CLIMB_TIMEOUT_EXTRA_S = 8.0  # extra time allowed to reach altitude
CAMERA_STALE_S = 0.5         # no depth frame for this long -> stop (counts as obstacle)
CAMERA_STALE_LAND_S = 3.0    # no depth frame for this long in the air -> land
TELEMETRY_STALE_S = 1.0      # no position from the Pixhawk for this long -> land
LANDED_TIMEOUT_S = 40.0      # give up waiting for touchdown after this
OFFBOARD_PRESTREAM_S = 1.5   # PX4 wants setpoints for > 1 s before accepting offboard
CARROT_LEAD_M = 0.6          # forward target may run at most this far ahead (m)
HEADING_JUMP_DEG = 10.0      # heading change between two samples that counts as a jump

# =============================================================================
#  OBSTACLE DETECTOR
# =============================================================================
DEPTH_SIZE = (640, 400)      # stereo resolution
EXTENDED_DISPARITY = False   # True: sees closer (~0.2 m instead of ~0.35 m)
ROI_WIDTH = 0.50             # share of image width checked (centred)
ROI_HEIGHT = 0.40            # share of image height checked
ROI_CENTER_Y = 0.50          # vertical centre of the checked area (0 = top)
NEAR_MIN_FRACTION = 0.015    # obstacle if this share of the area is closer than STOP_DIST_M
MIN_VALID_FRACTION = 0.08    # less valid depth than this -> "no data" -> treated as blocked
OBSTACLE_CONFIRM_FRAMES = 2  # consecutive obstacle frames needed to stop
CLEAR_FRAMES_TO_START = 15   # consecutive clear frames needed before moving forward
CAMERA_VFOV_DEG = 50.0       # vertical field of view of the depth image (ground check only)
CAMERA_TILT_DOWN_DEG = 0.0   # if the camera is tilted down on its mount
PITCH_MARGIN_DEG = 6.0       # nose-down pitch allowed for in the ground check
DISPLAY_MAX_MM = 6000
COLOR_SIZE = (640, 360)      # colour picture size (small = less USB / Wi-Fi load)
COLOR_FPS = 15               # colour frames per second (also the recording rate)
COLOR_STALE_S = 1.0          # colour picture older than this -> "COLOUR STALLED" label

WINDOW = "OAK-D obstacle stop v2 colour  (q / space = stop)"
FONT = cv2.FONT_HERSHEY_SIMPLEX
ABORT_KEYS = {ord("q"), 32, 27}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------- config checks
def ground_hit_distance(alt_m: float) -> float:
    """Distance at which the bottom edge of the checked area meets flat ground."""
    f = ROI_CENTER_Y + ROI_HEIGHT / 2 - 0.5          # bottom edge, below centre
    angle = math.degrees(math.atan(2 * f * math.tan(math.radians(CAMERA_VFOV_DEG / 2))))
    angle += CAMERA_TILT_DOWN_DEG + PITCH_MARGIN_DEG
    if angle <= 0:
        return math.inf
    return alt_m / math.tan(math.radians(angle))


def check_settings(alt: float, speed: float, stop_dist: float, fwd_dist: float):
    """Return (errors, warnings). Errors block flight mode."""
    errors, warnings = [], []
    if not 0.5 <= alt <= MAX_ALT_M - 0.5:
        errors.append(f"altitude {alt:.2f} m must be 0.5 .. {MAX_ALT_M - 0.5:.1f} m "
                      f"(MAX_ALT_M - 0.5)")
    if MAX_ALT_M > 5.0:
        errors.append("MAX_ALT_M above 5 m is not allowed for this test")
    if not 0.1 <= speed <= MAX_SPEED_M_S:
        errors.append(f"speed {speed:.2f} m/s must be 0.1 .. {MAX_SPEED_M_S:.1f} m/s")
    # reaction (detection latency + confirm frames + stale window) + braking + margin
    needed = speed * (0.3 + CAMERA_STALE_S) + speed ** 2 / (2 * 1.0) + 0.5
    if stop_dist < needed:
        errors.append(f"stop distance {stop_dist:.2f} m is too short for {speed:.2f} m/s "
                      f"(need at least {needed:.2f} m)")
    if not 0.5 <= fwd_dist <= FENCE_RADIUS_M - 1.0:
        errors.append(f"forward distance {fwd_dist:.1f} m must be 0.5 .. "
                      f"{FENCE_RADIUS_M - 1.0:.1f} m (FENCE_RADIUS_M - 1)")
    g = ground_hit_distance(alt)
    if g < stop_dist * 1.3:
        errors.append(f"at {alt:.2f} m the camera's checked area meets the ground "
                      f"{g:.1f} m ahead - it would 'see' the ground as an obstacle. "
                      f"Fly higher or raise ROI_CENTER_Y / shrink ROI_HEIGHT.")
    elif g > 12:
        warnings.append(f"at {alt:.2f} m the checked area only sees ground beyond {g:.0f} m; "
                        f"in an open field that may read as 'no depth data'.")
    return errors, warnings


# ------------------------------------------------------------- detection
@dataclass
class Detection:
    blocked: bool
    reason: str                      # CLEAR / OBSTACLE / NO DEPTH DATA
    nearest_m: Optional[float]
    near_frac: float                 # share of area closer than the stop distance
    valid_frac: float                # share of area with any depth
    box: Tuple[int, int, int, int]

    def text(self) -> str:
        d = "" if self.nearest_m is None else f" {self.nearest_m:.2f} m"
        return (f"{self.reason}{d}  (near {self.near_frac * 100:.1f}%, "
                f"valid {self.valid_frac * 100:.0f}%)")


_KERNEL = np.ones((3, 3), np.uint8)


def roi_box(h: int, w: int) -> Tuple[int, int, int, int]:
    x0 = max(0, int(w * (0.5 - ROI_WIDTH / 2)))
    x1 = min(w, int(w * (0.5 + ROI_WIDTH / 2)))
    y0 = max(0, int(h * (ROI_CENTER_Y - ROI_HEIGHT / 2)))
    y1 = min(h, int(h * (ROI_CENTER_Y + ROI_HEIGHT / 2)))
    return x0, y0, x1, y1


def analyze_depth(depth_mm: np.ndarray, stop_dist_m: float) -> Detection:
    """depth_mm: uint16 millimetres, 0 = no depth.

    Obstacle = enough pixels CLOSER than the stop distance (after removing
    single-pixel speckle). Counting near pixels, instead of taking a percentile
    of all pixels, means a thin pole or a small object still triggers a stop.
    """
    h, w = depth_mm.shape[:2]
    box = roi_box(h, w)
    x0, y0, x1, y1 = box
    roi = depth_mm[y0:y1, x0:x1]
    n = max(roi.size, 1)
    valid = roi > 0
    valid_count = int(np.count_nonzero(valid))
    valid_frac = valid_count / n

    near = (valid & (roi < stop_dist_m * 1000.0)).astype(np.uint8)
    near = cv2.erode(near, _KERNEL)
    near_count = int(np.count_nonzero(near))
    near_frac = near_count / n

    if near_frac >= NEAR_MIN_FRACTION:
        dist = float(np.median(roi[near > 0])) / 1000.0
        return Detection(True, "OBSTACLE", dist, near_frac, valid_frac, box)
    if valid_frac < MIN_VALID_FRACTION:
        return Detection(True, "NO DEPTH DATA", None, near_frac, valid_frac, box)
    nearest = float(np.percentile(roi[valid], 2)) / 1000.0
    return Detection(False, "CLEAR", nearest, near_frac, valid_frac, box)


# ------------------------------------------------------------- camera
def oak_depth_frames(stop: threading.Event, color: bool = True) -> Iterator:
    """Yield (depth, colour) from the OAK-D Lite.
    depth: uint16 mm. colour: latest BGR frame, or None (colour off or not ready).
    If the colour camera fails to start, depth keeps running without it."""
    import depthai as dai
    if int(dai.__version__.split(".")[0]) < 3:
        raise RuntimeError("needs DepthAI v3: python3 -m pip install -U depthai")
    with dai.Pipeline() as pipeline:
        left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        stereo = pipeline.create(dai.node.StereoDepth).build(
            left.requestOutput(DEPTH_SIZE),
            right.requestOutput(DEPTH_SIZE),
            presetMode=dai.node.StereoDepth.PresetMode.ROBOTICS,
        )
        if EXTENDED_DISPARITY:
            try:
                stereo.setExtendedDisparity(True)
            except Exception as e:
                log(f"(extended disparity not available: {e})")
        q = stereo.depth.createOutputQueue(maxSize=1, blocking=False)
        cq = None
        if color:
            try:
                rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
                cq = rgb.requestOutput(COLOR_SIZE, dai.ImgFrame.Type.BGR888i,
                                       fps=COLOR_FPS).createOutputQueue(maxSize=1, blocking=False)
            except Exception as e:
                cq = None
                log(f"(colour camera not available: {e} - depth only)")
        pipeline.start()
        log("Depth pipeline running" + (" + colour camera" if cq else ""))
        latest_color = None
        while not stop.is_set() and pipeline.isRunning():
            if cq is not None:
                cmsg = cq.tryGet()
                if cmsg is not None:
                    latest_color = cmsg.getCvFrame()
            msg = q.tryGet()
            if msg is None:
                time.sleep(0.005)
                continue
            yield msg.getFrame(), latest_color


def oak_source(color: bool):
    return lambda stop: oak_depth_frames(stop, color=color)


@dataclass
class PerceptionSnapshot:
    det: Optional[Detection]
    frame: Optional[np.ndarray]
    age_s: float                     # seconds since the last frame (inf = never)
    seq: int
    blocked_streak: int
    clear_streak: int
    fps: float
    error: Optional[str]
    color: Optional[np.ndarray] = None
    color_age_s: float = math.inf

    @property
    def stale(self) -> bool:
        return self.age_s > CAMERA_STALE_S

    def text(self) -> str:
        if self.error and self.stale:
            return f"CAMERA ERROR: {self.error}"
        if self.det is None:
            return "waiting for first depth frame"
        if self.stale:
            return f"CAMERA STALLED ({self.age_s:.1f} s without a frame)"
        return self.det.text()


class Perception:
    """Runs the depth camera in its own thread, so a busy event loop can't
    freeze the camera and a slow camera can't freeze the flight control."""

    def __init__(self, stop_dist_m: float,
                 source: Callable[[threading.Event], Iterator] = oak_depth_frames,
                 record_path: Optional[str] = None):
        self.stop_dist_m = stop_dist_m
        self.record_path = record_path
        self._writer = None
        self._color = None
        self._color_t = 0.0
        self._source = source
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._det: Optional[Detection] = None
        self._frame = None
        self._t = 0.0
        self._seq = 0
        self._blocked = 0
        self._clear = 0
        self._fps = 0.0
        self._error: Optional[str] = None
        self._thread = threading.Thread(target=self._run, name="depth", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3.0)
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            log(f"Colour video saved: {self.record_path}")

    def _record(self, frame):
        """Write a colour frame to the video file (camera thread). Never raises."""
        if not self.record_path:
            return
        try:
            if self._writer is None:
                h, w = frame.shape[:2]
                self._writer = cv2.VideoWriter(self.record_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                               float(COLOR_FPS), (w, h))
                if not self._writer.isOpened():
                    log(f"(could not open {self.record_path} for recording)")
                    self.record_path = None
                    self._writer = None
                    return
                log(f"Recording colour video to {self.record_path}")
            self._writer.write(frame)
        except Exception as e:
            log(f"(recording stopped: {e})")
            self.record_path = None

    def _run(self):
        try:
            for item in self._source(self._stop):
                if self._stop.is_set():
                    break
                depth, color = item if isinstance(item, tuple) else (item, None)
                det = analyze_depth(depth, self.stop_dist_m)
                now = time.monotonic()
                new_color = color is not None and color is not self._color
                if new_color:
                    self._record(color)
                with self._lock:
                    if new_color:
                        self._color, self._color_t = color, now
                    if self._t:
                        dt = now - self._t
                        if dt > 0:
                            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt)
                    self._det, self._frame, self._t = det, depth, now
                    self._seq += 1
                    if det.blocked:
                        self._blocked += 1
                        self._clear = 0
                    else:
                        self._clear += 1
                        self._blocked = 0
        except Exception as e:  # camera unplugged / not found
            with self._lock:
                self._error = f"{type(e).__name__}: {e}"
            log(f"DEPTH ERROR: {e}  (no frames -> treated as blocked)")

    def snapshot(self) -> PerceptionSnapshot:
        with self._lock:
            age = (time.monotonic() - self._t) if self._t else math.inf
            cage = (time.monotonic() - self._color_t) if self._color_t else math.inf
            return PerceptionSnapshot(self._det, self._frame, age, self._seq,
                                      self._blocked, self._clear, self._fps, self._error,
                                      self._color, cage)


# ------------------------------------------------------------- display
class Ui:
    def __init__(self):
        self.flight_text = "STARTING"
        self.fc_text = ""
        self.closed = False


def put_text(img, text, org, scale, thickness=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 3)
    cv2.putText(img, text, org, FONT, scale, (255, 255, 255), thickness)


def draw_view(snap: PerceptionSnapshot, ui: Ui, stop_dist_m: float) -> np.ndarray:
    depth = snap.frame
    scaled = np.clip(depth, 0, DISPLAY_MAX_MM).astype(np.float32) / DISPLAY_MAX_MM
    img = cv2.applyColorMap((255 - scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[depth == 0] = 0
    det = snap.det
    x0, y0, x1, y1 = det.box
    # pixels closer than the stop distance inside the box -> magenta
    roi = depth[y0:y1, x0:x1]
    near = (roi > 0) & (roi < stop_dist_m * 1000)
    img[y0:y1, x0:x1][near] = (255, 0, 255)

    blocked = det.blocked or snap.stale
    color = (0, 0, 255) if blocked else (0, 170, 0)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 3)
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), color, -1)
    put_text(img, ("STOP: " if blocked else "") + snap.text(), (8, 28), 0.6, 2)
    put_text(img, ui.flight_text[:60], (8, img.shape[0] - 38), 0.6, 2)
    if ui.fc_text:
        put_text(img, ui.fc_text[:70], (8, img.shape[0] - 12), 0.5, 1)
    if snap.color is None:
        return img
    return np.hstack([color_panel(snap, img.shape[0], color), img])


def color_panel(snap: PerceptionSnapshot, height: int, bar_color) -> np.ndarray:
    """Colour picture scaled to the depth view's height, with a status bar.
    View only: the stop box is NOT drawn here because the colour camera sees a
    wider area than the depth camera, so a box would be in the wrong place."""
    c = snap.color
    w = int(round(c.shape[1] * height / c.shape[0]))
    panel = cv2.resize(c, (w, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(panel, (0, 0), (w, 40), bar_color, -1)
    put_text(panel, "COLOUR (view only)", (8, 28), 0.6, 2)
    if snap.color_age_s > COLOR_STALE_S:
        put_text(panel, f"COLOUR STALLED ({min(snap.color_age_s, 99):.0f} s)",
                 (8, height // 2), 0.8, 2)
    cv2.line(panel, (w - 1, 0), (w - 1, height), (255, 255, 255), 2)
    return panel


async def ui_loop(perc: Perception, ui: Ui, show: bool, stop_dist_m: float,
                  on_key: Callable[[int], None]):
    """Draws the window (or prints status) and reads keys. Runs on the main
    thread's event loop because OpenCV windows must live there."""
    last_seq, last_print = -1, 0.0
    try:
        while not ui.closed:
            snap = perc.snapshot()
            if show:
                if snap.seq != last_seq and snap.frame is not None and snap.det is not None:
                    last_seq = snap.seq
                    cv2.imshow(WINDOW, draw_view(snap, ui, stop_dist_m))
                k = cv2.waitKey(1)
                if k is not None and k != -1 and (k & 0xFF) != 255:
                    on_key(k & 0xFF)
            elif time.monotonic() - last_print > 0.5:
                last_print = time.monotonic()
                print(f"   cam: {snap.text():<52} | {ui.flight_text} {ui.fc_text}", flush=True)
            await asyncio.sleep(0.03)
    finally:
        if show:
            cv2.destroyAllWindows()


# ------------------------------------------------------------- Pixhawk link
def import_mavsdk():
    """MAVSDK-Python changed API in v4. This script uses the gRPC API
    (mavsdk < 4, or the same code renamed 'mavsdk_grpc')."""
    errors = []
    for name in ("mavsdk", "mavsdk_grpc"):
        try:
            mod = __import__(name)
            off = __import__(f"{name}.offboard", fromlist=["x"])
            return mod.System, off.PositionNedYaw, off.VelocityNedYaw
        except Exception as e:
            errors.append(f"{name}: {e}")
    raise RuntimeError("Could not load the MAVSDK gRPC API. Install it with\n"
                       "    python3 -m pip install \"mavsdk<4\"\n"
                       "(or: pip install mavsdk-grpc)\nDetails: " + " | ".join(errors))


class Telem:
    def __init__(self):
        self.n = self.e = self.d = 0.0
        self.pos_t = 0.0
        self.heading = math.nan
        self.heading_t = 0.0
        self.mode = "UNKNOWN"
        self.in_air = False
        self.armed = False
        self.health = None
        self.battery_pct: Optional[float] = None
        self.battery_v: Optional[float] = None
        self.battery_id: Optional[int] = None    # lowest id seen = main battery
        self.rc_ok = False
        self.heading_jumps: List[Tuple[float, float]] = []   # (time, jump deg)


class FcLink:
    """Talks to the Pixhawk. `drone` can be injected for testing."""

    def __init__(self, address: str, drone=None):
        System, self.PositionNedYaw, self.VelocityNedYaw = import_mavsdk()
        self.address = address
        self.drone = drone if drone is not None else System()
        self.t = Telem()
        self._tasks: List[asyncio.Task] = []

    async def connect(self, timeout=20.0):
        log(f"Connecting to the flight controller at {self.address} ...")
        await self.drone.connect(system_address=self.address)

        async def wait():
            async for s in self.drone.core.connection_state():
                if s.is_connected:
                    return
        try:
            await asyncio.wait_for(wait(), timeout)
        except asyncio.TimeoutError:
            raise RuntimeError("No heartbeat from the Pixhawk (check cable, port, baud).")
        log("Flight controller connected")

    def start_streams(self):
        tel = self.drone.telemetry
        t = self.t

        def on_pos(p):
            t.n, t.e, t.d = p.position.north_m, p.position.east_m, p.position.down_m
            t.pos_t = time.monotonic()

        def on_heading(h):
            now = time.monotonic()
            new = float(h.heading_deg)
            if not math.isnan(t.heading) and now - t.heading_t < 0.5:
                jump = abs(wrap180(new - t.heading))
                if jump >= HEADING_JUMP_DEG:
                    t.heading_jumps.append((now, jump))
                    log(f"HEADING JUMP {jump:.0f} deg in {1000 * (now - t.heading_t):.0f} ms "
                        f"({t.heading:.0f} -> {new:.0f}). Usually the compass/estimator "
                        f"re-aligning - see the compass notes.")
            t.heading, t.heading_t = new, now

        def on_mode(m):
            t.mode = getattr(m, "name", str(m))

        def on_battery(b):
            # PX4 numbers batteries from 0; ignore everything but the main one
            bid = getattr(b, "id", 0)
            if t.battery_id is not None and bid > t.battery_id:
                return
            t.battery_id = bid
            v = getattr(b, "voltage_v", None)
            t.battery_v = float(v) if v is not None and v > 0 else None   # NaN > 0 is False
            p = b.remaining_percent
            if p is None or (isinstance(p, float) and math.isnan(p)):
                t.battery_pct = None
            else:
                t.battery_pct = float(p) * (100.0 if p <= 1.0 else 1.0)

        def on_in_air(v):
            t.in_air = bool(v)

        def on_armed(v):
            t.armed = bool(v)

        def on_health(h):
            t.health = h

        def on_rc(r):
            t.rc_ok = bool(r.is_available)

        streams = [(tel.position_velocity_ned, on_pos), (tel.heading, on_heading),
                   (tel.flight_mode, on_mode), (tel.in_air, on_in_air), (tel.armed, on_armed),
                   (tel.health, on_health), (tel.battery, on_battery), (tel.rc_status, on_rc)]
        for gen_fn, handler in streams:
            self._tasks.append(asyncio.create_task(self._watch(gen_fn, handler)))

    async def set_rates(self):
        for name, hz in (("set_rate_position_velocity_ned", 20.0), ("set_rate_position", 10.0),
                         ("set_rate_battery", 2.0)):
            try:
                await getattr(self.drone.telemetry, name)(hz)
            except Exception as e:
                log(f"(could not set {name}: {e})")

    @staticmethod
    async def _watch(gen_fn, handler):
        try:
            async for x in gen_fn():
                handler(x)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            log(f"(telemetry stream {getattr(gen_fn, '__name__', '?')} ended: {e})")

    async def close(self):
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def fc_text(self) -> str:
        t = self.t
        h = self.t.health
        gps = "?" if h is None else ("OK" if h.is_global_position_ok else "NO")
        bat = "?" if t.battery_pct is None else f"{t.battery_pct:.0f}%"
        return (f"hdg {t.heading:5.1f}  N{t.n:+.2f} E{t.e:+.2f} D{t.d:+.2f}  "
                f"{t.mode}  GPS {gps}  bat {bat}  RC {'OK' if t.rc_ok else 'NO'}")


# ------------------------------------------------------------- CSV log
_RUN_STAMP = time.strftime('%Y%m%d_%H%M%S')


def log_path(tag: str, ext: str) -> str:
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"obstacle_stop_v2_color_{tag}_{_RUN_STAMP}.{ext}")


def make_perception(args, tag: str, depth_source=None) -> "Perception":
    """Camera thread for bench/flight. Test code passes its own depth_source."""
    color = not getattr(args, "no_color", False)
    rec = log_path(tag, "mp4") if (getattr(args, "record", False) and color) else None
    if getattr(args, "record", False) and not color:
        log("--record needs the colour camera - ignoring it because of --no-color")
    return Perception(args.stop_dist, depth_source or oak_source(color), record_path=rec)
class FlightLog:
    COLS = ["t", "phase", "mode", "armed", "in_air", "alt_m", "north_m", "east_m",
            "heading_deg", "yaw_target_deg", "from_home_m", "forward_m", "cam_age_s",
            "cam_reason", "cam_nearest_m", "near_pct", "valid_pct", "battery_pct", "battery_v"]

    def __init__(self, tag: str):
        self.path = log_path(tag, "csv")
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.COLS)
        self._t0 = time.monotonic()

    def row(self, **v):
        v["t"] = f"{time.monotonic() - self._t0:.2f}"
        self._w.writerow([v.get(c, "") for c in self.COLS])

    def close(self):
        self._f.close()


# ------------------------------------------------------------- flight
class Abort(Exception):
    """Stop and land."""


class PilotTookOver(Exception):
    """The safety pilot changed mode: stop commanding immediately."""


class Flight:
    def __init__(self, fc: FcLink, perc: Perception, ui: Ui, abort: asyncio.Event,
                 alt: float, speed: float, stop_dist: float, fwd_dist: float):
        self.fc, self.perc, self.ui, self.abort = fc, perc, ui, abort
        self.alt_target, self.speed, self.stop_dist, self.fwd_dist = alt, speed, stop_dist, fwd_dist
        self.phase = "PREFLIGHT"
        self.home = (0.0, 0.0, 0.0)
        self.yaw0 = 0.0
        self.dir = (1.0, 0.0)
        self.fwd_start = None
        self.offboard_started = False
        self.armed_by_us = False
        self.seen_offboard = False
        self.commanded_exit = False      # True once WE switch the mode (land)
        self._yaw_bad_since: Optional[float] = None
        self._batt_low_since: Optional[float] = None
        self._cam_stale_since: Optional[float] = None
        self.result = ""

    # ---- helpers
    def alt(self) -> float:
        return self.home[2] - self.fc.t.d

    def from_home(self) -> float:
        return math.hypot(self.fc.t.n - self.home[0], self.fc.t.e - self.home[1])

    def forward_progress(self) -> float:
        if self.fwd_start is None:
            return 0.0
        dn, de = self.fc.t.n - self.fwd_start[0], self.fc.t.e - self.fwd_start[1]
        return dn * self.dir[0] + de * self.dir[1]

    def set_phase(self, phase: str, text: Optional[str] = None):
        if phase != self.phase:
            log(f"--- {phase}")
        self.phase = phase
        self.ui.flight_text = text or phase

    async def send(self, n, e, d, vn=0.0, ve=0.0):
        await self.fc.drone.offboard.set_position_velocity_ned(
            self.fc.PositionNedYaw(n, e, d, self.yaw0),
            self.fc.VelocityNedYaw(vn, ve, 0.0, self.yaw0))

    def check(self):
        """Called every control cycle once armed. Raises Abort / PilotTookOver."""
        t, now = self.fc.t, time.monotonic()
        if self.offboard_started and not self.commanded_exit:
            if t.mode == "OFFBOARD":
                self.seen_offboard = True
            elif self.seen_offboard:
                raise PilotTookOver(f"flight mode changed to {t.mode}")
        if self.abort.is_set():
            raise Abort("operator abort (key or Ctrl+C)")
        if now - t.pos_t > TELEMETRY_STALE_S:
            raise Abort("lost position telemetry from the Pixhawk")
        if self.alt() > MAX_ALT_M:
            raise Abort(f"altitude {self.alt():.2f} m is above MAX_ALT_M {MAX_ALT_M:.1f} m")
        if self.from_home() > FENCE_RADIUS_M:
            raise Abort(f"{self.from_home():.1f} m from takeoff, outside FENCE_RADIUS_M")
        if t.in_air and not math.isnan(t.heading):
            if abs(wrap180(t.heading - self.yaw0)) > MAX_YAW_ERROR_DEG:
                self._yaw_bad_since = self._yaw_bad_since or now
                if now - self._yaw_bad_since > YAW_ERROR_GRACE_S:
                    raise Abort(f"heading {t.heading:.0f} deg stayed more than "
                                f"{MAX_YAW_ERROR_DEG:.0f} deg from target {self.yaw0:.0f} deg")
            else:
                self._yaw_bad_since = None
        snap = self.perc.snapshot()
        if t.in_air and snap.stale:
            self._cam_stale_since = self._cam_stale_since or now
            if now - self._cam_stale_since > CAMERA_STALE_LAND_S:
                raise Abort("depth camera stalled")
        else:
            self._cam_stale_since = None
        self.check_battery(now)

    def check_battery(self, now: float):
        """Land only if the charge stays low for LOW_BATTERY_HOLD_S."""
        t = self.fc.t
        if t.battery_pct is None:
            return                  # a missing reading does not restart the timer
        if not t.in_air or t.battery_pct >= LAND_BATTERY_PCT:
            if self._batt_low_since is not None:
                log(f"Battery back to {t.battery_pct:.0f}%")
            self._batt_low_since = None
        elif self._batt_low_since is None:
            self._batt_low_since = now
            log(f"Battery {t.battery_pct:.0f}% is below LAND_BATTERY_PCT - landing if it "
                f"stays there for {LOW_BATTERY_HOLD_S:.0f} s")
        elif now - self._batt_low_since >= LOW_BATTERY_HOLD_S:
            raise Abort(f"battery {t.battery_pct:.0f}% stayed below LAND_BATTERY_PCT "
                        f"for {LOW_BATTERY_HOLD_S:.0f} s")

    # ---- phases
    async def preflight(self):
        self.set_phase("PREFLIGHT", "PREFLIGHT CHECKS")
        t0 = time.monotonic()
        while self.perc.snapshot().det is None:
            if time.monotonic() - t0 > 15:
                raise RuntimeError("No depth frames from the OAK-D after 15 s - not flying.")
            await asyncio.sleep(0.1)
        log("Depth camera OK")

        await self.fc.connect()
        await self.fc.set_rates()
        self.fc.start_streams()
        t = self.fc.t
        deadline = time.monotonic() + 20
        while True:
            h = t.health
            ok = (h is not None and h.is_local_position_ok and h.is_global_position_ok
                  and h.is_home_position_ok and t.pos_t > 0 and not math.isnan(t.heading))
            if ok:
                break
            if time.monotonic() > deadline:
                raise RuntimeError("No position estimate / GPS lock after 20 s. Wait for a GPS "
                                   "fix outdoors (QGroundControl shows it), then try again.")
            await asyncio.sleep(0.2)
        log("Position estimate OK")
        if not t.health.is_armable:
            raise RuntimeError("PX4 says the vehicle is not armable - check QGroundControl "
                               "for the pre-arm message.")
        if not t.health.is_magnetometer_calibration_ok:
            raise RuntimeError("Compass (magnetometer) not calibrated.")
        await asyncio.sleep(1.0)            # let RC / battery streams arrive
        if REQUIRE_RC and not t.rc_ok:
            raise RuntimeError("RC transmitter not connected. A safety pilot is required "
                               "(set REQUIRE_RC = False only if you know why).")
        if t.battery_pct is None:
            log("Battery percentage not reported - check it yourself.")
        elif t.battery_pct < MIN_BATTERY_PCT:
            raise RuntimeError(f"Battery {t.battery_pct:.0f}% below MIN_BATTERY_PCT.")
        if t.armed or t.in_air:
            raise RuntimeError("Vehicle already armed/in the air - not taking over.")
        await self.report_params()

        # takeoff reference: average a few position samples
        ns, es, ds = [], [], []
        for _ in range(10):
            ns.append(t.n); es.append(t.e); ds.append(t.d)
            await asyncio.sleep(0.05)
        self.home = (float(np.mean(ns)), float(np.mean(es)), float(np.mean(ds)))
        self.yaw0 = t.heading
        r = math.radians(self.yaw0)
        self.dir = (math.cos(r), math.sin(r))
        log(f"Takeoff point recorded. Heading {self.yaw0:.1f} deg - the drone will hold this "
            f"heading and fly forward along it.")

    async def report_params(self):
        p = self.fc.drone.param
        for name in ("COM_OF_LOSS_T", "COM_OBL_RC_ACT", "COM_RC_OVERRIDE", "MAN_OVERRIDE_SPD",
                     "EKF2_HGT_REF", "MPC_XY_VEL_MAX"):
            val = None
            for getter in (p.get_param_float, p.get_param_int):
                try:
                    val = await getter(name)
                    break
                except Exception:
                    continue
            if val is not None:
                log(f"   PX4 {name} = {val}")

    async def takeoff(self):
        self.set_phase("ARMING")
        hn, he, hd = self.home
        dt = 1.0 / SETPOINT_HZ
        # PX4 must see a setpoint stream before it accepts offboard
        t0 = time.monotonic()
        while time.monotonic() - t0 < OFFBOARD_PRESTREAM_S:
            if self.abort.is_set():
                raise Abort("operator abort before arming")
            await self.send(hn, he, hd)
            await asyncio.sleep(dt)
        log("ARM")
        await self.fc.drone.action.arm()
        self.armed_by_us = True          # don't wait for the (slower) armed telemetry
        try:
            await self.send(hn, he, hd)
            await self.fc.drone.offboard.start()
        except Exception as e:
            raise RuntimeError(f"PX4 refused offboard mode: {e}")
        self.offboard_started = True
        log("OFFBOARD started")

        self.set_phase("CLIMB", f"CLIMB to {self.alt_target:.1f} m")
        t0 = time.monotonic()
        limit = self.alt_target / CLIMB_RATE_M_S + CLIMB_TIMEOUT_EXTRA_S
        while True:
            el = time.monotonic() - t0
            up = min(self.alt_target, CLIMB_RATE_M_S * el)
            await self.send(hn, he, hd - up)
            self.check()
            if up >= self.alt_target and abs(self.alt() - self.alt_target) < REACH_ALT_TOLERANCE_M:
                break
            if el > limit:
                raise Abort(f"did not reach {self.alt_target:.1f} m in {limit:.0f} s "
                            f"(at {self.alt():.2f} m)")
            await asyncio.sleep(dt)
        log(f"At altitude: {self.alt():.2f} m (target {self.alt_target:.2f})")

    async def hover_until_clear(self):
        self.set_phase("HOVER", "HOVER - waiting for clear view")
        hn, he, hd = self.home
        d_target = hd - self.alt_target
        dt = 1.0 / SETPOINT_HZ
        t0 = time.monotonic()
        last_note = 0.0
        while True:
            await self.send(hn, he, d_target)
            self.check()
            el = time.monotonic() - t0
            snap = self.perc.snapshot()
            if el >= HOVER_SETTLE_S and not snap.stale and snap.clear_streak >= CLEAR_FRAMES_TO_START:
                log(f"Camera reports clear space: {snap.text()}")
                return
            if el - last_note > 1.0:
                last_note = el
                log(f"   hovering {el:4.1f} s | alt {self.alt():.2f} m | hdg {self.fc.t.heading:.0f} "
                    f"(target {self.yaw0:.0f}) | cam: {snap.text()}")
            if el > HOVER_CLEAR_TIMEOUT_S:
                raise Abort(f"camera never reported clear space ({snap.text()}). If it says "
                            f"NO DEPTH DATA in open space, see the notes on sky/far ground.")
            await asyncio.sleep(dt)

    async def forward_until_stop(self) -> str:
        self.set_phase("FORWARD", f"FORWARD {self.speed:.1f} m/s")
        t = self.fc.t
        hd = self.home[2]
        d_target = hd - self.alt_target
        self.fwd_start = (t.n, t.e)
        sn, se = self.fwd_start
        un, ue = self.dir
        dt = 1.0 / SETPOINT_HZ
        s = 0.0                                    # carrot distance along the track
        t0 = last = time.monotonic()
        while True:
            now = time.monotonic()
            step, last = now - last, now
            self.check()
            snap = self.perc.snapshot()
            if snap.stale:
                return f"camera stalled ({snap.age_s:.1f} s)"
            if snap.det is not None and snap.det.blocked and snap.blocked_streak >= OBSTACLE_CONFIRM_FRAMES:
                return f"{snap.det.text()}"
            prog = self.forward_progress()
            if prog >= self.fwd_dist:
                return f"reached MAX forward distance ({prog:.2f} m)"
            if now - t0 > MAX_FORWARD_TIME_S:
                return f"reached MAX_FORWARD_TIME_S ({MAX_FORWARD_TIME_S:.0f} s)"
            s = min(s + self.speed * step, prog + CARROT_LEAD_M, self.fwd_dist)
            await self.send(sn + un * s, se + ue * s, d_target,
                            un * self.speed, ue * self.speed)
            self.ui.flight_text = f"FORWARD {self.speed:.1f} m/s  {prog:.1f}/{self.fwd_dist:.1f} m"
            await asyncio.sleep(dt)

    async def hold(self, seconds: float, label: str):
        t = self.fc.t
        n, e = t.n, t.e                         # hold where it is now
        d_target = self.home[2] - self.alt_target
        dt = 1.0 / SETPOINT_HZ
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            await self.send(n, e, d_target)
            self.check()
            self.ui.flight_text = f"{label}  hold {seconds - (time.monotonic() - t0):.1f} s"
            await asyncio.sleep(dt)

    async def land(self, why: str):
        self.set_phase("LAND", f"LANDING - {why}"[:60])
        self.commanded_exit = True
        action = self.fc.drone.action
        for attempt in range(3):
            try:
                await action.land()
                break
            except Exception as e:
                log(f"land command failed ({e}), retrying")
                await asyncio.sleep(0.5)
        else:
            log("!!! LAND COMMAND FAILED. SAFETY PILOT: TAKE OVER ON THE RC NOW !!!")
            self.ui.flight_text = "LAND FAILED - PILOT TAKE OVER"
            return
        t = self.fc.t
        t0 = time.monotonic()
        while time.monotonic() - t0 < LANDED_TIMEOUT_S:
            if t.mode not in ("LAND", "UNKNOWN") and time.monotonic() - t0 > 2.0 and t.in_air:
                log(f"Mode changed to {t.mode} during landing - the pilot has control.")
                return
            if not t.in_air and not t.armed:
                log("Landed and disarmed")
                return
            await asyncio.sleep(0.2)
        log("Still reports in-air/armed after landing timeout - disarm from the RC or QGC.")

    async def run(self):
        try:
            await self.preflight()
        except Exception as e:
            self.result = f"not flying: {e}"
            log(f"NOT FLYING: {e}")
            return
        try:
            await self.takeoff()
            await self.hover_until_clear()
            why = await self.forward_until_stop()
            log(f"!!! STOP !!!  {why}")
            self.set_phase("STOPPED", "STOPPED - " + why[:40])
            await self.hold(HOLD_AFTER_STOP_S, "STOPPED")
            self.result = f"stopped: {why}"
            await self.land("test finished")
        except PilotTookOver as e:
            self.result = f"pilot took over: {e}"
            log(f"PILOT TOOK CONTROL ({e}) - script stops sending commands.")
            self.set_phase("PILOT", "PILOT IN CONTROL - script idle")
        except Abort as e:
            self.result = f"aborted: {e}"
            log(f"ABORT: {e}")
            await self._safe_land(str(e))
        except Exception as e:
            self.result = f"error: {e}"
            log(f"ERROR: {type(e).__name__}: {e}")
            await self._safe_land(f"error: {e}")

    async def _safe_land(self, why: str):
        t = self.fc.t
        try:
            if t.in_air or (self.offboard_started and self.alt() > 0.15):
                await self.land(why)
            elif t.armed or self.armed_by_us:
                log("Disarming (still on the ground)")
                self.commanded_exit = True
                await self.fc.drone.action.disarm()
        except Exception as e:
            log(f"!!! could not land/disarm ({e}). SAFETY PILOT: TAKE OVER !!!")


# ------------------------------------------------------------- runners
def install_sigint(abort: asyncio.Event):
    loop = asyncio.get_running_loop()

    def on_sigint():
        if abort.is_set():
            log("Ctrl+C again - already stopping. Use the RC to take over if needed.")
        else:
            log("Ctrl+C - stopping")
        abort.set()
    try:
        loop.add_signal_handler(signal.SIGINT, on_sigint)
    except (NotImplementedError, RuntimeError, ValueError):
        pass


def want_display(args) -> bool:
    show = (not args.no_display) and bool(os.environ.get("DISPLAY"))
    if not show:
        log("No display - printing status in the terminal instead of a window")
    return show


async def run_flight(args, drone=None, depth_source=None, confirmed=False) -> Flight:
    abort = asyncio.Event()
    install_sigint(abort)
    ui = Ui()
    perc = make_perception(args, "flight", depth_source)
    perc.start()
    fc = FcLink(args.address, drone=drone)
    flight = Flight(fc, perc, ui, abort, args.altitude, args.speed, args.stop_dist, args.forward_dist)
    flog = FlightLog("flight")
    log(f"Logging to {flog.path}")

    def on_key(k):
        if k in ABORT_KEYS and not abort.is_set():
            log("Stop key pressed")
            abort.set()

    async def logger():
        while not ui.closed:
            t, snap = fc.t, perc.snapshot()
            d = snap.det
            flog.row(phase=flight.phase, mode=t.mode, armed=int(t.armed), in_air=int(t.in_air),
                     alt_m=f"{flight.alt():.2f}", north_m=f"{t.n:.2f}", east_m=f"{t.e:.2f}",
                     heading_deg=f"{t.heading:.1f}", yaw_target_deg=f"{flight.yaw0:.1f}",
                     from_home_m=f"{flight.from_home():.2f}",
                     forward_m=f"{flight.forward_progress():.2f}",
                     cam_age_s=f"{min(snap.age_s, 99):.2f}", cam_reason=d.reason if d else "",
                     cam_nearest_m="" if not d or d.nearest_m is None else f"{d.nearest_m:.2f}",
                     near_pct=f"{d.near_frac * 100:.1f}" if d else "",
                     valid_pct=f"{d.valid_frac * 100:.0f}" if d else "",
                     battery_pct="" if t.battery_pct is None else f"{t.battery_pct:.0f}",
                     battery_v="" if t.battery_v is None else f"{t.battery_v:.2f}")
            ui.fc_text = fc.fc_text()
            await asyncio.sleep(0.1)

    ui_task = asyncio.create_task(ui_loop(perc, ui, want_display(args), args.stop_dist, on_key))
    log_task = asyncio.create_task(logger())
    try:
        await flight.run()
    finally:
        ui.flight_text = (flight.result or "DONE")[:60]
        log(f"Result: {flight.result}")
        if fc.t.heading_jumps:
            log(f"Heading jumps seen this flight: {len(fc.t.heading_jumps)} "
                f"(largest {max(j for _, j in fc.t.heading_jumps):.0f} deg)")
        await asyncio.sleep(1.0)
        ui.closed = True
        await asyncio.gather(ui_task, log_task, return_exceptions=True)
        await fc.close()
        perc.stop()
        flog.close()
        log(f"Log saved: {flog.path}")
    return flight


async def run_bench(args, depth_source=None):
    """Camera + detector + a simulated flight state machine. Never commands the drone."""
    abort = asyncio.Event()
    install_sigint(abort)
    ui = Ui()
    perc = make_perception(args, "bench", depth_source)
    perc.start()
    fc = None
    if args.fc:
        fc = FcLink(args.address)
        try:
            await fc.connect()
            await fc.set_rates()
            fc.start_streams()
            log("Reading the Pixhawk (read-only - nothing is commanded)")
        except Exception as e:
            log(f"Pixhawk not available ({e}) - continuing camera-only")
            fc = None

    state = {"sim": "HOVER", "reset": False}

    def on_key(k):
        if k == ord("q") or k == 27:
            abort.set()
        elif k == ord("r"):
            state["reset"] = True

    flog = FlightLog("bench")
    log(f"Logging to {flog.path}")
    ui_task = asyncio.create_task(ui_loop(perc, ui, want_display(args), args.stop_dist, on_key))
    log("BENCH: simulated flight. Walk an obstacle toward the camera. q = quit, r = reset.")
    t_last_row = 0.0
    try:
        while not abort.is_set():
            snap = perc.snapshot()
            if state["reset"]:
                state["reset"] = False
                state["sim"] = "HOVER"
                log("[SIM] reset -> HOVER")
            sim = state["sim"]
            if sim == "HOVER":
                ui.flight_text = f"[SIM] HOVER - need {CLEAR_FRAMES_TO_START} clear frames ({snap.clear_streak})"
                if not snap.stale and snap.clear_streak >= CLEAR_FRAMES_TO_START:
                    state["sim"] = "FORWARD"
                    log(f"[SIM] would fly FORWARD at {FORWARD_SPEED_M_S:.1f} m/s  | {snap.text()}")
            elif sim == "FORWARD":
                ui.flight_text = f"[SIM] FORWARD {FORWARD_SPEED_M_S:.1f} m/s"
                if snap.stale:
                    state["sim"] = "STOPPED"
                    log("[SIM] !!! STOP !!!  camera stalled")
                elif snap.det and snap.det.blocked and snap.blocked_streak >= OBSTACLE_CONFIRM_FRAMES:
                    state["sim"] = "STOPPED"
                    log(f"[SIM] !!! STOP !!!  {snap.det.text()}")
            else:
                ui.flight_text = "[SIM] STOPPED (latched) - press r to reset"
            if fc:
                ui.fc_text = fc.fc_text()
            now = time.monotonic()
            if now - t_last_row > 0.1:
                t_last_row = now
                d = snap.det
                t = fc.t if fc else None
                flog.row(phase=state["sim"], mode=t.mode if t else "",
                         heading_deg=f"{t.heading:.1f}" if t else "",
                         north_m=f"{t.n:.2f}" if t else "", east_m=f"{t.e:.2f}" if t else "",
                         cam_age_s=f"{min(snap.age_s, 99):.2f}", cam_reason=d.reason if d else "",
                         cam_nearest_m="" if not d or d.nearest_m is None else f"{d.nearest_m:.2f}",
                         near_pct=f"{d.near_frac * 100:.1f}" if d else "",
                         valid_pct=f"{d.valid_frac * 100:.0f}" if d else "",
                         battery_pct=("" if not t or t.battery_pct is None
                                      else f"{t.battery_pct:.0f}"),
                         battery_v=("" if not t or t.battery_v is None
                                    else f"{t.battery_v:.2f}"))
            await asyncio.sleep(0.03)
    finally:
        ui.closed = True
        await asyncio.gather(ui_task, return_exceptions=True)
        if fc:
            await fc.close()
        perc.stop()
        flog.close()
        log(f"Log saved: {flog.path}")


# ------------------------------------------------------------- selftest
def synthetic(far=4000, patch=None, zero=None, h=400, w=640):
    d = np.full((h, w), far, np.uint16)
    if patch:
        x0, y0, x1, y1, z = patch
        d[y0:y1, x0:x1] = z
    if zero:
        x0, y0, x1, y1 = zero
        d[y0:y1, x0:x1] = 0
    return d


def selftest() -> bool:
    x0, y0, x1, y1 = roi_box(400, 640)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    rng = np.random.default_rng(0)
    speckle = synthetic()
    m = rng.random(speckle.shape) < 0.01                       # 1% single-pixel noise
    speckle[m] = 500
    sky = synthetic(far=6000)
    sky[:200] = 0                                              # top half: sky, no depth
    blank = np.zeros((400, 640), np.uint16)
    sparse = np.zeros((400, 640), np.uint16)
    mm = rng.random(sparse.shape) < 0.05
    sparse[mm] = 5000
    cases = [
        ("open space 4 m", synthetic(), False),
        ("wall 1.0 m filling the view", synthetic(patch=(0, 0, 640, 400, 1000)), True),
        ("thin pole 1.0 m, 8 px wide", synthetic(patch=(cx - 4, y0, cx + 4, y1, 1000)), True),
        ("small box 1.0 m, 30x30 px", synthetic(patch=(cx - 15, cy - 15, cx + 15, cy + 15, 1000)), True),
        ("object at 2.0 m (beyond stop distance)", synthetic(patch=(0, 0, 640, 400, 2000)), False),
        ("1% random speckle at 0.5 m", speckle, False),
        ("open field: sky on top, ground 6 m", sky, False),
        ("lens covered / no depth at all", blank, True),
        ("only 5% scattered depth", sparse, True),
        ("obstacle at the very edge of the box", synthetic(patch=(x1 - 12, y0, x1, y1, 1000)), True),
        ("obstacle just outside the box", synthetic(patch=(x1 + 2, y0, x1 + 40, y1, 1000)), False),
    ]
    ok_all = True
    print(f"Detector (stop distance {STOP_DIST_M} m, box {x1 - x0}x{y1 - y0} px):")
    for name, frame, expect in cases:
        det = analyze_depth(frame, STOP_DIST_M)
        ok = det.blocked == expect
        ok_all &= ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<42} -> {'BLOCKED' if det.blocked else 'clear  '} "
              f"{det.text()}")
    errs, warns = check_settings(TAKEOFF_ALT_M, FORWARD_SPEED_M_S, STOP_DIST_M, MAX_FORWARD_DIST_M)
    print(f"Settings: takeoff {TAKEOFF_ALT_M} m, ceiling {MAX_ALT_M} m, speed {FORWARD_SPEED_M_S} m/s, "
          f"stop {STOP_DIST_M} m, forward {MAX_FORWARD_DIST_M} m, fence {FENCE_RADIUS_M} m")
    print(f"  checked area meets flat ground {ground_hit_distance(TAKEOFF_ALT_M):.1f} m ahead "
          f"at {TAKEOFF_ALT_M} m height")
    for e in errs:
        print(f"  FAIL  {e}")
    for w in warns:
        print(f"  note  {w}")
    ok_all &= not errs
    print("SELFTEST " + ("PASSED" if ok_all else "FAILED"))
    return ok_all


# ------------------------------------------------------------- CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="OAK-D obstacle-stop test for PX4, version 2 (with colour view).")
    sub = p.add_subparsers(dest="mode", required=True)

    sub.add_parser("selftest", help="check the detector and settings (no hardware)")

    b = sub.add_parser("bench", help="camera-only test indoors; never commands the drone")
    b.add_argument("--fc", action="store_true", help="also read Pixhawk telemetry (read-only)")
    b.add_argument("--address", default="serial:///dev/ttyTHS1:921600")
    b.add_argument("--stop-dist", type=float, default=STOP_DIST_M)
    b.add_argument("--no-display", action="store_true")
    b.add_argument("--no-color", action="store_true", help="depth view only")
    b.add_argument("--record", action="store_true", help="save the colour video to logs/")

    f = sub.add_parser("flight", help="REAL outdoor flight (propellers on, safety pilot)")
    f.add_argument("--address", default="serial:///dev/ttyTHS1:921600")
    f.add_argument("--altitude", type=float, default=TAKEOFF_ALT_M)
    f.add_argument("--speed", type=float, default=FORWARD_SPEED_M_S)
    f.add_argument("--stop-dist", type=float, default=STOP_DIST_M)
    f.add_argument("--forward-dist", type=float, default=MAX_FORWARD_DIST_M)
    f.add_argument("--no-display", action="store_true")
    f.add_argument("--no-color", action="store_true", help="depth view only")
    f.add_argument("--record", action="store_true", help="save the colour video to logs/")
    return p.parse_args(argv)


def confirm_flight(args) -> bool:
    print(f"""
*** FLIGHT MODE: the drone will ARM, TAKE OFF and FLY. ***

  Plan: climb to {args.altitude:.1f} m (ceiling {MAX_ALT_M:.1f} m) at {CLIMB_RATE_M_S:.1f} m/s,
        hover, fly forward up to {args.forward_dist:.1f} m at {args.speed:.1f} m/s along the heading
        it points at now, stop {args.stop_dist:.1f} m before an obstacle, hold, land.
        Fence {FENCE_RADIUS_M:.0f} m around the takeoff spot.

  Checklist:
    [ ] Open area, nobody within 10 m except the safety pilot, who stands BEHIND/BESIDE.
    [ ] The obstacle is an object (big textured board/box), NOT a person.
    [ ] Safety pilot holds the RC, knows the mode switch for Position/Land and the KILL switch.
    [ ] QGroundControl shows GPS fix, no pre-arm errors, compass recently calibrated.
    [ ] Drone points straight at the obstacle, at least {args.stop_dist + 3:.0f} m away.
""")
    try:
        return input("Type  FLY  to continue: ").strip() == "FLY"
    except EOFError:
        return False


def main(argv=None):
    args = parse_args(argv)
    if args.mode == "selftest":
        sys.exit(0 if selftest() else 1)
    if args.mode == "bench":
        try:
            asyncio.run(run_bench(args))
        except KeyboardInterrupt:
            log("Ctrl+C - exiting")
        return
    # flight
    errs, warns = check_settings(args.altitude, args.speed, args.stop_dist, args.forward_dist)
    for w in warns:
        log(f"note: {w}")
    if errs:
        for e in errs:
            log(f"SETTING ERROR: {e}")
        sys.exit("Not flying - fix the settings above.")
    try:
        import_mavsdk()
    except RuntimeError as e:
        sys.exit(str(e))
    if not confirm_flight(args):
        sys.exit("Aborted.")
    try:
        asyncio.run(run_flight(args, confirmed=True))
    except KeyboardInterrupt:
        log("Ctrl+C - exiting")


if __name__ == "__main__":
    main()