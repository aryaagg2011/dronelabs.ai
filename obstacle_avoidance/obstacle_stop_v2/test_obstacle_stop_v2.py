#!/usr/bin/env python3
"""
End-to-end tests for obstacle_stop_v2.py WITHOUT a drone or camera.

A fake Pixhawk (simple physics, same Python API as MAVSDK) and a fake depth
camera (renders a board in front of the drone from its position) let the real
flight code run start to finish. Runs in real time, about 2-3 minutes.

    python3 test_obstacle_stop_v2.py            # all scenarios
    python3 test_obstacle_stop_v2.py obstacle   # one scenario
"""
import asyncio
import math
import sys
import time
from types import SimpleNamespace as NS

import numpy as np

import obstacle_stop_v2 as v2


# ------------------------------------------------------------- fake Pixhawk
class FakeDrone:
    def __init__(self, heading=30.0, origin=(2.0, -1.0, 0.3), **opts):
        self.opts = opts
        self.n, self.e, self.d = origin            # EKF origin is NOT the takeoff point
        self.ground_d = origin[2]
        self.heading = heading
        self.armed = False
        self.mode = "POSCTL"
        self.sp = None                             # (n, e, d, yaw, vn, ve)
        self.last_sp_t = 0.0
        self.land_calls = 0
        self.disarm_calls = 0
        self.max_alt = 0.0
        self.sp_yaws = set()
        self.t0 = time.monotonic()
        self.core = NS(connection_state=self._conn)
        self.telemetry = NS(
            position_velocity_ned=self._pos, heading=self._heading, flight_mode=self._mode,
            in_air=self._in_air, armed=self._armed, health=self._health, battery=self._battery,
            rc_status=self._rc, set_rate_position_velocity_ned=self._noop,
            set_rate_position=self._noop)
        self.action = NS(arm=self._arm, land=self._land, disarm=self._disarm)
        self.offboard = NS(set_position_velocity_ned=self._set_pv, start=self._start)
        self.param = NS(get_param_float=self._param, get_param_int=self._param)
        self._phys = None

    # ---- helpers
    def alt(self):
        return self.ground_d - self.d

    def elapsed(self):
        return time.monotonic() - self.t0

    async def _noop(self, *a):
        return None

    async def _param(self, name):
        return {"COM_OF_LOSS_T": 1.0, "COM_OBL_RC_ACT": 0}.get(name, 0)

    async def connect(self, system_address=""):
        self._phys = asyncio.create_task(self._physics())

    async def _stream(self, make, hz=20.0):
        while True:
            yield make()
            await asyncio.sleep(1.0 / hz)

    def _conn(self):
        return self._stream(lambda: NS(is_connected=True), 5)

    def _pos(self):
        return self._stream(lambda: NS(position=NS(north_m=self.n, east_m=self.e, down_m=self.d)))

    def _heading(self):
        return self._stream(lambda: NS(heading_deg=self.heading % 360))

    def _mode(self):
        return self._stream(lambda: NS(name=self.mode), 10)

    def _in_air(self):
        return self._stream(lambda: self.alt() > 0.05, 10)

    def _armed(self):
        return self._stream(lambda: self.armed, 10)

    def _health(self):
        h = NS(is_local_position_ok=True, is_global_position_ok=True, is_home_position_ok=True,
               is_armable=True, is_magnetometer_calibration_ok=True)
        return self._stream(lambda: h, 2)

    def _battery(self):
        return self._stream(lambda: NS(remaining_percent=self.opts.get("battery", 90.0)), 2)

    def _rc(self):
        return self._stream(lambda: NS(is_available=self.opts.get("rc", True)), 2)

    async def _arm(self):
        self.armed = True

    async def _disarm(self):
        self.disarm_calls += 1
        self.armed = False

    async def _land(self):
        self.land_calls += 1
        self.mode = "LAND"

    async def _start(self):
        if self.opts.get("refuse_offboard"):
            raise Exception("COMMAND_DENIED")
        if time.monotonic() - self.last_sp_t > 0.5:
            raise Exception("NO_SETPOINT_SET")
        self.mode = "OFFBOARD"

    async def _set_pv(self, p, v):
        self.sp = (p.north_m, p.east_m, p.down_m, p.yaw_deg, v.north_m_s, v.east_m_s)
        self.sp_yaws.add(round(p.yaw_deg, 3))
        self.last_sp_t = time.monotonic()

    async def _physics(self):
        dt = 0.02
        while True:
            await asyncio.sleep(dt)
            el = self.elapsed()
            if self.mode == "OFFBOARD" and self.armed and self.sp:
                if time.monotonic() - self.last_sp_t > 1.0:      # COM_OF_LOSS_T
                    self.mode = "LAND"
                    continue
                n, e, d, yaw, vn, ve = self.sp
                d += self.opts.get("climb_bias", 0.0) * -1       # simulate a bad altitude hold
                cvn = max(-1.0, min(1.0, 1.5 * (n - self.n) + vn))
                cve = max(-1.0, min(1.0, 1.5 * (e - self.e) + ve))
                cvd = max(-0.8, min(0.8, 1.5 * (d - self.d)))
                self.n += cvn * dt
                self.e += cve * dt
                self.d = min(self.ground_d, self.d + cvd * dt)
                err = v2.wrap180(yaw - self.heading)
                self.heading += max(-60 * dt, min(60 * dt, err))
            elif self.mode == "LAND" and self.armed:
                self.d = min(self.ground_d, self.d + 0.5 * dt)
                if self.alt() <= 0.0:
                    self.armed = False
            # injected events
            jt = self.opts.get("heading_jump_at")
            if jt and el > jt and not self.opts.get("_jumped"):
                self.opts["_jumped"] = True
                self.heading += 40
            pt = self.opts.get("pilot_at")
            if pt and el > pt and self.mode == "OFFBOARD":
                self.mode = "POSCTL"
            self.max_alt = max(self.max_alt, self.alt())


# ------------------------------------------------------------- fake camera
def camera_for(drone: FakeDrone, obstacle=None, stall_at=None, sky_only=False):
    """obstacle = (north, east, width_m, height_m) of a board facing the drone."""
    H, W = 400, 640
    f = W / (2 * math.tan(math.radians(73 / 2)))
    cx, cy = W / 2, H / 2

    def source(stop):
        while not stop.is_set():
            if stall_at is not None and drone.elapsed() > stall_at:
                time.sleep(0.05)
                continue
            img = np.zeros((H, W), np.uint16)
            if not sky_only:
                img[H // 2:] = 6000                         # ground far away; sky = no depth
            if obstacle:
                on, oe, bw, bh = obstacle
                r = math.radians(drone.heading)
                fwd = (math.cos(r), math.sin(r))
                dn, de = on - drone.n, oe - drone.e
                z = dn * fwd[0] + de * fwd[1]
                lat = -dn * fwd[1] + de * fwd[0]
                if z > 0.2:
                    alt = drone.alt()
                    xa = int(cx + f * (lat - bw / 2) / z)
                    xb = int(cx + f * (lat + bw / 2) / z)
                    ya = int(cy - f * (bh - alt) / z)
                    yb = int(cy + f * alt / z)
                    xa, xb = max(0, xa), min(W, xb)
                    ya, yb = max(0, ya), min(H, yb)
                    if xa < xb and ya < yb:
                        img[ya:yb, xa:xb] = int(z * 1000)
            yield img
            time.sleep(1 / 30)
    return source


# ------------------------------------------------------------- scenarios
def args_ns(**kw):
    a = NS(address="fake", altitude=v2.TAKEOFF_ALT_M, speed=v2.FORWARD_SPEED_M_S,
           stop_dist=v2.STOP_DIST_M, forward_dist=v2.MAX_FORWARD_DIST_M, no_display=True)
    for k, val in kw.items():
        setattr(a, k, val)
    return a


def point_ahead(drone, dist):
    r = math.radians(drone.heading)
    return drone.n + dist * math.cos(r), drone.e + dist * math.sin(r)


async def run(drone, cam, **kw):
    return await v2.run_flight(args_ns(**kw), drone=drone, depth_source=cam, confirmed=True)


def stop_gap(drone, obstacle):
    return math.hypot(obstacle[0] - drone.n, obstacle[1] - drone.e)


async def sc_obstacle():
    d = FakeDrone(heading=30.0)
    on, oe = point_ahead(d, 4.0)
    obs = (on, oe, 1.0, 1.8)
    fl = await run(d, camera_for(d, obstacle=obs))
    gap = stop_gap(d, obs)
    return [
        ("stopped for the obstacle", "OBSTACLE" in fl.result),
        (f"stopped {gap:.2f} m from it (>= 1.0 m)", gap >= 1.0),
        (f"max altitude {d.max_alt:.2f} m <= {v2.TAKEOFF_ALT_M + 0.3:.1f}", d.max_alt <= v2.TAKEOFF_ALT_M + 0.3),
        (f"yaw setpoints only {sorted(d.sp_yaws)} (held 30 deg)", d.sp_yaws == {30.0}),
        ("landed via Land mode and disarmed", d.land_calls >= 1 and not d.armed),
    ]


async def sc_no_obstacle():
    d = FakeDrone(heading=200.0)
    sn, se = d.n, d.e
    fl = await run(d, camera_for(d))
    travelled = math.hypot(d.n - sn, d.e - se)
    return [
        ("stopped at the distance limit", "MAX forward distance" in fl.result),
        (f"travelled {travelled:.2f} m (<= limit + 0.5)", travelled <= v2.MAX_FORWARD_DIST_M + 0.5),
        ("landed", d.land_calls >= 1 and not d.armed),
    ]


async def sc_open_sky():
    d = FakeDrone()
    fl = await run(d, camera_for(d, sky_only=True))
    return [
        ("did not move forward with no depth data", "never reported clear" in fl.result),
        ("landed", d.land_calls >= 1 and not d.armed),
    ]


async def sc_operator_abort():
    d = FakeDrone()
    task = asyncio.create_task(run(d, camera_for(d)))
    while not (d.mode == "OFFBOARD" and d.alt() > 1.0):
        await asyncio.sleep(0.1)
    await asyncio.sleep(1.0)
    # same thing the q key / Ctrl+C does
    flights = [o for o in __import__("gc").get_objects() if isinstance(o, v2.Flight)]
    flights[-1].abort.set()
    fl = await task
    return [("aborted by operator", "operator abort" in fl.result),
            ("landed", d.land_calls >= 1 and not d.armed)]


async def sc_pilot_takeover():
    d = FakeDrone(pilot_at=9.0)
    fl = await run(d, camera_for(d))
    return [("detected pilot takeover", "pilot took over" in fl.result),
            ("did NOT command land after takeover", d.land_calls == 0)]


async def sc_camera_stall():
    d = FakeDrone()
    fl = await run(d, camera_for(d, stall_at=11.0))
    return [("stopped or aborted on camera stall",
             "camera stalled" in fl.result or "depth camera stalled" in fl.result),
            ("landed", d.land_calls >= 1 and not d.armed)]


async def sc_altitude_overshoot():
    d = FakeDrone(climb_bias=1.2)          # drone climbs 1.2 m higher than commanded
    fl = await run(d, camera_for(d))
    return [("aborted for altitude ceiling", "MAX_ALT_M" in fl.result),
            (f"max altitude {d.max_alt:.2f} m (ceiling {v2.MAX_ALT_M})", d.max_alt < v2.MAX_ALT_M + 0.3),
            ("landed", d.land_calls >= 1)]


async def sc_offboard_refused():
    d = FakeDrone(refuse_offboard=True)
    fl = await run(d, camera_for(d))
    return [("reported offboard refusal", "refused offboard" in fl.result),
            ("disarmed on the ground", d.disarm_calls >= 1 and not d.armed)]


async def sc_no_rc():
    d = FakeDrone(rc=False)
    fl = await run(d, camera_for(d))
    return [("refused to fly without RC", fl.result.startswith("not flying") and "RC" in fl.result),
            ("never armed", d.max_alt == 0.0 and not d.armed)]


async def sc_heading_jump():
    d = FakeDrone(heading_jump_at=8.0)
    on, oe = point_ahead(d, 4.5)
    fl = await run(d, camera_for(d, obstacle=(on, oe, 1.0, 1.8)))
    return [("logged the heading jump", len(fl.fc.t.heading_jumps) >= 1),
            ("turned back and still finished (stop or limit)", fl.result.startswith("stopped")),
            ("landed", d.land_calls >= 1 and not d.armed)]


SCENARIOS = {
    "obstacle": sc_obstacle, "no_obstacle": sc_no_obstacle, "open_sky": sc_open_sky,
    "abort": sc_operator_abort, "pilot": sc_pilot_takeover, "stall": sc_camera_stall,
    "overshoot": sc_altitude_overshoot, "refused": sc_offboard_refused, "no_rc": sc_no_rc,
    "heading_jump": sc_heading_jump,
}


def main():
    # shorter waits so the suite runs faster; the flight logic is unchanged
    v2.HOLD_AFTER_STOP_S = 1.5
    names = sys.argv[1:] or list(SCENARIOS)
    failed = 0
    for name in names:
        print(f"\n================ {name} ================", flush=True)
        t0 = time.monotonic()
        checks = asyncio.run(SCENARIOS[name]())
        for text, ok in checks:
            failed += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  {text}")
        print(f"  ({time.monotonic() - t0:.0f} s)")
    print("\nALL PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
