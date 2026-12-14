#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Supervised D1 Ultra-W attitude-height sweep and stationary native frame acquisition.

SAFETY & EXECUTION GATE:
  - Requires `--execute-live` to connect to the Ubuntu VM / wheeled SDK or move the robot.
  - Without `--execute-live`, prints the physical pre-run verification gates or runs
    `--simulate-worker` offline unit checks against an in-process mock SDK.
  - Uses `mc_sdk_zsl_1w_py.HighLevel` ONLY (never legged `mc_sdk_zsl_1_py`).
  - `include/zsl-1w/highlevel.h` declares `attitudeControl(roll_vel, pitch_vel, yaw_vel, height_vel)`,
    whereas `mc_sdk_zsl_1w_py` exposes `(yaw_vel, roll_vel, pitch_vel, height_vel)`. In both
    signatures, `height_vel` is the 4th positional argument; passing positional
    `(0.0, 0.0, 0.0, height_vel)` keeps all 3 angular rates strictly zero.
  - Commanded `height_vel * step_seconds` is NOT a measured camera baseline. Reconstruction
    never consumes SDK telemetry; telemetry is strictly for execution safety and stop confirmation.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import threading
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "d1-observations"
DEFAULT_CALIB = EVIDENCE / "calibration" / "calibration.json"
DEFAULT_VM = "francis@192.168.64.18"
DEFAULT_RTSP = "rtsp://192.168.234.1:8554/test"
SWEEP_PREFIX = "D1_SWEEP "


VM_WORKER_CODE = r'''
import importlib
import ipaddress
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

ROBOT = "192.168.234.1"
PORT = 43988
PERIOD = 0.05
# Modes (SDK Guide §4.1.22 & api_zsl-1w.md §1.15):
# 0=damping, 1=standing, 3=wheeled-move, 18=moving, 21=action/attitude control state
NOMINAL_UPRIGHT_MODES = (1, 3, 18)
ACTIVE_UPRIGHT_MODES = (1, 3, 18, 21)
SWEEP_PREFIX = "D1_SWEEP "


class Hold(RuntimeError):
    pass


def log(msg):
    print(msg, flush=True)


def emit(event, payload):
    print(SWEEP_PREFIX + event + " " + json.dumps(payload), flush=True)


class SimulatedWheeledHighLevel:
    """Offline mock of mc_sdk_zsl_1w_py.HighLevel for --simulate-worker safety verification.

    Models observed wheeled zsl-1w behavior:
      - Startup in damping mode (0) at z=0.214 m (folded legs).
      - standUp() transitions mode -> 1 and rises smoothly to z=0.380 m.
      - attitudeControl(0, 0, 0, h_cmd) acts as a spring-loaded held height offset
        around neutral z=0.355 m (returning to 0.355 m when h_cmd=0.0).
    """

    def __init__(self, fault=None):
        self.fault = fault
        self.connected = True
        self.mode = 0
        self.battery = 82
        self.pos = [0.0, 0.0, 0.214]
        self.rpy = [0.0, 0.0, 0.0]
        self.bvel = [0.0, 0.0, 0.0]
        self.gyro = [0.0, 0.0, 0.0]
        self.abad_q = [0.0, 0.0, 0.0, 0.0]
        self.hip_q = [1.40, 1.40, 1.40, 1.40]
        self.knee_q = [-2.45, -2.45, -2.45, -2.45]
        self.foot_q = [0.0, 0.0, 0.0, 0.0]
        self.hip_qd = [0.0, 0.0, 0.0, 0.0]
        self.knee_qd = [0.0, 0.0, 0.0, 0.0]
        self.foot_qd = [0.0, 0.0, 0.0, 0.0]
        self.cmd_calls = 0
        self.hip_reads = 0
        self._standup_ticks_left = 0

    def _update_joints_from_z(self, dz, dt=PERIOD):
        dq = -dz * 2.2
        self.hip_q = [q + 0.5 * dq for q in self.hip_q]
        self.knee_q = [q - dq for q in self.knee_q]
        rate_q = abs(dq) / dt if abs(dz) > 1e-6 else 0.0
        self.hip_qd = [0.5 * rate_q] * 4
        self.knee_qd = [rate_q] * 4

    def initRobot(self, local_ip, local_port, dog_ip):
        self.connected = True

    def checkConnect(self):
        if self.fault == "sdk_disconnect" and self.cmd_calls >= 6:
            return False
        return self.connected

    def standUp(self):
        if not self.connected:
            return 0x3012
        self.mode = 1
        self.bvel = [0.0, 0.0, 0.0]
        self.gyro = [0.0, 0.0, 0.0]
        self._standup_ticks_left = 4 if self.pos[2] < 0.35 else 0
        if self._standup_ticks_left == 0:
            self.pos[2] = 0.380
            self.hip_q = [0.78, 0.78, 0.78, 0.78]
            self.knee_q = [-1.55, -1.55, -1.55, -1.55]
            self.hip_qd = [0.0, 0.0, 0.0, 0.0]
            self.knee_qd = [0.0, 0.0, 0.0, 0.0]
        return 0

    def passive(self):
        if self.fault == "passive_fail":
            return 0x3007
        self.mode = 0
        self._standup_ticks_left = 0
        self.bvel = [0.0, 0.0, 0.0]
        self.gyro = [0.0, 0.0, 0.0]
        self.hip_qd = [0.0, 0.0, 0.0, 0.0]
        self.knee_qd = [0.0, 0.0, 0.0, 0.0]
        self.foot_qd = [0.0, 0.0, 0.0, 0.0]
        return 0

    def move(self, vx, vy, yaw_rate):
        if self.fault == "zero_stop_fail" and vx == 0.0 and vy == 0.0 and yaw_rate == 0.0:
            self.bvel = [0.05, 0.0, 0.0]
            return 0
        self.bvel = [float(vx), float(vy), 0.0]
        self.gyro[2] = float(yaw_rate)
        return 0

    def attitudeControl(self, a1, a2, a3, height_cmd):
        self.cmd_calls += 1
        if a1 != 0.0 or a2 != 0.0 or a3 != 0.0:
            raise AssertionError("Non-zero rotational rate passed to attitudeControl!")
        self.mode = 21
        self._standup_ticks_left = 0
        hc = float(height_cmd)
        if self.fault == "horiz_drift" and self.cmd_calls >= 4:
            self.pos[0] = 0.065
        if self.fault == "mode_drop" and self.cmd_calls >= 4:
            self.mode = 10
        if self.fault == "battery_low" and self.cmd_calls >= 4:
            self.battery = 18
        if self.fault == "zero_stop_fail" and hc == 0.0:
            self.bvel = [0.05, 0.0, 0.0]
            return 0
        target_z = max(0.28, min(0.42, 0.355 + 0.35 * hc))
        err_z = target_z - self.pos[2]
        max_step = 0.006  # smooth tracking (0.12 m/s at 20 Hz)
        dz = max(-max_step, min(max_step, err_z))
        self.pos[2] += dz
        self.bvel = [0.0, 0.0, dz / PERIOD if abs(dz) > 1e-5 else 0.0]
        self.gyro = [0.0, 0.0, 0.30 if (self.fault == "yaw_rate" and self.cmd_calls >= 4) else 0.0]
        self._update_joints_from_z(dz, PERIOD)
        return 0

    def getCurrentCtrlmode(self):
        return self.mode

    def getBatteryPower(self):
        return self.battery

    def getPosition(self):
        if self._standup_ticks_left > 0:
            self._standup_ticks_left -= 1
            target_z = 0.380
            step = (target_z - self.pos[2]) / (self._standup_ticks_left + 1)
            self.pos[2] += step
            self.bvel = [0.0, 0.0, step / PERIOD if self._standup_ticks_left > 0 else 0.0]
            if self._standup_ticks_left == 0:
                self.hip_q = [0.78, 0.78, 0.78, 0.78]
                self.knee_q = [-1.55, -1.55, -1.55, -1.55]
                self.hip_qd = [0.0, 0.0, 0.0, 0.0]
                self.knee_qd = [0.0, 0.0, 0.0, 0.0]
            else:
                self._update_joints_from_z(step, PERIOD)
        return list(self.pos)

    def getRPY(self):
        return list(self.rpy)

    def getBodyVelocity(self):
        return list(self.bvel)

    def getBodyGyro(self):
        return list(self.gyro)

    def getLegHipJoint(self):
        self.hip_reads += 1
        if self.fault == "joint_shift_capture" and self.cmd_calls >= 5 and self.bvel[2] == 0.0 and (self.hip_reads % 2 == 0):
            return [q + 0.06 for q in self.hip_q]
        return list(self.hip_q)

    def getLegKneeJoint(self):
        return list(self.knee_q)

    def getLegHipJointVel(self):
        return list(self.hip_qd)

    def getLegKneeJointVel(self):
        return list(self.knee_qd)

    def getLegFootJointVel(self):
        return list(self.foot_qd)


def connect_sdk(simulate=False, fault=None):
    if simulate:
        log(f"SIMULATION MODE: using in-process SimulatedWheeledHighLevel (fault={fault!r})")
        robot = SimulatedWheeledHighLevel(fault=fault)
        robot.initRobot("192.168.234.14", PORT, ROBOT)
        return robot

    for directory, dirs, files in os.walk(Path.home()):
        dirs[:] = [n for n in dirs if not n.startswith(".")]
        if directory.endswith("/lib/zsl-1w/aarch64") and any(
            n.startswith("mc_sdk_zsl_1w_py") and n.endswith(".so") for n in files
        ):
            sys.path.insert(0, directory)
            break
    module = importlib.import_module("mc_sdk_zsl_1w_py")

    route = json.loads(subprocess.check_output(["ip", "-4", "-j", "route", "get", ROBOT]))[0]
    bind = route.get("prefsrc") or route.get("src")
    if not bind or route.get("gateway") or ipaddress.ip_address(bind) not in ipaddress.ip_network("192.168.234.0/24"):
        raise Hold(f"No direct Ubuntu route to {ROBOT}: {route}")

    log(f"SDK bind {bind}:{PORT} -> {ROBOT} (mc_sdk_zsl_1w_py). Robot target_ip must be {bind}.")
    robot = module.HighLevel()
    robot.initRobot(bind, PORT, ROBOT)
    deadline = time.monotonic() + 3.5
    while time.monotonic() < deadline:
        if robot.checkConnect() and robot.getBatteryPower() > 0:
            # Allow UDP telemetry packets (mode, z, joints) to populate cleanly before reading startup mode
            for _ in range(5):
                time.sleep(PERIOD)
            return robot
        time.sleep(PERIOD)
    raise Hold("SDK failed to establish active connection within 3.5 s")


def sample(robot):
    t0 = time.monotonic()
    if not robot.checkConnect():
        raise Hold("SDK connection lost")
    mode = int(robot.getCurrentCtrlmode())
    battery = int(robot.getBatteryPower())
    if not 20 <= battery <= 100:
        raise Hold(f"Battery {battery}% outside [20%, 100%] operating range")

    pos = list(robot.getPosition())
    rpy = list(robot.getRPY())
    bvel = list(robot.getBodyVelocity())
    gyro = list(robot.getBodyGyro())
    hip_q = list(robot.getLegHipJoint())
    knee_q = list(robot.getLegKneeJoint())
    hip_qd = list(robot.getLegHipJointVel())
    knee_qd = list(robot.getLegKneeJointVel())
    foot_qd = list(robot.getLegFootJointVel())

    elapsed = time.monotonic() - t0
    vectors = (pos, rpy, bvel, gyro, hip_q, knee_q, hip_qd, knee_qd, foot_qd)
    if elapsed > 0.35 or any(not all(map(math.isfinite, v)) for v in vectors):
        raise Hold("SDK telemetry slow or non-finite")

    horiz_speed = math.hypot(bvel[0], bvel[1])
    yaw_rate = float(gyro[2])
    max_wheel_vel = max(abs(x) for x in foot_qd)
    max_leg_vel = max(max(abs(x) for x in hip_qd), max(abs(x) for x in knee_qd))

    return {
        "mono_s": round(time.monotonic(), 4),
        "mode": mode,
        "battery_pct": battery,
        "pos_m": [round(x, 5) for x in pos],
        "rpy_rad": [round(x, 5) for x in rpy],
        "body_vel_m_s": [round(x, 5) for x in bvel],
        "gyro_rad_s": [round(x, 5) for x in gyro],
        "horiz_speed_m_s": round(horiz_speed, 5),
        "yaw_rate_rad_s": round(yaw_rate, 5),
        "hip_q_rad": [round(x, 5) for x in hip_q],
        "knee_q_rad": [round(x, 5) for x in knee_q],
        "max_wheel_vel_rad_s": round(max_wheel_vel, 5),
        "max_leg_vel_rad_s": round(max_leg_vel, 5),
    }


def yaw_diff(a, b):
    return math.remainder(a - b, math.tau)


def check_pose_guards(s, origin, allow_leg_motion=False):
    if s["mode"] not in ACTIVE_UPRIGHT_MODES:
        raise Hold(f"Unexpected control mode {s['mode']} during posture sweep")
    dx = s["pos_m"][0] - origin["pos_m"][0]
    dy = s["pos_m"][1] - origin["pos_m"][1]
    horiz_drift = math.hypot(dx, dy)
    roll, pitch, yaw = s["rpy_rad"]
    dyaw = abs(yaw_diff(yaw, origin["rpy_rad"][2]))

    if horiz_drift > 0.04 or s["horiz_speed_m_s"] > 0.06:
        raise Hold(f"Horizontal motion guard tripped: drift={horiz_drift:.4f} m, speed={s['horiz_speed_m_s']:.4f} m/s")
    if s["max_wheel_vel_rad_s"] > 0.22:
        raise Hold(f"Wheel rotation guard tripped: max_wheel_vel={s['max_wheel_vel_rad_s']:.3f} rad/s")
    if abs(roll) > math.radians(8.0) or abs(pitch) > math.radians(8.0) or dyaw > math.radians(8.0):
        raise Hold(
            f"Attitude guard tripped: roll={math.degrees(roll):.1f} deg, "
            f"pitch={math.degrees(pitch):.1f} deg, dyaw={math.degrees(dyaw):.1f} deg"
        )
    gx, gy, gz = s["gyro_rad_s"]
    if abs(gz) > 0.20:
        raise Hold(f"Angular rate guard tripped (yaw): yaw_rate={gz:.3f} rad/s")
    rp_rate_limit = 0.60 if allow_leg_motion else 0.25
    if max(abs(gx), abs(gy)) > rp_rate_limit:
        raise Hold(f"Angular rate guard tripped (roll/pitch): gx={gx:.3f}, gy={gy:.3f} rad/s (limit {rp_rate_limit:.2f})")
    if not allow_leg_motion and s["max_leg_vel_rad_s"] > 0.20:
        raise Hold(f"Unexpected leg joint motion while holding stationary: {s['max_leg_vel_rad_s']:.3f} rad/s")


def wait_settled(robot, modes, timeout=4.5, hold_height_cmd=None, min_z=None, origin=None):
    """Confirm stationary telemetry: speed <= 0.02 m/s and |yaw_rate| <= 0.04 rad/s for >= 0.50 s
    (plus vertical velocity, 3-axis gyro, wheel, and leg joint stillness).
    When hold_height_cmd is set and mode==21, streams attitudeControl(0,0,0,hold_height_cmd)
    continuously so the robot holds the target offset smoothly without snapping back to neutral.
    """
    deadline = time.monotonic() + timeout
    stable_since = None
    last_s = None
    while time.monotonic() < deadline:
        if hold_height_cmd is not None and robot.getCurrentCtrlmode() == 21:
            rc_hold = robot.attitudeControl(0.0, 0.0, 0.0, float(hold_height_cmd))
            if rc_hold != 0:
                raise Hold(f"attitudeControl(0,0,0,{hold_height_cmd:+.3f}) rejected while settling: 0x{rc_hold:x}")
        s = sample(robot)
        if origin is not None:
            check_pose_guards(s, origin, allow_leg_motion=True)
        last_s = s
        now = time.monotonic()
        gyro_norm = max(abs(x) for x in s["gyro_rad_s"])
        height_ok = (min_z is None) or (s["pos_m"][2] >= min_z)
        is_still = (
            s["mode"] in modes
            and height_ok
            and s["horiz_speed_m_s"] <= 0.02
            and abs(s["yaw_rate_rad_s"]) <= 0.04
            and abs(s["body_vel_m_s"][2]) <= 0.03
            and gyro_norm <= 0.04
            and s["max_wheel_vel_rad_s"] <= 0.08
            and s["max_leg_vel_rad_s"] <= 0.10
        )
        if is_still:
            if stable_since is None:
                stable_since = now
            if now - stable_since >= 0.50:
                log(
                    f"Stationary confirmed (0.50 s): mode={s['mode']}, z={s['pos_m'][2]:.4f} m, "
                    f"speed={s['horiz_speed_m_s']:.4f} m/s, yaw_rate={s['yaw_rate_rad_s']:.4f} rad/s."
                )
                return s
        else:
            stable_since = None
        time.sleep(PERIOD)
    raise Hold(f"Could not confirm stationary telemetry in mode(s) {modes} within {timeout:.1f} s (last={last_s})")


def stand_nominal(robot):
    s = sample(robot)
    if s["mode"] == 0:
        log(f"SDK reports damping mode (0) at startup (z={s['pos_m'][2]:.4f} m). Standing up in place.")
        rc = robot.standUp()
        if rc != 0:
            raise Hold(f"standUp() failed with code 0x{rc:x}")
        settled = wait_settled(robot, NOMINAL_UPRIGHT_MODES, timeout=8.0, min_z=0.31)
    elif s["mode"] in NOMINAL_UPRIGHT_MODES:
        # Match live-tested d1_slow_demo_no_check.py: do not re-issue standUp() if already upright in (1, 3, 18)
        log(f"SDK startup mode {s['mode']} (z={s['pos_m'][2]:.4f} m). Checking stable upright posture.")
        min_z = 0.31 if s["pos_m"][2] < 0.31 else None
        settled = wait_settled(robot, NOMINAL_UPRIGHT_MODES, timeout=8.0, min_z=min_z)
    elif s["mode"] == 21:
        log("SDK startup mode 21 (attitude state). Ramping attitudeControl to 0.0 then standUp().")
        for _ in range(5):
            robot.attitudeControl(0.0, 0.0, 0.0, 0.0)
            time.sleep(PERIOD)
        wait_settled(robot, ACTIVE_UPRIGHT_MODES, timeout=4.0, hold_height_cmd=0.0)
        rc = robot.standUp()
        if rc != 0:
            raise Hold(f"standUp() from mode 21 failed with code 0x{rc:x}")
        settled = wait_settled(robot, NOMINAL_UPRIGHT_MODES, timeout=8.0, min_z=0.31)
    else:
        raise Hold(f"Refusing to start posture sweep from unexpected control mode {s['mode']}")
    log(f"Nominal standing settled: mode={settled['mode']}, z={settled['pos_m'][2]:.4f} m, battery={settled['battery_pct']}%.")
    return settled


def stop_and_recover(robot, current_h=0.0):
    """Explicit multi-tier stop escalation:
    1. Smoothly ramp held attitudeControl offset back to 0.0 (avoiding jerky snap-back) + move(0,0,0)
       and confirm stationary (0.5 s).
    2. Restore nominal standing travel posture via standUp() if in mode 21 and re-confirm stationary.
    3. On any failure or guard violation, escalate to passive() damping (0) and confirm stationary.
    4. If connection is lost or passive() fails, emit immediate onsite operator handheld-stop alert.
    """
    if not robot.checkConnect():
        log("ALERT OPERATOR: STOP UNCONFIRMED — SDK CONNECTION LOST. USE HANDHELD STOP IMMEDIATELY!")
        raise Hold("Stop unconfirmed: SDK connection lost")

    if robot.getCurrentCtrlmode() == 0:
        wait_settled(robot, (0,), timeout=3.0)
        return

    try:
        cur_mode = robot.getCurrentCtrlmode()
        if cur_mode == 21:
            h = float(current_h)
            step = 0.20 * PERIOD
            while abs(h) > 1e-4:
                h = 0.0 if abs(h) <= step else (h - math.copysign(step, h))
                rc_att = robot.attitudeControl(0.0, 0.0, 0.0, h)
                if rc_att != 0:
                    raise Hold(f"attitudeControl ramp-to-zero returned 0x{rc_att:x}")
                time.sleep(PERIOD)
            for _ in range(6):
                rc_att = robot.attitudeControl(0.0, 0.0, 0.0, 0.0)
                if rc_att != 0:
                    raise Hold(f"Zero attitudeControl returned 0x{rc_att:x}")
                time.sleep(PERIOD)
        rc_mv = robot.move(0.0, 0.0, 0.0)
        if rc_mv != 0 and cur_mode in NOMINAL_UPRIGHT_MODES:
            raise Hold(f"Zero move(0,0,0) returned 0x{rc_mv:x}")

        settled = wait_settled(robot, (0, *ACTIVE_UPRIGHT_MODES), timeout=4.0, hold_height_cmd=0.0)
        if settled["mode"] == 21:
            rc_st = robot.standUp()
            if rc_st != 0:
                log(f"Warning: standUp() from stationary mode 21 returned 0x{rc_st:x}; verifying stationary hold.")
            settled = wait_settled(robot, (0, *ACTIVE_UPRIGHT_MODES), timeout=5.0)
        log(
            f"Stop confirmed: mode={settled['mode']}, z={settled['pos_m'][2]:.4f} m, "
            f"speed={settled['horiz_speed_m_s']:.4f} m/s, yaw_rate={settled['yaw_rate_rad_s']:.4f} rad/s."
        )
    except (Hold, KeyboardInterrupt, RuntimeError) as exc:
        log(f"Zero-command upright stop/recovery failed ({exc}); escalating to passive() damping stop!")
        if not robot.checkConnect():
            log("ALERT OPERATOR: STOP UNCONFIRMED — SDK CONNECTION LOST. USE HANDHELD STOP IMMEDIATELY!")
            raise Hold("Stop unconfirmed: SDK connection lost") from None
        rc = robot.passive()
        if rc != 0:
            log(f"ALERT OPERATOR: passive() returned 0x{rc:x} — USE HANDHELD STOP IMMEDIATELY!")
            raise Hold(f"Stop unconfirmed: passive() returned 0x{rc:x}") from None
        wait_settled(robot, (0,), timeout=4.0)
        log("Stopped safely in passive damping mode (0).")
        raise Hold(f"Zero-velocity stop escalated to damping mode (0): {exc}") from None


def request_mac_capture(robot, origin, step_index, label, hold_height_cmd=None, allow_damping=False):
    before = sample(robot)
    if allow_damping:
        if before["mode"] != 0:
            raise Hold(f"Expected damping mode (0) for {label}, got {before['mode']}")
    else:
        check_pose_guards(before, origin, allow_leg_motion=False)
    if before["horiz_speed_m_s"] > 0.02 or abs(before["yaw_rate_rad_s"]) > 0.04:
        raise Hold("Refusing frame capture while speed > 0.02 m/s or |yaw_rate| > 0.04 rad/s")

    emit("CAPTURE", {"step_index": step_index, "label": label, "telemetry_before": before})

    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        # Maintain held attitudeControl offset during capture (SDK Guide §6.9 3s watchdog + spring-loaded hold)
        if not allow_damping and hold_height_cmd is not None and robot.getCurrentCtrlmode() == 21:
            rc_keep = robot.attitudeControl(0.0, 0.0, 0.0, float(hold_height_cmd))
            if rc_keep != 0:
                raise Hold(f"Held attitudeControl({hold_height_cmd:+.3f}) keepalive rejected during capture: 0x{rc_keep:x}")

        cur = sample(robot)
        if not allow_damping:
            check_pose_guards(cur, origin, allow_leg_motion=False)
        if cur["horiz_speed_m_s"] > 0.02 or abs(cur["yaw_rate_rad_s"]) > 0.04:
            raise Hold(
                f"Robot moved during frame capture (speed={cur['horiz_speed_m_s']:.4f} m/s, "
                f"yaw_rate={cur['yaw_rate_rad_s']:.4f} rad/s)"
            )
        joint_shift = max(
            max(abs(a - b) for a, b in zip(cur["hip_q_rad"], before["hip_q_rad"])),
            max(abs(a - b) for a, b in zip(cur["knee_q_rad"], before["knee_q_rad"])),
        )
        if joint_shift > 0.045:
            raise Hold(f"Posture shifted by {joint_shift:.4f} rad during frame capture")

        if select.select([sys.stdin], [], [], PERIOD)[0]:
            line = sys.stdin.readline()
            if not line:
                raise Hold("Mac host closed stdin during sweep")
            reply = line.strip()
            if reply != "CAPTURED_OK":
                raise Hold(f"Mac capture reported failure: {reply}")
            after = sample(robot)
            emit("CAPTURED_TELEMETRY", {"step_index": step_index, "label": label, "telemetry_after": after})
            return after
    raise Hold("Timed out waiting for Mac frame capture confirmation")


def ramp_height_offset(robot, origin, current_h, target_h, ramp_rate):
    """Smoothly slew attitudeControl(0,0,0,h) from current_h to target_h at ramp_rate (/s)
    and hold target_h continuously until stationary (zero snap-back jerk).
    """
    before = sample(robot)
    check_pose_guards(before, origin, allow_leg_motion=False)

    h = float(current_h)
    target = float(target_h)
    max_dh = max(0.002, abs(float(ramp_rate)) * PERIOD)
    n_steps = max(1, int(math.ceil(abs(target - h) / max_dh)))
    for k in range(1, n_steps + 1):
        s = sample(robot)
        check_pose_guards(s, origin, allow_leg_motion=True)
        h = current_h + (target - current_h) * (k / n_steps)
        # Positional (0, 0, 0, h): keeps all 3 rotational commands strictly 0.0
        rc = robot.attitudeControl(0.0, 0.0, 0.0, h)
        if rc != 0:
            raise Hold(f"attitudeControl(0,0,0,{h:+.3f}) rejected with code 0x{rc:x}")
        time.sleep(PERIOD)

    after = wait_settled(robot, ACTIVE_UPRIGHT_MODES, timeout=3.5, hold_height_cmd=target, origin=origin)
    check_pose_guards(after, origin, allow_leg_motion=False)

    joint_delta = sum(
        abs(a - b) for a, b in zip(after["knee_q_rad"], before["knee_q_rad"])
    ) / 4.0 + sum(
        abs(a - b) for a, b in zip(after["hip_q_rad"], before["hip_q_rad"])
    ) / 4.0
    return after, joint_delta, target


def main():
    cfg = json.loads(sys.argv[1])
    down_steps = int(cfg["down_steps"])
    up_steps = int(cfg["up_steps"])
    max_height_cmd = abs(float(cfg["height_vel"]))
    ramp_rate = abs(float(cfg.get("ramp_rate", 0.12)))
    capture_damping_start = bool(cfg.get("capture_damping_start", True))
    simulate = bool(cfg.get("simulate", False))
    fault = cfg.get("fault")

    if max_height_cmd > 0.25 or ramp_rate > 0.25:
        raise Hold("Refusing unsafe sweep parameters on VM worker (height_cmd <= 0.25, ramp_rate <= 0.25 /s)")

    def on_signal(signum, _frame):
        raise Hold(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, on_signal)

    robot = connect_sdk(simulate=simulate, fault=fault)
    current_h = 0.0
    try:
        step_idx = 0
        s0 = sample(robot)
        if capture_damping_start and s0["mode"] == 0:
            log(f"Robot is stationary in damping mode (0) at z={s0['pos_m'][2]:.4f} m; capturing low anchor before standing.")
            low_settled = wait_settled(robot, (0,), timeout=3.0)
            request_mac_capture(robot, low_settled, step_idx, "damping_low", allow_damping=True)
            step_idx += 1

        origin = stand_nominal(robot)
        request_mac_capture(robot, origin, step_idx, "nominal_start")
        step_idx += 1

        # Smoothly sweep downward to held offsets, then upward through neutral to upper offsets
        down_targets = [-max_height_cmd * (i + 1) / down_steps for i in range(down_steps)]
        for i, target_h in enumerate(down_targets):
            log(f"Smooth ramp down {i + 1}/{len(down_targets)}: offset {current_h:+.3f} -> {target_h:+.3f} (rate={ramp_rate:.2f}/s)")
            after, j_delta, current_h = ramp_height_offset(robot, origin, current_h, target_h, ramp_rate)
            dz_cm = (after["pos_m"][2] - origin["pos_m"][2]) * 100.0
            log(f"  Held & settled: z={after['pos_m'][2]:.4f} m (dz={dz_cm:+.2f} cm vs stand), mean hip+knee change={math.degrees(j_delta):.2f} deg")
            request_mac_capture(robot, origin, step_idx, f"down_{i + 1:02d}", hold_height_cmd=current_h)
            step_idx += 1
            if i > 0 and j_delta < 0.004:
                log("  Soft lower posture limit detected cleanly; stopping further downward offsets.")
                break

        up_targets = [0.0] + [max_height_cmd * (i + 1) / up_steps for i in range(up_steps)] if up_steps > 0 else [0.0]
        for i, target_h in enumerate(up_targets):
            log(f"Smooth ramp up {i + 1}/{len(up_targets)}: offset {current_h:+.3f} -> {target_h:+.3f} (rate={ramp_rate:.2f}/s)")
            after, j_delta, current_h = ramp_height_offset(robot, origin, current_h, target_h, ramp_rate)
            dz_cm = (after["pos_m"][2] - origin["pos_m"][2]) * 100.0
            log(f"  Held & settled: z={after['pos_m'][2]:.4f} m (dz={dz_cm:+.2f} cm vs stand), mean hip+knee change={math.degrees(j_delta):.2f} deg")
            label = "attitude_neutral" if abs(target_h) < 1e-6 else f"up_{i:02d}"
            request_mac_capture(robot, origin, step_idx, label, hold_height_cmd=current_h)
            step_idx += 1
            if i > 0 and j_delta < 0.004:
                log("  Soft upper posture limit detected cleanly; stopping further upward offsets.")
                break

        if abs(current_h) > 1e-4:
            log(f"Smoothly returning attitude offset {current_h:+.3f} -> 0.000 before standUp()...")
            _, _, current_h = ramp_height_offset(robot, origin, current_h, 0.0, ramp_rate)

        log("Restoring nominal standing travel posture via standUp()...")
        rc = robot.standUp()
        if rc != 0:
            log(f"Warning: final standUp() returned 0x{rc:x}; verifying stationary settlement.")
        wait_settled(robot, ACTIVE_UPRIGHT_MODES, timeout=5.0, min_z=0.31)
        request_mac_capture(robot, origin, step_idx, "nominal_end")
        emit("COMPLETE", {"total_captures": step_idx + 1})
    except Hold as exc:
        log(f"GUARD TRIPPED: {exc}")
        raise
    finally:
        stop_and_recover(robot, current_h=current_h)


if __name__ == "__main__":
    try:
        main()
    except Hold as exc:
        log(f"HOLD: {exc}")
        sys.exit(2)
'''


def find_bin(name: str) -> str:
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = Path(prefix) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Required binary {name!r} not found")
    return found


def probe_rtsp(rtsp_url: str) -> dict:
    ffprobe = find_bin("ffprobe")
    res = subprocess.run(
        [
            ffprobe, "-v", "error", "-rtsp_transport", "tcp", "-timeout", "4000000",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate",
            "-of", "json", rtsp_url,
        ],
        capture_output=True,
        text=True,
        timeout=12,
    )
    if res.returncode != 0:
        raise RuntimeError(f"RTSP precheck failed ({rtsp_url}): {res.stderr.strip()}")
    streams = json.loads(res.stdout).get("streams") or []
    if not streams:
        raise RuntimeError("No video stream found on RTSP URL")
    return streams[0]


def capture_single_png(rtsp_url: str, dest: Path) -> None:
    ffmpeg = find_bin("ffmpeg")
    res = subprocess.run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-rtsp_transport", "tcp", "-timeout", "4000000",
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-i", rtsp_url, "-map", "0:v:0", "-frames:v", "1",
            "-f", "image2", "-update", "1", str(dest),
        ],
        capture_output=True,
        text=True,
        timeout=12,
    )
    if res.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg frame capture failed: {res.stderr.strip() or 'empty output'}")


class LiveRTSPFrameGrabber:
    """Persistent native-resolution bgr24 RTSP reader so stationary frame grabs take ~0.12 s instead of ~2.5 s."""

    def __init__(self, rtsp_url: str, width: int, height: int):
        self.rtsp_url = rtsp_url
        self.width = width
        self.height = height
        self.frame_bytes = width * height * 3
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._latest_mono: float = 0.0
        self._frame_seq: int = 0
        self._closed = False
        self._err: str | None = None
        ffmpeg = find_bin("ffmpeg")
        cmd = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-rtsp_transport", "tcp", "-timeout", "5000000",
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-i", rtsp_url, "-map", "0:v:0", "-an", "-sn",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        assert self._proc.stdout is not None
        try:
            while not self._closed:
                buf = bytearray()
                while len(buf) < self.frame_bytes and not self._closed:
                    chunk = self._proc.stdout.read(self.frame_bytes - len(buf))
                    if not chunk:
                        err = self._proc.stderr.read().decode("utf-8", errors="replace").strip() if self._proc.stderr else ""
                        with self._cond:
                            self._err = err or "RTSP stream closed"
                            self._cond.notify_all()
                        return
                    buf.extend(chunk)
                if len(buf) == self.frame_bytes:
                    arr = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
                    ts = time.monotonic()
                    with self._cond:
                        self._latest_frame = arr
                        self._latest_mono = ts
                        self._frame_seq += 1
                        self._cond.notify_all()
        except Exception as exc:
            with self._cond:
                self._err = str(exc)
                self._cond.notify_all()

    def save_fresh_png(self, dest: Path, min_after_mono: float, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if self._latest_frame is not None and self._latest_mono >= min_after_mono:
                    frame = self._latest_frame.copy()
                    break
                if self._err is not None:
                    raise RuntimeError(f"Live RTSP grabber error: {self._err}")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise RuntimeError("Timed out waiting for fresh post-settle frame from live RTSP stream")
                self._cond.wait(timeout=min(0.2, rem))
        if not cv2.imwrite(str(dest), frame) or not dest.is_file() or dest.stat().st_size == 0:
            raise RuntimeError(f"Failed to encode PNG to {dest}")

    def close(self) -> None:
        self._closed = True
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()


def camera_preflight(rtsp_url: str, calib_path: Path, allow_uncalibrated: bool, precheck_dir: Path) -> dict:
    stream = probe_rtsp(rtsp_url)
    width, height = int(stream["width"]), int(stream["height"])

    if not allow_uncalibrated:
        if not calib_path.is_file():
            raise RuntimeError(
                f"Calibration file {calib_path} missing. Run scripts/d1_calibrate.py first (or pass --allow-uncalibrated)."
            )
        calib = json.loads(calib_path.read_text())
        cw, ch = int(calib["image_width"]), int(calib["image_height"])
        if (width, height) != (cw, ch):
            raise RuntimeError(
                f"Stream resolution {width}x{height} does not match calibration {cw}x{ch}. SDK not started."
            )

    precheck_dir.mkdir(parents=True, exist_ok=True)
    f0 = precheck_dir / "precheck_0.png"
    f1 = precheck_dir / "precheck_1.png"
    capture_single_png(rtsp_url, f0)
    time.sleep(0.45)
    capture_single_png(rtsp_url, f1)
    if f0.read_bytes() == f1.read_bytes():
        raise RuntimeError("Two RTSP precheck frames were byte-identical; stream freshness unverified. SDK not started.")
    return stream


def run_simulated_worker(args: argparse.Namespace) -> int:
    """Run VM_WORKER_CODE locally against SimulatedWheeledHighLevel (zero network/SDK connection)."""
    worker_cfg = {
        "down_steps": args.down_steps,
        "up_steps": args.up_steps,
        "height_vel": args.height_vel,
        "ramp_rate": args.ramp_rate,
        "capture_damping_start": not args.no_damping_start,
        "simulate": True,
        "fault": args.fault,
    }
    cmd = [sys.executable, "-u", "-c", VM_WORKER_CODE, json.dumps(worker_cfg)]
    captures = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        assert proc.stdout is not None and proc.stdin is not None
        try:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                if not line.startswith(SWEEP_PREFIX):
                    print(f"[SIM-WORKER] {line}")
                    continue
                rest = line[len(SWEEP_PREFIX):]
                event, payload_str = rest.split(" ", 1)
                payload = json.loads(payload_str)
                if event == "CAPTURE":
                    captures += 1
                    with suppress(BrokenPipeError):
                        proc.stdin.write("CAPTURED_OK\n")
                        proc.stdin.flush()
                elif event == "COMPLETE":
                    print(f"[SIM-HOST] Completed {payload['total_captures']} simulated stationary captures.")
        finally:
            with suppress(BrokenPipeError):
                proc.stdin.close()
        rc = proc.wait()
    print(f"[SIM-HOST] Worker exited with status {rc} (captures={captures}, fault={args.fault!r}).")
    return rc


def print_execution_gates(args: argparse.Namespace) -> int:
    print("=== D1 Posture-Sweep Supervised Worker (Prepared — NOT Executed) ===")
    print("Live execution requires passing `--execute-live` ONLY after verifying all physical gates:")
    print("  1. Exclusive controller ownership: no competing SDK client; `.drive.lock` free; onsite operator holding handheld RC (`L1+R1` / `L2+R2`).")
    print("  2. Wheeled SDK binding: `mc_sdk_zsl_1w_py.HighLevel` over `francis@192.168.64.18` -> `192.168.234.1:43988`, positional `attitudeControl(0.0, 0.0, 0.0, height_offset)` ramped smoothly and held during capture.")
    print(
        f"  3. Conservative offset bounds: down_steps={args.down_steps}, up_steps={args.up_steps}, "
        f"max_height_cmd={args.height_vel:.3f} (<=0.25), ramp_rate={args.ramp_rate:.2f}/s (<=0.25), "
        f"capture_damping_start={not args.no_damping_start}."
    )
    print("  4. Stationary confirmation: speed <= 0.02 m/s and |yaw_rate| <= 0.04 rad/s continuously for >= 0.50 s before every capture and after final stop; standUp() height >= 0.31 m verified.")
    print("  5. Camera & calibration readiness: native RTSP stream live, non-identical precheck frames, and `calibration.json` matching stream resolution.")
    print("  6. Current physical clearance: unobstructed vertical standing/squatting envelope around body and legs.")
    print("\nTo verify the worker state machine and fault escalation offline right now, run:")
    print("  .venv/bin/python scripts/d1_posture_sweep.py --simulate-worker")
    return 0


def validate_bounds(args: argparse.Namespace) -> None:
    if not (0.01 <= args.height_vel <= 0.25):
        raise ValueError("--height-vel / max height offset must stay within conservative bounds [0.01, 0.25]")
    if not (0.02 <= args.ramp_rate <= 0.25):
        raise ValueError("--ramp-rate must stay within conservative bounds [0.02, 0.25] /s")
    if not (0.20 <= args.step_seconds <= 0.60):
        raise ValueError("--step-seconds must stay within conservative bounds [0.20, 0.60] s")
    if not (1 <= args.down_steps <= 6) or not (0 <= args.up_steps <= 4):
        raise ValueError("Step counts exceed conservative bounds (down_steps in [1,6], up_steps in [0,4])")


def run_live_sweep(args: argparse.Namespace) -> int:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir = args.out_dir or (EVIDENCE / f"sweep-{stamp}")
    images_dir = session_dir / "images"
    precheck_dir = session_dir / "precheck"
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    lock_path = EVIDENCE / ".drive.lock"
    with lock_path.open("a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another D1 controller holds .drive.lock; aborting before SDK connection.") from None

        print(f"Preflight: checking RTSP camera {args.rtsp} with SDK CLOSED...")
        stream_info = camera_preflight(args.rtsp, args.calib, args.allow_uncalibrated, precheck_dir)
        print(
            f"Camera ready: {stream_info['width']}x{stream_info['height']} "
            f"({stream_info.get('codec_name')}, {stream_info.get('r_frame_rate')} fps)."
        )

        images_dir.mkdir(parents=True, exist_ok=True)
        worker_cfg = {
            "down_steps": args.down_steps,
            "up_steps": args.up_steps,
            "height_vel": args.height_vel,
            "ramp_rate": args.ramp_rate,
            "capture_damping_start": not args.no_damping_start,
        }
        remote_cmd = (
            "exec python3.10 -u -c "
            + shlex.quote(VM_WORKER_CODE)
            + " "
            + shlex.quote(json.dumps(worker_cfg))
        )
        ssh_cmd = [
            "ssh", "-T",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            "-o", "IdentitiesOnly=yes",
            "-i", str(Path.home() / ".ssh" / "d1_nav2"),
            "-o", "ConnectTimeout=5",
            "-o", "ServerAliveInterval=3",
            "-o", "ServerAliveCountMax=2",
            args.vm,
            remote_cmd,
        ]

        captures_meta: list[dict] = []
        audit_events: list[dict] = []
        vm_console_lines: list[str] = []
        completed_cleanly = False

        grabber = LiveRTSPFrameGrabber(
            args.rtsp,
            int(stream_info["width"]),
            int(stream_info["height"]),
        )
        try:
            # Confirm live persistent stream delivers a decoded frame before connecting SDK
            grabber.save_fresh_png(precheck_dir / "live_stream_ready.png", min_after_mono=time.monotonic(), timeout=6.0)
            print(f"Persistent 1080p stream warmed up. Launching supervised VM posture worker on {args.vm}. Have handheld RC ready.")

            with subprocess.Popen(ssh_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as worker:
                assert worker.stdout is not None and worker.stdin is not None
                try:
                    for raw_line in worker.stdout:
                        line = raw_line.rstrip("\n")
                        if not line.startswith(SWEEP_PREFIX):
                            vm_console_lines.append(line)
                            print(f"[VM] {line}", flush=True)
                            continue

                        rest = line[len(SWEEP_PREFIX):]
                        event, payload_str = rest.split(" ", 1)
                        payload = json.loads(payload_str)
                        audit_events.append({"event": event, "payload": payload})

                        if event == "CAPTURE":
                            idx = int(payload["step_index"])
                            label = str(payload["label"])
                            img_name = f"pose_{idx:02d}_{label}.png"
                            img_path = images_dir / img_name
                            try:
                                t_cap0 = time.monotonic()
                                try:
                                    # Wait >=0.08 s past CAPTURE request so frame is strictly post-settle
                                    grabber.save_fresh_png(img_path, min_after_mono=t_cap0 + 0.08, timeout=4.0)
                                except Exception:
                                    capture_single_png(args.rtsp, img_path)
                                cap_dt = time.monotonic() - t_cap0
                                captures_meta.append({
                                    "step_index": idx,
                                    "label": label,
                                    "file": img_name,
                                    "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "capture_duration_s": round(cap_dt, 3),
                                })
                                print(f"[Mac] Captured {img_name} ({cap_dt:.2f} s)", flush=True)
                                worker.stdin.write("CAPTURED_OK\n")
                                worker.stdin.flush()
                            except Exception as exc:
                                print(f"[Mac] Capture error: {exc}", file=sys.stderr, flush=True)
                                with suppress(BrokenPipeError):
                                    worker.stdin.write(f"CAPTURE_ERROR:{exc}\n")
                                    worker.stdin.flush()
                        elif event == "COMPLETE":
                            completed_cleanly = True
                            print(f"[Mac] Sweep complete ({payload['total_captures']} stationary views).", flush=True)
                finally:
                    with suppress(BrokenPipeError):
                        worker.stdin.close()
                rc = worker.wait()
        finally:
            grabber.close()

        (session_dir / "worker_console.log").write_text("\n".join(vm_console_lines) + "\n")

        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "stream": stream_info,
            "calibration_file": str(args.calib) if args.calib.is_file() else None,
            "sweep_command_parameters_not_a_measured_baseline": worker_cfg,
            "note": (
                "Commanded height_vel * step_seconds is NOT a measured camera baseline. "
                "Reconstruction consumes images only; measure camera baseline from reconstructed poses."
            ),
            "completed_cleanly": completed_cleanly and rc == 0,
            "captures": captures_meta,
        }
        (session_dir / "capture_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (session_dir / "safety_audit_telemetry.json").write_text(json.dumps(audit_events, indent=2) + "\n")

        print(f"Saved sweep images & manifest to: {session_dir}")
        if rc != 0 or not completed_cleanly:
            raise RuntimeError(f"Posture sweep ended with non-zero worker status ({rc}). Inspect logs and robot pose.")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vm", default=DEFAULT_VM, help="Ubuntu VM SSH target")
    parser.add_argument("--rtsp", default=DEFAULT_RTSP, help="D1 RTSP stream URL")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB, help="Path to calibration.json")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output session directory")
    parser.add_argument("--down-steps", type=int, default=3, help="Smooth downward held-offset steps (default: 3)")
    parser.add_argument("--up-steps", type=int, default=2, help="Smooth upward held-offset steps past neutral (default: 2)")
    parser.add_argument("--height-vel", "--max-height-cmd", dest="height_vel", type=float, default=0.18, help="Max held attitudeControl height offset (default: 0.18, max: 0.25)")
    parser.add_argument("--ramp-rate", type=float, default=0.12, help="Smooth slew rate for attitudeControl height ramp in /s (default: 0.12, max: 0.25)")
    parser.add_argument("--step-seconds", type=float, default=0.25, help="(Legacy compatibility arg; smooth ramp uses --ramp-rate)")
    parser.add_argument("--no-damping-start", action="store_true", help="Skip capturing a stationary low-anchor frame if robot starts in damping mode (0)")
    parser.add_argument("--allow-uncalibrated", action="store_true", help="Allow sweep capture before calibration.json exists")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--execute-live",
        action="store_true",
        help="Explicit authorization flag required to connect to VM/SDK and run a physical sweep",
    )
    mode_group.add_argument(
        "--simulate-worker",
        action="store_true",
        help="Run VM posture-sweep worker offline against an in-process mock wheeled SDK",
    )
    parser.add_argument(
        "--fault",
        choices=(
            "horiz_drift",
            "yaw_rate",
            "mode_drop",
            "battery_low",
            "joint_shift_capture",
            "zero_stop_fail",
            "sdk_disconnect",
        ),
        default=None,
        help="Inject a synthetic safety fault during --simulate-worker",
    )
    args = parser.parse_args()
    if args.fault and not args.simulate_worker:
        parser.error("--fault is only valid with --simulate-worker")

    validate_bounds(args)
    if args.simulate_worker:
        return run_simulated_worker(args)
    if not args.execute_live:
        return print_execution_gates(args)
    return run_live_sweep(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Sweep ended: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
