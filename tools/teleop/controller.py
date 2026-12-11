"""Pure control-chain logic for keyboard teleoperation.

ZERO dependency on robot_tasks / Isaac Sim / numpy.  This module owns the
entire control chain: key mapping, arm/speed selection, long-press detection,
and end-effector-frame jog math.  It can be edited, imported and unit-tested
standalone.  The simulation side lives only in r5_bridge.py.

Every helper returns plain Python values (tuples, floats, dataclasses) so the
bridge is a thin, replaceable adapter.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field

try:  # POSIX-only terminal control; unavailable on Windows where self-test runs.
    import select
    import termios
    import tty

    _HAS_TERMIOS = True
except ImportError:  # pragma: no cover
    select = termios = tty = None
    _HAS_TERMIOS = False

# --- Key map. Axes follow the repo TCP convention (operating_notes.py):
# +X forward along fingers, +Y jaw closing, +Z transverse.
# Signs are design choices; flip here to invert a direction. ---
TRANSLATE = {
    "w": (1.0, 0.0, 0.0),   # forward  +X
    "s": (-1.0, 0.0, 0.0),  # backward -X
    "a": (0.0, -1.0, 0.0),  # left     -Y
    "d": (0.0, 1.0, 0.0),   # right    +Y
    "q": (0.0, 0.0, 1.0),   # up       +Z
    "e": (0.0, 0.0, -1.0),  # down     -Z
}
ROTATE = {"j": 1.0, "k": -1.0}  # wrist CW/CCW about local +X
ARM_KEYS = {"l": "left", "r": "right"}
SPEED_KEYS = {"1": 1, "2": 2, "3": 3, "4": 4}
GRIP_CLOSE, GRIP_OPEN = "z", "x"

HELP = (
    "L/R select arm | W S A D Q E jog TCP fwd/back/left/right/up/down in EEF frame | "
    "Z/X close/open gripper | J/K wrist CW/CCW | 1 2 3 4 = x1/x2/x3/x4 | H help | P state | Ctrl-C quit\n"
)


# --------------------------------------------------------------------------- #
# Quaternion / pose math (pure). Poses are (x, y, z, qw, qx, qy, qz).            #
# --------------------------------------------------------------------------- #
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_from_axis_angle(axis, angle_rad):
    n = math.sqrt(sum(float(v) ** 2 for v in axis))
    x, y, z = (float(v) / n for v in axis)
    s = math.sin(angle_rad / 2.0)
    return (math.cos(angle_rad / 2.0), x * s, y * s, z * s)


def rotate_vector(q, v):
    ux, uy, uz = q[1], q[2], q[3]
    tx = uy * v[2] - uz * v[1]
    ty = uz * v[0] - ux * v[2]
    tz = ux * v[1] - uy * v[0]
    rx = uy * tz - uz * ty
    ry = uz * tx - ux * tz
    rz = ux * ty - uy * tx
    t, r = (tx, ty, tz), (rx, ry, rz)
    return tuple(v[i] + 2.0 * (q[0] * t[i] + r[i]) for i in range(3))


def quat_normalize(q):
    n = math.sqrt(sum(float(v) ** 2 for v in q))
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(float(v) / n for v in q)


def jog_pose(pose_wxyz, translation_local, rotation_deg):
    """Apply a local-frame jog to a world TCP pose; returns a world pose."""
    q = quat_normalize(tuple(pose_wxyz[3:]))
    dx, dy, dz = rotate_vector(q, translation_local)
    nq = quat_mul(q, quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(rotation_deg))) \
        if abs(rotation_deg) > 1e-12 else q
    return (pose_wxyz[0] + dx, pose_wxyz[1] + dy, pose_wxyz[2] + dz, *quat_normalize(nq))


# --------------------------------------------------------------------------- #
# Control state                                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class ControlConfig:
    step_m: float = 0.005         # metres per jog step at x1
    rot_deg: float = 3.0          # degrees per jog step at x1
    hold_timeout_s: float = 0.60  # terminal auto-repeat gap => "released"
    poll_s: float = 0.02


def motion_from_held(held_keys, speed, cfg):
    """Pure: map a set of held keys to scaled (translation, rotation_deg)."""
    trans = [0.0, 0.0, 0.0]
    rot = 0.0
    for key in held_keys:
        if key in TRANSLATE:
            ax = TRANSLATE[key]
            for i in range(3):
                trans[i] += ax[i]
        elif key in ROTATE:
            rot += ROTATE[key]
    return tuple(v * speed for v in trans), rot * cfg.rot_deg * speed


def intent_from(arm, speed, held_keys, grip, cfg, measured_pose):
    """Pure: build a MotionIntent from an input snapshot (terminal or web)."""
    if grip is None and arm is None:
        return None
    target = None
    if arm is not None and measured_pose is not None:
        trans, rot = motion_from_held(held_keys, speed, cfg)
        if any(abs(v) > 1e-12 for v in trans) or abs(rot) > 1e-12:
            target = jog_pose(measured_pose, tuple(v * cfg.step_m for v in trans), rot)
    if target is None and grip is None:
        return None
    return MotionIntent(arm=arm, target_pose=target, grip=grip)


@dataclass
class MotionIntent:
    """Pure output of the control chain, consumed by the simulation bridge."""
    arm: str | None
    target_pose: tuple | None     # world TCP pose (7) if a jog step is active
    grip: float | None            # normalized gripper target if pending


@dataclass
class TeleopState:
    cfg: ControlConfig
    arm: str | None = None
    speed: int = 1
    held: dict[str, float] = field(default_factory=dict)
    grip: float | None = None
    print_state: bool = False

    def key_down(self, key, now):
        key = key.lower()
        if key in ARM_KEYS:
            if self.arm != ARM_KEYS[key]:
                self.arm, self.print_state = ARM_KEYS[key], True
            return
        if key in SPEED_KEYS:
            lvl = SPEED_KEYS[key]
            if self.speed != lvl:
                self.speed, self.print_state = lvl, True
            return
        if key in (GRIP_CLOSE, GRIP_OPEN):
            self.grip = 0.0 if key == GRIP_CLOSE else 1.0
            return
        if key in TRANSLATE or key in ROTATE:
            self.held[key] = now

    def expire(self, now):
        """Drop keys whose terminal auto-repeat stopped."""
        for k in [k for k, t in self.held.items() if now - t > self.cfg.hold_timeout_s]:
            self.held.pop(k, None)

    def active_motion(self, now):
        """Return (local_translation_scaled, rotation_deg_scaled) for held keys."""
        self.expire(now)
        return motion_from_held(self.held.keys(), self.speed, self.cfg)

    def intent(self, now, measured_pose):
        """Compute the next MotionIntent from held keys and the measured TCP pose.

        `measured_pose` is supplied by the bridge (simulation side); this module
        never reads simulation state itself.  Returns None when nothing to do.
        """
        grip, self.grip = self.grip, None
        return intent_from(self.arm, self.speed, self.held.keys(), grip, self.cfg, measured_pose)


def read_keys(fd, timeout_s):
    ready, _, _ = select.select([fd], [], [], timeout_s)
    if not ready:
        return ""
    try:
        return os.read(fd, 256).decode("utf-8", "replace")
    except OSError:
        return ""


class Keyboard:
    """Raw-TTY keyboard context manager. Simulation-agnostic."""

    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.saved = None

    def __enter__(self):
        if not _HAS_TERMIOS:
            raise RuntimeError("raw keyboard requires POSIX termios (run under SSH/Linux)")
        if not os.isatty(self.fd):
            raise RuntimeError("teleop needs an interactive TTY; run it directly under SSH")
        self.saved = termios.tcgetattr(self.fd)
        tty.setraw(self.fd)
        return self

    def __exit__(self, *_):
        if self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)


def self_test():
    # quaternion rotation: +90deg about Z maps X -> Y
    q = quat_from_axis_angle((0, 0, 1), math.pi / 2)
    v = rotate_vector(q, (1, 0, 0))
    assert abs(v[0]) < 1e-9 and abs(v[1] - 1.0) < 1e-9, v
    # local translation applied to identity pose
    moved = jog_pose((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), (0.01, 0.0, 0.0), 0.0)
    assert abs(moved[0] - 0.01) < 1e-9, moved

    cfg = ControlConfig()
    st = TeleopState(cfg)
    now = time.monotonic()
    pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    st.key_down("w", now)
    assert st.intent(now, pose) is None           # no arm selected yet
    st.key_down("r", now)
    st.key_down("3", now)
    st.key_down("w", now)
    intent = st.intent(now, pose)
    assert intent.arm == "right" and intent.target_pose is not None
    assert abs(intent.target_pose[0] - 0.015) < 1e-9, intent  # 0.005 * 3
    st.expire(now + cfg.hold_timeout_s + 0.05)
    assert st.intent(now + cfg.hold_timeout_s + 0.05, pose) is None  # released
    st.key_down("z", now)
    gi = st.intent(now, pose)
    assert gi.grip == 0.0, gi
    print("CONTROLLER_SELF_TEST_OK")


if __name__ == "__main__":
    self_test()
