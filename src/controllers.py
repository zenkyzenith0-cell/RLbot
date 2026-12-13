"""Low-level math and PD controllers for Rocket League (RLBot)."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


@dataclass
class Vec3:
    x: float
    y: float
    z: float

    @classmethod
    def from_rl(cls, v) -> "Vec3":
        return cls(float(v.x), float(v.y), float(v.z))

    def __add__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: float) -> "Vec3":
        return Vec3(self.x * s, self.y * s, self.z * s)

    def dot(self, o: "Vec3") -> float:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: "Vec3") -> "Vec3":
        return Vec3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def length(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def flat_length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec3":
        l = self.length()
        if l < 1e-6:
            return Vec3(0.0, 0.0, 0.0)
        return Vec3(self.x / l, self.y / l, self.z / l)

    def flat(self) -> "Vec3":
        return Vec3(self.x, self.y, 0.0)


@dataclass
class Orientation:
    forward: Vec3
    right: Vec3
    up: Vec3

    @classmethod
    def from_rotator(cls, rot) -> "Orientation":
        cp = math.cos(rot.pitch)
        sp = math.sin(rot.pitch)
        cy = math.cos(rot.yaw)
        sy = math.sin(rot.yaw)
        cr = math.cos(rot.roll)
        sr = math.sin(rot.roll)

        forward = Vec3(cp * cy, cp * sy, sp)
        right = Vec3(
            cy * sp * sr - cr * sy,
            sy * sp * sr + cr * cy,
            -cp * sr,
        )
        up = Vec3(
            -cr * cy * sp - sr * sy,
            -cr * sy * sp + sr * cy,
            cp * cr,
        )
        return cls(forward, right, up)

    def to_local(self, v: Vec3) -> Vec3:
        return Vec3(v.dot(self.forward), v.dot(self.right), v.dot(self.up))


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def steer_towards(ori: Orientation, car_pos: Vec3, target: Vec3) -> tuple[float, float]:
    """Return (steer, local_angle_rad) to steer toward a 3D target on the ground."""
    rel = ori.to_local(target - car_pos)
    angle = math.atan2(rel.y, rel.x)
    steer = clamp(angle * 3.2, -1.0, 1.0)
    return steer, angle


def pd_aerial_orient(
    ori: Orientation,
    ang_vel_world: Vec3,
    target_forward: Vec3,
    target_up: Vec3 = Vec3(0.0, 0.0, 1.0),
) -> tuple[float, float, float]:
    """PD controller for 3D aerial orientation returning (pitch, yaw, roll)."""
    f_des = target_forward.normalized()
    if f_des.length() < 1e-4:
        f_des = ori.forward

    # Project desired up orthogonal to f_des
    u_proj = target_up - f_des * target_up.dot(f_des)
    u_des = u_proj.normalized() if u_proj.length() > 1e-4 else ori.up

    # Local frame errors
    f_loc = ori.to_local(f_des)
    u_loc = ori.to_local(u_des)
    w_loc = ori.to_local(ang_vel_world)

    pitch_err = math.atan2(f_loc.z, f_loc.x)
    yaw_err = math.atan2(f_loc.y, f_loc.x)
    roll_err = math.atan2(-u_loc.y, u_loc.z)

    kp_py, kd_py = 4.5, 0.85
    kp_r, kd_r = 3.2, 0.65

    pitch = clamp(kp_py * pitch_err - kd_py * w_loc.y, -1.0, 1.0)
    yaw = clamp(kp_py * yaw_err + kd_py * w_loc.z, -1.0, 1.0)
    roll = clamp(kp_r * roll_err - kd_r * w_loc.x, -1.0, 1.0)
    return pitch, yaw, roll
