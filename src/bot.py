"""ZenithHybrid — Hybrid RLBot Agent for Rocket League (1v1 / 2v2 / 3v3)."""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import types

# Python 3.12+ removed `imp`, which flatbuffers==1.12 (rlbot dep) imports
if "imp" not in sys.modules:
    _imp = types.ModuleType("imp")
    _imp.find_module = lambda name: (None, None, None) if importlib.util.find_spec(name) else None
    _imp.load_source = lambda name, path: importlib.util.module_from_spec(
        importlib.util.spec_from_file_location(name, path)
    )
    sys.modules["imp"] = _imp

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rlbot.agents.base_agent import BaseAgent, SimpleControllerState
from rlbot.utils.structures.game_data_struct import GameTickPacket

from src.controllers import Orientation, Vec3, clamp, pd_aerial_orient, steer_towards

GOAL_Y = 5120.0
CAR_MAX_SPEED = 2300.0
GRAVITY_Z = -650.0


class ZenithHybrid(BaseAgent):
    """Deterministic physics + BallPrediction + Aerial + Shadow Defense + Speedflip Kickoff."""

    def initialize_agent(self):
        self.controller = SimpleControllerState()
        self.dodge_active = False
        self.dodge_start = 0.0
        self.dodge_pitch = -1.0
        self.dodge_yaw = 0.0
        self.aerialing = False
        self.kickoff_side = 0.0
        self.team_sign = 1.0 if self.team == 0 else -1.0
        self.opp_goal = Vec3(0.0, GOAL_Y * self.team_sign, 120.0)
        self.own_goal = Vec3(0.0, -GOAL_Y * self.team_sign, 120.0)

    def _start_dodge(self, now: float, pitch: float, yaw: float) -> None:
        self.dodge_active = True
        self.dodge_start = now
        self.dodge_pitch = clamp(pitch, -1.0, 1.0)
        self.dodge_yaw = clamp(yaw, -1.0, 1.0)

    def _step_dodge(self, now: float) -> SimpleControllerState:
        dt = now - self.dodge_start
        c = SimpleControllerState()
        c.throttle = 1.0
        if dt < 0.07:
            c.jump = True
        elif dt < 0.12:
            c.jump = False
        elif dt < 0.22:
            c.jump = True
            c.pitch = self.dodge_pitch
            c.yaw = self.dodge_yaw
        elif dt < 0.55:
            c.jump = False
            c.pitch = self.dodge_pitch
            c.yaw = self.dodge_yaw
        else:
            self.dodge_active = False
        return c

    def _nearest_boost_pad(self, packet: GameTickPacket, car_pos: Vec3) -> Vec3 | None:
        info = self.get_field_info()
        best_pos = None
        best_score = 1e9
        for i in range(info.num_boosts):
            pad = info.boost_pads[i]
            state = packet.game_boosts[i]
            if not state.is_active:
                continue
            p = Vec3.from_rl(pad.location)
            d = (p - car_pos).flat_length()
            # Prefer full pads slightly when nearby
            score = d * (0.65 if pad.is_full_boost else 1.0)
            if score < best_score:
                best_score = score
                best_pos = p
        return best_pos

    def _find_intercept(self, packet: GameTickPacket, car_pos: Vec3, car_speed: float, car_boost: float):
        pred = self.get_ball_prediction_struct()
        if pred is None or pred.num_slices == 0:
            return Vec3.from_rl(packet.game_ball.physics.location), 0.1, False

        now = packet.game_info.seconds_elapsed
        est_speed = max(1100.0, car_speed + (450.0 if car_boost > 20.0 else 0.0))

        best_loc = Vec3.from_rl(packet.game_ball.physics.location)
        best_t = 0.1
        best_aerial = False

        # Scan slices (step 3 = 40 Hz resolution over 3.5s)
        for i in range(0, min(pred.num_slices, 420), 3):
            sl = pred.slices[i]
            t = sl.game_seconds - now
            if t < 0.05:
                continue
            loc = Vec3.from_rl(sl.physics.location)
            dist = (loc - car_pos).length()
            if loc.z <= 145.0:
                if dist / est_speed <= t:
                    return loc, t, False
            elif loc.z <= 900.0 and car_boost >= 28.0:
                # Rough aerial reachability check
                if dist / max(est_speed, 1450.0) <= t * 0.92:
                    return loc, t, True

            best_loc, best_t = loc, t
        return best_loc, best_t, best_aerial

    def _is_goal_threat(self, packet: GameTickPacket) -> bool:
        pred = self.get_ball_prediction_struct()
        if pred is None:
            return False
        own_y = self.own_goal.y
        for i in range(0, min(pred.num_slices, 240), 6):
            loc = pred.slices[i].physics.location
            if abs(loc.y - own_y) < 350.0 and abs(loc.x) < 1100.0:
                return True
        return False

    def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
        if not packet.game_info.is_round_active:
            self.dodge_active = False
            self.aerialing = False
            return SimpleControllerState()

        me = packet.game_cars[self.index]
        now = packet.game_info.seconds_elapsed

        if self.dodge_active:
            return self._step_dodge(now)

        car_pos = Vec3.from_rl(me.physics.location)
        car_vel = Vec3.from_rl(me.physics.velocity)
        car_ang = Vec3.from_rl(me.physics.angular_velocity)
        ori = Orientation.from_rotator(me.physics.rotation)
        car_speed = car_vel.length()

        ball_pos = Vec3.from_rl(packet.game_ball.physics.location)
        ball_vel = Vec3.from_rl(packet.game_ball.physics.velocity)

        # Midair recovery (not aerialing)
        if not me.has_wheel_contact and not self.aerialing:
            c = SimpleControllerState()
            c.throttle = 1.0
            vel_dir = car_vel.flat().normalized()
            if vel_dir.length() < 0.1:
                vel_dir = ori.forward.flat().normalized()
            p, y, r = pd_aerial_orient(ori, car_ang, vel_dir, Vec3(0.0, 0.0, 1.0))
            c.pitch, c.yaw, c.roll = p, y, r
            return c

        # 1. Kickoff (ball at center)
        if packet.game_info.is_kickoff_pause or (ball_pos.flat_length() < 15.0 and ball_vel.length() < 10.0):
            self.aerialing = False
            c = SimpleControllerState()
            steer, ang = steer_towards(ori, car_pos, ball_pos)
            c.steer = steer
            c.throttle = 1.0
            c.boost = me.boost > 0 and abs(ang) < 0.35
            dist_ball = (ball_pos - car_pos).flat_length()
            if dist_ball < 1800.0 and dist_ball > 900.0 and car_speed > 1350.0 and me.has_wheel_contact:
                self._start_dodge(now, -1.0, clamp(-ang * 2.0, -0.5, 0.5))
            elif dist_ball < 450.0 and me.has_wheel_contact:
                self._start_dodge(now, -1.0, clamp(ang * 2.0, -0.4, 0.4))
            return c

        # Closest opponent distance to ball
        opp_dist_ball = 1e9
        for i in range(packet.num_cars):
            if i != self.index and packet.game_cars[i].team != self.team:
                op = Vec3.from_rl(packet.game_cars[i].physics.location)
                d = (op - ball_pos).length()
                if d < opp_dist_ball:
                    opp_dist_ball = d

        my_dist_ball = (car_pos - ball_pos).length()

        # 2. Intercept & Role Selection (Attack vs Shadow Defense vs Boost)
        intercept, t_hit, want_aerial = self._find_intercept(packet, car_pos, car_speed, me.boost)
        goal_threat = self._is_goal_threat(packet)

        # Check if we are on the wrong side of the ball relative to own goal
        ball_to_own = (self.own_goal - ball_pos).flat().normalized()
        car_to_ball = (ball_pos - car_pos).flat().normalized()
        wrong_side = ball_to_own.dot(car_to_ball) > 0.35 and (my_dist_ball > opp_dist_ball + 350.0)

        # 3. Aerial Execution
        if want_aerial or (self.aerialing and not me.has_wheel_contact and intercept.z > 220.0):
            self.aerialing = True
            c = SimpleControllerState()
            to_target = (intercept - car_pos).normalized()
            if me.has_wheel_contact:
                c.jump = True
                c.pitch = -0.6
                return c
            p, y, r = pd_aerial_orient(ori, car_ang, to_target, Vec3(0.0, 0.0, 1.0))
            c.pitch, c.yaw, c.roll = p, y, r
            c.boost = ori.forward.dot(to_target) > 0.75 and me.boost > 0
            c.throttle = 1.0
            if me.has_wheel_contact or intercept.z < 160.0:
                self.aerialing = False
            return c
        self.aerialing = False

        # 4. Target Selection
        if goal_threat or wrong_side:
            # Shadow / Goal-line save point between ball and own goal
            target = intercept + (self.own_goal - intercept).flat().normalized() * 380.0
            if (self.own_goal - car_pos).flat_length() < 600.0:
                target = intercept
            allow_boost = True
        elif me.boost < 20.0 and my_dist_ball > 1800.0 and opp_dist_ball < my_dist_ball:
            pad = self._nearest_boost_pad(packet, car_pos)
            target = pad if pad is not None else intercept
            allow_boost = False
        else:
            # Shot alignment: aim behind the ball along (ball -> opp_goal)
            shot_dir = (self.opp_goal - intercept).flat().normalized()
            offset_dist = clamp((my_dist_ball - 250.0) * 0.22, 0.0, 260.0)
            target = intercept - shot_dir * offset_dist
            allow_boost = True

        # 5. Drive + Powerslide + Flip Speed/Shot
        steer, ang = steer_towards(ori, car_pos, target)
        c = SimpleControllerState()
        c.steer = steer
        c.throttle = 1.0
        c.handbrake = abs(ang) > 1.35 and car_speed > 650.0
        c.boost = allow_boost and me.boost > 0 and abs(ang) < 0.28 and car_speed < 2250.0 and not c.handbrake

        # Flip into ball for power shot when close & aligned
        dist_ball_flat = (ball_pos - car_pos).flat_length()
        if me.has_wheel_contact and dist_ball_flat < 340.0 and ball_pos.z < 190.0 and abs(ang) < 0.35:
            self._start_dodge(now, -1.0, clamp(ang * 1.5, -0.4, 0.4))
            return self._step_dodge(now)

        # Speed-flip / front-flip across field when low boost and aligned
        if me.has_wheel_contact and (target - car_pos).flat_length() > 2600.0 and abs(ang) < 0.15 and car_speed > 1250.0 and me.boost < 25.0:
            self._start_dodge(now, -1.0, 0.0)
            return self._step_dodge(now)

        return c
