"""Self-Play / Bot-Play PPO Training Pipeline using RocketSim + Gymnasium + Stable-Baselines3.

Requires Rocket League collision meshes in ./collision_meshes/ (soccar).
Run:
    python train_ppo.py --steps 5000000
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import gymnasium as gym
import numpy as np
import RocketSim
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv


OBS_DIM = 29
# Discrete/MultiDiscrete action space: [throttle(3), steer(3), pitch(3), yaw(3), roll(3), jump(2), boost(2), handbrake(2)]
ACTION_NVEC = [3, 3, 3, 3, 3, 2, 2, 2]


class RocketSim1v1Env(gym.Env):
    """Fast C++ RocketSim 1v1 Soccer environment for PPO."""

    metadata = {"render_modes": []}

    def __init__(self, tick_skip: int = 8):
        super().__init__()
        self.tick_skip = tick_skip
        self.arena = RocketSim.Arena(RocketSim.GameMode.SOCCAR)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(ACTION_NVEC)
        self.car_ids: list[int] = []
        self.step_count = 0
        self.max_steps = 1200  # ~80s at 15 Hz (120/8)
        self.prev_ball_goal_dist = 5120.0
        self._init_cars()

    def _init_cars(self) -> None:
        self.car_ids.clear()
        c0 = self.arena.add_car(RocketSim.Team.BLUE)
        c1 = self.arena.add_car(RocketSim.Team.ORANGE)
        self.car_ids = [c0.id, c1.id]

    def _get_obs(self, idx: int = 0) -> np.ndarray:
        me = self.arena.get_car(self.car_ids[idx])
        opp = self.arena.get_car(self.car_ids[1 - idx])
        ms = me.get_state()
        os_ = opp.get_state()
        bs = self.arena.get_ball().get_state()

        sign = 1.0 if idx == 0 else -1.0
        p = np.array([ms.pos.x, ms.pos.y * sign, ms.pos.z], dtype=np.float32) / 5120.0
        v = np.array([ms.vel.x, ms.vel.y * sign, ms.vel.z], dtype=np.float32) / 2300.0
        bp = np.array([bs.pos.x, bs.pos.y * sign, bs.pos.z], dtype=np.float32) / 5120.0
        bv = np.array([bs.vel.x, bs.vel.y * sign, bs.vel.z], dtype=np.float32) / 6000.0
        op = np.array([os_.pos.x, os_.pos.y * sign, os_.pos.z], dtype=np.float32) / 5120.0
        ov = np.array([os_.vel.x, os_.vel.y * sign, os_.vel.z], dtype=np.float32) / 2300.0

        rel_b = bp - p
        fwd = np.array([ms.rot_mat.forward.x, ms.rot_mat.forward.y * sign, ms.rot_mat.forward.z], dtype=np.float32)
        up = np.array([ms.rot_mat.up.x, ms.rot_mat.up.y * sign, ms.rot_mat.up.z], dtype=np.float32)
        extras = np.array([
            ms.boost / 100.0,
            1.0 if ms.is_on_ground else 0.0,
            1.0 if ms.has_jumped else 0.0,
            1.0 if ms.has_flipped else 0.0,
            os_.boost / 100.0,
        ], dtype=np.float32)
        return np.concatenate([p, v, rel_b, bp, bv, op, ov, fwd, up, extras], axis=0)[:OBS_DIM]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.arena.reset_to_random_kickoff()
        self.step_count = 0
        bs = self.arena.get_ball().get_state()
        self.prev_ball_goal_dist = math.hypot(bs.pos.x, 5120.0 - bs.pos.y)
        return self._get_obs(0), {}

    def _decode_controls(self, action: np.ndarray) -> RocketSim.CarControls:
        ctrl = RocketSim.CarControls()
        ctrl.throttle = float(action[0] - 1)
        ctrl.steer = float(action[1] - 1)
        ctrl.pitch = float(action[2] - 1)
        ctrl.yaw = float(action[3] - 1)
        ctrl.roll = float(action[4] - 1)
        ctrl.jump = bool(action[5])
        ctrl.boost = bool(action[6])
        ctrl.handbrake = bool(action[7])
        return ctrl

    def step(self, action):
        me = self.arena.get_car(self.car_ids[0])
        opp = self.arena.get_car(self.car_ids[1])
        me.set_controls(self._decode_controls(action))

        # Simple chase bot opponent during bootstrap
        os_ = opp.get_state()
        bs = self.arena.get_ball().get_state()
        opp_ctrl = RocketSim.CarControls()
        opp_ctrl.throttle = 1.0
        dx = bs.pos.x - os_.pos.x
        dy = bs.pos.y - os_.pos.y
        target_yaw = math.atan2(dy, dx)
        car_yaw = math.atan2(os_.rot_mat.forward.y, os_.rot_mat.forward.x)
        err = (target_yaw - car_yaw + math.pi) % (2 * math.pi) - math.pi
        opp_ctrl.steer = float(np.clip(err * 2.5, -1.0, 1.0))
        opp_ctrl.boost = abs(err) < 0.25
        opp.set_controls(opp_ctrl)

        self.arena.step(self.tick_skip)
        self.step_count += 1

        bs = self.arena.get_ball().get_state()
        ms = me.get_state()
        goal_dist = math.hypot(bs.pos.x, 5120.0 - bs.pos.y)
        car_ball_dist = math.sqrt((bs.pos.x - ms.pos.x) ** 2 + (bs.pos.y - ms.pos.y) ** 2 + (bs.pos.z - ms.pos.z) ** 2)

        reward = 0.0
        reward += (self.prev_ball_goal_dist - goal_dist) / 5120.0 * 2.0
        reward += max(0.0, 1.0 - car_ball_dist / 3000.0) * 0.01
        self.prev_ball_goal_dist = goal_dist

        terminated = False
        if bs.pos.y > 5120.0:
            reward += 10.0
            terminated = True
        elif bs.pos.y < -5120.0:
            reward -= 10.0
            terminated = True

        truncated = self.step_count >= self.max_steps
        return self._get_obs(0), float(reward), terminated, truncated, {}


def make_env():
    return RocketSim1v1Env()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--envs", type=int, default=4)
    args = p.parse_args()

    if not os.path.isdir("collision_meshes"):
        print("[ERROR] Missing ./collision_meshes/ folder required by RocketSim.")
        print("Copy your Rocket League arena collision meshes into C:\\Users\\Zenky\\Downloads\\Rlbot\\collision_meshes\\")
        sys.exit(1)

    os.makedirs("checkpoints", exist_ok=True)
    vec_env = SubprocVecEnv([make_env for _ in range(args.envs)])
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=2048,
        batch_size=512,
        learning_rate=3e-4,
        gamma=0.995,
        verbose=1,
    )
    cb = CheckpointCallback(save_freq=50_000, save_path="checkpoints", name_prefix="ppo_rl")
    model.learn(total_timesteps=args.steps, callback=cb)
    model.save("checkpoints/ppo_rl_final")


if __name__ == "__main__":
    main()
