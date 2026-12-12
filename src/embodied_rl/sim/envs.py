"""Headless, deterministic MuJoCo environments for Tier 0 tasks."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import mujoco
import numpy as np

from embodied_rl.tasks.spec import TaskSpec


CONTROL_DT = 0.02
PHYSICS_SUBSTEPS = 5
PHYSICS_DT = CONTROL_DT / PHYSICS_SUBSTEPS
STABLE_SPEED_LIMIT = 0.15


class PhysicsEnv(ABC):
    """Minimal deterministic simulation interface decoupled from policy/training backends."""

    def __init__(self, spec: TaskSpec) -> None:
        self.spec = spec
        self.step_count = 0
        self.hold_count = 0
        self.initial_distance = 0.0

    @abstractmethod
    def reset(self, seed: int) -> tuple[dict, dict]:
        """Reset simulation deterministically and return (obs, task_info)."""

    @abstractmethod
    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        """Advance one control step and return (obs, done, info)."""

    @abstractmethod
    def state_hash(self) -> str:
        """Return a deterministic SHA-256 hex digest of MuJoCo qpos/qvel."""


class PlanarReachEnv(PhysicsEnv):
    """2D point-mass reaching task in headless MuJoCo."""

    def __init__(self, spec: TaskSpec) -> None:
        super().__init__(spec)
        mass = spec.physics_params.get("mass", 1.0)
        damping = spec.physics_params.get("damping", 1.0)
        max_force = spec.physics_params.get("max_force", 12.0)

        xml = f"""
        <mujoco model="planar_reach">
          <option timestep="{PHYSICS_DT}" integrator="RK4" gravity="0 0 0"/>
          <worldbody>
            <body name="agent" pos="0 0 0.05">
              <joint name="jx" type="slide" axis="1 0 0" limited="true" range="-1.0 1.0" damping="{damping}"/>
              <joint name="jy" type="slide" axis="0 1 0" limited="true" range="-1.0 1.0" damping="{damping}"/>
              <geom name="agent_geom" type="cylinder" size="0.05 0.04" mass="{mass}" contype="0" conaffinity="0"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="fx" joint="jx" gear="{max_force}" ctrllimited="true" ctrlrange="-1 1"/>
            <motor name="fy" joint="jy" gear="{max_force}" ctrllimited="true" ctrlrange="-1 1"/>
          </actuator>
        </mujoco>
        """
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.target = np.zeros(2, dtype=np.float64)

    def reset(self, seed: int) -> tuple[dict, dict]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        # Sample start and target at least 0.35 m apart inside [-0.75, 0.75]^2
        start = rng.uniform(-0.75, 0.75, size=2)
        for _ in range(50):
            target = rng.uniform(-0.75, 0.75, size=2)
            if float(np.linalg.norm(target - start)) >= 0.35:
                break
        self.data.qpos[:] = start
        self.data.qvel[:] = 0.0
        self.target = target
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.hold_count = 0
        self.initial_distance = float(np.linalg.norm(self.data.qpos[:2] - self.target))

        task_info = {
            "family": self.spec.family,
            "action_dim": self.spec.action_dim,
            "max_steps": self.spec.max_steps,
            "hold_steps": self.spec.hold_steps,
            "success_threshold": self.spec.success_threshold,
            "dt": CONTROL_DT,
            "target": [float(self.target[0]), float(self.target[1])],
        }
        return self._get_obs(), task_info

    def _get_obs(self) -> dict:
        return {
            "pos": [float(self.data.qpos[0]), float(self.data.qpos[1])],
            "vel": [float(self.data.qvel[0]), float(self.data.qvel[1])],
            "target": [float(self.target[0]), float(self.target[1])],
            "step": self.step_count,
            "dt": CONTROL_DT,
        }

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = clipped
        for _ in range(PHYSICS_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        pos = self.data.qpos[:2]
        vel = self.data.qvel[:2]
        dist = float(np.linalg.norm(pos - self.target))
        speed = float(np.linalg.norm(vel))

        in_goal = dist <= self.spec.success_threshold and speed <= STABLE_SPEED_LIMIT
        if in_goal:
            self.hold_count += 1
        else:
            self.hold_count = 0

        success = self.hold_count >= self.spec.hold_steps
        done = success or self.step_count >= self.spec.max_steps
        info = {
            "distance": dist,
            "speed": speed,
            "in_goal": in_goal,
            "hold_count": self.hold_count,
            "success": success,
            "action_norm": float(np.linalg.norm(clipped) / np.sqrt(len(clipped))),
        }
        return self._get_obs(), done, info

    def state_hash(self) -> str:
        payload = np.concatenate([self.data.qpos, self.data.qvel, self.target]).tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]


class PlanarPushEnv(PhysicsEnv):
    """2D pusher-puck contact manipulation task in headless MuJoCo."""

    def __init__(self, spec: TaskSpec) -> None:
        super().__init__(spec)
        p = spec.physics_params
        pusher_mass = p.get("pusher_mass", 1.0)
        pusher_damping = p.get("pusher_damping", 2.5)
        max_force = p.get("max_force", 18.0)
        puck_mass = p.get("puck_mass", 0.7)
        puck_damping = p.get("puck_damping", 2.5)
        puck_friction = p.get("puck_friction", 0.5)

        xml = f"""
        <mujoco model="planar_push">
          <option timestep="{PHYSICS_DT}" integrator="RK4" gravity="0 0 -9.81"/>
          <worldbody>
            <geom name="floor" type="plane" pos="0 0 0" size="1.5 1.5 0.05"
                  friction="{puck_friction} 0.005 0.0001" contype="1" conaffinity="1"/>
            <body name="pusher" pos="0 0 0.05">
              <joint name="px" type="slide" axis="1 0 0" limited="true" range="-1.0 1.0" damping="{pusher_damping}"/>
              <joint name="py" type="slide" axis="0 1 0" limited="true" range="-1.0 1.0" damping="{pusher_damping}"/>
              <geom name="pusher_geom" type="cylinder" size="0.06 0.045" mass="{pusher_mass}"
                    friction="0.6 0.005 0.0001" contype="2" conaffinity="4"/>
            </body>
            <body name="puck" pos="0 0 0.05">
              <joint name="bx" type="slide" axis="1 0 0" limited="true" range="-0.95 0.95" damping="{puck_damping}"/>
              <joint name="by" type="slide" axis="0 1 0" limited="true" range="-0.95 0.95" damping="{puck_damping}"/>
              <geom name="puck_geom" type="cylinder" size="0.07 0.045" mass="{puck_mass}"
                    friction="{puck_friction} 0.005 0.0001" contype="4" conaffinity="3"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="fx" joint="px" gear="{max_force}" ctrllimited="true" ctrlrange="-1 1"/>
            <motor name="fy" joint="py" gear="{max_force}" ctrllimited="true" ctrlrange="-1 1"/>
          </actuator>
        </mujoco>
        """
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.target = np.zeros(2, dtype=np.float64)

    def reset(self, seed: int) -> tuple[dict, dict]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        # Sample puck near center, target 0.35-0.65m away, pusher behind/offset without overlap
        puck_pos = rng.uniform(-0.35, 0.35, size=2)
        for _ in range(50):
            target = rng.uniform(-0.70, 0.70, size=2)
            d = float(np.linalg.norm(target - puck_pos))
            if 0.35 <= d <= 0.70:
                break

        for _ in range(50):
            pusher_pos = rng.uniform(-0.70, 0.70, size=2)
            if float(np.linalg.norm(pusher_pos - puck_pos)) >= 0.22:
                break

        self.data.qpos[0:2] = pusher_pos
        self.data.qpos[2:4] = puck_pos
        self.data.qvel[:] = 0.0
        self.target = target
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.hold_count = 0
        self.initial_distance = float(np.linalg.norm(self.data.qpos[2:4] - self.target))

        task_info = {
            "family": self.spec.family,
            "action_dim": self.spec.action_dim,
            "max_steps": self.spec.max_steps,
            "hold_steps": self.spec.hold_steps,
            "success_threshold": self.spec.success_threshold,
            "dt": CONTROL_DT,
            "target": [float(self.target[0]), float(self.target[1])],
            "pusher_radius": 0.06,
            "puck_radius": 0.07,
        }
        return self._get_obs(), task_info

    def _get_obs(self) -> dict:
        return {
            "pusher_pos": [float(self.data.qpos[0]), float(self.data.qpos[1])],
            "pusher_vel": [float(self.data.qvel[0]), float(self.data.qvel[1])],
            "puck_pos": [float(self.data.qpos[2]), float(self.data.qpos[3])],
            "puck_vel": [float(self.data.qvel[2]), float(self.data.qvel[3])],
            "target": [float(self.target[0]), float(self.target[1])],
            "step": self.step_count,
            "dt": CONTROL_DT,
        }

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = clipped
        for _ in range(PHYSICS_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        puck_pos = self.data.qpos[2:4]
        puck_vel = self.data.qvel[2:4]
        dist = float(np.linalg.norm(puck_pos - self.target))
        speed = float(np.linalg.norm(puck_vel))

        in_goal = dist <= self.spec.success_threshold and speed <= STABLE_SPEED_LIMIT
        if in_goal:
            self.hold_count += 1
        else:
            self.hold_count = 0

        success = self.hold_count >= self.spec.hold_steps
        done = success or self.step_count >= self.spec.max_steps
        info = {
            "distance": dist,
            "speed": speed,
            "in_goal": in_goal,
            "hold_count": self.hold_count,
            "success": success,
            "action_norm": float(np.linalg.norm(clipped) / np.sqrt(len(clipped))),
        }
        return self._get_obs(), done, info

    def state_hash(self) -> str:
        payload = np.concatenate([self.data.qpos, self.data.qvel, self.target]).tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]


class TwoLinkArmEnv(PhysicsEnv):
    """2-DoF planar articulated robot arm (shoulder + elbow hinge joints) in headless MuJoCo."""

    def __init__(self, spec: TaskSpec) -> None:
        super().__init__(spec)
        p = spec.physics_params
        self.l1 = float(p.get("l1", 0.45))
        self.l2 = float(p.get("l2", 0.40))
        link_mass = float(p.get("link_mass", 0.6))
        damping = float(p.get("joint_damping", 0.25))
        shoulder_gear = float(p.get("shoulder_gear", 8.0))
        elbow_gear = float(p.get("elbow_gear", 4.5))

        xml = f"""
        <mujoco model="two_link_arm">
          <compiler angle="radian"/>
          <option timestep="{PHYSICS_DT}" integrator="RK4" gravity="0 0 0"/>
          <worldbody>
            <body name="link1" pos="0 0 0.05">
              <joint name="j1" type="hinge" axis="0 0 1" damping="{damping}"/>
              <geom name="g1" type="capsule" fromto="0 0 0 {self.l1} 0 0" size="0.025"
                    mass="{link_mass}" contype="0" conaffinity="0"/>
              <body name="link2" pos="{self.l1} 0 0">
                <joint name="j2" type="hinge" axis="0 0 1" limited="true" range="-2.8 2.8" damping="{damping}"/>
                <geom name="g2" type="capsule" fromto="0 0 0 {self.l2} 0 0" size="0.022"
                      mass="{link_mass * 0.75}" contype="0" conaffinity="0"/>
                <site name="ee" pos="{self.l2} 0 0" size="0.02"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <motor name="m1" joint="j1" gear="{shoulder_gear}" ctrllimited="true" ctrlrange="-1 1"/>
            <motor name="m2" joint="j2" gear="{elbow_gear}" ctrllimited="true" ctrlrange="-1 1"/>
          </actuator>
        </mujoco>
        """
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee")
        self._link2_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link2")
        self.target = np.zeros(2, dtype=np.float64)
        self._prev_ee_pos = np.zeros(2, dtype=np.float64)
        self._ee_vel = np.zeros(2, dtype=np.float64)

    def _ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._ee_site_id, :2].copy()

    def _elbow_pos(self) -> np.ndarray:
        return self.data.xpos[self._link2_body_id, :2].copy()

    def reset(self, seed: int) -> tuple[dict, dict]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        # Random initial arm pose
        q1 = float(rng.uniform(-np.pi, np.pi))
        q2 = float(rng.uniform(-2.0, 2.0))
        self.data.qpos[0] = q1
        self.data.qpos[1] = q2
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        ee_start = self._ee_pos()
        r_min = abs(self.l1 - self.l2) + 0.14
        r_max = (self.l1 + self.l2) - 0.10
        target = np.array([r_min, 0.0], dtype=np.float64)
        for _ in range(80):
            r = float(rng.uniform(r_min, r_max))
            theta = float(rng.uniform(-np.pi, np.pi))
            cand = np.array([r * np.cos(theta), r * np.sin(theta)], dtype=np.float64)
            if float(np.linalg.norm(cand - ee_start)) >= 0.30:
                target = cand
                break

        self.target = target
        self._prev_ee_pos = ee_start.copy()
        self._ee_vel = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        self.hold_count = 0
        self.initial_distance = float(np.linalg.norm(ee_start - self.target))

        task_info = {
            "family": self.spec.family,
            "action_dim": self.spec.action_dim,
            "max_steps": self.spec.max_steps,
            "hold_steps": self.spec.hold_steps,
            "success_threshold": self.spec.success_threshold,
            "dt": CONTROL_DT,
            "target": [float(self.target[0]), float(self.target[1])],
            "link_lengths": [self.l1, self.l2],
        }
        return self._get_obs(), task_info

    def _get_obs(self) -> dict:
        ee = self._ee_pos()
        elbow = self._elbow_pos()
        return {
            "q": [float(self.data.qpos[0]), float(self.data.qpos[1])],
            "qd": [float(self.data.qvel[0]), float(self.data.qvel[1])],
            "ee_pos": [float(ee[0]), float(ee[1])],
            "ee_vel": [float(self._ee_vel[0]), float(self._ee_vel[1])],
            "elbow_pos": [float(elbow[0]), float(elbow[1])],
            "target": [float(self.target[0]), float(self.target[1])],
            "link_lengths": [self.l1, self.l2],
            "step": self.step_count,
            "dt": CONTROL_DT,
        }

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = clipped
        for _ in range(PHYSICS_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        ee = self._ee_pos()
        self._ee_vel = (ee - self._prev_ee_pos) / CONTROL_DT
        self._prev_ee_pos = ee.copy()

        dist = float(np.linalg.norm(ee - self.target))
        speed = float(np.linalg.norm(self._ee_vel))

        in_goal = dist <= self.spec.success_threshold and speed <= STABLE_SPEED_LIMIT
        if in_goal:
            self.hold_count += 1
        else:
            self.hold_count = 0

        success = self.hold_count >= self.spec.hold_steps
        done = success or self.step_count >= self.spec.max_steps
        info = {
            "distance": dist,
            "speed": speed,
            "in_goal": in_goal,
            "hold_count": self.hold_count,
            "success": success,
            "action_norm": float(np.linalg.norm(clipped) / np.sqrt(len(clipped))),
        }
        return self._get_obs(), done, info

    def state_hash(self) -> str:
        payload = np.concatenate([self.data.qpos, self.data.qvel, self.target]).tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]


def make_env(spec: TaskSpec) -> PhysicsEnv:
    """Instantiate the MuJoCo environment matching a TaskSpec."""
    if spec.family == "planar_reach":
        return PlanarReachEnv(spec)
    if spec.family == "planar_push":
        return PlanarPushEnv(spec)
    if spec.family == "two_link_arm":
        return TwoLinkArmEnv(spec)
    raise ValueError(f"Unsupported task family: {spec.family}")
