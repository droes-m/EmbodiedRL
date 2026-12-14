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
            "stable_speed_limit": STABLE_SPEED_LIMIT,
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
            "limit_hit": bool(abs(float(pos[0])) >= 0.98 or abs(float(pos[1])) >= 0.98),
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
            "stable_speed_limit": STABLE_SPEED_LIMIT,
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
        pusher_pos = self.data.qpos[0:2]
        puck_pos = self.data.qpos[2:4]
        puck_vel = self.data.qvel[2:4]
        dist = float(np.linalg.norm(puck_pos - self.target))
        speed = float(np.linalg.norm(puck_vel))
        pusher_puck_dist = float(np.linalg.norm(pusher_pos - puck_pos))

        in_goal = dist <= self.spec.success_threshold and speed <= STABLE_SPEED_LIMIT
        if in_goal:
            self.hold_count += 1
        else:
            self.hold_count = 0

        success = self.hold_count >= self.spec.hold_steps
        done = success or self.step_count >= self.spec.max_steps
        limit_hit = bool(
            abs(float(pusher_pos[0])) >= 0.98
            or abs(float(pusher_pos[1])) >= 0.98
            or abs(float(puck_pos[0])) >= 0.93
            or abs(float(puck_pos[1])) >= 0.93
        )
        info = {
            "distance": dist,
            "speed": speed,
            "in_goal": in_goal,
            "hold_count": self.hold_count,
            "success": success,
            "action_norm": float(np.linalg.norm(clipped) / np.sqrt(len(clipped))),
            "pusher_puck_dist": pusher_puck_dist,
            "in_contact": bool(pusher_puck_dist <= 0.145),
            "limit_hit": limit_hit,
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
            "stable_speed_limit": STABLE_SPEED_LIMIT,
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
            "limit_hit": bool(abs(float(self.data.qpos[1])) >= 2.75),
        }
        return self._get_obs(), done, info

    def state_hash(self) -> str:
        payload = np.concatenate([self.data.qpos, self.data.qvel, self.target]).tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]


def _build_arm3d_xml(
    *,
    l1: float,
    l2: float,
    link_mass: float,
    damping: float,
    kp: float = 180.0,
    kv: float = 8.0,
    include_socket: bool = False,
    clearance: float = 0.006,
    socket_friction: float = 0.25,
) -> str:
    """Build a self-contained pure-MJCF 4-DoF 3D robot arm (zero external STL meshes)."""
    peg_r = 0.015
    peg_len = 0.08
    # 4-wall square socket around (0, 0) in socket mocap frame; opening half-width = peg_r + clearance
    half_open = peg_r + clearance
    wall_t = 0.018
    wall_h = 0.065  # total height = 0.065 m (top at z = 0.065)
    wall_span = half_open + wall_t
    wall_offset = half_open + wall_t * 0.5

    socket_xml = ""
    if include_socket:
        socket_xml = f"""
            <body name="socket" mocap="true" pos="0.38 0.0 0.0">
              <camera name="socket_closeup" pos="0.14 -0.14 0.17" xyaxes="0.707 0.707 0.0 -0.45 0.45 0.77" fovy="44"/>
              <geom name="sock_base" type="box" pos="0 0 0.005" size="{wall_span:.4f} {wall_span:.4f} 0.005"
                    rgba="0.28 0.34 0.44 1" friction="{socket_friction:.3f} 0.005 0.0001" contype="1" conaffinity="1"/>
              <geom name="sock_px" type="box" pos="{wall_offset:.4f} 0 {wall_h*0.5:.4f}" size="{wall_t*0.5:.4f} {wall_span:.4f} {wall_h*0.5:.4f}"
                    rgba="0.30 0.68 0.52 0.85" friction="{socket_friction:.3f} 0.005 0.0001" contype="1" conaffinity="1"/>
              <geom name="sock_nx" type="box" pos="{-wall_offset:.4f} 0 {wall_h*0.5:.4f}" size="{wall_t*0.5:.4f} {wall_span:.4f} {wall_h*0.5:.4f}"
                    rgba="0.30 0.68 0.52 0.85" friction="{socket_friction:.3f} 0.005 0.0001" contype="1" conaffinity="1"/>
              <geom name="sock_py" type="box" pos="0 {wall_offset:.4f} {wall_h*0.5:.4f}" size="{half_open:.4f} {wall_t*0.5:.4f} {wall_h*0.5:.4f}"
                    rgba="0.30 0.68 0.52 0.85" friction="{socket_friction:.3f} 0.005 0.0001" contype="1" conaffinity="1"/>
              <geom name="sock_ny" type="box" pos="0 {-wall_offset:.4f} {wall_h*0.5:.4f}" size="{half_open:.4f} {wall_t*0.5:.4f} {wall_h*0.5:.4f}"
                    rgba="0.30 0.68 0.52 0.85" friction="{socket_friction:.3f} 0.005 0.0001" contype="1" conaffinity="1"/>
            </body>
        """

    target_xml = ""
    if not include_socket:
        target_xml = """
            <body name="target_marker" mocap="true" pos="0.38 0.0 0.25">
              <camera name="socket_closeup" pos="0.16 -0.16 0.14" xyaxes="0.707 0.707 0.0 -0.35 0.35 0.87" fovy="48"/>
              <geom name="target_sphere" type="sphere" size="0.032" rgba="0.22 0.88 0.48 0.55" contype="0" conaffinity="0"/>
            </body>
        """

    return f"""
    <mujoco model="arm3d">
      <compiler angle="radian"/>
      <option timestep="{PHYSICS_DT}" integrator="implicitfast" gravity="0 0 -9.81" cone="elliptic" impratio="5"/>
      <visual>
        <global offwidth="512" offheight="512"/>
        <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
      </visual>
      <asset>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.13 0.16 0.22" rgb2="0.17 0.21 0.28" width="256" height="256"/>
        <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.05"/>
      </asset>
      <worldbody>
        <light pos="0.4 -0.5 1.3" dir="-0.2 0.3 -1" diffuse="0.9 0.9 0.9"/>
        <camera name="iso" pos="0.72 -0.62 0.52" xyaxes="0.65 0.76 0.0 -0.34 0.29 0.89"/>
        <camera name="side_cam" pos="0.38 -0.58 0.16" xyaxes="1.0 0.0 0.0 0.0 0.22 0.975" fovy="46"/>
        <geom name="floor" type="plane" pos="0 0 0" size="1.5 1.5 0.05" material="floor_mat" contype="1" conaffinity="1"/>
        <geom name="pedestal" type="cylinder" pos="0 0 0.09" size="0.055 0.09" rgba="0.35 0.40 0.50 1" contype="0" conaffinity="0"/>
        {target_xml}
        {socket_xml}
        <body name="turret" pos="0 0 0.18" gravcomp="1">
          <joint name="j1" type="hinge" axis="0 0 1" limited="true" range="-2.4 2.4" damping="{damping}" armature="0.05"/>
          <geom name="turret_geom" type="sphere" size="0.042" mass="{link_mass*0.5:.3f}" rgba="0.28 0.55 0.92 1" contype="0" conaffinity="0"/>
          <body name="upper_arm" pos="0 0 0" gravcomp="1">
            <joint name="j2" type="hinge" axis="0 1 0" limited="true" range="-2.0 2.0" damping="{damping}" armature="0.05"/>
            <geom name="upper_geom" type="capsule" fromto="0 0 0 {l1:.4f} 0 0" size="0.024" mass="{link_mass:.3f}"
                  rgba="0.38 0.65 0.98 1" contype="0" conaffinity="0"/>
            <body name="forearm" pos="{l1:.4f} 0 0" gravcomp="1">
              <joint name="j3" type="hinge" axis="0 1 0" limited="true" range="-2.7 2.7" damping="{damping}" armature="0.04"/>
              <geom name="forearm_geom" type="capsule" fromto="0 0 0 {l2:.4f} 0 0" size="0.020" mass="{link_mass*0.75:.3f}"
                    rgba="0.18 0.80 0.92 1" contype="0" conaffinity="0"/>
              <body name="wrist" pos="{l2:.4f} 0 0" gravcomp="1">
                <joint name="j4" type="hinge" axis="0 1 0" limited="true" range="-2.7 2.7" damping="{damping*0.6:.3f}" armature="0.02"/>
                <camera name="wrist_cam" pos="0.07 -0.06 0.03" xyaxes="0.65 0.76 0.0 -0.58 0.49 0.65" fovy="58"/>
                <site name="wrist_sensor" pos="0 0 0" size="0.015"/>
                <geom name="wrist_hub" type="sphere" size="0.024" mass="0.12" rgba="0.85 0.88 0.95 1" contype="0" conaffinity="0"/>
                <geom name="peg_geom" type="cylinder" pos="0 0 {-0.015 - peg_len * 0.5:.4f}" size="{peg_r:.4f} {peg_len * 0.5:.4f}" mass="0.15"
                      rgba="0.96 0.65 0.12 1" friction="0.25 0.005 0.0001" contype="1" conaffinity="1"/>
                <site name="ee_tip" pos="0 0 {-0.015 - peg_len:.4f}" size="0.012" rgba="1 0.85 0.1 1"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="a1" joint="j1" kp="{kp:.1f}" kv="{kv:.1f}" ctrlrange="-2.4 2.4" forcerange="-45 45"/>
        <position name="a2" joint="j2" kp="{kp:.1f}" kv="{kv:.1f}" ctrlrange="-2.0 2.0" forcerange="-45 45"/>
        <position name="a3" joint="j3" kp="{kp*0.8:.1f}" kv="{kv*0.8:.1f}" ctrlrange="-2.7 2.7" forcerange="-35 35"/>
        <position name="a4" joint="j4" kp="{kp*0.5:.1f}" kv="{kv*0.5:.1f}" ctrlrange="-2.7 2.7" forcerange="-20 20"/>
      </actuator>
      <sensor>
        <force name="wrist_force" site="wrist_sensor"/>
      </sensor>
    </mujoco>
    """


class _BaseArm3DEnv(PhysicsEnv):
    """Shared 4-DoF 3D arm impedance controller (DLS-IK -> finite-stiffness position servos)."""

    MAX_EE_STEP = 0.025  # 2.5 cm max desired step per 20 ms (1.25 m/s ceiling)

    def __init__(self, spec: TaskSpec, *, include_socket: bool) -> None:
        super().__init__(spec)
        p = spec.physics_params
        self.l1 = float(p.get("l1", 0.36))
        self.l2 = float(p.get("l2", 0.34))
        self.clearance = float(p.get("clearance", 0.006))
        xml = _build_arm3d_xml(
            l1=self.l1,
            l2=self.l2,
            link_mass=float(p.get("link_mass", 0.65)),
            damping=float(p.get("joint_damping", 0.25)),
            kp=float(p.get("servo_kp", 180.0)),
            kv=float(p.get("servo_kv", 8.0)),
            include_socket=include_socket,
            clearance=self.clearance,
            socket_friction=float(p.get("socket_friction", 0.25)),
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self._peg_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom")
        self._q_min = self.model.jnt_range[:4, 0].copy()
        self._q_max = self.model.jnt_range[:4, 1].copy()
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._prev_ee_pos = np.zeros(3, dtype=np.float64)
        self._ee_vel = np.zeros(3, dtype=np.float64)

    def _ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._ee_site_id].copy()

    def _ee_force(self) -> np.ndarray:
        # Net world-frame contact reaction force [fx, fy, fz] (N) acting on the peg
        net = np.zeros(3, dtype=np.float64)
        f6 = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 != self._peg_geom_id and c.geom2 != self._peg_geom_id:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            rot = c.frame.reshape(3, 3)
            f_world = rot.T @ f6[:3]
            if c.geom2 == self._peg_geom_id:
                net += f_world
            else:
                net -= f_world
        return net

    def _step_ee_impedance(self, action: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        delta_xyz = clipped * self.MAX_EE_STEP

        # Compute 3x4 positional Jacobian + 4th row keeping peg upright (q2 + q3 + q4 = 0)
        mujoco.mj_jacSite(self.model, self.data, self._jacp, None, self._ee_site_id)
        J_aug = np.zeros((4, 4), dtype=np.float64)
        J_aug[:3, :] = self._jacp[:, :4]
        J_aug[3, :] = [0.0, 1.0, 1.0, 1.0]

        pitch_err = -(self.data.qpos[1] + self.data.qpos[2] + self.data.qpos[3])
        rhs = np.array([delta_xyz[0], delta_xyz[1], delta_xyz[2], 0.8 * pitch_err], dtype=np.float64)

        lam2 = 0.045**2
        dq = J_aug.T @ np.linalg.solve(J_aug @ J_aug.T + lam2 * np.eye(4), rhs)
        dq = np.clip(dq, -0.25, 0.25)

        q_target = np.clip(self.data.qpos[:4] + dq, self._q_min, self._q_max)
        self.data.ctrl[:4] = q_target

        for _ in range(PHYSICS_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        ee = self._ee_pos()
        self._ee_vel = (ee - self._prev_ee_pos) / CONTROL_DT
        self._prev_ee_pos = ee.copy()
        return clipped


class Arm3DReachEnv(_BaseArm3DEnv):
    """Tier 2a: 4-DoF 3D robot arm reaching randomized 3D targets under gravity."""

    def __init__(self, spec: TaskSpec) -> None:
        super().__init__(spec, include_socket=False)
        self._target_mocap_id = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_marker")
        ]
        self.target = np.array([0.40, 0.0, 0.25], dtype=np.float64)

    def reset(self, seed: int) -> tuple[dict, dict]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        # Start in an upright-peg neutral configuration with slight randomization
        q1 = float(rng.uniform(-0.7, 0.7))
        q2 = float(rng.uniform(-0.85, -0.45))
        q3 = float(rng.uniform(0.95, 1.45))
        q4 = -(q2 + q3)
        self.data.qpos[:4] = np.clip([q1, q2, q3, q4], self._q_min, self._q_max)
        self.data.ctrl[:4] = self.data.qpos[:4]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        ee_start = self._ee_pos()
        target = np.array([0.36, 0.0, 0.18], dtype=np.float64)
        for _ in range(60):
            r = float(rng.uniform(0.24, 0.44))
            th = float(rng.uniform(-0.95, 0.95))
            tz = float(rng.uniform(0.08, 0.28))
            cand = np.array([r * np.cos(th), r * np.sin(th), tz], dtype=np.float64)
            if float(np.linalg.norm(cand - ee_start)) >= 0.16:
                target = cand
                break

        self.target = target
        self.data.mocap_pos[self._target_mocap_id] = self.target
        mujoco.mj_forward(self.model, self.data)

        self._prev_ee_pos = ee_start.copy()
        self._ee_vel = np.zeros(3, dtype=np.float64)
        self.step_count = 0
        self.hold_count = 0
        self.initial_distance = float(np.linalg.norm(ee_start - self.target))

        task_info = {
            "family": self.spec.family,
            "action_dim": self.spec.action_dim,
            "max_steps": self.spec.max_steps,
            "hold_steps": self.spec.hold_steps,
            "success_threshold": self.spec.success_threshold,
            "stable_speed_limit": 0.12,
            "dt": CONTROL_DT,
            "target": self.target.tolist(),
        }
        return self._get_obs(), task_info

    def _get_obs(self) -> dict:
        return {
            "ee_pos": self._ee_pos().tolist(),
            "ee_vel": self._ee_vel.tolist(),
            "ee_force": self._ee_force().tolist(),
            "q": self.data.qpos[:4].tolist(),
            "target": self.target.tolist(),
            "step": self.step_count,
            "dt": CONTROL_DT,
        }

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        clipped = self._step_ee_impedance(action)
        ee = self._ee_pos()
        dist = float(np.linalg.norm(ee - self.target))
        speed = float(np.linalg.norm(self._ee_vel))

        in_goal = dist <= self.spec.success_threshold and speed <= 0.12
        self.hold_count = self.hold_count + 1 if in_goal else 0
        success = self.hold_count >= self.spec.hold_steps
        done = success or self.step_count >= self.spec.max_steps
        q = self.data.qpos[:4]
        limit_hit = bool(np.any((q <= self._q_min + 0.04) | (q >= self._q_max - 0.04)))
        frc = self._ee_force()
        info = {
            "distance": dist,
            "speed": speed,
            "in_goal": in_goal,
            "hold_count": self.hold_count,
            "success": success,
            "action_norm": float(np.linalg.norm(clipped) / np.sqrt(len(clipped))),
            "limit_hit": limit_hit,
            "in_contact": bool(np.linalg.norm(frc) > 0.5),
            "force_norm": float(np.linalg.norm(frc)),
            "ee_force_z": float(frc[2]),
            "ee_z": float(ee[2]),
        }
        return self._get_obs(), done, info

    def state_hash(self) -> str:
        payload = np.concatenate([self.data.qpos, self.data.qvel, self.target]).tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]


class Arm3DPegInHoleEnv(_BaseArm3DEnv):
    """Tier 2b (AlphaNIST-inspired): 4-DoF 3D tight-clearance peg-in-hole with tactile force sensing."""

    SOCKET_TOP_Z = 0.065
    SEAT_Z = 0.032  # peg tip must penetrate >3.3 cm below the 6.5 cm rim
    PEG_RADIUS = 0.015

    def __init__(self, spec: TaskSpec) -> None:
        super().__init__(spec, include_socket=True)
        self._socket_mocap_id = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "socket")
        ]
        self.hole_xy = np.array([0.38, 0.0], dtype=np.float64)
        self.hole_pos_est = np.array([0.38, 0.0, self.SOCKET_TOP_Z], dtype=np.float64)
        self.noise_std = float(spec.physics_params.get("hole_noise_xy", 0.012))

    def _goal_pos(self) -> np.ndarray:
        return np.array([self.hole_xy[0], self.hole_xy[1], self.SEAT_Z], dtype=np.float64)

    def reset(self, seed: int) -> tuple[dict, dict]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        # Place socket at reachable table XY
        r = float(rng.uniform(0.32, 0.44))
        th = float(rng.uniform(-0.55, 0.55))
        self.hole_xy = np.array([r * np.cos(th), r * np.sin(th)], dtype=np.float64)
        self.data.mocap_pos[self._socket_mocap_id] = [self.hole_xy[0], self.hole_xy[1], 0.0]

        # Bounded XY perception uncertainty around the true hole center (forces tactile search!)
        angle = float(rng.uniform(-np.pi, np.pi))
        mag = float(rng.uniform(0.6 * self.noise_std, self.noise_std))
        noisy_xy = self.hole_xy + np.array([mag * np.cos(angle), mag * np.sin(angle)], dtype=np.float64)
        self.hole_pos_est = np.array([noisy_xy[0], noisy_xy[1], self.SOCKET_TOP_Z], dtype=np.float64)

        # Start peg cleanly above the socket with upright wrist
        q1 = float(np.clip(th + rng.uniform(-0.15, 0.15), -1.8, 1.8))
        q2 = -0.68
        q3 = 1.25
        q4 = -(q2 + q3)
        self.data.qpos[:4] = np.clip([q1, q2, q3, q4], self._q_min, self._q_max)
        self.data.ctrl[:4] = self.data.qpos[:4]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        ee_start = self._ee_pos()
        self._prev_ee_pos = ee_start.copy()
        self._ee_vel = np.zeros(3, dtype=np.float64)
        self.step_count = 0
        self.hold_count = 0
        self.initial_distance = float(np.linalg.norm(ee_start - self._goal_pos()))

        task_info = {
            "family": self.spec.family,
            "action_dim": self.spec.action_dim,
            "max_steps": self.spec.max_steps,
            "hold_steps": self.spec.hold_steps,
            "success_threshold": self.spec.success_threshold,
            "stable_speed_limit": 0.12,
            "dt": CONTROL_DT,
            "hole_pos_est": self.hole_pos_est.tolist(),
            "socket_top_z": self.SOCKET_TOP_Z,
            "seat_z": self.SEAT_Z,
            "peg_radius": self.PEG_RADIUS,
            "hole_noise_bound": self.noise_std,
        }
        return self._get_obs(), task_info

    def _get_obs(self) -> dict:
        return {
            "ee_pos": self._ee_pos().tolist(),
            "ee_vel": self._ee_vel.tolist(),
            "ee_force": self._ee_force().tolist(),
            "q": self.data.qpos[:4].tolist(),
            "hole_pos_est": self.hole_pos_est.tolist(),
            "step": self.step_count,
            "dt": CONTROL_DT,
        }

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        clipped = self._step_ee_impedance(action)
        ee = self._ee_pos()
        goal = self._goal_pos()
        dist = float(np.linalg.norm(ee - goal))
        xy_err = float(np.linalg.norm(ee[:2] - self.hole_xy))
        speed = float(np.linalg.norm(self._ee_vel))

        # Verified physical insertion: peg centered inside socket opening AND seated below SEAT_Z
        in_goal = (xy_err <= self.clearance + 0.008) and (ee[2] <= self.SEAT_Z + 0.006) and (speed <= 0.12)
        self.hold_count = self.hold_count + 1 if in_goal else 0
        success = self.hold_count >= self.spec.hold_steps
        done = success or self.step_count >= self.spec.max_steps
        q = self.data.qpos[:4]
        limit_hit = bool(np.any((q <= self._q_min + 0.04) | (q >= self._q_max - 0.04)))
        frc = self._ee_force()
        info = {
            "distance": dist,
            "xy_err": xy_err,
            "ee_z": float(ee[2]),
            "speed": speed,
            "in_goal": in_goal,
            "hold_count": self.hold_count,
            "success": success,
            "action_norm": float(np.linalg.norm(clipped) / np.sqrt(len(clipped))),
            "limit_hit": limit_hit,
            "in_contact": bool(np.linalg.norm(frc) > 0.5),
            "force_norm": float(np.linalg.norm(frc)),
            "ee_force": frc.tolist(),
            "ee_force_z": float(frc[2]),
            "clearance": float(self.clearance),
            "socket_top_z": float(self.SOCKET_TOP_Z),
            "seat_z": float(self.SEAT_Z),
        }
        return self._get_obs(), done, info

    def state_hash(self) -> str:
        payload = np.concatenate([self.data.qpos, self.data.qvel, self.hole_xy, self.hole_pos_est]).tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]


def make_env(spec: TaskSpec) -> PhysicsEnv:
    """Instantiate the MuJoCo environment matching a TaskSpec."""
    if spec.family == "planar_reach":
        return PlanarReachEnv(spec)
    if spec.family == "planar_push":
        return PlanarPushEnv(spec)
    if spec.family == "two_link_arm":
        return TwoLinkArmEnv(spec)
    if spec.family == "arm3d_reach":
        return Arm3DReachEnv(spec)
    if spec.family == "arm3d_peg_in_hole":
        return Arm3DPegInHoleEnv(spec)
    raise ValueError(f"Unsupported task family: {spec.family}")
