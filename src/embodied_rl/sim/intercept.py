"""Deterministic MuJoCo Cartesian Intercept-Push environment for Gate B1.

Implements Section 2 of `docs/GATE_B1_IMPLEMENTATIEPLAN.md`:
  - Horizontal frictionless table (zero gravity) with linear XY viscous damping on the object.
  - Cylindrical blue pusher (r=23 mm, m=0.4 kg) driven by XY position servos (kp=3500, kv=65).
  - Rectangular orange block (76x42 mm ID; 66x48 / 86x36 mm OOD) or control disk (r=30 mm).
  - Two visible green goal zones on x = +170 mm: upper (y = +40 mm, hw = 39 mm) and lower (y = -40 mm, hw = 39 mm).
  - Exact backward-calculated free-motion history (-280..0 ms, 8 frames @ 25 Hz) so paired (+vy, -vy)
    trajectories share the EXACT same physical pose and byte-for-byte identical RGB at t = 0.
  - 49 deterministic candidate push actions (-144..+144 mm in 6 mm steps) with full state restore.
  - Object pose/velocity are NEVER exposed to the policy (kept strictly inside simulator & evaluator).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import sys
from typing import Any

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from embodied_rl.tracking.render import OffscreenMuJoCoRenderer


RENDERER_VERSION = "b1_mujoco_overhead_v1"

# Canonical Gate B1 physics constants
DT = 0.002
PUSHER_RADIUS = 0.023
PUSHER_MASS = 0.40
PUSHER_START_X = -0.140
PUSHER_KP = 3500.0
PUSHER_KV = 65.0
OBJECT_MASS = 0.12
OBJECT_HALF_H = 0.020
CONTACT_FRICTION = 0.12
SOLREF = (0.008, 1.0)
ROT_DAMPING = 0.00005
LATERAL_RAMP_S = 0.120
FORWARD_SPEED_MPS = 0.85
FORWARD_MAX_DISP_M = 0.255
ROLLOUT_HORIZON_S = 0.600
CROSS_X_M = 0.170

DEFAULT_GOALS: tuple[tuple[str, float, float], ...] = (
    ("upper", 0.040, 0.039),
    ("lower", -0.040, 0.039),
)

ACTION_OFFSETS_MM = tuple(range(-144, 145, 6))  # 49 actions


@dataclass(frozen=True)
class ShapeSpec:
    name: str
    kind: str  # "box" or "disk"
    length_m: float = 0.076
    width_m: float = 0.042
    radius_m: float = 0.030


@dataclass(frozen=True)
class DecisionState:
    """Hidden ground-truth object state at decision instant t = 0."""

    x: float
    y: float
    theta: float
    vx: float
    vy: float
    omega: float
    damp_rate: float
    shape_name: str

    def physics_hash(self) -> str:
        payload = (
            f"{self.shape_name}|{self.x:.8f}|{self.y:.8f}|{self.theta:.8f}|"
            f"{self.vx:.8f}|{self.vy:.8f}|{self.omega:.8f}|{self.damp_rate:.8f}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ActionOutcome:
    """Deterministic outcome of executing one candidate push offset from t = 0 to 600 ms."""

    offset_mm: int
    crossed: bool
    cross_time_ms: float | None
    cross_y_m: float | None
    success_by_goal: tuple[bool, ...]
    final_xy: tuple[float, float]
    had_contact: bool


def build_intercept_xml(
    shape: ShapeSpec,
    *,
    goals: tuple[tuple[str, float, float], ...] = DEFAULT_GOALS,
    camera_pos: tuple[float, float, float] = (0.03, 0.0, 0.65),
    camera_fovy: float = 46.0,
    offsize: int = 512,
    pusher_radius_m: float = PUSHER_RADIUS,
) -> str:
    """Build deterministic headless MuJoCo MJCF for the Gate B1 intercept-push table."""
    if shape.kind == "box":
        hx = shape.length_m / 2.0
        hy = shape.width_m / 2.0
        obj_geom = (
            f'<geom name="object_geom" type="box" size="{hx:.5f} {hy:.5f} {OBJECT_HALF_H:.5f}" '
            f'mass="{OBJECT_MASS:.5f}" rgba="0.95 0.45 0.08 1" '
            f'friction="{CONTACT_FRICTION:.4f} 0.005 0.0001" solref="{SOLREF[0]:.4f} {SOLREF[1]:.2f}" '
            f'contype="1" conaffinity="1"/>'
        )
    elif shape.kind == "disk":
        obj_geom = (
            f'<geom name="object_geom" type="cylinder" size="{shape.radius_m:.5f} {OBJECT_HALF_H:.5f}" '
            f'mass="{OBJECT_MASS:.5f}" rgba="0.95 0.45 0.08 1" '
            f'friction="{CONTACT_FRICTION:.4f} 0.005 0.0001" solref="{SOLREF[0]:.4f} {SOLREF[1]:.2f}" '
            f'contype="1" conaffinity="1"/>'
        )
    else:
        raise ValueError(f"Unsupported shape kind: {shape.kind}")

    goal_geoms = []
    for idx, (gname, cy, hw) in enumerate(goals):
        # Slightly distinct green shades keep both zones unmistakable while preserving equal width & contrast
        rgba = "0.14 0.72 0.28 0.92" if idx == 0 else "0.14 0.72 0.28 0.92"
        goal_geoms.append(
            f'<geom name="goal_{gname}" type="box" pos="{CROSS_X_M:.4f} {cy:.4f} 0.001" '
            f'size="0.008 {hw:.4f} 0.001" rgba="{rgba}" contype="0" conaffinity="0"/>'
        )
    # Thin dark divider between goal zones & reference crossing line
    goal_geoms.append(
        f'<geom name="cross_line" type="box" pos="{CROSS_X_M:.4f} 0.0 0.0005" '
        f'size="0.0015 0.18 0.0005" rgba="0.35 0.38 0.42 0.85" contype="0" conaffinity="0"/>'
    )
    goals_xml = "\n    ".join(goal_geoms)

    # Overhead camera with xyaxes="1 0 0 0 1 0":
    #   +X world -> rightward (+col), +Y world -> upward (-row), +Z world -> toward camera (so +omega is CCW).
    return f"""<mujoco model="b1_intercept_{shape.name}">
  <option timestep="{DT:.4f}" integrator="implicitfast" gravity="0 0 0"/>
  <visual>
    <global offwidth="{offsize}" offheight="{offsize}"/>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.32 0.32 0.32" specular="0.15 0.15 0.15"/>
  </visual>
  <worldbody>
    <light name="top_light" pos="0.05 0.0 1.2" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.05 0.05 0.05" castshadow="false"/>
    <camera name="overhead" pos="{camera_pos[0]:.4f} {camera_pos[1]:.4f} {camera_pos[2]:.4f}"
            xyaxes="1 0 0 0 1 0" fovy="{camera_fovy:.2f}"/>
    <geom name="table" type="plane" pos="0 0 0" size="0.6 0.6 0.01" rgba="0.88 0.89 0.91 1"
          contype="0" conaffinity="0"/>
    {goals_xml}

    <body name="pusher" pos="0 0 {OBJECT_HALF_H:.5f}">
      <joint name="px" type="slide" axis="1 0 0" damping="0"/>
      <joint name="py" type="slide" axis="0 1 0" damping="0"/>
      <geom name="pusher_geom" type="cylinder" size="{pusher_radius_m:.5f} {OBJECT_HALF_H:.5f}"
            mass="{PUSHER_MASS:.5f}" rgba="0.12 0.42 0.92 1"
            friction="{CONTACT_FRICTION:.4f} 0.005 0.0001" solref="{SOLREF[0]:.4f} {SOLREF[1]:.2f}"
            contype="1" conaffinity="1"/>
    </body>

    <body name="object" pos="0 0 {OBJECT_HALF_H:.5f}">
      <joint name="ox" type="slide" axis="1 0 0" damping="0.10"/>
      <joint name="oy" type="slide" axis="0 1 0" damping="0.10"/>
      <joint name="oz" type="hinge" axis="0 0 1" damping="{ROT_DAMPING:.8f}"/>
      {obj_geom}
    </body>
  </worldbody>
  <actuator>
    <position name="act_px" joint="px" kp="{PUSHER_KP:.1f}" kv="{PUSHER_KV:.1f}"/>
    <position name="act_py" joint="py" kp="{PUSHER_KP:.1f}" kv="{PUSHER_KV:.1f}"/>
  </actuator>
</mujoco>
"""


def pusher_target_xy(t_sec: float, offset_m: float) -> tuple[float, float]:
    """Deterministic pusher trajectory (120 ms cubic lateral ramp, then 0.85 m/s forward up to 255 mm)."""
    u = float(np.clip(t_sec / LATERAL_RAMP_S, 0.0, 1.0))
    smooth = 3.0 * u * u - 2.0 * u * u * u
    y_cmd = offset_m * smooth
    if t_sec <= LATERAL_RAMP_S:
        x_cmd = PUSHER_START_X
    else:
        x_cmd = PUSHER_START_X + min(FORWARD_MAX_DISP_M, FORWARD_SPEED_MPS * (t_sec - LATERAL_RAMP_S))
    return x_cmd, y_cmd


class InterceptSim:
    """Fast, deterministic MuJoCo simulator for Gate B1 intercept-push scenarios.

    Reuses one compiled `MjModel` per object shape and updates linear XY damping in-place.
    """

    def __init__(
        self,
        shape: ShapeSpec,
        *,
        goals: tuple[tuple[str, float, float], ...] = DEFAULT_GOALS,
        img_size: int = 384,
        camera_pos: tuple[float, float, float] = (0.03, 0.0, 0.65),
        camera_fovy: float = 46.0,
        enable_renderer: bool = True,
        pusher_radius_m: float = PUSHER_RADIUS,
    ) -> None:
        self.shape = shape
        self.goals = goals
        self.img_size = img_size
        offsize = max(512, img_size)
        self.xml = build_intercept_xml(
            shape,
            goals=goals,
            camera_pos=camera_pos,
            camera_fovy=camera_fovy,
            offsize=offsize,
            pusher_radius_m=pusher_radius_m,
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)

        # Resolve joint/DOF/body IDs once
        self._px_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "px")])
        self._py_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "py")])
        self._ox_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ox")])
        self._oy_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "oy")])
        self._oz_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "oz")])

        self._ox_d = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ox")])
        self._oy_d = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "oy")])
        self._oz_d = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "oz")])

        obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        self._obj_izz = float(self.model.body_inertia[obj_body_id, 2])

        self._renderer: OffscreenMuJoCoRenderer | None = (
            OffscreenMuJoCoRenderer(self.model, width=img_size, height=img_size, camera="overhead")
            if enable_renderer
            else None
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> InterceptSim:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def set_damping_rate(self, damp_rate: float) -> None:
        d_lin = OBJECT_MASS * float(damp_rate)
        self.model.dof_damping[self._ox_d] = d_lin
        self.model.dof_damping[self._oy_d] = d_lin
        self.model.dof_damping[self._oz_d] = ROT_DAMPING

    def _set_state(
        self,
        *,
        px: float,
        py: float,
        ox: float,
        oy: float,
        oz: float,
        vx: float,
        vy: float,
        omega: float,
        damp_rate: float,
    ) -> None:
        self.set_damping_rate(damp_rate)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._px_q] = px
        self.data.qpos[self._py_q] = py
        self.data.qpos[self._ox_q] = ox
        self.data.qpos[self._oy_q] = oy
        self.data.qpos[self._oz_q] = oz
        self.data.qvel[:] = 0.0
        self.data.qvel[self._ox_d] = vx
        self.data.qvel[self._oy_d] = vy
        self.data.qvel[self._oz_d] = omega
        self.data.ctrl[0] = px
        self.data.ctrl[1] = py
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _backtrack_initial_state(
        self,
        state: DecisionState,
        n_steps: int,
    ) -> tuple[float, float, float, float, float, float]:
        """Analytically invert MuJoCo `implicitfast` free damped motion backwards by `n_steps`."""
        c_lin = float(state.damp_rate)
        c_rot = ROT_DAMPING / max(self._obj_izz, 1e-12)
        f_lin = 1.0 + c_lin * DT
        f_rot = 1.0 + c_rot * DT

        x, y, th = float(state.x), float(state.y), float(state.theta)
        vx, vy, om = float(state.vx), float(state.vy), float(state.omega)

        for _ in range(n_steps):
            # Forward implicitfast step is: v_{k+1} = v_k / (1 + c*dt), x_{k+1} = x_k + dt * v_{k+1}
            x -= DT * vx
            y -= DT * vy
            th -= DT * om
            vx *= f_lin
            vy *= f_lin
            om *= f_rot
        return x, y, th, vx, vy, om

    def render_frame(self) -> np.ndarray:
        if self._renderer is None:
            raise RuntimeError("InterceptSim was created with enable_renderer=False.")
        return self._renderer.render(self.data, camera="overhead")

    def generate_history_clip(
        self,
        state: DecisionState,
        *,
        history_times_ms: tuple[int, ...] = (-280, -240, -200, -160, -120, -80, -40, 0),
        render: bool = True,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Simulate free motion from t_start to t = 0 and render exact history frames.

        Verifies zero pusher contacts and exact arrival at `state`, then explicitly snaps the final
        t = 0 pose to `state` before rendering the final frame so paired (+vy, -vy) clips are
        byte-for-byte identical at t = 0.
        """
        t_start_ms = int(history_times_ms[0])
        if t_start_ms > 0 or history_times_ms[-1] != 0:
            raise ValueError(f"history_times_ms must start <= 0 and end at 0, got {history_times_ms}")
        dt_ms = int(round(DT * 1000))
        capture_steps = {int(round((t_ms - t_start_ms) / dt_ms)): i for i, t_ms in enumerate(history_times_ms)}
        n_steps = int(round((0 - t_start_ms) / dt_ms))

        x0, y0, th0, vx0, vy0, om0 = self._backtrack_initial_state(state, n_steps)
        self._set_state(
            px=PUSHER_START_X,
            py=0.0,
            ox=x0,
            oy=y0,
            oz=th0,
            vx=vx0,
            vy=vy0,
            omega=om0,
            damp_rate=state.damp_rate,
        )

        frames: list[np.ndarray | None] = [None] * len(history_times_ms)
        if render and 0 in capture_steps:
            frames[capture_steps[0]] = self.render_frame()

        max_ncon = int(self.data.ncon)
        for k in range(1, n_steps + 1):
            self.data.ctrl[0] = PUSHER_START_X
            self.data.ctrl[1] = 0.0
            mujoco.mj_step(self.model, self.data)
            if int(self.data.ncon) > max_ncon:
                max_ncon = int(self.data.ncon)
            if render and k in capture_steps and k < n_steps:
                frames[capture_steps[k]] = self.render_frame()

        # Verify forward physics reached target decision state accurately
        pose_err = float(
            max(
                abs(self.data.qpos[self._ox_q] - state.x),
                abs(self.data.qpos[self._oy_q] - state.y),
                abs(self.data.qpos[self._oz_q] - state.theta),
            )
        )
        vel_err = float(
            max(
                abs(self.data.qvel[self._ox_d] - state.vx),
                abs(self.data.qvel[self._oy_d] - state.vy),
                abs(self.data.qvel[self._oz_d] - state.omega),
            )
        )
        if max_ncon > 0:
            raise RuntimeError(f"Unexpected contact during free-motion history (ncon={max_ncon}) for {state}")
        if pose_err > 1e-4 or vel_err > 5e-4:
            raise RuntimeError(f"History backtrack mismatch: pose_err={pose_err:.2e}, vel_err={vel_err:.2e}")

        # Explicitly snap shared decision pose before rendering t=0 for exact byte-level RGB identity across pairs
        self._set_state(
            px=PUSHER_START_X,
            py=0.0,
            ox=state.x,
            oy=state.y,
            oz=state.theta,
            vx=state.vx,
            vy=state.vy,
            omega=state.omega,
            damp_rate=state.damp_rate,
        )
        if render:
            frames[-1] = self.render_frame()
            clip = np.stack([f for f in frames if f is not None], axis=0)
            assert clip.shape == (len(history_times_ms), self.img_size, self.img_size, 3)
        else:
            clip = None

        diag = {
            "pose_err": pose_err,
            "vel_err": vel_err,
            "history_contacts": max_ncon,
            "initial_xy": [x0, y0],
            "initial_theta": th0,
        }
        return clip, diag

    def simulate_action(
        self,
        state: DecisionState,
        offset_mm: int,
        *,
        future_times_ms: tuple[int, ...] | None = None,
    ) -> tuple[ActionOutcome, np.ndarray | None]:
        """Restore exact decision state and run one candidate push action for 600 ms."""
        self._set_state(
            px=PUSHER_START_X,
            py=0.0,
            ox=state.x,
            oy=state.y,
            oz=state.theta,
            vx=state.vx,
            vy=state.vy,
            omega=state.omega,
            damp_rate=state.damp_rate,
        )
        offset_m = float(offset_mm) / 1000.0
        n_steps = int(round(ROLLOUT_HORIZON_S / DT))
        dt_ms = int(round(DT * 1000))
        future_map = (
            {int(round(t_ms / dt_ms)): i for i, t_ms in enumerate(future_times_ms)}
            if future_times_ms is not None
            else {}
        )
        fut_frames: list[np.ndarray | None] = [None] * len(future_map)

        crossed = False
        cross_time_ms: float | None = None
        cross_y_m: float | None = None
        had_contact = False

        prev_x = float(self.data.qpos[self._ox_q])
        prev_y = float(self.data.qpos[self._oy_q])

        for k in range(1, n_steps + 1):
            t_sec = k * DT
            cx, cy = pusher_target_xy(t_sec, offset_m)
            self.data.ctrl[0] = cx
            self.data.ctrl[1] = cy
            mujoco.mj_step(self.model, self.data)
            if self.data.ncon > 0:
                had_contact = True

            cur_x = float(self.data.qpos[self._ox_q])
            cur_y = float(self.data.qpos[self._oy_q])
            if not crossed and prev_x < CROSS_X_M <= cur_x:
                alpha = (CROSS_X_M - prev_x) / max(cur_x - prev_x, 1e-12)
                cross_y_m = prev_y + alpha * (cur_y - prev_y)
                cross_time_ms = ((k - 1) + alpha) * DT * 1000.0
                crossed = True
            prev_x, prev_y = cur_x, cur_y

            if future_map and k in future_map:
                fut_frames[future_map[k]] = self.render_frame()

        success_by_goal = tuple(
            bool(crossed and cross_y_m is not None and abs(cross_y_m - g_cy) <= g_hw)
            for _gname, g_cy, g_hw in self.goals
        )
        outcome = ActionOutcome(
            offset_mm=int(offset_mm),
            crossed=crossed,
            cross_time_ms=round(cross_time_ms, 3) if cross_time_ms is not None else None,
            cross_y_m=round(cross_y_m, 6) if cross_y_m is not None else None,
            success_by_goal=success_by_goal,
            final_xy=(round(prev_x, 5), round(prev_y, 5)),
            had_contact=had_contact,
        )
        fut_clip = (
            np.stack([f for f in fut_frames if f is not None], axis=0)
            if future_map
            else None
        )
        return outcome, fut_clip

    def simulate_all_actions(
        self,
        state: DecisionState,
        offsets_mm: tuple[int, ...] = ACTION_OFFSETS_MM,
    ) -> list[ActionOutcome]:
        """Simulate every candidate action from the exact restored decision state."""
        return [self.simulate_action(state, off)[0] for off in offsets_mm]
