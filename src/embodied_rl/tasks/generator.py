"""Deterministic parametric task generator for Tier 0 MuJoCo environments."""

from __future__ import annotations

import numpy as np

from embodied_rl.tasks.spec import TaskFamily, TaskSpec, TaskSplit


PLANAR_REACH_OBS_SCHEMA = {
    "pos": "np.ndarray of shape (2,) — agent [x, y] position in meters (workspace [-1, 1]^2)",
    "vel": "np.ndarray of shape (2,) — agent [vx, vy] velocity in m/s",
    "target": "np.ndarray of shape (2,) — goal [tx, ty] position in meters",
    "step": "int — current control step index (0-based)",
    "dt": "float — control timestep in seconds (0.02s)",
}

PLANAR_PUSH_OBS_SCHEMA = {
    "pusher_pos": "np.ndarray of shape (2,) — pusher [x, y] position in meters (radius 0.06m)",
    "pusher_vel": "np.ndarray of shape (2,) — pusher [vx, vy] velocity in m/s",
    "puck_pos": "np.ndarray of shape (2,) — puck [x, y] position in meters (radius 0.07m)",
    "puck_vel": "np.ndarray of shape (2,) — puck [vx, vy] velocity in m/s",
    "target": "np.ndarray of shape (2,) — goal [tx, ty] position in meters",
    "step": "int — current control step index (0-based)",
    "dt": "float — control timestep in seconds (0.02s)",
}

TWO_LINK_ARM_OBS_SCHEMA = {
    "q": "np.ndarray of shape (2,) — joint angles [q1, q2] in radians (shoulder, elbow)",
    "qd": "np.ndarray of shape (2,) — joint angular velocities [qd1, qd2] in rad/s",
    "ee_pos": "np.ndarray of shape (2,) — end-effector [x, y] position in meters",
    "ee_vel": "np.ndarray of shape (2,) — end-effector [vx, vy] velocity in m/s",
    "elbow_pos": "np.ndarray of shape (2,) — elbow joint [x, y] position in meters",
    "target": "np.ndarray of shape (2,) — reachable goal [tx, ty] position in meters",
    "link_lengths": "np.ndarray of shape (2,) — arm segment lengths [L1, L2] in meters",
    "step": "int — current control step index (0-based)",
    "dt": "float — control timestep in seconds (0.02s)",
}


def _build_prompt(
    family: TaskFamily,
    obs_schema: dict[str, str],
    action_dim: int,
    max_steps: int,
    hold_steps: int,
    success_threshold: float,
) -> str:
    schema_lines = "\n".join(f"  - `{k}`: {v}" for k, v in obs_schema.items())
    if family == "planar_reach":
        objective = (
            f"Move the 2D planar actuator to `target` (within {success_threshold:.2f} m) "
            f"and hold it there stably (speed < 0.15 m/s) for {hold_steps} consecutive steps."
        )
        action_desc = f"list/array of {action_dim} floats bounded in [-1.0, 1.0] representing normalized [fx, fy] force."
    elif family == "planar_push":
        objective = (
            f"Use the 2D pusher (radius 0.06 m) to push the puck (radius 0.07 m) onto `target` "
            f"(within {success_threshold:.2f} m) and hold the puck stably (speed < 0.15 m/s) "
            f"for {hold_steps} consecutive steps."
        )
        action_desc = f"list/array of {action_dim} floats bounded in [-1.0, 1.0] representing normalized [fx, fy] force."
    else:
        objective = (
            f"Control a 2-link planar articulated robot arm (base fixed at [0, 0], shoulder joint q1, "
            f"elbow joint q2) so its end-effector `ee_pos` reaches `target` (within {success_threshold:.2f} m) "
            f"and remains inside the target zone with end-effector speed < 0.15 m/s for {hold_steps} "
            f"consecutive steps.\n"
            f"- Kinematics & sign convention: `elbow_pos = [L1*cos(q1), L1*sin(q1)]`, "
            f"`ee_pos = elbow_pos + [L2*cos(q1 + q2), L2*sin(q1 + q2)]`; `q2` is limited to [-2.8, 2.8] rad; "
            f"positive joint torques rotate counter-clockwise."
        )
        action_desc = (
            f"list/array of {action_dim} floats bounded in [-1.0, 1.0] representing normalized "
            "[shoulder_torque, elbow_torque]."
        )

    task_info_keys = "`target`, `dt`, `max_steps`, `hold_steps`, `success_threshold`, `action_dim`, `family`"
    if family == "two_link_arm":
        task_info_keys += ", `link_lengths`"
    elif family == "planar_push":
        task_info_keys += ", `pusher_radius`, `puck_radius`"

    return (
        "Write a closed-loop Python robot controller for a 2D MuJoCo physics task.\n\n"
        f"## Objective\n{objective}\n\n"
        f"## Constraints\n"
        f"- Episode horizon: {max_steps} steps (dt = 0.02 s).\n"
        f"- Action: {action_desc}\n"
        f"- Your controller will be evaluated across multiple randomized initial positions.\n"
        f"- Allowed imports: pure-Python math/data stdlib (`math`, `random`, `collections`, `dataclasses`, `typing`, etc.) and `numpy`.\n\n"
        f"## `task_info` passed to `reset(task_info)`\n"
        f"  - {task_info_keys}\n\n"
        f"## Observation Dictionary (`obs`)\n{schema_lines}\n\n"
        "## Required Interface\n"
        "Return a single Python code block defining:\n"
        "```python\n"
        "class Controller:\n"
        "    def reset(self, task_info: dict) -> None:\n"
        "        ...\n"
        "    def act(self, obs: dict) -> list[float]:\n"
        "        ...\n"
        "```\n"
    )


def generate_task(
    family: TaskFamily,
    seed: int,
    split: TaskSplit = "train",
    k_eval_seeds: int = 3,
) -> TaskSpec:
    """Deterministically generate a parametric TaskSpec for a given family and seed."""
    rng = np.random.default_rng(seed)
    eval_seeds = tuple(int(rng.integers(0, 2**31 - 1)) for _ in range(k_eval_seeds))

    if family == "planar_reach":
        if split == "test_ood":
            mass = float(rng.uniform(0.3, 3.0))
            damping = float(rng.uniform(0.2, 4.0))
        else:
            mass = float(rng.uniform(0.6, 1.8))
            damping = float(rng.uniform(0.5, 2.0))
        physics_params = {
            "mass": round(mass, 4),
            "damping": round(damping, 4),
            "max_force": 12.0,
        }
        max_steps = 150
        hold_steps = 15
        success_threshold = 0.05
        obs_schema = PLANAR_REACH_OBS_SCHEMA
    elif family == "planar_push":
        if split == "test_ood":
            puck_mass = float(rng.uniform(0.2, 2.5))
            puck_damping = float(rng.uniform(0.5, 5.0))
            puck_friction = float(rng.uniform(0.1, 1.2))
        else:
            puck_mass = float(rng.uniform(0.4, 1.2))
            puck_damping = float(rng.uniform(2.0, 3.5))
            puck_friction = float(rng.uniform(0.3, 0.8))
        physics_params = {
            "pusher_mass": 1.0,
            "pusher_damping": 2.5,
            "max_force": 24.0,
            "puck_mass": round(puck_mass, 4),
            "puck_damping": round(puck_damping, 4),
            "puck_friction": round(puck_friction, 4),
        }
        max_steps = 300
        hold_steps = 15
        success_threshold = 0.10
        obs_schema = PLANAR_PUSH_OBS_SCHEMA
    elif family == "two_link_arm":
        if split == "test_ood":
            l1 = float(rng.uniform(0.32, 0.55))
            l2 = float(rng.uniform(0.28, 0.48))
            link_mass = float(rng.uniform(0.25, 1.4))
            joint_damping = float(rng.uniform(0.05, 0.8))
        else:
            l1 = float(rng.uniform(0.40, 0.50))
            l2 = float(rng.uniform(0.35, 0.45))
            link_mass = float(rng.uniform(0.45, 0.85))
            joint_damping = float(rng.uniform(0.15, 0.40))
        physics_params = {
            "l1": round(l1, 4),
            "l2": round(l2, 4),
            "link_mass": round(link_mass, 4),
            "joint_damping": round(joint_damping, 4),
            "shoulder_gear": 3.5,
            "elbow_gear": 2.0,
        }
        max_steps = 200
        hold_steps = 15
        success_threshold = 0.06
        obs_schema = TWO_LINK_ARM_OBS_SCHEMA
    else:
        raise ValueError(f"Unsupported task family: {family}")

    prompt = _build_prompt(
        family=family,
        obs_schema=obs_schema,
        action_dim=2,
        max_steps=max_steps,
        hold_steps=hold_steps,
        success_threshold=success_threshold,
    )
    return TaskSpec(
        task_id=f"{family}_{split}_s{seed}",
        family=family,
        split=split,
        seed=seed,
        physics_params=physics_params,
        obs_schema=obs_schema,
        action_dim=2,
        max_steps=max_steps,
        hold_steps=hold_steps,
        success_threshold=success_threshold,
        eval_seeds=eval_seeds,
        prompt=prompt,
    )
