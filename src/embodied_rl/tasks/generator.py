"""Deterministic parametric task generator for Tier 0 MuJoCo environments."""

from __future__ import annotations

import numpy as np

from embodied_rl.tasks.spec import TaskDifficulty, TaskFamily, TaskSpec, TaskSplit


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

ARM3D_REACH_OBS_SCHEMA = {
    "ee_pos": "np.ndarray of shape (3,) — end-effector tip [x, y, z] position in meters",
    "ee_vel": "np.ndarray of shape (3,) — end-effector [vx, vy, vz] velocity in m/s",
    "ee_force": "np.ndarray of shape (3,) — 3D wrist contact force [fx, fy, fz] in Newtons",
    "target": "np.ndarray of shape (3,) — 3D goal [tx, ty, tz] position in meters",
    "step": "int — current control step index (0-based)",
    "dt": "float — control timestep in seconds (0.02s)",
}

ARM3D_PEG_OBS_SCHEMA = {
    "ee_pos": "np.ndarray of shape (3,) — peg tip [x, y, z] position in meters",
    "ee_vel": "np.ndarray of shape (3,) — peg tip [vx, vy, vz] velocity in m/s",
    "ee_force": "np.ndarray of shape (3,) — 3D wrist contact force [fx, fy, fz] in Newtons (spikes on rim/wall contact)",
    "hole_pos_est": "np.ndarray of shape (3,) — noisy estimate of socket RIM TOP center [hx_est, hy_est, socket_top_z=0.065] (NOT seat_z=0.032!; true XY is within hole_noise_bound)",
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
    enable_probe_mode: bool = False,
) -> str:
    schema_lines = "\n".join(f"  - `{k}`: {v}" for k, v in obs_schema.items())
    if family == "planar_reach":
        objective = (
            f"Move the 2D planar actuator to `target` (within {success_threshold:.2f} m) "
            f"and hold it there stably (speed <= 0.15 m/s) for {hold_steps} consecutive steps."
        )
        action_desc = f"list/array of {action_dim} floats bounded in [-1.0, 1.0] representing normalized [fx, fy] force."
        datasheet = (
            "- Frame & gravity: 2D XY plane (+x right, +y up), gravity = 0.\n"
            "- Workspace limits: x, y in [-1.0, 1.0] m.\n"
            "- Actuators: peak force ~12 N per axis; actions outside [-1, 1] are clipped (saturated)."
        )
    elif family == "planar_push":
        objective = (
            f"Use the 2D pusher (radius 0.06 m) to push the puck (radius 0.07 m) onto `target` "
            f"(within {success_threshold:.2f} m) and hold the puck stably (speed <= 0.15 m/s) "
            f"for {hold_steps} consecutive steps."
        )
        action_desc = f"list/array of {action_dim} floats bounded in [-1.0, 1.0] representing normalized [fx, fy] force."
        datasheet = (
            "- Frame & gravity: 2D XY plane with table gravity (-9.81 m/s^2 along -z; floor Coulomb friction active).\n"
            "- Workspace limits: pusher x, y in [-1.0, 1.0] m; puck x, y in [-0.95, 0.95] m.\n"
            "- Actuators: peak pusher force ~24 N per axis; actions outside [-1, 1] are clipped."
        )
    elif family == "two_link_arm":
        objective = (
            f"Control a 2-link planar articulated robot arm (base fixed at [0, 0], shoulder joint q1, "
            f"elbow joint q2) so its end-effector `ee_pos` reaches `target` (within {success_threshold:.2f} m) "
            f"and remains inside the target zone with end-effector speed <= 0.15 m/s for {hold_steps} "
            f"consecutive steps.\n"
            f"- Kinematics & sign convention: `elbow_pos = [L1*cos(q1), L1*sin(q1)]`, "
            f"`ee_pos = elbow_pos + [L2*cos(q1 + q2), L2*sin(q1 + q2)]`; positive torques rotate CCW."
        )
        action_desc = (
            f"list/array of {action_dim} floats bounded in [-1.0, 1.0] representing normalized "
            "[shoulder_torque, elbow_torque]."
        )
        datasheet = (
            "- Frame & gravity: 2D horizontal XY plane, gravity = 0.\n"
            "- Joint limits: q1 is unbounded continuous (wrap angular error to [-pi, pi]); q2 limited to [-2.8, 2.8] rad.\n"
            "- Actuators: peak torques ~[3.5, 2.0] N*m; actions outside [-1, 1] are clipped."
        )
    elif family == "arm3d_reach":
        objective = (
            f"Control a 4-DoF 3D robot arm via operational-space impedance so its "
            f"end-effector `ee_pos` reaches the 3D `target` (within {success_threshold:.2f} m) and "
            f"holds stably (speed <= 0.12 m/s) for {hold_steps} consecutive steps."
        )
        action_desc = (
            "list/array of EXACTLY 3 floats bounded in [-1.0, 1.0] representing desired 3D Cartesian end-effector step "
            "[dx, dy, dz] ONLY (scaled by 0.025 m/step into the arm's internal damped-IK servo; do NOT output joint angles)."
        )
        datasheet = (
            "- Frame & gravity: 3D XYZ (+z up), internal gravity compensation & inverse kinematics active; pedestal base at [0, 0, 0.18] m.\n"
            "- Actuators: compliant operational-space position servo tracks +/-0.025 m/step (max ~1.25 m/s); actions outside [-1, 1] are clipped."
        )
    else:
        objective = (
            f"Control a 4-DoF 3D robot arm holding a vertical flat-bottom cylindrical peg (radius 0.015 m) to insert "
            f"it into a tight-clearance socket on the table (rim top at `socket_top_z = 0.065 m`, seated at `seat_z <= 0.032 m`) "
            f"and hold stably (speed <= 0.12 m/s) for {hold_steps} consecutive steps.\n"
            f"- Important: `hole_pos_est` gives the noisy RIM TOP `[hx_est, hy_est, 0.065]` — NOT the final seated goal (`z <= 0.032 m`)! "
            f"Its XY calibration error (`hole_noise_bound` ~1.2-2.1 cm) can exceed socket clearance (3-14 mm). "
            f"Descending below `z = 0.065 m` outside the socket hits the outer wall; descending onto the rim produces upward `ee_force[2] > 0` "
            f"and stalls `ee_pos[2]` near `0.065 m`. Use closed-loop tactile search to locate the opening and descend to `seat_z`."
        )
        action_desc = (
            "list/array of EXACTLY 3 floats bounded in [-1.0, 1.0] representing desired 3D Cartesian end-effector step "
            "[dx, dy, dz] ONLY (scaled by 0.025 m/step into the arm's internal compliant damped-IK servo; do NOT output joint angles)."
        )
        datasheet = (
            "- Frame & gravity: 3D XYZ (+z up), internal gravity compensation & inverse kinematics active, peg kept vertical.\n"
            "- Force sensor (`ee_force`): world-frame [fx, fy, fz] contact force on peg in Newtons ([0,0,0] in free air; +fz upward on rim hit; lateral fx/fy or negative fz friction on side-wall contact).\n"
            "- Actuators: compliant operational-space position servo tracks +/-0.025 m/step; actions outside [-1, 1] are clipped."
        )

    task_info_keys = "`target`, `dt`, `max_steps`, `hold_steps`, `success_threshold`, `stable_speed_limit`, `action_dim`, `family`"
    if family == "two_link_arm":
        task_info_keys += ", `link_lengths`"
    elif family == "planar_push":
        task_info_keys += ", `pusher_radius`, `puck_radius`"
    elif family == "arm3d_peg_in_hole":
        task_info_keys = (
            "`hole_pos_est`, `socket_top_z`, `seat_z`, `peg_radius`, `hole_noise_bound`, `stable_speed_limit`, "
            "`dt`, `max_steps`, `hold_steps`, `action_dim`, `family`"
        )

    probe_line = ""
    if enable_probe_mode:
        probe_line = (
            "- Interactive sandbox mode: tag a draft block as ```python # probe to test on probe seeds "
            "(returning physics telemetry + `print()` + optional `self.debug = {...}` dict) before finalizing "
            "with ```python # submit (or an untagged ```python``` block).\n"
        )

    dim_label = "3D" if family.startswith("arm3d_") else "2D"
    return (
        f"Write a closed-loop Python robot controller for a {dim_label} MuJoCo physics task.\n\n"
        f"## Objective\n{objective}\n\n"
        f"## Robot & Physics Datasheet\n{datasheet}\n\n"
        f"## Constraints\n"
        f"- Episode horizon: {max_steps} steps (dt = 0.02 s). `obs[\"step\"]` is elapsed steps (0..{max_steps}); "
        f"the evaluator tracks consecutive in-goal hold steps independently.\n"
        f"- Action: {action_desc}\n"
        f"- Your controller will be evaluated across multiple randomized initial positions and unseen physical parameters.\n"
        f"- Allowed imports: pure-Python math/data stdlib (`math`, `random`, `collections`, etc.) and `numpy`.\n"
        f"- Optional debugging: `print()` inside `reset()`/`act()` and `self.debug = {{...}}` (<=6 keys) are captured during sandbox testing.\n"
        f"{probe_line}\n"
        f"## `task_info` passed to `reset(task_info)`\n"
        f"  - {task_info_keys}\n\n"
        f"## Observation Dictionary (`obs`)\n{schema_lines}\n\n"
        "## Required Interface\n"
        "Return a single Python code block defining `class Controller` (instantiated with **no arguments** as `Controller()`; "
        "do not require `__init__` arguments — read all task settings inside `reset(task_info)`):\n"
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
    k_probe_seeds: int = 2,
    difficulty: TaskDifficulty = "standard",
    enable_probe_mode: bool = False,
) -> TaskSpec:
    """Deterministically generate a parametric TaskSpec for a given family and seed."""
    rng = np.random.default_rng(seed)
    eval_seeds = tuple(int(rng.integers(0, 2**31 - 1)) for _ in range(k_eval_seeds))
    # Strictly disjoint probe seeds from an independent RNG stream (RHO-REaaS isolation)
    probe_rng = np.random.default_rng(int(seed) ^ 0x5A5A5A5A)
    eval_set = set(eval_seeds)
    probe_list: list[int] = []
    while len(probe_list) < k_probe_seeds:
        cand = int(probe_rng.integers(0, 2**31 - 1))
        if cand not in eval_set and cand not in probe_list:
            probe_list.append(cand)
    probe_seeds = tuple(probe_list)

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
        action_dim = 2
    elif family == "arm3d_reach":
        if split == "test_ood":
            l1 = float(rng.uniform(0.32, 0.42))
            l2 = float(rng.uniform(0.30, 0.40))
            link_mass = float(rng.uniform(0.35, 1.2))
            joint_damping = float(rng.uniform(0.10, 0.60))
        else:
            l1 = float(rng.uniform(0.35, 0.38))
            l2 = float(rng.uniform(0.33, 0.36))
            link_mass = float(rng.uniform(0.55, 0.80))
            joint_damping = float(rng.uniform(0.20, 0.35))
        physics_params = {
            "l1": round(l1, 4),
            "l2": round(l2, 4),
            "link_mass": round(link_mass, 4),
            "joint_damping": round(joint_damping, 4),
            "servo_kp": 180.0,
            "servo_kv": 8.0,
        }
        max_steps = 160
        hold_steps = 12
        success_threshold = 0.04
        obs_schema = ARM3D_REACH_OBS_SCHEMA
        action_dim = 3
    elif family == "arm3d_peg_in_hole":
        if split == "test_ood" or difficulty == "hard":
            clearance = float(rng.uniform(0.003, 0.005))
            hole_noise_xy = float(rng.uniform(0.014, 0.021))
            socket_friction = float(rng.uniform(0.15, 0.55))
        elif difficulty == "easy":
            # ~50% fit straight down and ~50% need a small 2-4mm tactile search (teaches contact search early!)
            clearance = float(rng.uniform(0.011, 0.014))
            hole_noise_xy = float(rng.uniform(0.012, 0.017))
            socket_friction = float(rng.uniform(0.15, 0.25))
        elif difficulty == "medium":
            clearance = float(rng.uniform(0.007, 0.009))
            hole_noise_xy = float(rng.uniform(0.012, 0.016))
            socket_friction = float(rng.uniform(0.18, 0.30))
        else:
            clearance = float(rng.uniform(0.004, 0.006))
            hole_noise_xy = float(rng.uniform(0.012, 0.017))
            socket_friction = float(rng.uniform(0.20, 0.35))
        physics_params = {
            "l1": 0.36,
            "l2": 0.34,
            "link_mass": 0.65,
            "joint_damping": 0.25,
            "servo_kp": 160.0,
            "servo_kv": 10.0,
            "clearance": round(clearance, 5),
            "hole_noise_xy": round(hole_noise_xy, 5),
            "socket_friction": round(socket_friction, 4),
        }
        max_steps = 300
        hold_steps = 10
        success_threshold = 0.015
        obs_schema = ARM3D_PEG_OBS_SCHEMA
        action_dim = 3
    else:
        raise ValueError(f"Unsupported task family: {family}")

    if family in ("planar_reach", "planar_push"):
        action_dim = 2

    prompt = _build_prompt(
        family=family,
        obs_schema=obs_schema,
        action_dim=action_dim,
        max_steps=max_steps,
        hold_steps=hold_steps,
        success_threshold=success_threshold,
        enable_probe_mode=enable_probe_mode,
    )
    return TaskSpec(
        task_id=f"{family}_{split}_s{seed}",
        family=family,
        split=split,
        seed=seed,
        physics_params=physics_params,
        obs_schema=obs_schema,
        action_dim=action_dim,
        max_steps=max_steps,
        hold_steps=hold_steps,
        success_threshold=success_threshold,
        eval_seeds=eval_seeds,
        prompt=prompt,
        probe_seeds=probe_seeds,
    )
