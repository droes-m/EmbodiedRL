"""Collect multi-camera 5 Hz MuJoCo 3D video + action + code dataset for V-JEPA 2 / 2.1 Gate 1.

Key design guarantees (post-adversarial audit):
  - Headless Linux safety: sets `MUJOCO_GL=egl` BEFORE importing `mujoco`.
  - Zero timeout survivorship bias: decouples sandboxed physics rollout (<20 ms) from offline
    multi-camera rendering via `mj_forward` replay of recorded `(qpos, mocap_pos)`.
  - Camera-angle & camera-count agnosticism: defaults to realistic sim-to-real multi-camera
    setup (`wrist_cam`, `side_cam`, `iso`) with optional camera-pose jitter (`±2.5 cm`, `±3.5°`).
  - Zero code leakage: procedural controller + surgical-mutation generator creates 250+ unique
    Python controllers (plus any harvested LLM controllers from `--llm-bank` or `runs/`) and
    partitions `train` vs. `val_unseen_code` strictly by `code_sha256` / template group.
  - Zero appearance-control leakage: `appearance_ctrl` duplicates ONLY held-out `val` episodes
    1-to-1 (recording `source_episode_id`), randomizing `<headlight>`, directional light, floor
    tint, camera pose, and mild per-frame illumination flicker (`arXiv:2611.01815`).
  - Contact-verified `rim_snag` labels (requiring real contact force, zero mid-air false positives).

Usage:
  .venv/bin/python scripts/collect_vjepa_dataset.py --dry-run
  .venv/bin/python scripts/collect_vjepa_dataset.py --episodes 1600 --out-dir data/vjepa_gate1
"""

from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import time
from pathlib import Path

import mujoco
import numpy as np

from embodied_rl.eval.evaluator import compute_episode_reward
from embodied_rl.sandbox import SandboxedControllerClient, SandboxError, extract_code
from embodied_rl.sim.envs import make_env
from embodied_rl.tasks.generator import generate_task
from embodied_rl.tracking.render import OffscreenMuJoCoRenderer


# ── Procedural Diverse Controller + Surgical Counterfactual Generator ────────

def _make_reach_program(
    *,
    kp: float,
    kd: float,
    max_u: float,
    var_prefix: str,
    use_helper: bool,
    bug_kind: str | None = None,
) -> str:
    """Synthesize a unique, clean Python `arm3d_reach` controller (optionally with a 1-line surgical bug)."""
    err_expr = f"float(tgt[i] - ee[i])"
    if bug_kind == "inverted_sign":
        err_expr = f"float(ee[i] - tgt[i])"
    elif bug_kind == "wrong_z_axis":
        err_expr = f"(float(ee[i] - tgt[i]) if i == 2 else float(tgt[i] - ee[i]))"
    elif bug_kind == "zero_z":
        err_expr = f"(0.0 if i == 2 else float(tgt[i] - ee[i]))"

    kp_eff = kp * 6.0 if bug_kind == "unstable_osc" else (kp * 0.06 if bug_kind == "too_slow" else kp)
    kd_eff = -2.4 if bug_kind == "unstable_osc" else kd

    if use_helper:
        return f"""class Controller:
    def reset(self, task_info: dict) -> None:
        self.{var_prefix}_kp = {kp_eff:.3f}
        self.{var_prefix}_kd = {kd_eff:.3f}
        self.{var_prefix}_lim = {max_u:.3f}

    def _pd_axis(self, err: float, vel: float) -> float:
        raw = self.{var_prefix}_kp * err - self.{var_prefix}_kd * vel
        return max(-self.{var_prefix}_lim, min(self.{var_prefix}_lim, raw))

    def act(self, obs: dict) -> list[float]:
        ee = obs["ee_pos"]
        vel = obs["ee_vel"]
        tgt = obs["target"]
        return [self._pd_axis({err_expr}, float(vel[i])) for i in range(3)]
"""
    return f"""class Controller:
    def reset(self, task_info: dict) -> None:
        self.{var_prefix}_gain = {kp_eff:.3f}
        self.{var_prefix}_damp = {kd_eff:.3f}
        self.{var_prefix}_cap = {max_u:.3f}

    def act(self, obs: dict) -> list[float]:
        ee = obs["ee_pos"]
        vel = obs["ee_vel"]
        tgt = obs["target"]
        out = []
        for i in range(3):
            u = self.{var_prefix}_gain * {err_expr} - self.{var_prefix}_damp * float(vel[i])
            out.append(max(-self.{var_prefix}_cap, min(self.{var_prefix}_cap, u)))
        return out
"""


def _make_peg_program(
    *,
    kp_xy: float,
    kd_xy: float,
    hover_h: float,
    spiral_pitch: float,
    rim_uz: float,
    free_uz: float,
    admit_gain: float,
    var_prefix: str,
    bug_kind: str | None = None,
) -> str:
    """Synthesize a unique `arm3d_peg_in_hole` tactile controller (optionally with a 1-line surgical bug)."""
    est_line = f"hx, hy = self.{var_prefix}_est[0], self.{var_prefix}_est[1]"
    theta_step = "self.theta += min(0.75, 0.0038 / max(r, 0.004))"
    uz_line = f"uz = {rim_uz:.3f} if on_rim else {free_uz:.3f}"

    if bug_kind == "inverted_z":
        uz_line = f"uz = {abs(rim_uz):.3f} if on_rim else {abs(free_uz):.3f}"
    elif bug_kind == "no_spiral":
        theta_step = "self.theta += 0.0"
    elif bug_kind == "wrong_xy_offset":
        est_line = f"hx, hy = self.{var_prefix}_est[0] + 0.055, self.{var_prefix}_est[1] - 0.055"
    elif bug_kind == "hover_stall":
        uz_line = "uz = 0.0"

    return f"""import math

class Controller:
    def reset(self, task_info: dict) -> None:
        self.{var_prefix}_est = [float(x) for x in task_info["hole_pos_est"]]
        self.top_z = float(task_info.get("socket_top_z", 0.065))
        self.seat_z = float(task_info.get("seat_z", 0.032))
        self.noise_bound = float(task_info.get("hole_noise_bound", 0.014))
        self.phase = "approach"
        self.theta = 0.0
        self.contact_steps = 0
        self.hole_xy = None

    def act(self, obs: dict) -> list[float]:
        ee = [float(x) for x in obs["ee_pos"]]
        vel = [float(x) for x in obs["ee_vel"]]
        frc = [float(x) for x in obs["ee_force"]]
        {est_line}

        if self.phase == "approach":
            tx, ty, tz = hx, hy, self.top_z + {hover_h:.4f}
            if math.hypot(tx - ee[0], ty - ee[1]) < 0.009 and ee[2] < self.top_z + {hover_h + 0.02:.4f}:
                self.phase = "search"
            return [
                max(-1.0, min(1.0, {kp_xy:.2f} * (tx - ee[0]) - {kd_xy:.3f} * vel[0])),
                max(-1.0, min(1.0, {kp_xy:.2f} * (ty - ee[1]) - {kd_xy:.3f} * vel[1])),
                max(-1.0, min(1.0, 16.0 * (tz - ee[2]) - 0.40 * vel[2])),
            ]

        if self.phase == "search":
            if ee[2] < self.top_z - 0.005:
                self.phase = "insert"
                self.hole_xy = [ee[0], ee[1]]
            else:
                on_rim = (frc[2] > 1.0) or (ee[2] < self.top_z + 0.012 and vel[2] > -0.025)
                r = min(self.noise_bound + 0.005, {spiral_pitch:.5f} * (self.theta / (2.0 * math.pi)) + 0.003)
                if on_rim:
                    self.contact_steps += 1
                    {theta_step}
                    r = min(self.noise_bound + 0.005, {spiral_pitch:.5f} * (self.theta / (2.0 * math.pi)) + 0.003)
                if self.contact_steps == 0:
                    tx, ty = hx, hy
                else:
                    tx = hx + r * math.cos(self.theta)
                    ty = hy + r * math.sin(self.theta)
                ux = max(-0.6, min(0.6, {kp_xy + 4.0:.2f} * (tx - ee[0]) - {kd_xy:.3f} * vel[0]))
                uy = max(-0.6, min(0.6, {kp_xy + 4.0:.2f} * (ty - ee[1]) - {kd_xy:.3f} * vel[1]))
                {uz_line}
                return [ux, uy, uz]

        if self.hole_xy is None:
            self.hole_xy = [ee[0], ee[1]]
        self.hole_xy[0] += max(-0.002, min(0.002, {admit_gain:.5f} * frc[0]))
        self.hole_xy[1] += max(-0.002, min(0.002, {admit_gain:.5f} * frc[1]))
        tz = self.seat_z - 0.004
        ux = max(-0.5, min(0.5, 16.0 * (self.hole_xy[0] - ee[0]) - 0.45 * vel[0]))
        uy = max(-0.5, min(0.5, 16.0 * (self.hole_xy[1] - ee[1]) - 0.45 * vel[1]))
        uz = max(-0.6, min(0.6, 16.0 * (tz - ee[2]) - 0.45 * vel[2]))
        return [ux, uy, uz]
"""


def build_procedural_controller_bank(
    *,
    n_pairs_per_family: int = 80,
    seed: int = 2026,
) -> dict[str, list[dict]]:
    """Build a diverse bank of `2 * n_pairs_per_family` matched `(base, 1-line-bug)` pairs per family.

    Each pair has a unique `template_group` so `train` and `val_unseen_code` share ZERO code strings
    and ZERO parameter templates!
    """
    rng = np.random.default_rng(seed)
    prefixes = [
        "ctrl", "arm", "srv", "pd", "imp", "ee", "rob", "kin", "nav", "tac",
        "peg", "ins", "drv", "mot", "vel", "pos", "ref", "trk", "stg", "act",
    ]
    reach_bugs = ["inverted_sign", "wrong_z_axis", "zero_z", "unstable_osc", "too_slow"]
    peg_bugs = ["inverted_z", "no_spiral", "wrong_xy_offset", "hover_stall"]

    bank: dict[str, list[dict]] = {"arm3d_reach": [], "arm3d_peg_in_hole": []}

    for idx in range(n_pairs_per_family):
        pref = f"{prefixes[idx % len(prefixes)]}{idx}"
        kp = float(rng.uniform(12.0, 26.0))
        kd = float(rng.uniform(0.30, 0.70))
        max_u = float(rng.uniform(0.75, 1.0))
        use_helper = bool(idx % 2 == 0)
        bug = reach_bugs[idx % len(reach_bugs)]
        base_code = _make_reach_program(kp=kp, kd=kd, max_u=max_u, var_prefix=pref, use_helper=use_helper, bug_kind=None)
        bug_code = _make_reach_program(kp=kp, kd=kd, max_u=max_u, var_prefix=pref, use_helper=use_helper, bug_kind=bug)
        bank["arm3d_reach"].append(
            {
                "template_group": f"reach_grp_{idx:04d}",
                "base_name": f"reach_proc_{idx:04d}",
                "base_code": base_code,
                "bug_name": f"reach_cf_{bug}_{idx:04d}",
                "bug_kind": bug,
                "bug_code": bug_code,
            }
        )

    for idx in range(n_pairs_per_family):
        pref = f"{prefixes[(idx + 7) % len(prefixes)]}{idx}"
        kp_xy = float(rng.uniform(15.0, 24.0))
        kd_xy = float(rng.uniform(0.30, 0.55))
        hover_h = float(rng.uniform(0.025, 0.048))
        spiral_pitch = float(rng.uniform(0.0034, 0.0052))
        rim_uz = float(rng.uniform(-0.34, -0.20))
        free_uz = float(rng.uniform(-0.55, -0.38))
        admit_gain = float(rng.uniform(0.0002, 0.0006))
        bug = peg_bugs[idx % len(peg_bugs)]
        base_code = _make_peg_program(
            kp_xy=kp_xy,
            kd_xy=kd_xy,
            hover_h=hover_h,
            spiral_pitch=spiral_pitch,
            rim_uz=rim_uz,
            free_uz=free_uz,
            admit_gain=admit_gain,
            var_prefix=pref,
            bug_kind=None,
        )
        bug_code = _make_peg_program(
            kp_xy=kp_xy,
            kd_xy=kd_xy,
            hover_h=hover_h,
            spiral_pitch=spiral_pitch,
            rim_uz=rim_uz,
            free_uz=free_uz,
            admit_gain=admit_gain,
            var_prefix=pref,
            bug_kind=bug,
        )
        bank["arm3d_peg_in_hole"].append(
            {
                "template_group": f"peg_grp_{idx:04d}",
                "base_name": f"peg_proc_{idx:04d}",
                "base_code": base_code,
                "bug_name": f"peg_cf_{bug}_{idx:04d}",
                "bug_kind": bug,
                "bug_code": bug_code,
            }
        )

    return bank


def harvest_llm_controllers(
    runs_root: Path,
    *,
    llm_bank_jsonl: Path | None = None,
    max_per_family: int = 120,
) -> dict[str, list[tuple[str, str]]]:
    """Extract deduplicated valid LLM-written `arm3d_*` controllers from `llm_bank_jsonl` and `runs/*/rollouts.jsonl`."""
    harvested: dict[str, list[tuple[str, str]]] = {"arm3d_peg_in_hole": [], "arm3d_reach": []}
    seen_hashes: set[str] = set()

    def _add(fam: str, name: str, code: str) -> None:
        if len(harvested[fam]) >= max_per_family or "class Controller" not in code:
            return
        h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        harvested[fam].append((name, code))

    if llm_bank_jsonl is not None and llm_bank_jsonl.exists():
        for line in llm_bank_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fam = str(rec.get("family", ""))
            if fam in harvested:
                _add(fam, str(rec.get("name", "llm_bank")), str(rec.get("code", "")))

    if runs_root.exists():
        for rfile in sorted(runs_root.glob("*/rollouts.jsonl"), reverse=True):
            try:
                lines = rfile.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not rec.get("valid"):
                    continue
                task_id = str(rec.get("task_id", ""))
                fam = "arm3d_peg_in_hole" if "peg" in task_id else ("arm3d_reach" if "arm3d_reach" in task_id else None)
                if fam is None:
                    continue
                code = extract_code(str(rec.get("completion") or ""))
                h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:6]
                _add(fam, f"llm_{rfile.parent.name[-10:]}_{h}", code)
    return harvested


def apply_appearance_jitter(model: mujoco.MjModel, rng: np.random.Generator) -> None:
    """Randomize headlight, directional light, and floor tint without touching physics."""
    if model.nlight > 0:
        model.light_pos[0] = np.array(
            [rng.uniform(-0.8, 1.0), rng.uniform(-1.0, 0.8), rng.uniform(0.8, 1.9)],
            dtype=np.float64,
        )
        scale = float(rng.uniform(0.45, 1.45))
        model.light_diffuse[0] = np.clip(np.array([0.9, 0.9, 0.9]) * scale, 0.20, 1.0)
    # Also jitter the headlight (provides ~50% of MuJoCo scene illumination!)
    hl_scale = float(rng.uniform(0.45, 1.35))
    model.vis.headlight.diffuse[:] = np.clip(np.array([0.7, 0.7, 0.7]) * hl_scale, 0.2, 1.0)
    model.vis.headlight.ambient[:] = np.clip(np.array([0.35, 0.35, 0.35]) * float(rng.uniform(0.4, 1.5)), 0.1, 0.8)

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id >= 0:
        model.geom_rgba[floor_id, :3] = rng.uniform(0.08, 0.85, size=3)


def apply_camera_pose_jitter(
    model: mujoco.MjModel,
    rng: np.random.Generator,
    *,
    pos_std_m: float = 0.025,
    rot_std_rad: float = 0.06,
) -> None:
    """Perturb fixed camera positions (±2.5 cm) and orientations (±3.5°) for camera-angle robustness."""
    for cam_name in ("iso", "side_cam", "wrist_cam", "socket_closeup"):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            continue
        scale = 0.4 if cam_name in ("wrist_cam", "socket_closeup") else 1.0
        model.cam_pos[cid] += rng.uniform(-pos_std_m * scale, pos_std_m * scale, size=3)
        # Small quaternion rotation perturbation
        axis = rng.normal(size=3)
        norm = float(np.linalg.norm(axis))
        if norm > 1e-8:
            axis /= norm
            ang = float(rng.uniform(-rot_std_rad * scale, rot_std_rad * scale))
            dq = np.array([np.cos(ang / 2.0), *(axis * np.sin(ang / 2.0))], dtype=np.float64)
            q = model.cam_quat[cid].copy()
            # Hamilton product q_new = q * dq
            w1, x1, y1, z1 = q
            w2, x2, y2, z2 = dq
            q_new = np.array(
                [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ],
                dtype=np.float64,
            )
            model.cam_quat[cid] = q_new / max(float(np.linalg.norm(q_new)), 1e-8)


def _execute_controller_in_process(code: str, env, obs: dict, task_info: dict, spec, frame_stride: int, family: str):
    """Fast-path execution ONLY for trusted procedural templates (untrusted LLM code always uses Sandbox)."""
    ns: dict = {}
    exec(compile(code, "<procedural>", "exec"), ns, ns)  # noqa: S102
    ctrl = ns["Controller"]()
    if hasattr(ctrl, "reset"):
        ctrl.reset(task_info)
    return _rollout_loop(ctrl.act, env, obs, task_info, spec, frame_stride, family)


def _rollout_loop(act_fn, env, obs: dict, task_info: dict, spec, frame_stride: int, family: str):
    keyframes_qpos: list[np.ndarray] = [env.data.qpos.copy()]
    keyframes_mocap: list[np.ndarray] = [env.data.mocap_pos.copy()]
    ee_pos_list: list[np.ndarray] = []
    ee_vel_list: list[np.ndarray] = []
    ee_force_list: list[np.ndarray] = []
    in_contact_list: list[int] = []
    rim_snag_list: list[int] = []
    macro_actions: list[np.ndarray] = []

    def _record_state(cur_obs: dict, mean_cmd: np.ndarray | None) -> None:
        pos = np.asarray(cur_obs["ee_pos"], dtype=np.float32)
        vel = np.asarray(cur_obs["ee_vel"], dtype=np.float32)
        frc = np.asarray(cur_obs["ee_force"], dtype=np.float32)
        ee_pos_list.append(pos)
        ee_vel_list.append(vel)
        ee_force_list.append(frc)
        contact = int(np.linalg.norm(frc) > 1.0)
        in_contact_list.append(contact)
        snag = 0
        if family == "arm3d_peg_in_hole" and mean_cmd is not None:
            top_z = float(task_info.get("socket_top_z", 0.065))
            has_contact = (contact == 1) or (float(frc[2]) > 0.5)
            if (
                has_contact
                and float(mean_cmd[2]) < -0.10
                and (top_z - 0.006) <= pos[2] <= (top_z + 0.012)
                and vel[2] > -0.025
            ):
                snag = 1
        rim_snag_list.append(snag)

    _record_state(obs, None)

    action_acc = np.zeros(3, dtype=np.float32)
    step_in_stride = 0
    last_info: dict = {"distance": float(env.initial_distance), "success": False, "hold_count": 0}
    initial_dist = float(env.initial_distance)
    action_norms: list[float] = []
    action_jerks: list[float] = []
    prev_action: np.ndarray | None = None

    for _step_idx in range(spec.max_steps):
        raw_action = act_fn(obs)
        obs, done, info = env.step(np.asarray(raw_action, dtype=np.float64))
        clipped = np.clip(np.asarray(raw_action, dtype=np.float32), -1.0, 1.0)
        action_norms.append(float(np.linalg.norm(clipped)) / np.sqrt(spec.action_dim))
        if prev_action is not None:
            diff = clipped - prev_action
            action_jerks.append(float(np.dot(diff, diff)) / spec.action_dim)
        prev_action = clipped

        action_acc += clipped
        step_in_stride += 1
        last_info = info

        if step_in_stride >= frame_stride or done:
            mean_a = action_acc / max(step_in_stride, 1)
            dt_frac = float(step_in_stride) / float(frame_stride)
            macro_actions.append(np.array([mean_a[0], mean_a[1], mean_a[2], dt_frac], dtype=np.float32))
            keyframes_qpos.append(env.data.qpos.copy())
            keyframes_mocap.append(env.data.mocap_pos.copy())
            _record_state(obs, mean_a)
            action_acc.fill(0.0)
            step_in_stride = 0
        if done:
            break

    return (
        keyframes_qpos,
        keyframes_mocap,
        macro_actions,
        ee_pos_list,
        ee_vel_list,
        ee_force_list,
        in_contact_list,
        rim_snag_list,
        last_info,
        initial_dist,
        action_norms,
        action_jerks,
    )


def _render_from_keyframes(
    env,
    keyframes_qpos: list[np.ndarray],
    keyframes_mocap: list[np.ndarray],
    *,
    cameras: list[str],
    img_size: int,
    appearance_jitter_seed: int | None = None,
    camera_jitter_seed: int | None = None,
    per_frame_flicker: bool = False,
    existing_renderer: OffscreenMuJoCoRenderer | None = None,
) -> dict[str, np.ndarray]:
    """Replay recorded `(qpos, mocap_pos)` via `mj_forward` and render all cameras cleanly."""
    # Snapshot visual/camera state so the same env can render clean AND appearance_ctrl twins sequentially!
    orig_light_pos = env.model.light_pos.copy() if env.model.nlight > 0 else None
    orig_light_diff = env.model.light_diffuse.copy() if env.model.nlight > 0 else None
    orig_hl_diff = env.model.vis.headlight.diffuse.copy()
    orig_hl_amb = env.model.vis.headlight.ambient.copy()
    orig_geom_rgba = env.model.geom_rgba.copy()
    orig_cam_pos = env.model.cam_pos.copy()
    orig_cam_quat = env.model.cam_quat.copy()

    try:
        if appearance_jitter_seed is not None:
            apply_appearance_jitter(env.model, np.random.default_rng(appearance_jitter_seed))
        if camera_jitter_seed is not None:
            apply_camera_pose_jitter(env.model, np.random.default_rng(camera_jitter_seed))

        flicker_rng = (
            np.random.default_rng(appearance_jitter_seed + 777)
            if (per_frame_flicker and appearance_jitter_seed is not None)
            else None
        )
        base_hl_diff = env.model.vis.headlight.diffuse.copy()
        base_l0_diff = env.model.light_diffuse[0].copy() if env.model.nlight > 0 else None

        renderer = (
            existing_renderer
            if existing_renderer is not None
            else OffscreenMuJoCoRenderer(env.model, width=img_size, height=img_size, camera=cameras[0])
        )
        frames_by_cam: dict[str, list[np.ndarray]] = {c: [] for c in cameras}
        try:
            for qp, mp in zip(keyframes_qpos, keyframes_mocap):
                env.data.qpos[:] = qp
                if mp.size > 0:
                    env.data.mocap_pos[:] = mp
                if flicker_rng is not None:
                    f_scale = float(flicker_rng.uniform(0.90, 1.10))
                    env.model.vis.headlight.diffuse[:] = np.clip(base_hl_diff * f_scale, 0.15, 1.0)
                    if base_l0_diff is not None:
                        env.model.light_diffuse[0] = np.clip(base_l0_diff * f_scale, 0.15, 1.0)
                mujoco.mj_forward(env.model, env.data)
                for cam in cameras:
                    frames_by_cam[cam].append(renderer.render(env.data, camera=cam))
        finally:
            if existing_renderer is None:
                renderer.close()
        return {f"frames_{cam}": np.stack(frames_by_cam[cam], axis=0) for cam in cameras}
    finally:
        if orig_light_pos is not None:
            env.model.light_pos[:] = orig_light_pos
        if orig_light_diff is not None:
            env.model.light_diffuse[:] = orig_light_diff
        env.model.vis.headlight.diffuse[:] = orig_hl_diff
        env.model.vis.headlight.ambient[:] = orig_hl_amb
        env.model.geom_rgba[:] = orig_geom_rgba
        env.model.cam_pos[:] = orig_cam_pos
        env.model.cam_quat[:] = orig_cam_quat


def record_episode_multiview(
    *,
    code: str,
    family: str,
    task_seed: int,
    eval_seed: int,
    difficulty: str,
    cameras: list[str],
    img_size: int = 256,
    frame_stride: int = 10,
    appearance_jitter_seed: int | None = None,
    camera_jitter_seed: int | None = None,
    per_frame_flicker: bool = False,
    trusted_procedural: bool = False,
    paired_app_jitter_seed: int | None = None,
) -> dict | None:
    """Decoupled sim-then-render: run physics fast, then render multi-camera frames (+ optional paired app_ctrl twin!)."""
    spec = generate_task(
        family,
        seed=task_seed,
        split="train",
        k_eval_seeds=1,
        k_probe_seeds=1,
        difficulty=difficulty,
    )
    env = make_env(spec)
    obs, task_info = env.reset(eval_seed)

    try:
        if trusted_procedural:
            roll = _execute_controller_in_process(code, env, obs, task_info, spec, frame_stride, family)
        else:
            with SandboxedControllerClient(code=code, action_dim=spec.action_dim, episode_timeout_s=8.0) as client:
                client.reset(task_info)
                roll = _rollout_loop(client.act, env, obs, task_info, spec, frame_stride, family)
    except (SandboxError, Exception):
        return None

    (
        keyframes_qpos,
        keyframes_mocap,
        macro_actions,
        ee_pos_list,
        ee_vel_list,
        ee_force_list,
        in_contact_list,
        rim_snag_list,
        last_info,
        initial_dist,
        action_norms,
        action_jerks,
    ) = roll

    steps_taken = int(env.step_count)
    final_state_hash = env.state_hash()

    reward = compute_episode_reward(
        valid=True,
        success=bool(last_info.get("success", False)),
        initial_distance=initial_dist if np.isfinite(initial_dist) else 1.0,
        final_distance=float(last_info.get("distance", 1.0)),
        steps_taken=steps_taken,
        max_steps=spec.max_steps,
        mean_action_norm=float(np.mean(action_norms)) if action_norms else 0.0,
        mean_action_jerk=float(np.mean(action_jerks)) if action_jerks else 0.0,
    )

    shared_scalars = {
        "macro_actions": np.stack(macro_actions, axis=0) if macro_actions else np.zeros((0, 4), dtype=np.float32),
        "ee_pos": np.stack(ee_pos_list, axis=0),
        "ee_vel": np.stack(ee_vel_list, axis=0),
        "ee_force": np.stack(ee_force_list, axis=0),
        "in_contact": np.asarray(in_contact_list, dtype=np.uint8),
        "rim_snag": np.asarray(rim_snag_list, dtype=np.uint8),
    }
    base_meta = {
        "family": family,
        "task_seed": task_seed,
        "eval_seed": eval_seed,
        "difficulty": difficulty,
        "steps": steps_taken,
        "num_frames": len(ee_pos_list),
        "success": bool(last_info.get("success", False)),
        "reward": round(float(reward), 4),
        "final_distance": round(float(last_info.get("distance", 0.0)), 4),
        "contact_frames": int(sum(in_contact_list)),
        "rim_snag_frames": int(sum(rim_snag_list)),
        "appearance_jitter_seed": appearance_jitter_seed,
        "camera_jitter_seed": camera_jitter_seed,
        "state_hash": final_state_hash,
    }

    shared_renderer = OffscreenMuJoCoRenderer(env.model, width=img_size, height=img_size, camera=cameras[0])
    try:
        frames_main = _render_from_keyframes(
            env,
            keyframes_qpos,
            keyframes_mocap,
            cameras=cameras,
            img_size=img_size,
            appearance_jitter_seed=appearance_jitter_seed,
            camera_jitter_seed=camera_jitter_seed,
            per_frame_flicker=per_frame_flicker,
            existing_renderer=shared_renderer,
        )
        out: dict = {**shared_scalars, **frames_main, "meta": base_meta}

        # Zero-duplicate-physics paired appearance_ctrl twin rendered from exact same keyframes & camera_jitter_seed!
        if paired_app_jitter_seed is not None:
            frames_app = _render_from_keyframes(
                env,
                keyframes_qpos,
                keyframes_mocap,
                cameras=cameras,
                img_size=img_size,
                appearance_jitter_seed=paired_app_jitter_seed,
                camera_jitter_seed=camera_jitter_seed,
                per_frame_flicker=True,
                existing_renderer=shared_renderer,
            )
            app_meta = dict(base_meta)
            app_meta["appearance_jitter_seed"] = paired_app_jitter_seed
            out["_paired_app_ctrl"] = {**shared_scalars, **frames_app, "meta": app_meta}
    finally:
        shared_renderer.close()

    return out


def _worker_collect_job(payload: dict) -> list[dict]:
    """ProcessPool worker: executes one job (+ paired val_appearance_ctrl twin), writes `.npz`, returns metadata rows."""
    job = payload["job"]
    out_dir = Path(payload["out_dir"])
    cameras = payload["cameras"]
    img_size = int(payload["img_size"])
    frame_stride = int(payload["frame_stride"])
    compress = bool(payload["compress"])
    trust_proc = bool(payload["trust_procedural"]) and (job.get("regime") != "harvested_llm")
    ep_id = int(payload["ep_id"])
    app_ep_id = payload["app_ep_id"]
    app_jitter_seed = payload["app_jitter_seed"]

    rec = record_episode_multiview(
        code=job["code"],
        family=job["family"],
        task_seed=job["task_seed"],
        eval_seed=job["eval_seed"],
        difficulty=job["difficulty"],
        cameras=cameras,
        img_size=img_size,
        frame_stride=frame_stride,
        appearance_jitter_seed=job["appearance_jitter_seed"],
        camera_jitter_seed=job["camera_jitter_seed"],
        per_frame_flicker=bool(job.get("per_frame_flicker", False)),
        trusted_procedural=trust_proc,
        paired_app_jitter_seed=app_jitter_seed,
    )
    if rec is None:
        return []

    saver = np.savez_compressed if compress else np.savez
    code_hash = hashlib.sha256(job["code"].encode("utf-8")).hexdigest()[:16]
    rows: list[dict] = []

    def _pack_and_write(r_dict: dict, eid: int, *, split_name: str, regime: str, pair_id: str | None, src_eid: int | None):
        npz_rel = f"episodes/ep_{eid:05d}.npz"
        arrays = {k: v for k, v in r_dict.items() if k not in ("meta", "_paired_app_ctrl")}
        saver(out_dir / npz_rel, **arrays)
        meta = dict(r_dict["meta"])
        meta.update(
            {
                "episode_id": eid,
                "source_episode_id": src_eid,
                "split": split_name,
                "npz_file": npz_rel,
                "policy_name": job["policy_name"],
                "template_group": job["template_group"],
                "bug_kind": job.get("bug_kind"),
                "regime": regime,
                "pair_id": pair_id,
                "cameras": cameras,
                "img_size": img_size,
                "frame_stride": frame_stride,
                "code_sha256": code_hash,
                "code": job["code"],
            }
        )
        rows.append(meta)

    _pack_and_write(
        rec,
        ep_id,
        split_name=job["split"],
        regime=job["regime"],
        pair_id=job["pair_id"],
        src_eid=None,
    )
    if "_paired_app_ctrl" in rec and app_ep_id is not None:
        _pack_and_write(
            rec["_paired_app_ctrl"],
            int(app_ep_id),
            split_name="val_appearance_ctrl",
            regime="appearance_ctrl",
            pair_id=f"app_{ep_id:05d}",
            src_eid=ep_id,
        )
    return rows


def collect_dataset(
    *,
    out_dir: Path,
    episodes: int,
    cameras: list[str],
    img_size: int = 256,
    frame_stride: int = 10,
    runs_root: Path = Path("runs"),
    llm_bank_jsonl: Path | None = None,
    val_frac: float = 0.22,
    camera_jitter_prob: float = 0.4,
    workers: int = 0,
    compress: bool = False,
    trust_procedural: bool = True,
    seed: int = 2026,
) -> dict:
    """Collect a leakage-free Gate 1 dataset with strict `train` vs. `val_unseen_code` + paired `appearance_ctrl`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    rng = np.random.default_rng(seed)
    n_pairs_per_fam = max(12, min(140, episodes // 4))
    proc_bank = build_procedural_controller_bank(n_pairs_per_family=n_pairs_per_fam, seed=seed)
    llm_bank = harvest_llm_controllers(runs_root, llm_bank_jsonl=llm_bank_jsonl)

    # Strictly partition procedural template_groups, HELD-OUT unseen bug kinds, AND harvested LLM controllers!
    # Holding out `wrong_z_axis` (reach) and `hover_stall` (peg) strictly for val_unseen_code tests genuine
    # unseen-bug generalization rather than seen bug-syntax recognition (Audit 2 P1-1).
    val_only_bugs = {"wrong_z_axis", "hover_stall"}
    train_pairs: dict[str, list[dict]] = {}
    val_pairs: dict[str, list[dict]] = {}
    train_llm: dict[str, list[tuple[str, str]]] = {}
    val_llm: dict[str, list[tuple[str, str]]] = {}

    for fam in ("arm3d_peg_in_hole", "arm3d_reach"):
        p_all = list(proc_bank[fam])
        p_val_unseen_bug = [p for p in p_all if p["bug_kind"] in val_only_bugs]
        p_other = [p for p in p_all if p["bug_kind"] not in val_only_bugs]
        n_extra_val = max(1, int(round(len(p_other) * max(0.05, val_frac - 0.12))))
        val_pairs[fam] = p_val_unseen_bug + p_other[:n_extra_val]
        train_pairs[fam] = p_other[n_extra_val:]

        l_list = list(llm_bank[fam])
        n_val_l = max(1, int(round(len(l_list) * val_frac))) if len(l_list) >= 2 else 0
        val_llm[fam] = l_list[:n_val_l]
        train_llm[fam] = l_list[n_val_l:]

    n_val_target = max(4, int(round(episodes * val_frac)))
    n_train_target = max(4, episodes - n_val_target)

    def _build_split_jobs(split_name: str, target_n: int, pairs_map: dict, llm_map: dict) -> list[dict]:
        jobs: list[dict] = []
        slot_idx = 0
        fam_pair_idx = {"arm3d_peg_in_hole": 0, "arm3d_reach": 0}
        fam_llm_idx = {"arm3d_peg_in_hole": 0, "arm3d_reach": 0}
        families = ["arm3d_peg_in_hole", "arm3d_reach"]
        while len(jobs) < target_n:
            # Alternate families via slot_idx (NOT len(jobs) % 2, which locked onto 1 family when emitting pairs!)
            fam = families[slot_idx % len(families)]
            slot_idx += 1
            task_seed = int(rng.integers(1000, 999999))
            eval_seed = int(rng.integers(1000, 999999))
            diff = "easy" if (fam == "arm3d_peg_in_hole" and fam_pair_idx[fam] % 4 == 0) else "standard"
            cam_j = int(rng.integers(10000, 999999)) if (camera_jitter_prob > 0 and float(rng.random()) < camera_jitter_prob) else None

            bank = llm_map.get(fam, [])
            # On val_unseen_code, reserve ~20% of slots for held-out real LLM controllers when available
            want_llm = bool(bank) and (
                (split_name == "val_unseen_code" and slot_idx % 5 == 0)
                or (split_name == "train" and slot_idx % 3 == 0)
            )
            emit_pair = (len(jobs) + 2 <= target_n) and (not want_llm)

            if emit_pair:
                p_choices = pairs_map[fam]
                p = p_choices[fam_pair_idx[fam] % len(p_choices)]
                fam_pair_idx[fam] += 1
                pid = f"pair_{split_name}_{slot_idx:05d}"
                for role, pname, pcode in (
                    ("counterfactual_base", p["base_name"], p["base_code"]),
                    ("counterfactual_bug", p["bug_name"], p["bug_code"]),
                ):
                    jobs.append(
                        {
                            "split": split_name,
                            "family": fam,
                            "task_seed": task_seed,
                            "eval_seed": eval_seed,
                            "difficulty": diff,
                            "policy_name": pname,
                            "template_group": p["template_group"],
                            "bug_kind": None if role == "counterfactual_base" else p["bug_kind"],
                            "regime": role,
                            "pair_id": pid,
                            "code": pcode,
                            "appearance_jitter_seed": None,
                            "camera_jitter_seed": cam_j,
                            "per_frame_flicker": False,
                        }
                    )
            else:
                if bank:
                    pname, pcode = bank[fam_llm_idx[fam] % len(bank)]
                    fam_llm_idx[fam] += 1
                    regime = "harvested_llm"
                    tgrp = f"llm_{hashlib.sha256(pcode.encode('utf-8')).hexdigest()[:10]}"
                    bkind = None
                else:
                    p = pairs_map[fam][fam_pair_idx[fam] % len(pairs_map[fam])]
                    fam_pair_idx[fam] += 1
                    pname, pcode = p["bug_name"], p["bug_code"]
                    regime = "procedural_bug"
                    tgrp = p["template_group"]
                    bkind = p["bug_kind"]
                jobs.append(
                    {
                        "split": split_name,
                        "family": fam,
                        "task_seed": task_seed,
                        "eval_seed": eval_seed,
                        "difficulty": diff,
                        "policy_name": pname,
                        "template_group": tgrp,
                        "bug_kind": bkind,
                        "regime": regime,
                        "pair_id": None,
                        "code": pcode,
                        "appearance_jitter_seed": None,
                        "camera_jitter_seed": cam_j,
                        "per_frame_flicker": False,
                    }
                )
        return jobs

    train_jobs = _build_split_jobs("train", n_train_target, train_pairs, train_llm)
    val_jobs = _build_split_jobs("val_unseen_code", n_val_target, val_pairs, val_llm)

    # Pre-assign deterministic episode IDs so ProcessPool workers write disjoint `.npz` files in parallel!
    work_items: list[dict] = []
    next_ep_id = 0
    for job in train_jobs:
        work_items.append(
            {
                "job": job,
                "out_dir": str(out_dir),
                "cameras": cameras,
                "img_size": img_size,
                "frame_stride": frame_stride,
                "compress": compress,
                "trust_procedural": trust_procedural,
                "ep_id": next_ep_id,
                "app_ep_id": None,
                "app_jitter_seed": None,
            }
        )
        next_ep_id += 1
    for job in val_jobs:
        eid = next_ep_id
        app_eid = next_ep_id + 1
        next_ep_id += 2
        work_items.append(
            {
                "job": job,
                "out_dir": str(out_dir),
                "cameras": cameras,
                "img_size": img_size,
                "frame_stride": frame_stride,
                "compress": compress,
                "trust_procedural": trust_procedural,
                "ep_id": eid,
                "app_ep_id": app_eid,
                "app_jitter_seed": int(rng.integers(10000, 999999)),
            }
        )

    n_workers = workers if workers > 0 else (1 if len(work_items) <= 16 else min(6, os.cpu_count() or 4))
    saved = 0
    dropped = 0
    t0 = time.perf_counter()
    all_rows: list[dict] = []

    if n_workers <= 1:
        for item in work_items:
            rows = _worker_collect_job(item)
            if not rows:
                dropped += 1
            else:
                all_rows.extend(rows)
                saved += len(rows)
    else:
        print(f"[collect_vjepa] Launching {len(work_items)} jobs across {n_workers} parallel workers (compress={compress})...", flush=True)
        # Always use `spawn` so EGL/OpenGL contexts are initialized cleanly per worker on Linux & macOS
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
            for rows in pool.map(_worker_collect_job, work_items, chunksize=4):
                if not rows:
                    dropped += 1
                else:
                    all_rows.extend(rows)
                    saved += len(rows)
                    if saved % 100 < len(rows):
                        el = time.perf_counter() - t0
                        print(f"[collect_vjepa] saved {saved} eps ({saved/max(el,1e-3):.1f} ep/s, dropped={dropped})", flush=True)

    all_rows.sort(key=lambda r: int(r["episode_id"]))
    with manifest_path.open("w", encoding="utf-8") as mf:
        for row in all_rows:
            mf.write(json.dumps(row) + "\n")

    n_val_saved = sum(1 for r in all_rows if r["split"] == "val_unseen_code")
    n_app_saved = sum(1 for r in all_rows if r["split"] == "val_appearance_ctrl")
    elapsed = time.perf_counter() - t0
    print(
        f"[collect_vjepa] DONE: saved={saved} (train={saved - n_val_saved - n_app_saved}, val={n_val_saved}, "
        f"val_app_ctrl={n_app_saved}, dropped={dropped}) in {elapsed:.1f}s ({saved/max(elapsed,1e-3):.1f} ep/s)",
        flush=True,
    )
    summary = {
        "out_dir": str(out_dir),
        "saved_episodes": saved,
        "dropped_episodes": dropped,
        "cameras": cameras,
        "img_size": img_size,
        "workers": n_workers,
        "compress": compress,
        "harvested_llm_counts": {k: len(v) for k, v in llm_bank.items()},
        "elapsed_seconds": round(elapsed, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect leakage-free multi-view 5 Hz MuJoCo dataset for V-JEPA Gate 1.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/vjepa_gate1_dryrun"))
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--cameras", nargs="+", default=["wrist_cam", "side_cam", "iso"])
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--frame-stride", type=int, default=10, help="10 control steps @ 50Hz = 5 Hz frames.")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--llm-bank", type=Path, default=None, help="Optional tracked JSONL of harvested LLM controllers.")
    parser.add_argument("--camera-jitter-prob", type=float, default=0.4)
    parser.add_argument("--workers", type=int, default=0, help="0=auto (1 for <=16 eps, else up to 6 parallel procs).")
    parser.add_argument("--compress", action="store_true", help="Use slower zlib compression for .npz files.")
    parser.add_argument("--sandbox-all", action="store_true", help="Run even procedural templates through OS sandbox.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true", help="Collect 10 base + paired val_appearance_ctrl fast.")
    args = parser.parse_args()

    n_eps = 10 if args.dry_run else args.episodes
    summary = collect_dataset(
        out_dir=args.out_dir,
        episodes=n_eps,
        cameras=args.cameras,
        img_size=args.img_size,
        frame_stride=args.frame_stride,
        runs_root=args.runs_root,
        llm_bank_jsonl=args.llm_bank,
        camera_jitter_prob=args.camera_jitter_prob,
        workers=args.workers,
        compress=args.compress,
        trust_procedural=not args.sandbox_all,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
