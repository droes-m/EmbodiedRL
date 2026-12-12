"""Lightweight top-down 2D GIF renderer for Tier 0 MuJoCo rollouts (zero OpenGL)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from embodied_rl.eval.evaluator import RewardMode, compute_episode_reward
from embodied_rl.sandbox import SandboxedControllerClient, SandboxError, extract_code, validate_controller_code
from embodied_rl.sim import make_env
from embodied_rl.tasks.spec import TaskSpec


def _world_to_px(x: float, y: float, size: int, margin: int = 24) -> tuple[float, float]:
    span = size - 2 * margin
    px = margin + ((x + 1.0) * 0.5) * span
    py = margin + ((1.0 - y) * 0.5) * span
    return px, py


def _radius_px(r_world: float, size: int, margin: int = 24) -> float:
    span = size - 2 * margin
    return r_world * 0.5 * span


def _draw_circle(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    *,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: int = 2,
) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=width)


def _render_frame(
    *,
    family: str,
    obs: dict,
    success_threshold: float,
    dist: float,
    hold_count: int,
    in_goal: bool,
    agent_trail: list[tuple[float, float]],
    puck_trail: list[tuple[float, float]],
    title: str,
    size: int = 360,
) -> Image.Image:
    img = Image.new("RGB", (size, size), (15, 18, 26))
    draw = ImageDraw.Draw(img)
    margin = 28

    # Workspace border & subtle grid
    draw.rectangle((margin, margin, size - margin, size - margin), outline=(52, 60, 78), width=2)
    for g in (-0.5, 0.0, 0.5):
        gx, _ = _world_to_px(g, 0.0, size, margin)
        _, gy = _world_to_px(0.0, g, size, margin)
        draw.line((gx, margin, gx, size - margin), fill=(28, 33, 46), width=1)
        draw.line((margin, gy, size - margin, gy), fill=(28, 33, 46), width=1)

    # Target zone
    tx, ty = obs["target"]
    tcx, tcy = _world_to_px(tx, ty, size, margin)
    tr = _radius_px(success_threshold, size, margin)
    goal_fill = (30, 120, 75) if in_goal else (22, 62, 46)
    goal_outline = (74, 222, 128) if in_goal else (52, 168, 108)
    _draw_circle(draw, tcx, tcy, tr, fill=goal_fill, outline=goal_outline, width=2)
    draw.line((tcx - 5, tcy, tcx + 5, tcy), fill=goal_outline, width=1)
    draw.line((tcx, tcy - 5, tcx, tcy + 5), fill=goal_outline, width=1)

    # Trails
    if len(agent_trail) > 1:
        pts = [_world_to_px(x, y, size, margin) for x, y in agent_trail[-80:]]
        draw.line(pts, fill=(56, 130, 210), width=2)
    if len(puck_trail) > 1:
        pts = [_world_to_px(x, y, size, margin) for x, y in puck_trail[-80:]]
        draw.line(pts, fill=(217, 119, 6), width=2)

    if family == "planar_reach":
        ax, ay = obs["pos"]
        acx, acy = _world_to_px(ax, ay, size, margin)
        ar = _radius_px(0.05, size, margin)
        _draw_circle(draw, acx, acy, ar, fill=(59, 130, 246), outline=(191, 219, 254), width=2)
    elif family == "two_link_arm":
        bx, by = _world_to_px(0.0, 0.0, size, margin)
        elx, ely = _world_to_px(obs["elbow_pos"][0], obs["elbow_pos"][1], size, margin)
        eex, eey = _world_to_px(obs["ee_pos"][0], obs["ee_pos"][1], size, margin)
        # Arm segments
        draw.line((bx, by, elx, ely), fill=(96, 165, 250), width=7)
        draw.line((elx, ely, eex, eey), fill=(34, 211, 238), width=5)
        # Base, elbow, end-effector joints
        _draw_circle(draw, bx, by, 7, fill=(148, 163, 184), outline=(226, 232, 240), width=2)
        _draw_circle(draw, elx, ely, 6, fill=(59, 130, 246), outline=(219, 234, 254), width=2)
        _draw_circle(draw, eex, eey, 6, fill=(250, 204, 21), outline=(254, 249, 195), width=2)
    else:
        rx, ry = obs["pusher_pos"]
        rcx, rcy = _world_to_px(rx, ry, size, margin)
        rr = _radius_px(0.06, size, margin)
        _draw_circle(draw, rcx, rcy, rr, fill=(59, 130, 246), outline=(191, 219, 254), width=2)

        px, py = obs["puck_pos"]
        pcx, pcy = _world_to_px(px, py, size, margin)
        pr = _radius_px(0.07, size, margin)
        _draw_circle(draw, pcx, pcy, pr, fill=(245, 158, 11), outline=(254, 243, 199), width=2)

    # Top HUD
    step = obs.get("step", 0)
    hud = f"{title} | s={step:3d} d={dist:.2f} hold={hold_count:2d}"
    draw.text((10, 6), hud, fill=(226, 232, 240))
    return img


def record_and_render_gif(
    raw_code: str,
    spec: TaskSpec,
    seed: int,
    out_path: Path,
    *,
    title: str = "",
    reward_mode: RewardMode = "shaped",
    frame_stride: int = 2,
    size: int = 360,
    use_seatbelt: bool = True,
) -> dict:
    """Safely execute a controller on one seed and save a top-down 2D rollout GIF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    code = extract_code(raw_code)
    is_valid, err_type, err_msg = validate_controller_code(code)
    if not is_valid:
        return {
            "valid": False,
            "success": False,
            "reward": -1.0,
            "error_type": err_type,
            "error_message": err_msg,
            "gif": None,
        }

    env = make_env(spec)
    frames: list[Image.Image] = []
    agent_trail: list[tuple[float, float]] = []
    puck_trail: list[tuple[float, float]] = []
    action_norms: list[float] = []
    action_jerks: list[float] = []
    prev_action: np.ndarray | None = None
    label = title or spec.family

    try:
        with SandboxedControllerClient(
            code=code,
            action_dim=spec.action_dim,
            use_seatbelt=use_seatbelt,
        ) as client:
            obs, task_info = env.reset(seed)
            client.reset(task_info)
            last_info = {
                "distance": env.initial_distance,
                "hold_count": 0,
                "in_goal": False,
                "success": False,
            }

            def _capture(cur_obs: dict, info: dict) -> None:
                if spec.family == "planar_reach":
                    agent_trail.append((cur_obs["pos"][0], cur_obs["pos"][1]))
                elif spec.family == "two_link_arm":
                    agent_trail.append((cur_obs["ee_pos"][0], cur_obs["ee_pos"][1]))
                else:
                    agent_trail.append((cur_obs["pusher_pos"][0], cur_obs["pusher_pos"][1]))
                    puck_trail.append((cur_obs["puck_pos"][0], cur_obs["puck_pos"][1]))
                frames.append(
                    _render_frame(
                        family=spec.family,
                        obs=cur_obs,
                        success_threshold=spec.success_threshold,
                        dist=float(info["distance"]),
                        hold_count=int(info["hold_count"]),
                        in_goal=bool(info["in_goal"]),
                        agent_trail=agent_trail,
                        puck_trail=puck_trail,
                        title=label,
                        size=size,
                    )
                )

            _capture(obs, last_info)
            done = False
            while not done:
                action = client.act(obs)
                act_arr = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
                if prev_action is not None:
                    diff = act_arr - prev_action
                    action_jerks.append(float(np.mean(diff * diff)))
                prev_action = act_arr
                obs, done, last_info = env.step(act_arr)
                action_norms.append(last_info["action_norm"])
                if done or (env.step_count % frame_stride == 0):
                    _capture(obs, last_info)

    except SandboxError as exc:
        return {
            "valid": False,
            "success": False,
            "reward": -1.0,
            "error_type": exc.error_type,
            "error_message": exc.message,
            "gif": None,
        }

    mean_norm = float(np.mean(action_norms)) if action_norms else 0.0
    mean_jerk = float(np.mean(action_jerks)) if action_jerks else 0.0
    reward = compute_episode_reward(
        valid=True,
        success=bool(last_info["success"]),
        initial_distance=env.initial_distance,
        final_distance=float(last_info["distance"]),
        steps_taken=env.step_count,
        max_steps=spec.max_steps,
        mean_action_norm=mean_norm,
        mean_action_jerk=mean_jerk,
        mode=reward_mode,
    )

    if frames:
        # Hold final frame briefly so outcome is easy to see
        frames.extend([frames[-1]] * 6)
        frames[0].save(
            out_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(20 * frame_stride),
            loop=0,
            optimize=True,
        )

    return {
        "valid": True,
        "success": bool(last_info["success"]),
        "reward": reward,
        "steps": env.step_count,
        "final_distance": round(float(last_info["distance"]), 4),
        "gif": out_path.name if frames else None,
    }
