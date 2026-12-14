"""Independent evaluator and gated hierarchical / binary reward computation."""

from __future__ import annotations

from typing import Literal

import numpy as np

from embodied_rl.sandbox import (
    SandboxedControllerClient,
    SandboxError,
    extract_code,
    has_unclosed_code_fence,
    validate_controller_code,
)
from embodied_rl.sim import make_env
from embodied_rl.tasks.spec import EpisodeResult, EvaluationSummary, TaskSpec


RewardMode = Literal["shaped", "binary"]


def apply_soft_overlong_penalty(
    reward: float,
    *,
    valid: bool,
    num_tokens: int,
    free_tokens: int = 600,
    max_tokens: int = 2048,
    max_penalty: float = 0.25,
) -> float:
    """DAPO-style Soft Overlong Punishment applied strictly to valid completions.

    - Up to `free_tokens`: 0.0 penalty (free thinking/scratchpad budget).
    - Between `free_tokens` and `max_tokens`: linear penalty up to `-max_penalty`.
    - Invalid completions stay at -1.0 so valid long solutions always beat short crashes.
    """
    if not valid or max_penalty <= 0.0 or num_tokens <= free_tokens:
        return reward
    span = max(max_tokens - free_tokens, 1)
    frac = max(0.0, min(1.0, (num_tokens - free_tokens) / span))
    return round(reward - max_penalty * frac, 6)


def compute_episode_reward(
    *,
    valid: bool,
    success: bool,
    initial_distance: float,
    final_distance: float,
    steps_taken: int,
    max_steps: int,
    mean_action_norm: float,
    mean_action_jerk: float = 0.0,
    mode: RewardMode = "shaped",
    progress_override: float | None = None,
) -> float:
    """Compute scalar episode reward independently of untrusted controller code.

    Shaped mode ([-1.0, 2.0]):
      - Invalid / crash / timeout / violation: -1.0
      - Valid incomplete: bounded monotone progress in [0.0, 0.5]
      - Verified success: 1.5 + 0.5 * (0.4*time_eff + 0.3*energy_eff + 0.3*smooth_eff) in [1.5, 2.0]

    Binary mode (AlphaNIST-inspired, {-1.0, 0.0, 1.0}):
      - Invalid / crash / timeout / violation: -1.0
      - Valid incomplete: 0.0
      - Verified success: 1.0
    """
    if not valid:
        return -1.0

    if mode == "binary":
        return 1.0 if success else 0.0

    if not success:
        if progress_override is not None:
            progress = max(0.0, min(1.0, float(progress_override)))
        else:
            denom = max(initial_distance, 1e-6)
            progress = max(0.0, min(1.0, 1.0 - (final_distance / denom)))
        return round(0.5 * progress, 6)

    time_eff = max(0.0, min(1.0, 1.0 - (steps_taken / max(max_steps, 1))))
    energy_eff = max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, mean_action_norm))))
    # Penalize high-frequency action chatter ||a_t - a_{t-1}||^2 (normalized to [0, 1])
    smooth_eff = max(0.0, min(1.0, 1.0 - min(1.0, mean_action_jerk / 2.0)))
    bonus = 0.5 * (0.4 * time_eff + 0.3 * energy_eff + 0.3 * smooth_eff)
    return round(1.5 + bonus, 6)


def _format_task_checkpoint(
    family: str,
    step: int,
    obs: dict,
    info: dict,
    clipped_act: np.ndarray | None,
    contact_steps: int,
    debug_str: str | None = None,
) -> str:
    d = float(info.get("distance", 0.0))
    v = float(info.get("speed", 0.0))
    if family == "planar_push":
        pp = float(info.get("pusher_puck_dist", 0.0))
        base = f"s={step}: d_puck={d:.2f} d_push={pp:.2f} con={contact_steps}"
    elif family == "two_link_arm":
        q = obs.get("q", [0.0, 0.0])
        if clipped_act is not None and len(clipped_act) >= 2:
            base = f"s={step}: d={d:.2f} q=[{q[0]:.2f},{q[1]:.2f}] u=[{clipped_act[0]:.2f},{clipped_act[1]:.2f}]"
        else:
            base = f"s={step}: d={d:.2f} q=[{q[0]:.2f},{q[1]:.2f}]"
    elif family == "arm3d_peg_in_hole":
        ez = float(info.get("ee_z", obs.get("ee_pos", [0.0, 0.0, 0.0])[2]))
        frc = info.get("ee_force", obs.get("ee_force", [0.0, 0.0, 0.0]))
        fx, fy, fz = float(frc[0]), float(frc[1]), float(frc[2])
        xy = float(info.get("xy_err", d))
        base = f"s={step}: z={ez:.3f} xy={xy:.3f} Fz={fz:+.1f}N Fxy=[{fx:+.1f},{fy:+.1f}]N"
    elif family == "arm3d_reach":
        base = f"s={step}: d={d:.3f} v={v:.2f}"
    else:
        base = f"s={step}: d={d:.2f} v={v:.2f}"
    return f"{base} | dbg={debug_str}" if debug_str else base


def format_simulator_feedback(
    summary: EvaluationSummary,
    spec: TaskSpec,
    *,
    probe_budget: tuple[int, int] | None = None,
) -> str:
    """Format concise, factual execution feedback for Multi-Turn RL (FreeHand + ACI style).

    Reports only observed sandbox/physics outcomes (line-numbered error, per-seed outcomes,
    actuator saturation, limit hits, task-aware checkpoints, optional self.debug, and
    bounded print() logs) without prescribing a hardcoded control law.
    """
    budget_line = ""
    if probe_budget is not None:
        used, max_p = probe_budget
        rem = max(0, max_p - used)
        if rem > 0:
            budget_line = (
                f"\n[Probe {used}/{max_p} used | Remaining probes: {rem} | "
                "Test again with ```python # probe or finalize with ```python # submit]"
            )
        else:
            budget_line = (
                f"\n[Probe {used}/{max_p} used | Final turn: submit your final Controller in a ```python``` block]"
            )

    if not summary.valid:
        logs_block = ""
        if summary.debug_logs:
            joined = "\n  ".join(summary.debug_logs)
            logs_block = f"\nCaptured print() output before failure:\n  {joined}\n"
        return (
            f"Execution failed ({summary.error_type or 'error'}): {summary.error_message or 'unknown error'}.\n"
            f"{logs_block}"
            "Fix the error and return a complete, working `Controller` class in a ```python``` block."
            f"{budget_line}"
        )

    if summary.success_rate >= 1.0:
        return (
            f"Success! All {len(summary.episodes)} probe seeds solved (mean_reward={summary.mean_reward:.3f})."
            f"{budget_line}"
        )

    n = max(len(summary.episodes), 1)
    solved = sum(1 for e in summary.episodes if e.success)

    # Per-seed compact summary (exposes bimodal failures instead of hiding them in averages)
    seed_parts: list[str] = []
    for idx, ep in enumerate(summary.episodes):
        if ep.success:
            seed_parts.append(f"[s{idx}: SOLVED in {ep.steps_taken}s]")
        else:
            extra_peg = ""
            if spec.family == "arm3d_peg_in_hole" and ep.min_ee_z is not None:
                cls_tag = f", {ep.contact_class}" if ep.contact_class else ""
                extra_peg = f", min_z={ep.min_ee_z:.3f}m{cls_tag}"
            seed_parts.append(
                f"[s{idx}: FAIL d={ep.final_distance:.3f}m "
                f"(min={ep.min_distance:.3f}m @v={ep.speed_at_min_dist:.2f}, hold={ep.hold_count}/{spec.hold_steps}{extra_peg})]"
            )
    seeds_line = " ".join(seed_parts)

    # Worst unsolved episode for task-aware trajectory & print() diagnostics
    unsolved = [e for e in summary.episodes if not e.success]
    worst_ep = max(unsolved, key=lambda e: e.final_distance) if unsolved else (summary.episodes[0] if summary.episodes else None)

    avg_sat = 100.0 * sum(e.saturation_rate for e in summary.episodes) / n
    max_raw_u = max((e.max_raw_action for e in summary.episodes), default=0.0)
    avg_jerk = sum(e.mean_action_jerk for e in summary.episodes) / n
    avg_lim = 100.0 * sum(e.limit_hit_rate for e in summary.episodes) / n
    max_osc = max((e.oscillation_count for e in summary.episodes), default=0)

    meter_line = (
        f"- Actuator & limits: sat={avg_sat:.0f}% (max_raw_u={max_raw_u:.2f}), "
        f"jerk={avg_jerk:.3f}, limit_hits={avg_lim:.0f}%, oscillations={max_osc}"
    )
    if spec.family in ("planar_push", "arm3d_peg_in_hole"):
        avg_con = sum(e.contact_steps for e in summary.episodes) / n
        peak_f = max((e.peak_force_n for e in summary.episodes), default=0.0)
        if spec.family == "arm3d_peg_in_hole":
            meter_line += f", contact={avg_con:.0f} steps (peak_F={peak_f:.1f}N)"
        else:
            meter_line += f", contact={avg_con:.0f} steps"

    trace_line = ""
    if worst_ep is not None:
        if worst_ep.task_trace:
            trace_line = f"- Worst-seed trajectory: {' -> '.join(worst_ep.task_trace)}\n"
        elif worst_ep.trace:
            pts = " -> ".join(f"s={s}: d={d:.2f} v={v:.2f}" for s, d, v in worst_ep.trace)
            trace_line = f"- Worst-seed trajectory: {pts}\n"

    logs_line = ""
    sample_logs = (worst_ep.debug_logs if worst_ep and worst_ep.debug_logs else summary.debug_logs)
    if sample_logs:
        joined = "\n  ".join(sample_logs)
        logs_line = f"- Captured print() output:\n  {joined}\n"

    if spec.family == "arm3d_peg_in_hole":
        clr = float(spec.physics_params.get("clearance", 0.005))
        criteria_str = (
            f"goal: z<=0.038m & xy<={clr + 0.008:.3f}m & speed<=0.12m/s, required hold={spec.hold_steps} steps"
        )
    else:
        criteria_str = f"threshold={spec.success_threshold:.3f}m, required hold={spec.hold_steps} steps"

    return (
        f"Sandbox probe ran without errors on {n} test seeds, solving {solved}/{n} "
        f"({criteria_str}).\n"
        f"- Seeds: {seeds_line}\n"
        f"{meter_line}\n"
        f"{trace_line}"
        f"{logs_line}"
        "Analyze the physical failure mode from these measurements and return an improved "
        "`Controller` class in a ```python``` block."
        f"{budget_line}"
    )


def evaluate_controller(
    raw_code: str,
    spec: TaskSpec,
    *,
    reward_mode: RewardMode = "shaped",
    use_seatbelt: bool = True,
    step_timeout_s: float = 0.25,
    episode_timeout_s: float = 3.0,
    trace_points: int = 4,
    seeds: tuple[int, ...] | None = None,
    capture_prints: bool = False,
) -> EvaluationSummary:
    """Validate, sandbox-execute, and evaluate a candidate controller across specified seeds."""
    if has_unclosed_code_fence(raw_code):
        return EvaluationSummary(
            task_id=spec.task_id,
            valid=False,
            mean_reward=-1.0,
            success_rate=0.0,
            episodes=(),
            error_type="truncated_code",
            error_message=(
                "Output was truncated before closing the ```python``` code block (hit max_tokens limit). "
                "Write a concise (<80-line) Controller and close the ``` fence."
            ),
        )
    code = extract_code(raw_code)
    is_valid, err_type, err_msg = validate_controller_code(code)
    if not is_valid:
        return EvaluationSummary(
            task_id=spec.task_id,
            valid=False,
            mean_reward=-1.0,
            success_rate=0.0,
            episodes=(),
            error_type=err_type,
            error_message=err_msg,
        )

    run_seeds = seeds if seeds is not None else spec.eval_seeds
    env = make_env(spec)
    episodes: list[EpisodeResult] = []
    client_ref: SandboxedControllerClient | None = None

    try:
        with SandboxedControllerClient(
            code=code,
            action_dim=spec.action_dim,
            step_timeout_s=step_timeout_s,
            episode_timeout_s=episode_timeout_s,
            use_seatbelt=use_seatbelt,
            capture_prints=capture_prints,
        ) as client:
            client_ref = client
            for seed in run_seeds:
                obs, task_info = env.reset(seed)
                client.reset(task_info)

                action_norms: list[float] = []
                action_jerks: list[float] = []
                prev_action: np.ndarray | None = None
                min_dist = env.initial_distance
                speed_at_min = 0.0
                sat_steps = 0
                max_raw_action = 0.0
                limit_hits = 0
                contact_steps = 0
                peak_force_n = 0.0
                oscillation_count = 0
                prev_dist = env.initial_distance
                prev_dd_sign = 0
                init_xy_err = (
                    float(np.linalg.norm(np.asarray(obs["ee_pos"])[:2] - env.hole_xy))
                    if spec.family == "arm3d_peg_in_hole" and hasattr(env, "hole_xy")
                    else env.initial_distance
                )
                min_ee_z = float(obs["ee_pos"][2]) if spec.family == "arm3d_peg_in_hole" else None

                if trace_points >= 2:
                    intermediate_n = trace_points - 2
                    trace_steps = {
                        max(1, min(spec.max_steps - 1, round((k + 1) * spec.max_steps / (intermediate_n + 1))))
                        for k in range(intermediate_n)
                    }
                    trace: list[tuple[int, float, float]] = [(0, round(env.initial_distance, 4), 0.0)]
                    init_info = {
                        "distance": env.initial_distance,
                        "speed": 0.0,
                        "pusher_puck_dist": float(
                            np.linalg.norm(
                                np.asarray(obs["pusher_pos"]) - np.asarray(obs["puck_pos"])
                            )
                        )
                        if spec.family == "planar_push"
                        else 0.0,
                        "ee_z": float(obs["ee_pos"][2]) if spec.family == "arm3d_peg_in_hole" else 0.0,
                        "ee_force": list(obs["ee_force"]) if spec.family == "arm3d_peg_in_hole" else [0.0, 0.0, 0.0],
                        "ee_force_z": float(obs["ee_force"][2]) if spec.family == "arm3d_peg_in_hole" else 0.0,
                        "xy_err": init_xy_err,
                    }
                    task_trace: list[str] = [
                        _format_task_checkpoint(spec.family, 0, obs, init_info, None, 0)
                    ]
                else:
                    trace_steps = set()
                    trace = []
                    task_trace = []

                last_info: dict = {
                    "distance": env.initial_distance,
                    "speed": 0.0,
                    "hold_count": 0,
                    "success": False,
                }
                done = False
                while not done:
                    action = client.act(obs)
                    raw_arr = np.asarray(action, dtype=np.float64)
                    raw_inf = float(np.max(np.abs(raw_arr))) if raw_arr.size else 0.0
                    if raw_inf > max_raw_action:
                        max_raw_action = raw_inf
                    if raw_inf >= 0.99:
                        sat_steps += 1

                    act_arr = np.clip(raw_arr, -1.0, 1.0)
                    if prev_action is not None:
                        diff = act_arr - prev_action
                        action_jerks.append(float(np.mean(diff * diff)))
                    prev_action = act_arr
                    obs, done, last_info = env.step(act_arr)
                    action_norms.append(last_info["action_norm"])

                    if last_info.get("limit_hit"):
                        limit_hits += 1
                    if last_info.get("in_contact"):
                        contact_steps += 1
                    f_norm = float(last_info.get("force_norm", 0.0))
                    if f_norm > peak_force_n:
                        peak_force_n = f_norm
                    if min_ee_z is not None:
                        cur_z = float(last_info.get("ee_z", obs["ee_pos"][2]))
                        if cur_z < min_ee_z:
                            min_ee_z = cur_z

                    cur_d = float(last_info["distance"])
                    cur_v = float(last_info.get("speed", 0.0))
                    if cur_d < min_dist:
                        min_dist = cur_d
                        speed_at_min = cur_v

                    dd = cur_d - prev_dist
                    if abs(dd) > 1e-4:
                        cur_sign = 1 if dd > 0 else -1
                        if (
                            prev_dd_sign != 0
                            and cur_sign != prev_dd_sign
                            and cur_d <= max(2.5 * spec.success_threshold, 0.08)
                        ):
                            oscillation_count += 1
                        prev_dd_sign = cur_sign
                    prev_dist = cur_d

                    if trace_points > 0 and (done or env.step_count in trace_steps):
                        trace.append((env.step_count, round(cur_d, 4), round(cur_v, 4)))
                        task_trace.append(
                            _format_task_checkpoint(
                                spec.family,
                                env.step_count,
                                obs,
                                last_info,
                                act_arr,
                                contact_steps,
                                debug_str=client.last_debug if capture_prints else None,
                            )
                        )

                ep_prints = client.get_prints() if capture_prints else ()
                n_steps = max(env.step_count, 1)
                mean_norm = float(np.mean(action_norms)) if action_norms else 0.0
                mean_jerk = float(np.mean(action_jerks)) if action_jerks else 0.0

                # Physics-grounded decomposed progress for peg-in-hole (eliminates hover/wall r=0.40 local optimum!)
                # 0.40 * xy_alignment + 0.60 * depth_inside_socket -> scaled by 0.50 into [0.0, 0.50]
                progress_override: float | None = None
                contact_class = ""
                if spec.family == "arm3d_peg_in_hole":
                    final_xy = float(last_info.get("xy_err", init_xy_err))
                    final_z = float(last_info.get("ee_z", obs["ee_pos"][2]))
                    clr = float(last_info.get("clearance", spec.physics_params.get("clearance", 0.005)))
                    top_z = float(last_info.get("socket_top_z", 0.065))
                    seat_z = float(last_info.get("seat_z", 0.032))
                    xy_prog = max(0.0, min(1.0, 1.0 - (final_xy / max(init_xy_err, 1e-6))))
                    inside_opening = (final_xy <= clr + 0.008) and (final_z < top_z)
                    if inside_opening:
                        depth_prog = max(0.0, min(1.0, (top_z - final_z) / max(top_z - seat_z, 1e-6)))
                        contact_class = "inside_socket"
                    else:
                        depth_prog = 0.0
                        if final_z < top_z - 0.003:
                            contact_class = "outer_wall"
                        elif contact_steps > 0:
                            contact_class = "rim_contact"
                        else:
                            contact_class = "above_rim"
                    progress_override = 0.40 * xy_prog + 0.60 * depth_prog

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
                    progress_override=progress_override,
                )
                episodes.append(
                    EpisodeResult(
                        seed=seed,
                        valid=True,
                        reward=reward,
                        success=bool(last_info["success"]),
                        steps_taken=env.step_count,
                        initial_distance=env.initial_distance,
                        min_distance=min_dist,
                        final_distance=float(last_info["distance"]),
                        mean_action_norm=mean_norm,
                        mean_action_jerk=mean_jerk,
                        hold_count=int(last_info["hold_count"]),
                        trace=tuple(trace),
                        final_state_hash=env.state_hash(),
                        speed_at_min_dist=round(speed_at_min, 4),
                        saturation_rate=round(sat_steps / n_steps, 4),
                        max_raw_action=round(max_raw_action, 4),
                        limit_hit_rate=round(limit_hits / n_steps, 4),
                        oscillation_count=oscillation_count,
                        contact_steps=contact_steps,
                        peak_force_n=round(peak_force_n, 3),
                        task_trace=tuple(task_trace),
                        debug_logs=ep_prints,
                        min_ee_z=round(min_ee_z, 4) if min_ee_z is not None else None,
                        contact_class=contact_class,
                    )
                )
    except SandboxError as exc:
        err_prints = client_ref.last_error_prints if client_ref is not None else ()
        return EvaluationSummary(
            task_id=spec.task_id,
            valid=False,
            mean_reward=-1.0,
            success_rate=0.0,
            episodes=tuple(episodes),
            error_type=exc.error_type,
            error_message=exc.message,
            debug_logs=err_prints,
        )

    mean_reward = float(np.mean([e.reward for e in episodes])) if episodes else -1.0
    success_rate = float(np.mean([1.0 if e.success else 0.0 for e in episodes])) if episodes else 0.0
    first_logs = next((e.debug_logs for e in episodes if e.debug_logs), ())
    return EvaluationSummary(
        task_id=spec.task_id,
        valid=True,
        mean_reward=round(mean_reward, 6),
        success_rate=round(success_rate, 6),
        episodes=tuple(episodes),
        debug_logs=first_logs,
    )


def probe_controller(
    raw_code: str,
    spec: TaskSpec,
    *,
    reward_mode: RewardMode = "shaped",
    use_seatbelt: bool = True,
    step_timeout_s: float = 0.25,
    episode_timeout_s: float = 3.0,
    trace_points: int = 4,
) -> EvaluationSummary:
    """Run controller strictly on disjoint probe_seeds with bounded print() capture enabled.

    Never touches held-out eval_seeds (RHO-REaaS isolation boundary).
    """
    probe_seeds = spec.probe_seeds if spec.probe_seeds else spec.eval_seeds[:2]
    return evaluate_controller(
        raw_code,
        spec,
        reward_mode=reward_mode,
        use_seatbelt=use_seatbelt,
        step_timeout_s=step_timeout_s,
        episode_timeout_s=episode_timeout_s,
        trace_points=trace_points,
        seeds=probe_seeds,
        capture_prints=True,
    )
