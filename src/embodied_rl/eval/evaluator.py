"""Independent evaluator and gated hierarchical / binary reward computation."""

from __future__ import annotations

from typing import Literal

import numpy as np

from embodied_rl.sandbox import SandboxedControllerClient, SandboxError, extract_code, validate_controller_code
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
        denom = max(initial_distance, 1e-6)
        progress = max(0.0, min(1.0, 1.0 - (final_distance / denom)))
        return round(0.5 * progress, 6)

    time_eff = max(0.0, min(1.0, 1.0 - (steps_taken / max(max_steps, 1))))
    energy_eff = max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, mean_action_norm))))
    # Penalize high-frequency action chatter ||a_t - a_{t-1}||^2 (normalized to [0, 1])
    smooth_eff = max(0.0, min(1.0, 1.0 - min(1.0, mean_action_jerk / 2.0)))
    bonus = 0.5 * (0.4 * time_eff + 0.3 * energy_eff + 0.3 * smooth_eff)
    return round(1.5 + bonus, 6)


def format_simulator_feedback(summary: EvaluationSummary, spec: TaskSpec) -> str:
    """Format concise, factual execution feedback for Multi-Turn RL (FreeHand-style).

    Reports only observed simulator/sandbox outcomes (error message or trajectory metrics)
    without prescribing a hardcoded solution.
    """
    if not summary.valid:
        return (
            f"Execution failed ({summary.error_type or 'error'}): {summary.error_message or 'unknown error'}.\n"
            "Fix the error and return a complete, working `Controller` class in a ```python``` block."
        )

    if summary.success_rate >= 1.0:
        return (
            f"Success! All {len(summary.episodes)} seeds solved (mean_reward={summary.mean_reward:.3f})."
        )

    n = max(len(summary.episodes), 1)
    avg_init = sum(e.initial_distance for e in summary.episodes) / n
    avg_final = sum(e.final_distance for e in summary.episodes) / n
    avg_hold = sum(e.hold_count for e in summary.episodes) / n
    avg_norm = sum(e.mean_action_norm for e in summary.episodes) / n
    avg_jerk = sum(e.mean_action_jerk for e in summary.episodes) / n
    solved = sum(1 for e in summary.episodes if e.success)

    # Pick first unsolved episode for a compact 4-point trajectory trace
    sample_ep = next((e for e in summary.episodes if not e.success), summary.episodes[0]) if summary.episodes else None
    trace_line = ""
    if sample_ep is not None and sample_ep.trace:
        pts = " -> ".join(f"s={s}: d={d:.2f}m, v={v:.2f}" for s, d, v in sample_ep.trace)
        trace_line = f"- Sample trajectory (min_dist={sample_ep.min_distance:.3f} m): {pts}\n"

    return (
        f"Your controller ran without errors across {n} randomized seeds, but solved only {solved}/{n} "
        f"(mean_reward={summary.mean_reward:.3f}, target threshold={spec.success_threshold:.2f} m, "
        f"required hold={spec.hold_steps} steps).\n"
        f"Measured physics diagnostics:\n"
        f"- Mean distance to target: {avg_init:.3f} m -> {avg_final:.3f} m\n"
        f"{trace_line}"
        f"- Mean consecutive hold steps inside goal: {avg_hold:.1f} / {spec.hold_steps}\n"
        f"- Mean normalized action magnitude: {avg_norm:.2f}, action chatter (jerk): {avg_jerk:.3f}\n"
        "Analyze why the controller failed to converge or stabilize, and return an improved "
        "`Controller` class in a ```python``` block."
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
) -> EvaluationSummary:
    """Validate, sandbox-execute, and evaluate a candidate controller across all eval_seeds."""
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

    env = make_env(spec)
    episodes: list[EpisodeResult] = []

    try:
        with SandboxedControllerClient(
            code=code,
            action_dim=spec.action_dim,
            step_timeout_s=step_timeout_s,
            episode_timeout_s=episode_timeout_s,
            use_seatbelt=use_seatbelt,
        ) as client:
            for seed in spec.eval_seeds:
                obs, task_info = env.reset(seed)
                client.reset(task_info)

                action_norms: list[float] = []
                action_jerks: list[float] = []
                prev_action: np.ndarray | None = None
                min_dist = env.initial_distance
                if trace_points >= 2:
                    intermediate_n = trace_points - 2
                    trace_steps = {
                        max(1, min(spec.max_steps - 1, round((k + 1) * spec.max_steps / (intermediate_n + 1))))
                        for k in range(intermediate_n)
                    }
                    trace: list[tuple[int, float, float]] = [(0, round(env.initial_distance, 4), 0.0)]
                elif trace_points == 1:
                    trace_steps = set()
                    trace = []
                else:
                    trace_steps = set()
                    trace = []
                last_info: dict = {
                    "distance": env.initial_distance,
                    "speed": 0.0,
                    "hold_count": 0,
                    "success": False,
                }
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
                    cur_d = float(last_info["distance"])
                    if cur_d < min_dist:
                        min_dist = cur_d
                    if trace_points > 0 and (done or env.step_count in trace_steps):
                        trace.append((env.step_count, round(cur_d, 4), round(float(last_info.get("speed", 0.0)), 4)))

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
                    )
                )
    except SandboxError as exc:
        return EvaluationSummary(
            task_id=spec.task_id,
            valid=False,
            mean_reward=-1.0,
            success_rate=0.0,
            episodes=tuple(episodes),
            error_type=exc.error_type,
            error_message=exc.message,
        )

    mean_reward = float(np.mean([e.reward for e in episodes])) if episodes else -1.0
    success_rate = float(np.mean([1.0 if e.success else 0.0 for e in episodes])) if episodes else 0.0
    return EvaluationSummary(
        task_id=spec.task_id,
        valid=True,
        mean_reward=round(mean_reward, 6),
        success_rate=round(success_rate, 6),
        episodes=tuple(episodes),
    )
