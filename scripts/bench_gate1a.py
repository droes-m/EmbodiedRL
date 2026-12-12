"""Gate 1a throughput benchmark: measures raw MuJoCo and sandboxed controller episodes/sec on M5."""

from __future__ import annotations

import concurrent.futures
import time

import numpy as np

from embodied_rl.eval.evaluator import evaluate_controller
from embodied_rl.eval.reference_controllers import REFERENCE_PUSH_CODE, REFERENCE_REACH_CODE
from embodied_rl.sim import make_env
from embodied_rl.tasks import generate_task


def _run_raw_chunk(args: tuple[str, int, int]) -> tuple[int, int]:
    family, seed_offset, n_episodes = args
    spec = generate_task(family, seed=seed_offset, split="train", k_eval_seeds=1)
    env = make_env(spec)
    total_steps = 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed_offset * 1000 + i)
        done = False
        while not done:
            if family == "planar_reach":
                px, py = obs["pos"]
                vx, vy = obs["vel"]
                tx, ty = obs["target"]
                action = np.clip([4.0 * (tx - px) - 1.6 * vx, 4.0 * (ty - py) - 1.6 * vy], -1.0, 1.0)
            else:
                action = np.array([0.2, -0.1])
            obs, done, _ = env.step(action)
            total_steps += 1
    return n_episodes, total_steps


def _run_sandboxed_eval(args: tuple[str, int]) -> float:
    family, seed = args
    spec = generate_task(family, seed=seed, split="train", k_eval_seeds=3)
    code = REFERENCE_REACH_CODE if family == "planar_reach" else REFERENCE_PUSH_CODE
    res = evaluate_controller(code, spec)
    return res.mean_reward


def main() -> None:
    print("=== Gate 1a Throughput Benchmark ===")
    for family in ("planar_reach", "planar_push"):
        # 1. Raw MuJoCo single-core
        t0 = time.perf_counter()
        eps, steps = _run_raw_chunk((family, 1, 200))
        dt = time.perf_counter() - t0
        print(f"[Raw 1-core]  {family:12s}: {eps / dt:8.1f} eps/s  ({steps / dt:10.0f} steps/s)")

        # 2. Raw MuJoCo 8 CPU workers
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_run_raw_chunk, [(family, w + 10, 100) for w in range(8)]))
        dt = time.perf_counter() - t0
        total_eps = sum(r[0] for r in results)
        total_steps = sum(r[1] for r in results)
        print(f"[Raw 8-core]  {family:12s}: {total_eps / dt:8.1f} eps/s  ({total_steps / dt:10.0f} steps/s)")

        # 3. Full Sandboxed (Seatbelt + IPC) across 8 CPU workers (24 evals x 3 seeds = 72 episodes)
        t0 = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
            rewards = list(pool.map(_run_sandboxed_eval, [(family, i) for i in range(24)]))
        dt = time.perf_counter() - t0
        n_ep = 24 * 3
        print(
            f"[Sandbox 8w]  {family:12s}: {n_ep / dt:8.1f} eps/s  "
            f"(24 controllers x 3 seeds in {dt:.2f}s, mean_reward={np.mean(rewards):.3f})"
        )


if __name__ == "__main__":
    main()
