"""Self-contained remote job executed on a Google Colab GPU VM via `colab exec`.

Configured via environment variables (passed by `scripts/run_colab_cli.sh`):
  EMBODIED_MODEL       (default: Qwen/Qwen3-4B)
  EMBODIED_RUN_NAME    (default: colab_3d_t3_curr)
  EMBODIED_STEPS       (default: 60)
  EMBODIED_GROUP_SIZE  (default: 8)
  EMBODIED_TURNS       (default: 3)
  EMBODIED_REWARD_MODE (default: shaped)
  EMBODIED_DRY_RUN     (default: 1)
  EMBODIED_USE_VLLM    (default: 0)
  EMBODIED_RUN_TESTS   (default: 1)
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> int:
    print(f"[remote] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def main() -> None:
    repo = Path("/content/EmbodiedRL")
    repo.mkdir(parents=True, exist_ok=True)
    _run(["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", str(repo)])
    os.chdir(repo)

    print("\n=== GPU Hardware & Python ===", flush=True)
    print(f"Python: {sys.version}", flush=True)
    _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        check=False,
    )

    use_vllm = os.environ.get("EMBODIED_USE_VLLM", "0") == "1"
    run_tests = os.environ.get("EMBODIED_RUN_TESTS", "1") == "1"
    dry_run = os.environ.get("EMBODIED_DRY_RUN", "1") == "1"
    model_id = os.environ.get("EMBODIED_MODEL", "Qwen/Qwen3-4B")
    run_name = os.environ.get("EMBODIED_RUN_NAME", "colab_3d_t3_curr")
    steps = os.environ.get("EMBODIED_STEPS", "60")
    group_size = os.environ.get("EMBODIED_GROUP_SIZE", "8")
    turns = os.environ.get("EMBODIED_TURNS", "3")
    reward_mode = os.environ.get("EMBODIED_REWARD_MODE", "shaped")

    print("\n=== Installing Python dependencies ===", flush=True)
    pkgs = ["mujoco", "peft", "accelerate", "safetensors", "pyyaml", "pytest"]
    if use_vllm:
        pkgs.append("vllm")
    _run([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = f"{repo / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    if run_tests:
        print("\n=== Verifying Linux seccomp-bpf + EGL 3D + Stage 2 Harness ===", flush=True)
        _run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-v",
                "tests/test_tier2_3d.py",
                "tests/test_harness_stage1.py",
                "tests/test_stage2_and_colab.py",
            ],
            env=env,
        )

    runs_root = Path("/content/embodied_runs")
    runs_root.mkdir(parents=True, exist_ok=True)

    train_cmd = [
        sys.executable,
        "scripts/train_rl.py",
        "--backend",
        "torch",
        "--runs-root",
        str(runs_root),
        "--name",
        run_name,
        "--model",
        model_id,
        "--families",
        "arm3d_peg_in_hole",
        "arm3d_reach",
        "--turns",
        turns,
        "--curriculum",
        "--reward-mode",
        reward_mode,
        "--steps",
        steps,
        "--group-size",
        group_size,
        "--max-tokens",
        "2048",
        "--free-tokens",
        "800",
        "--kl-beta",
        "0.04",
        "--grad-clip",
        "0.3",
        "--eval-every",
        "10",
        "--val-tasks",
        "6",
    ]
    if use_vllm:
        train_cmd.append("--use-vllm")
    if dry_run:
        train_cmd.append("--dry-run")

    print("\n=== Starting EmbodiedRL CUDA Run ===", flush=True)
    _run(train_cmd, env=env)

    # Archive latest run directory for fast download back to local dashboard
    run_dirs = sorted([p for p in runs_root.iterdir() if p.is_dir()])
    if run_dirs:
        latest = run_dirs[-1]
        out_tar = Path("/content/embodied_run_out.tar.gz")
        with tarfile.open(out_tar, "w:gz") as tf:
            tf.add(latest, arcname=latest.name)
        size_mb = out_tar.stat().st_size / (1024 * 1024)
        print(f"\n[remote] Packed {latest.name} -> {out_tar} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
