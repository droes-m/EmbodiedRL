"""Self-contained remote job executed on a Google Colab GPU VM via `colab exec`.

Optimizations:
  - Skips packages already preinstalled on Colab (`importlib.util.find_spec`) + uses `uv` if present.
  - Enables `HF_HUB_ENABLE_HF_TRANSFER=1` for 4-6x faster model weight download on GCP links.
  - Streams subprocess output live through Python `sys.stdout` (visible in real time over `colab exec`).
  - Atomically updates `/content/embodied_run_out.tar.gz` on every eval checkpoint so `Ctrl+C` or
    crash rescues all completed steps before `colab stop`.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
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


def _pip_install_missing(pkgs: list[tuple[str, str]]) -> None:
    """Install only packages not already importable on the Colab VM."""
    missing = [pip_name for mod_name, pip_name in pkgs if importlib.util.find_spec(mod_name) is None]
    if not missing:
        print("[remote] All Python dependencies already installed.", flush=True)
        return
    uv_bin = shutil.which("uv")
    if uv_bin:
        _run([uv_bin, "pip", "install", "--system", "-q", *missing])
    else:
        _run([sys.executable, "-m", "pip", "install", "-q", *missing])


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
    vllm_quant = os.environ.get("EMBODIED_VLLM_QUANT", "auto")
    run_tests = os.environ.get("EMBODIED_RUN_TESTS", "1") == "1"
    dry_run = os.environ.get("EMBODIED_DRY_RUN", "1") == "1"
    model_id = os.environ.get("EMBODIED_MODEL", "Qwen/Qwen3-4B")
    run_name = os.environ.get("EMBODIED_RUN_NAME", "colab_3d_t3_curr")
    steps = os.environ.get("EMBODIED_STEPS", "60")
    group_size = os.environ.get("EMBODIED_GROUP_SIZE", "8")
    turns = os.environ.get("EMBODIED_TURNS", "3")
    reward_mode = os.environ.get("EMBODIED_REWARD_MODE", "shaped")
    resume_from = os.environ.get("EMBODIED_RESUME_FROM", "").strip()

    print("\n=== Checking Python dependencies (fast cold-start) ===", flush=True)
    req_pkgs: list[tuple[str, str]] = [
        ("mujoco", "mujoco"),
        ("peft", "peft"),
        ("accelerate", "accelerate"),
        ("safetensors", "safetensors"),
        ("yaml", "pyyaml"),
        ("pytest", "pytest"),
    ]
    if use_vllm:
        req_pkgs.append(("vllm", "vllm"))
    _pip_install_missing(req_pkgs)
    if importlib.util.find_spec("embodied_rl") is None:
        _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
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
    out_tar = Path("/content/embodied_run_out.tar.gz")

    train_cmd = [
        sys.executable,
        "scripts/train_rl.py",
        "--backend",
        "torch",
        "--runs-root",
        str(runs_root),
        "--checkpoint-archive",
        str(out_tar),
        "--live-sync-archive",
        "/content/embodied_live_sync.tar.gz",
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
        "--vllm-quant",
        vllm_quant,
    ]
    if use_vllm:
        train_cmd.append("--use-vllm")
    if dry_run:
        train_cmd.append("--dry-run")
    if resume_from:
        train_cmd.extend(["--resume-from", resume_from])

    print("\n=== Starting EmbodiedRL CUDA Run ===", flush=True)
    try:
        _run(train_cmd, env=env)
    finally:
        # Always pack latest run directory so even partial/interrupted runs are rescuable
        run_dirs = sorted([p for p in runs_root.iterdir() if p.is_dir()])
        if run_dirs:
            latest = run_dirs[-1]
            tmp_tar = out_tar.with_suffix(".tar.gz.tmp")
            with tarfile.open(tmp_tar, "w:gz") as tf:
                tf.add(latest, arcname=latest.name)
            os.replace(tmp_tar, out_tar)
            size_mb = out_tar.stat().st_size / (1024 * 1024)
            print(f"\n[remote] Packed {latest.name} -> {out_tar} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
