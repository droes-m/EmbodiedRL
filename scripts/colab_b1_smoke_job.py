"""Remote Colab L4 Gate B1 Week 2 runner with hard per-stage timeouts and failure-resilient report packing.

Strictly enforces Section 3.1 process separation:
  1. `gate_b1.py encode` runs in its own subprocess (loads frozen V-JEPA 2.1 ONLY across all 5 temporal
     interventions: full, repeat_last, repeat_first, shuffle_frames, reverse_frames; exits before Qwen loads).
  2. `gate_b1.py probe` runs on the cached features (tests 70 ms motion/speed/rotation + time-reversal flip
     + non-Qwen Ridge/MLP probes on both compact summary and full 144-token representations).
  3. `gate_b1.py smoke --variant b1.1` and `--variant b1.2` each run in their own clean subprocesses.

Always writes `status.json` and packs `/content/b1_smoke_reports.tar.gz` in a `finally:` block so
the local launcher rescues error diagnostics even if a stage fails or hits the hard runtime cap.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback


def _run_guarded(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    stage_timeout_s: float = 600.0,
    deadline: float | None = None,
) -> None:
    eff_timeout = stage_timeout_s
    if deadline is not None:
        rem = deadline - time.monotonic()
        if rem <= 5.0:
            raise TimeoutError("Global B1_MAX_RUNTIME_S wall-clock budget exhausted before starting stage.")
        eff_timeout = min(stage_timeout_s, rem)
    print(f"[remote-b1] (timeout={eff_timeout:.0f}s) $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env, timeout=eff_timeout)


def _pack_reports(repo_dir: Path, out_dir: Path, status: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    tar_path = Path("/content/b1_smoke_reports.tar.gz")
    tmp_path = Path("/content/b1_smoke_reports.tar.gz.tmp")
    with tarfile.open(tmp_path, "w:gz") as tf:
        tf.add(out_dir / "status.json", arcname="b1_smoke_reports/status.json")
        if repo_dir.exists():
            for p in sorted(repo_dir.glob("data/b1/*/vjepa_probe_*.json")):
                tf.add(p, arcname=f"b1_smoke_reports/{p.parent.name}/{p.name}")
            for p in sorted(repo_dir.glob("data/b1/*/audit_*.json")):
                tf.add(p, arcname=f"b1_smoke_reports/{p.parent.name}/{p.name}")
            for p in sorted(repo_dir.glob("runs/b1/*/smoke_report.json")):
                tf.add(p, arcname=f"b1_smoke_reports/{p.parent.name}/{p.name}")
    tmp_path.replace(tar_path)
    return tar_path


def main() -> None:
    t0 = time.perf_counter()
    max_runtime_s = float(os.environ.get("B1_MAX_RUNTIME_S", "1800"))
    deadline = time.monotonic() + max_runtime_s

    repo_dir = Path("/content/EmbodiedRL")
    out_dir = Path("/content/b1_smoke_out")
    status: dict = {
        "ok": False,
        "max_runtime_s": max_runtime_s,
        "stages_completed": [],
        "versions": {},
        "error": None,
    }

    try:
        repo_dir.mkdir(parents=True, exist_ok=True)
        _run_guarded(["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", str(repo_dir)], stage_timeout_s=60, deadline=deadline)
        os.chdir(repo_dir)
        status["stages_completed"].append("unpack")

        print("\n=== GPU Hardware & Versions ===", flush=True)
        _run_guarded(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stage_timeout_s=30,
            deadline=deadline,
        )

        print("\n=== Installing Dependencies ===", flush=True)
        _run_guarded(
            [sys.executable, "-m", "pip", "install", "-q", "mujoco", "peft", "accelerate", "safetensors", "pyyaml", "pytest", "timm", "einops"],
            stage_timeout_s=240,
            deadline=deadline,
        )
        _run_guarded([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], stage_timeout_s=60, deadline=deadline)
        status["stages_completed"].append("install")

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["TOKENIZERS_PARALLELISM"] = "false"

        import mujoco
        import peft
        import torch
        import transformers

        status["versions"] = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "mujoco": mujoco.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
        print(f"Pinned versions: {json.dumps(status['versions'])}", flush=True)

        run_tests = os.environ.get("B1_RUN_TESTS", "1") == "1"
        run_smoke = os.environ.get("B1_RUN_SMOKE", "1") == "1"
        variants = os.environ.get("B1_SMOKE_VARIANTS", "b1.1 b1.2").split()
        probe_modes = os.environ.get(
            "B1_PROBE_MODES",
            "full repeat_last repeat_first shuffle_frames reverse_frames",
        ).split()

        if run_tests:
            print("\n=== Running Gate B1 PyTorch + MuJoCo Tests ===", flush=True)
            _run_guarded(
                [sys.executable, "-m", "pytest", "-v", "tests/test_b1_sim.py", "tests/test_b1_splits.py", "tests/test_b1_vision.py", "tests/test_b1_model.py"],
                env=env,
                stage_timeout_s=180,
                deadline=deadline,
            )
            status["stages_completed"].append("pytest")

        print("\n=== Step 1: Collecting Gate B1 dev split (70 ms, 384x384 RGB) ===", flush=True)
        _run_guarded(
            [sys.executable, "scripts/gate_b1.py", "collect", "--config", "configs/gate_b1.yaml", "--split", "dev", "--workers", "4"],
            env=env,
            stage_timeout_s=240,
            deadline=deadline,
        )
        status["stages_completed"].append("collect_dev")

        print(f"\n=== Step 2: Encoding frozen V-JEPA 2.1 ({probe_modes}) in isolated process ===", flush=True)
        _run_guarded(
            [sys.executable, "scripts/gate_b1.py", "encode", "--config", "configs/gate_b1.yaml", "--split", "dev", "--modes", *probe_modes, "--batch-size", "8"],
            env=env,
            stage_timeout_s=600,
            deadline=deadline,
        )
        status["stages_completed"].append("encode_dev")

        print("\n=== Step 3: Running V-JEPA 2.1 70 ms probes across all interventions ===", flush=True)
        _run_guarded(
            [sys.executable, "scripts/gate_b1.py", "probe", "--config", "configs/gate_b1.yaml", "--split", "dev"],
            env=env,
            stage_timeout_s=180,
            deadline=deadline,
        )
        status["stages_completed"].append("probe_dev")

        if run_smoke:
            smoke_failures: list[str] = []
            for var in variants:
                print(f"\n=== Step 4 ({var}): Technical Coupling Smoke Test on Qwen3-4B ===", flush=True)
                try:
                    _run_guarded(
                        [sys.executable, "scripts/gate_b1.py", "smoke", "--config", "configs/gate_b1.yaml", "--split", "dev", "--variant", var],
                        env=env,
                        stage_timeout_s=480,
                        deadline=deadline,
                    )
                    status["stages_completed"].append(f"smoke_{var}")
                except Exception as var_exc:
                    smoke_failures.append(f"{var}: {var_exc}")
            if smoke_failures:
                raise RuntimeError("Smoke test failed for: " + "; ".join(smoke_failures))

        status["ok"] = True
    except Exception as exc:
        status["ok"] = False
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["traceback"] = traceback.format_exc()[-2000:]
        raise
    finally:
        status["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        tar_path = _pack_reports(repo_dir, out_dir, status)
        print(
            f"\n[remote-b1] Packed {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB, ok={status['ok']}, elapsed={status['elapsed_seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
