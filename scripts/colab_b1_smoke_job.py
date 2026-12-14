"""Remote Colab L4 Gate B1 Week 2 runner: pytest (with torch) + collect + V-JEPA 2.1 encode + probe + Qwen smoke.

Strictly enforces Section 3.1 process separation:
  1. `gate_b1.py encode` runs in its own subprocess (loads frozen V-JEPA 2.1 ONLY, exits before Qwen loads).
  2. `gate_b1.py probe` runs on the cached features (tests 70 ms motion/speed/rotation & non-Qwen MLP probe).
  3. `gate_b1.py smoke --variant b1.1` and `--variant b1.2` each run in their own clean subprocesses.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"[remote-b1] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    t0 = time.perf_counter()
    repo_dir = Path("/content/EmbodiedRL")
    repo_dir.mkdir(parents=True, exist_ok=True)
    _run(["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", str(repo_dir)])
    os.chdir(repo_dir)

    print("\n=== GPU Hardware & Versions ===", flush=True)
    _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])

    print("\n=== Installing Dependencies ===", flush=True)
    _run([sys.executable, "-m", "pip", "install", "-q", "mujoco", "peft", "accelerate", "safetensors", "pyyaml", "pytest", "timm", "einops"])
    _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    # Pin exact runtime versions per Section 5 of GATE_B1_IMPLEMENTATIEPLAN.md
    import torch
    import transformers
    import peft
    import mujoco

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "mujoco": mujoco.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    print(f"Pinned versions: {json.dumps(versions)}", flush=True)

    run_tests = os.environ.get("B1_RUN_TESTS", "1") == "1"
    run_smoke = os.environ.get("B1_RUN_SMOKE", "1") == "1"
    variants = os.environ.get("B1_SMOKE_VARIANTS", "b1.1 b1.2").split()

    if run_tests:
        print("\n=== Running Gate B1 PyTorch + MuJoCo Tests ===", flush=True)
        _run([sys.executable, "-m", "pytest", "-v", "tests/test_b1_sim.py", "tests/test_b1_splits.py", "tests/test_b1_vision.py", "tests/test_b1_model.py"], env=env)

    print("\n=== Step 1: Collecting Gate B1 dev split (70 ms, 384x384 RGB) ===", flush=True)
    _run([sys.executable, "scripts/gate_b1.py", "collect", "--config", "configs/gate_b1.yaml", "--split", "dev", "--workers", "4"], env=env)

    print("\n=== Step 2: Encoding frozen V-JEPA 2.1 (full + repeat_last) in isolated process ===", flush=True)
    _run([sys.executable, "scripts/gate_b1.py", "encode", "--config", "configs/gate_b1.yaml", "--split", "dev", "--modes", "full", "repeat_last", "--batch-size", "8"], env=env)

    print("\n=== Step 3: Running V-JEPA 2.1 70 ms motion/speed/rotation/action probes ===", flush=True)
    _run([sys.executable, "scripts/gate_b1.py", "probe", "--config", "configs/gate_b1.yaml", "--split", "dev"], env=env)

    if run_smoke:
        for var in variants:
            print(f"\n=== Step 4 ({var}): Technical Coupling Smoke Test on Qwen3-4B ===", flush=True)
            _run(
                [
                    sys.executable,
                    "scripts/gate_b1.py",
                    "smoke",
                    "--config",
                    "configs/gate_b1.yaml",
                    "--split",
                    "dev",
                    "--variant",
                    var,
                ],
                env=env,
            )

    # Pack lightweight JSON reports (exclude heavy .npz RGB clips and checkpoints)
    out_dir = Path("/content/b1_smoke_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")

    tar_path = Path("/content/b1_smoke_reports.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir / "versions.json", arcname="b1_smoke_reports/versions.json")
        for p in repo_dir.glob("data/b1/*/vjepa_probe_*.json"):
            tf.add(p, arcname=f"b1_smoke_reports/{p.parent.name}/{p.name}")
        for p in repo_dir.glob("data/b1/*/audit_*.json"):
            tf.add(p, arcname=f"b1_smoke_reports/{p.parent.name}/{p.name}")
        for p in repo_dir.glob("runs/b1/*/smoke_report.json"):
            tf.add(p, arcname=f"b1_smoke_reports/{p.parent.name}/{p.name}")

    elapsed = time.perf_counter() - t0
    print(f"\n[remote-b1] DONE in {elapsed:.1f}s -> packed {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
