"""Google Colab Pro launcher for EmbodiedRL CUDA training with Drive persistence & CU guard.

Usage inside a Google Colab Pro cell (L4 24GB or A100 40/80GB):
    !python scripts/colab_train.py \
        --model Qwen/Qwen3-4B \
        --families arm3d_reach arm3d_peg_in_hole \
        --turns 3 --curriculum --steps 60 --group-size 8 --use-vllm

Features:
  - Mounts/uses Google Drive for HuggingFace cache (`HF_HOME`) and persistent `runs/` checkpoints.
  - Configures `MUJOCO_GL=egl` for fast GPU-accelerated 3D eval GIF rendering on Linux.
  - Wraps execution in a `finally:` block calling `google.colab.runtime.unassign()` when
    `--auto-unassign` is set (default ON) so idle Colab Pro Compute Units are never wasted.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _unassign_colab_runtime() -> None:
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print("[CU Guard] Training complete — calling google.colab.runtime.unassign()...", flush=True)
        runtime.unassign()
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Pro CUDA wrapper for scripts/train_rl.py")
    parser.add_argument(
        "--drive-root",
        type=Path,
        default=Path("/content/drive/MyDrive/EmbodiedRL"),
        help="Persistent Google Drive folder for HF cache & runs/checkpoints.",
    )
    parser.add_argument(
        "--no-auto-unassign",
        action="store_true",
        help="Disable automatic runtime.unassign() in finally: (keep session alive for inspection).",
    )
    args, forward_args = parser.parse_known_args()

    runs_root = Path("runs")
    if args.drive_root.parent.exists():
        args.drive_root.mkdir(parents=True, exist_ok=True)
        hf_cache = args.drive_root / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        runs_root = args.drive_root / "runs"
        runs_root.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_cache)
        print(f"[Colab] Using Google Drive persistence: {args.drive_root}", flush=True)
    else:
        print("[Colab] Drive not mounted; storing runs locally in ./runs", flush=True)

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    cmd = [
        sys.executable,
        "scripts/train_rl.py",
        "--backend",
        "torch",
        "--runs-root",
        str(runs_root),
        *forward_args,
    ]
    print("[Colab] Launching:", " ".join(cmd), flush=True)

    try:
        subprocess.run(cmd, check=True)
    finally:
        if not args.no_auto_unassign:
            _unassign_colab_runtime()


if __name__ == "__main__":
    main()
