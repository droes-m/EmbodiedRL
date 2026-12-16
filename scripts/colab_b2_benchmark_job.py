"""Colab L4 runner for the Gate B2 throughput benchmark: install, restore the train data, measure, copy to Drive.

Uses the same `B2_*` environment variables and `job_verification.json` fields as `colab_b2_train_job.py`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from typing import Any

from colab_b2_train_job import (
    _copy_atomic_verified,
    _sha256_file,
    match_exact_gpu_model,
    restore_dataset_from_drive,
    run_cmd_with_watchdog,
)

REFERENCE_TRAIN_PY = "src/embodied_rl/b2/train.py"
REPORT_NAME = "benchmark.json"
# Final weights of the B2.2-Scale run, with the hashes from its job_verification.json.
TRAINED_CHECKPOINT_ON_DRIVE = "runs_b2/train/b2.2_scale_p1000_u1500_s101/ckpt_best"
TRAINED_CHECKPOINT_SHA256 = {
    "projector.pt": "c4d116ff08f32ef5150bbece3d7b171e74ea38f2315aa6a62be4a262f2621b8f",
    "motor_tokens.pt": "48389c3ddaffb6b5ce9d1fa4fd19948d003a6a7b1ca5f2b2089debb4cf956156",
    "motor_encoder.pt": "3d76919871bac4f551d632ddef92b40d0e19728026acc6c7e945ed8be0ccdab4",
    "action_decoder.pt": "520d6288d9c437de9fb62c4962da681fb750d2b4a5a0af7f6320621a5598fbef",
    "motor_lora.pt": "e6c7a6f92c7fbc4646e3f2a2f52ce62dfb817e70dd5a3c407a01b6ed5a20ed46",
    "audit.json": "4311617b4af415956802ac7fdd8fb5da9a2505a2ff928546deb6d975e3d23e64",
}


def extract_reference_train_py(archive: Path, expected_sha256: str, out_path: Path) -> None:
    """Take the original training step from the hash-pinned B2.2-Scale archive."""
    actual = _sha256_file(archive)
    if actual != expected_sha256:
        raise RuntimeError(f"Reference archive SHA-256 mismatch: actual={actual}, expected={expected_sha256}")
    with tarfile.open(archive, "r:gz") as tf:
        out_path.write_bytes(tf.extractfile(REFERENCE_TRAIN_PY).read())


def copy_trained_checkpoint(drive_dir: Path, out_dir: Path) -> None:
    """Copy the trained weights from Drive. They are only read; the Scale run on Drive stays untouched."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in TRAINED_CHECKPOINT_SHA256.items():
        shutil.copyfile(drive_dir / name, out_dir / name)
        actual = _sha256_file(out_dir / name)
        if actual != expected:
            raise RuntimeError(f"Checkpoint file {name} has SHA-256 {actual}, expected {expected}")


def main() -> int:
    t0 = time.monotonic()
    repo_dir = Path(os.environ["B2_REPO_DIR"])
    drive_cache = Path(os.environ["B2_DRIVE_CACHE"])
    config_rel = os.environ["B2_CONFIG"]
    run_name = os.environ["B2_RUN_NAME"]
    work_deadline = t0 + int(os.environ["B2_MAX_RUNTIME_S"]) - int(os.environ["B2_SHUTDOWN_MARGIN_S"])

    out_dir = repo_dir / "runs/b2/benchmark" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # The attempt id keeps every attempt in its own Drive folder, so nothing is ever overwritten.
    drive_out_dir = drive_cache / "runs_b2/benchmark" / f"{run_name}_{os.environ['B2_ATTEMPT_ID']}"
    verification: dict[str, Any] = {
        "attempt_id": os.environ["B2_ATTEMPT_ID"],
        "run_name": run_name,
        "src_tar_sha256": os.environ["B2_SRC_TAR_SHA256"],
        "config_sha256": _sha256_file(repo_dir / config_rel),
        "reference_tar_sha256": os.environ["B2_REFERENCE_TAR_SHA256"],
        "run_status": "FAILED",
        "all_final_artifacts_verified": False,
        "valid_for_selection": False,
        "drive_sync_verified": False,
        "errors": [],
    }

    try:
        os.chdir(repo_dir)
        sys.path.insert(0, str(repo_dir / "src"))
        env = {**os.environ, "PYTHONPATH": f"{repo_dir / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
        packages = ["mujoco", "peft", "accelerate", "safetensors", "pyyaml", "timm", "einops", "pytest"]
        run_cmd_with_watchdog(
            [sys.executable, "-m", "pip", "install", "-q", *packages],
            env=env,
            work_deadline=work_deadline,
            stage_timeout_s=240,
        )

        from embodied_rl.b1.dataset import get_dataset_dir
        from embodied_rl.b2.prompts import load_b2_config

        b2_cfg, ds_cfg = load_b2_config(config_rel)
        # nvidia-smi instead of torch: a CUDA context in this process would use GPU memory during the measurement.
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=20
        ).strip()
        if not match_exact_gpu_model(b2_cfg["budget"]["required_gpu"], gpu_name):
            raise RuntimeError(f"Expected GPU {b2_cfg['budget']['required_gpu']}, got {gpu_name}")

        reference_py = out_dir / "reference_train.py"
        extract_reference_train_py(
            Path(os.environ["B2_REFERENCE_TAR"]), os.environ["B2_REFERENCE_TAR_SHA256"], reference_py
        )
        trained_checkpoint = out_dir / "trained_checkpoint"
        copy_trained_checkpoint(drive_cache / TRAINED_CHECKPOINT_ON_DRIVE, trained_checkpoint)
        # Small FP32 models on this GPU: proves the mask and the positions with the installed library versions.
        run_cmd_with_watchdog(
            [sys.executable, "-m", "pytest", "-q", "tests/test_b2_policy.py", "-k", "shared_visual_prefix and cuda"],
            env=env,
            work_deadline=work_deadline,
            stage_timeout_s=120,
        )
        ds_dir = get_dataset_dir(ds_cfg)
        restore_dataset_from_drive(
            drive_cache / "data_b1" / ds_dir.name, ds_dir, splits=("train",), clip_mode=b2_cfg["training"]["clip_mode"]
        )
        run_cmd_with_watchdog(
            [
                sys.executable,
                "scripts/benchmark_b2_throughput.py",
                "--config",
                config_rel,
                "--reference-train-py",
                str(reference_py),
                "--trained-checkpoint",
                str(trained_checkpoint),
                "--out-json",
                str(out_dir / REPORT_NAME),
            ],
            env=env,
            work_deadline=work_deadline,
        )
        verification["run_status"] = "COMPLETED"
    except Exception as exc:
        verification["run_status"] = "TIMEOUT" if isinstance(exc, TimeoutError) else "FAILED"
        verification["errors"].append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    # A partial report is still useful: it holds every variant that finished.
    report_path = out_dir / REPORT_NAME
    if report_path.exists():
        _copy_atomic_verified(report_path, drive_out_dir / REPORT_NAME)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        verification["all_final_artifacts_verified"] = report["complete"]
        verification["valid_for_selection"] = report["valid_for_selection"]
    verification["drive_sync_verified"] = True
    verification["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    verification_path = out_dir / "job_verification.json"
    verification_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    _copy_atomic_verified(verification_path, drive_out_dir / verification_path.name)
    return 0 if verification["run_status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
