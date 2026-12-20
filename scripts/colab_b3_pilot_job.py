"""Colab L4 runner for the Gate B3 pilot: install, test, get the data and features, Control 1, train, verify, copy to Drive.

Every attempt has its own Drive folder `runs_b3/pilot/<run name>_<attempt id>`. Existing files of other attempts are
never overwritten. `scripts/gate_b3_train.py` does the actual work; this file only orders and guards the stages.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_b2_train_job import (  # noqa: E402
    _copy_atomic_verified,
    _sha256_file,
    compute_safe_runtime_cap_s,
    run_cmd_with_watchdog,
)

TRAINER = "scripts/gate_b3_train.py"
SPLITS = ("train", "val")  # The blind test split never comes to Colab.
TOKEN_SET = "plus_strip_12x3"
DATA_TAR_NAME = "splits_train_val.tar"
PACKAGES = ("mujoco", "peft", "accelerate", "safetensors", "pyyaml", "timm", "einops", "pytest")
REQUIRED_FILES = (
    "smoke_report.json",
    "run_meta.json",
    "metrics.jsonl",
    "report.json",
    "verification.json",
    "predictions_official.jsonl",
    "checkpoints/latest.json",
)
DETERMINISM_MIN_SECONDS = 300
SYNC_ATTEMPTS = 3


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def install_packages(env: dict[str, str], work_deadline: float) -> None:
    command = [sys.executable, "-m", "pip", "install", "-q", *PACKAGES]
    run_cmd_with_watchdog(command, env=env, work_deadline=work_deadline, stage_timeout_s=240)


def read_gpu_name() -> str:
    """nvidia-smi instead of torch: a CUDA context in this process would use GPU memory during the training."""
    command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    return subprocess.check_output(command, text=True, timeout=20).strip()


def run_project_tests(env: dict[str, str], work_deadline: float) -> None:
    """The second command checks the shared video prefix on this GPU, in FP32 and BF16."""
    for arguments in (
        ["tests/test_b3_policy.py"],
        ["tests/test_b2_policy.py", "-k", "shared_visual_prefix and cuda"],
    ):
        command = [sys.executable, "-m", "pytest", "-q", *arguments]
        run_cmd_with_watchdog(command, env=env, work_deadline=work_deadline, stage_timeout_s=400)


def unpack_dataset(data_tar: Path, expected_sha256: str, dataset_dir: Path) -> None:
    actual = _sha256_file(data_tar)
    if actual != expected_sha256:
        raise RuntimeError(f"Dataset archive SHA-256 mismatch: actual={actual}, expected={expected_sha256}")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(data_tar, "r:") as tf:
        tf.extractall(dataset_dir, filter="data")
    found = sorted(path.name for path in (dataset_dir / "splits").iterdir())
    if found != sorted(SPLITS):
        raise RuntimeError(f"Expected only the splits {SPLITS}, found {found}")


def copy_folder_verified(source: Path, target: Path) -> None:
    """Small files first, so the reports are safe before the checkpoints."""
    files = [path for path in source.rglob("*") if path.is_file() and not path.name.startswith(".")]
    for path in sorted(files, key=lambda p: (p.stat().st_size, str(p))):
        _copy_atomic_verified(path, target / path.relative_to(source))


def restore_features(drive_features: Path, local_features: Path) -> list[str]:
    """Copy the features that an earlier attempt left on Drive. Returns the splits that were found."""
    restored = []
    for split in SPLITS:
        name = f"{split}_{TOKEN_SET}"
        if (drive_features / name / "index.json").exists():
            copy_folder_verified(drive_features / name, local_features / name)
            restored.append(split)
    return restored


def publish_features(local_features: Path, drive_features: Path, attempt_id: str) -> None:
    """Keep new features on Drive for later attempts. A folder appears there only when it is complete."""
    for split in SPLITS:
        name = f"{split}_{TOKEN_SET}"
        if not (drive_features / name).exists():
            unfinished = drive_features / f".{name}_{attempt_id}"
            copy_folder_verified(local_features / name, unfinished)
            unfinished.rename(drive_features / name)


def restore_attempt(old_dir: Path, local_run_dir: Path, current: dict[str, Any]) -> bool:
    """Put the last checkpoint of an earlier attempt back. Returns whether its Control 1 still counts."""
    if not (old_dir / "mirror/checkpoints/latest.json").exists():
        raise FileNotFoundError(f"No saved checkpoint to continue from in {old_dir / 'mirror'}")
    copy_folder_verified(old_dir / "mirror", local_run_dir)
    old_smoke, old_job = old_dir / "smoke_report.json", old_dir / "job_verification.json"
    if not (old_smoke.exists() and old_job.exists()):
        return False
    old = read_json(old_job)
    same_code = all(old[key] == current[key] for key in ("src_tar_sha256", "config_sha256"))
    if not (same_code and read_json(old_smoke)["passed"] is True):
        return False
    _copy_atomic_verified(old_smoke, local_run_dir / old_smoke.name)
    return True


def status_after_failure(failed_stage: str, local_run_dir: Path) -> str:
    if failed_stage == "smoke":
        return "SMOKE_FAILED"
    if failed_stage == "verify":
        return "INVALID_RUN"
    if failed_stage == "train":
        report = local_run_dir / "report.json"
        return "INVALID_RUN" if report.exists() and not read_json(report)["valid"] else "TRAIN_FAILED"
    return "STARTUP_FAILED"


def main() -> int:
    t0 = time.monotonic()
    repo_dir = Path(os.environ["B3_REPO_DIR"])
    drive_cache = Path(os.environ["B3_DRIVE_CACHE"])
    config = os.environ["B3_CONFIG"]
    run_name = os.environ["B3_RUN_NAME"]
    attempt_id = os.environ["B3_ATTEMPT_ID"]
    resume_attempt_id = os.environ.get("B3_RESUME_ATTEMPT_ID", "")
    max_runtime_s = int(os.environ["B3_MAX_RUNTIME_S"])
    work_deadline = t0 + max_runtime_s - int(os.environ["B3_SHUTDOWN_MARGIN_S"])

    local_run_dir = repo_dir / "runs/b3/pilot" / run_name
    local_run_dir.mkdir(parents=True, exist_ok=True)
    drive_run_dir = drive_cache / "runs_b3/pilot" / f"{run_name}_{attempt_id}"
    drive_run_dir.mkdir(parents=True, exist_ok=False)  # An attempt id is used once.
    verification: dict[str, Any] = {
        "attempt_id": attempt_id,
        "run_name": run_name,
        "resumed_from_attempt_id": resume_attempt_id or None,
        "src_tar_sha256": os.environ["B3_SRC_TAR_SHA256"],
        "data_tar_sha256": os.environ["B3_DATA_TAR_SHA256"],
        "config_sha256": _sha256_file(repo_dir / config),
        "run_status": "RUNNING",
        "stages": {},
        "errors": [],
        "warnings": [],
        "missing_files": list(REQUIRED_FILES),
        "all_final_artifacts_verified": False,
        "drive_sync_verified": False,
    }

    def save_verification() -> None:
        path = local_run_dir / "job_verification.json"
        path.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
        _copy_atomic_verified(path, drive_run_dir / path.name)

    current_stage = "startup"

    @contextmanager
    def stage(name: str) -> Iterator[None]:
        nonlocal current_stage
        current_stage = name
        started = time.monotonic()
        result = {"completed": False, "seconds": 0.0}
        verification["stages"][name] = result
        print(f"[b3-job] stage {name}", flush=True)
        try:
            yield
            result["completed"] = True
        finally:
            result["seconds"] = round(time.monotonic() - started, 1)

    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_dir / 'src'}:{os.environ.get('PYTHONPATH', '')}",
    }
    if sys.platform.startswith("linux"):
        env["MUJOCO_GL"] = "egl"  # The tests render a small dataset, and Colab has no screen.

    def trainer(command: str, *arguments: str, timeout_s: float | None = None) -> None:
        run_cmd_with_watchdog(
            [sys.executable, TRAINER, command, *arguments],
            env=env,
            work_deadline=work_deadline,
            stage_timeout_s=timeout_s,
        )

    run_arguments = ("--config", config, "--run-dir", str(local_run_dir))
    try:
        # A runtime that disappears leaves this file behind. A later attempt needs the hashes in it to continue.
        save_verification()
        os.chdir(repo_dir)
        with stage("install"):
            install_packages(env, work_deadline)

        import yaml

        run_cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        with stage("budget_guard"):
            budget = compute_safe_runtime_cap_s(
                run_cfg, gpu_name=read_gpu_name(), requested_total_runtime_s=max_runtime_s
            )
            verification["budget"] = budget
            work_deadline = min(work_deadline, t0 + budget["effective_work_runtime_s"])
        with stage("tests"):
            run_project_tests(env, work_deadline)

        dataset_hash = run_cfg["expected_dataset_hash"]
        local_data = repo_dir / "data/b3" / dataset_hash
        drive_data = drive_cache / "data_b3" / dataset_hash
        with stage("dataset"):
            unpack_dataset(drive_data / DATA_TAR_NAME, verification["data_tar_sha256"], local_data)
        with stage("features"):
            verification["features_from_drive"] = restore_features(drive_data / "features", local_data / "features")
            trainer("encode", "--split", *SPLITS, "--device", "cuda", "--batch-size", "8")  # Skips valid splits.
            try:
                publish_features(local_data / "features", drive_data / "features", attempt_id)
            except (OSError, RuntimeError) as exc:  # Only later attempts need this copy.
                verification["warnings"].append(f"The features were not kept on Drive: {exc}")

        smoke_counts = False
        if resume_attempt_id:
            with stage("restore_attempt"):
                old_dir = drive_run_dir.with_name(f"{run_name}_{resume_attempt_id}")
                smoke_counts = restore_attempt(old_dir, local_run_dir, verification)
        verification["smoke_reused"] = smoke_counts
        if not smoke_counts:
            with stage("smoke"):
                trainer("smoke", *run_arguments)
        _copy_atomic_verified(local_run_dir / "smoke_report.json", drive_run_dir / "smoke_report.json")
        with stage("train"):
            trainer("train", *run_arguments, "--mirror-dir", str(drive_run_dir / "mirror"))
        with stage("verify"):
            trainer("verify", *run_arguments)
        verification["run_status"] = "COMPLETED"
    except Exception as exc:
        timed_out = isinstance(exc, TimeoutError)
        verification["run_status"] = "TIMEOUT" if timed_out else status_after_failure(current_stage, local_run_dir)
        verification["errors"].append(f"{current_stage}: {type(exc).__name__}: {exc}")
        traceback.print_exc()

    def copy_results() -> bool:
        """Copy everything to Drive. Returns False when that keeps failing."""
        for attempt in range(1, SYNC_ATTEMPTS + 1):
            try:
                copy_folder_verified(local_run_dir, drive_run_dir)
                return True
            except (OSError, RuntimeError) as exc:
                print(f"[b3-job] copy to Drive {attempt}/{SYNC_ATTEMPTS} failed: {exc}", flush=True)
                last_error = f"copy to Drive: {type(exc).__name__}: {exc}"
                time.sleep(attempt)
        verification["errors"].append(last_error)
        return False

    copied = copy_results()
    if copied and verification["run_status"] == "COMPLETED":
        # An extra measurement for the six later runs. The results above are already safe.
        if work_deadline - time.monotonic() >= DETERMINISM_MIN_SECONDS:
            try:
                with stage("determinism"):
                    trainer("determinism", *run_arguments)
            except Exception as exc:
                verification["warnings"].append(f"determinism: {type(exc).__name__}: {exc}")
            copied = copy_results()
        else:
            verification["warnings"].append("determinism: skipped, not enough time left")

    verification["missing_files"] = [name for name in REQUIRED_FILES if not (drive_run_dir / name).exists()]
    if not copied:
        verification["run_status"] = "SYNC_FAILED"
    elif verification["run_status"] == "COMPLETED" and verification["missing_files"]:
        verification["run_status"] = "INVALID_RUN"
        verification["errors"].append(f"Missing result files: {verification['missing_files']}")
    verification["all_final_artifacts_verified"] = copied and not verification["missing_files"]
    verification["drive_sync_verified"] = copied
    verification["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    save_verification()
    print(f"[b3-job] {verification['run_status']} after {verification['elapsed_seconds']} s", flush=True)
    return 0 if verification["run_status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
