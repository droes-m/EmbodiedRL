"""Colab L4 runner for Qwen3.5 (B3.3 and the start of B3.4): test, get the data, run the commands, copy to Drive.

Every command runs, also when an earlier one fails, unless it `requires` that one. Results are copied after each of them. Every attempt has its
own Drive folder `runs_b3/qwen35/<run name>_<attempt id>`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
import sys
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
from colab_b3_pilot_job import (  # noqa: E402
    DATA_TAR_NAME,
    SPLITS,
    copy_folder_verified,
    install_packages,
    read_gpu_name,
    restore_features,
    unpack_dataset,
)

QUESTIONS_MAX_SECONDS = 1800  # Leaves time for the second measurement.


@dataclass(frozen=True)
class Command:
    script: str
    files: tuple[str, ...]  # What it must leave in the output folder.
    max_seconds: float | None = None
    subcommand: str | None = None  # The first argument of the script, if it has several tasks.
    # When this command is in the same job: runs only if it and the copy of its results succeeded. A job without it
    # runs this command alone, on a decision recorded in its config (B3.4-1 after Astra's review of the diagnosis).
    requires: str | None = None
    mirror: bool = False  # The script copies its results to Drive itself while it runs.


COMMANDS = {
    "questions": Command(
        "scripts/gate_b3_qwen35.py", ("questions.json", "answers_direct.jsonl", "answers_instruction.jsonl", "answers_motion.jsonl"),
        QUESTIONS_MAX_SECONDS, "questions",
    ),  # fmt: skip
    "vision": Command("scripts/gate_b3_qwen35.py", ("vision.json",), subcommand="vision"),  # Also needs V-JEPA features.
    # B3.3b: four phrasings of the same questions, without the motion question.
    "prompts": Command(
        "scripts/gate_b3_qwen35.py",
        ("questions.json", *(f"answers_{p}.jsonl" for p in ("scene_instruction", "instruction", "target", "direct"))),
        subcommand="questions",
    ),
    "diagnose": Command("scripts/diagnose_b3_qwen35.py", ("diagnose.json",)),
    "kernels": Command("scripts/kernels_b3_qwen35.py", ("kernels.json",)),
    "b3_4_kernels": Command("scripts/b3_4_kernels.py", ("b3_4_kernels.json",)),
    "b3_4_overfit": Command("scripts/b3_4_overfit.py", ("overfit.json",), requires="b3_4_kernels", mirror=True),
    # Writes its summary also when the torch reference fails; then the job fails as well.
    "b3_4_diagnose": Command("scripts/b3_4_diagnose.py", ("b3_4_diagnose.json", "diagnose_fla.json", "trained.pt")),
}


def main() -> int:
    import yaml

    t0 = time.monotonic()
    repo_dir, drive_cache = Path(os.environ["B3_REPO_DIR"]), Path(os.environ["B3_DRIVE_CACHE"])
    config, run_name, attempt_id = os.environ["B3_CONFIG"], os.environ["B3_RUN_NAME"], os.environ["B3_ATTEMPT_ID"]
    os.chdir(repo_dir)
    run_cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    max_runtime_s = int(os.environ["B3_MAX_RUNTIME_S"])
    work_deadline = t0 + max_runtime_s - int(os.environ["B3_SHUTDOWN_MARGIN_S"])
    local_dir = repo_dir / "runs/b3/qwen35" / run_name
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = drive_cache / "runs_b3/qwen35" / f"{run_name}_{attempt_id}"
    drive_dir.mkdir(parents=True, exist_ok=False)  # An attempt id is used once.
    verification: dict[str, Any] = {
        "attempt_id": attempt_id,
        "run_name": run_name,
        "src_tar_sha256": os.environ["B3_SRC_TAR_SHA256"],
        "data_tar_sha256": os.environ["B3_DATA_TAR_SHA256"],
        "config_sha256": _sha256_file(Path(config)),
        "run_status": "RUNNING",
        "stages": {},
        "errors": [],
    }
    env = {**os.environ, "PYTHONPATH": f"{repo_dir / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    if sys.platform.startswith("linux"):
        env["MUJOCO_GL"] = "egl"  # Importing the simulator needs this without a screen.

    def save_verification() -> None:
        path = local_dir / "job_verification.json"
        path.write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
        _copy_atomic_verified(path, drive_dir / path.name)

    def run(*command: str, timeout_s: float | None = None) -> None:
        run_cmd_with_watchdog([sys.executable, *command], env=env, work_deadline=work_deadline, stage_timeout_s=timeout_s)

    def install() -> None:
        install_packages(env, work_deadline)
        version = run_cfg["model"].get("transformers_version")
        if version is not None:  # It decides how the video is put into the prompt.
            run("-m", "pip", "install", "-q", f"transformers=={version}", timeout_s=240)
        if run_cfg.get("extra_packages"):
            run("-m", "pip", "install", "-q", *run_cfg["extra_packages"], timeout_s=300)

    def check_budget() -> None:
        nonlocal work_deadline
        budget = compute_safe_runtime_cap_s(run_cfg, gpu_name=read_gpu_name(), requested_total_runtime_s=max_runtime_s)
        verification["budget"] = budget
        work_deadline = min(work_deadline, t0 + budget["effective_work_runtime_s"])

    local_data = repo_dir / "data/b3" / run_cfg["expected_dataset_hash"]
    drive_data = drive_cache / "data_b3" / run_cfg["expected_dataset_hash"]

    def get_features() -> None:
        if restore_features(drive_data / "features", local_data / "features") != list(SPLITS):
            raise FileNotFoundError("The V-JEPA features of the pilot are not complete on Drive.")

    def run_stage(name: str, action: Any) -> bool:
        print(f"[b3-job] stage {name}", flush=True)
        started = time.monotonic()
        try:
            action()
            completed = True
        except Exception as exc:
            completed = False
            verification["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        verification["stages"][name] = {"completed": completed, "seconds": round(time.monotonic() - started, 1)}
        return completed

    save_verification()
    preparation = {
        "install": install,
        "budget_guard": check_budget,
        "tests": lambda: run("-m", "pytest", "-q", *run_cfg.get("test_files", ["tests/test_b3_qwen35.py"]), timeout_s=400),
        "dataset": lambda: unpack_dataset(drive_data / DATA_TAR_NAME, verification["data_tar_sha256"], local_data),
    }
    ready = all(run_stage(name, action) for name, action in preparation.items())  # Stops at the first failure.
    # Without a list in the config: both measurements. The questions go first: they do not need the V-JEPA features.
    names = run_cfg.get("job_commands", ["questions", "vision"])
    if ready:
        arguments = ("--config", config, "--out-dir", str(local_dir))
        succeeded: dict[str, bool] = {}
        for name in names:
            command = COMMANDS[name]
            if command.requires in names and not succeeded.get(command.requires, False):
                verification["errors"].append(f"{name}: not started, because {command.requires} did not succeed.")
                verification["stages"][name] = {"completed": False, "skipped": True, "seconds": 0.0}
                continue
            if name == "vision" and not run_stage("features", get_features):
                continue
            own = (command.subcommand,) if command.subcommand else ()
            mirror = ("--mirror-dir", str(drive_dir)) if command.mirror else ()

            limit = run_cfg.get("stage_max_seconds", {}).get(name, command.max_seconds)
            ran = run_stage(name, lambda c=command, o=own, m=mirror, t=limit: run(c.script, *o, *arguments, *m, timeout_s=t))
            copied = run_stage(f"copy_{name}", lambda: copy_folder_verified(local_dir, drive_dir))
            succeeded[name] = ran and copied

    missing = [file for name in names for file in COMMANDS[name].files if not (drive_dir / file).exists()]
    verification["missing_files"] = missing
    completed = ready and not missing and not verification["errors"]
    verification["run_status"] = "COMPLETED" if completed else "FAILED"
    verification["all_final_artifacts_verified"] = verification["drive_sync_verified"] = completed
    verification["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    save_verification()
    print(f"[b3-job] {verification['run_status']} after {verification['elapsed_seconds']} s", flush=True)
    return 0 if completed else 1


if __name__ == "__main__":
    sys.exit(main())
