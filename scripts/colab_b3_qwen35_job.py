"""Colab L4 runner for Qwen3.5 (B3.3 and the start of B3.4): test, get the data, run the commands, copy to Drive.

Every command runs, also when an earlier one fails, unless it `requires` that one. Results are copied after each of them. Every attempt has its
own Drive folder `runs_b3/qwen35/<run name>_<attempt id>`.

With `B3_RESUME_ATTEMPT_ID`, the results and checkpoints of that earlier attempt are copied back first, and its runtime
counts against the budget of this one (B3.4-2B).
"""

from __future__ import annotations

import json
import os
import re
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
    source: bool = False  # It reads an earlier run on Drive: `source_run` of the config, under the Drive cache.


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
    # B3.4-2B. Continues from the checkpoint of an earlier attempt when it was copied back.
    "b3_4_pilot": Command("scripts/b3_4_pilot.py", ("report.json", "curve.json", "updates.jsonl"), subcommand="train", mirror=True),
    "b3_4_pilot_verify": Command("scripts/b3_4_pilot.py", ("verification.json",), subcommand="verify", requires="b3_4_pilot"),
    # B3.4-2B-R, step 2: read out the checkpoint of the pilot. Its shards go to Drive while it runs.
    "b3_4_extract": Command("scripts/b3_4_extract.py", ("extract.json",), subcommand="extract", mirror=True, source=True),
    "b3_4_extract_verify": Command(
        "scripts/b3_4_extract.py", ("extract_verification.json",), subcommand="verify", requires="b3_4_extract"
    ),
}


ATTEMPT_FOLDER = re.compile(r"^(?P<run>.+)_(?P<attempt>\d+_[0-9a-f]{8})$")
NOTEBOOK_OVERHEAD_S = 300  # Drive mount, extraction and unassign happen outside the job's own clock.


def copy_run_verified(source: Path, target: Path, skip: tuple[str, ...] = ()) -> None:
    """Copy every file with a hash check, small files first and every `checkpoints/latest.json` last: a copy that stops
    halfway never names a checkpoint whose files are not all there (Astra's code review)."""
    files = [p for p in source.rglob("*") if p.is_file() and not p.name.startswith(".") and p.name not in skip]
    pointers = [p for p in files if p.name == "latest.json" and p.parent.name == "checkpoints"]
    for path in sorted((p for p in files if p not in pointers), key=lambda p: (p.stat().st_size, str(p))) + pointers:
        _copy_atomic_verified(path, target / path.relative_to(source))


def seconds_used_by_run(runs_dir: Path, run_name: str, current_attempt_id: str, unrecorded_seconds: float) -> dict[str, Any]:
    """What every other attempt of this run used, from its own files on Drive: the elapsed time of a job that finished
    (plus the notebook around it), else its last recorded runtime plus `unrecorded_seconds`, else `unrecorded_seconds`.
    All attempts count, also two that continued from the same checkpoint."""
    attempts = []
    for folder in sorted(runs_dir.glob(f"{run_name}_*")):
        match = ATTEMPT_FOLDER.match(folder.name)
        if not folder.is_dir() or match is None or match["run"] != run_name or match["attempt"] == current_attempt_id:
            continue
        job = folder / "job_verification.json"
        elapsed = json.loads(job.read_text(encoding="utf-8")).get("elapsed_seconds") if job.exists() else None
        runtime = folder / "runtime.json"
        if elapsed is not None:
            used, source = elapsed + NOTEBOOK_OVERHEAD_S, "finished job"
        elif runtime.exists():
            used = json.loads(runtime.read_text(encoding="utf-8"))["seconds_this_attempt"] + unrecorded_seconds
            source = "last recorded runtime + unrecorded"
        else:
            used, source = unrecorded_seconds, "unrecorded"
        attempts.append({"attempt_id": match["attempt"], "seconds": used, "from": source})
    return {"seconds": sum(a["seconds"] for a in attempts), "attempts": attempts}


def resume_budget(run_cfg: dict[str, Any], runs_dir: Path, run_name: str, resume_attempt_id: str, attempt_id: str) -> dict[str, Any]:
    """Before anything heavy: may this attempt continue `resume_attempt_id`, and how many seconds are left of the cap?"""
    old_dir = runs_dir / f"{run_name}_{resume_attempt_id}"
    for needed in ("checkpoints/latest.json", "runtime.json"):
        if not (old_dir / needed).exists():
            raise FileNotFoundError(f"Cannot continue {old_dir.name}: it has no {needed}.")
    used = seconds_used_by_run(runs_dir, run_name, attempt_id, run_cfg["resume"]["unrecorded_seconds"])
    budget = run_cfg["budget"]
    cap_seconds = budget["hard_max_cu"] / budget["estimated_cu_per_hour"][budget["required_gpu"]] * 3600
    if used["seconds"] >= cap_seconds:
        raise RuntimeError(f"Earlier attempts used the whole budget ({used['seconds']:.0f} of {cap_seconds:.0f} s).")
    return {"previous_seconds": used["seconds"], "seconds_left": cap_seconds - used["seconds"], "attempts": used["attempts"]}


def restore_attempt(old_dir: Path, local_dir: Path) -> None:
    """Copy the results and checkpoints of an earlier attempt back, the checkpoint pointer last."""
    copy_run_verified(old_dir, local_dir, skip=("job_verification.json",))


def budget_left(run_cfg: dict[str, Any], previous_seconds: float) -> dict[str, Any]:
    """The config with `hard_max_cu` lowered by what earlier attempts used: a resumed run never gets the full cap again."""
    budget = dict(run_cfg["budget"])
    budget["hard_max_cu"] = budget["hard_max_cu"] - previous_seconds / 3600 * budget["estimated_cu_per_hour"][budget["required_gpu"]]
    if budget["hard_max_cu"] <= 0:
        raise RuntimeError(f"Earlier attempts used the whole budget ({previous_seconds:.0f} s).")
    return {**run_cfg, "budget": budget}


def main() -> int:
    import yaml

    t0 = time.monotonic()
    repo_dir, drive_cache = Path(os.environ["B3_REPO_DIR"]), Path(os.environ["B3_DRIVE_CACHE"])
    config, run_name, attempt_id = os.environ["B3_CONFIG"], os.environ["B3_RUN_NAME"], os.environ["B3_ATTEMPT_ID"]
    os.chdir(repo_dir)
    run_cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    max_runtime_s = int(os.environ["B3_MAX_RUNTIME_S"])
    resume_attempt_id = os.environ.get("B3_RESUME_ATTEMPT_ID", "")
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
        "resumed_from_attempt_id": resume_attempt_id or None,
        "previous_seconds": 0.0,
        "run_status": "RUNNING",
        "stages": {},
        "errors": [],
    }
    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_dir / 'src'}:{os.environ.get('PYTHONPATH', '')}",
        "B3_JOB_STARTED_UNIX": str(time.time() - (time.monotonic() - t0)),
    }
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

    def restore() -> None:
        restore_attempt(drive_dir.with_name(f"{run_name}_{resume_attempt_id}"), local_dir)

    def check_budget() -> None:
        """First of all, so a resumed attempt without budget stops before installing or copying anything."""
        nonlocal work_deadline
        if resume_attempt_id:
            found = resume_budget(run_cfg, drive_dir.parent, run_name, resume_attempt_id, attempt_id)
            verification["previous_seconds"], verification["earlier_attempts"] = found["previous_seconds"], found["attempts"]
            env["B3_PREVIOUS_SECONDS"] = str(found["previous_seconds"])
        left = budget_left(run_cfg, float(verification["previous_seconds"]))
        budget = compute_safe_runtime_cap_s(left, gpu_name=read_gpu_name(), requested_total_runtime_s=max_runtime_s)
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
        "budget_guard": check_budget,
        **({"restore_attempt": restore} if resume_attempt_id else {}),
        "install": install,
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
            if command.source:
                mirror += ("--source-dir", str(drive_cache / run_cfg["source_run"]))

            limit = run_cfg.get("stage_max_seconds", {}).get(name, command.max_seconds)
            ran = run_stage(name, lambda c=command, o=own, m=mirror, t=limit: run(c.script, *o, *arguments, *m, timeout_s=t))
            copied = run_stage(f"copy_{name}", lambda: copy_run_verified(local_dir, drive_dir))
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
