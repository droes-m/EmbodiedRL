"""Gate B3 Colab job: order of the stages, what may be reused and what must be refused. The trainer is a fake."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path("scripts").resolve()))

import colab_b3_pilot_job as job  # noqa: E402
import pack_b3_pilot  # noqa: E402

DATASET_HASH = "d69d94dc2556"
RUN = "b3_test"
CONFIG = "configs/pilot.yaml"

# Follows the command line contract of scripts/gate_b3_train.py. FAIL_AT names the command that goes wrong.
FAKE_TRAINER = '''
import argparse, json, os, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("command")
for name in ("--config", "--run-dir", "--mirror-dir", "--device", "--batch-size"):
    ap.add_argument(name)
ap.add_argument("--split", nargs="+")
args = ap.parse_args()
fail_at = os.environ.get("FAIL_AT", "")
with open("calls.txt", "a") as file:
    file.write(args.command + "\\n")

def save(folder, name, content):
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))

if args.command == "encode":
    for split in args.split:
        folder = Path("data/b3/d69d94dc2556/features") / f"{split}_plus_strip_12x3"
        if not (folder / "index.json").exists():
            save(folder, "features.npy", f"features of {split}")
            save(folder, "index.json", {"encoded": True})
elif args.command == "smoke":
    save(args.run_dir, "smoke_report.json", {"passed": fail_at != "smoke", "failed_checks": []})
elif args.command == "train":
    latest = Path(args.run_dir) / "checkpoints/latest.json"
    start = json.loads(latest.read_text())["update"] if latest.exists() else 0
    for folder in (args.run_dir, args.mirror_dir):
        save(folder, f"checkpoints/gen_{start + 300:04d}/weights.pt", start + 300)
        save(folder, "checkpoints/latest.json", {"update": start + 300})
    if fail_at == "train":
        sys.exit(1)
    save(args.run_dir, "report.json", {"valid": fail_at != "invalid", "invalid_reasons": []})
    for name in ("run_meta.json", "metrics.jsonl", "predictions_official.jsonl"):
        save(args.run_dir, name, {})
    sys.exit(fail_at == "invalid")
elif args.command == "verify":
    save(args.run_dir, "verification.json", {"valid": fail_at != "verify", "errors": []})
else:
    save(args.run_dir, "determinism.json", {})
sys.exit(args.command == fail_at)
'''


class Rig:
    """A small repository and a small Drive folder."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root, self.monkeypatch = root, monkeypatch
        self.repo, self.drive = root / "repo", root / "drive"
        self.data_tar = self.drive / "data_b3" / DATASET_HASH / job.DATA_TAR_NAME
        dataset, labels = root / "dataset", {}
        for split in ("train", "val", "test"):
            (dataset / "splits" / split / "clips").mkdir(parents=True)
            for name in ("labels.jsonl", "manifest.jsonl"):
                (dataset / "splits" / split / name).write_text(split)
            np.savez(dataset / "splits" / split / "clips/a.npz", frames=np.zeros(2))
            labels[split] = job._sha256_file(dataset / "splits" / split / "labels.jsonl")
        self.data_sha256 = str(pack_b3_pilot.pack_dataset(dataset, labels, self.data_tar)["sha256"])
        self.dataset, self.labels = dataset, labels

    def run(self, attempt_id: str, *, fail_at: str = "", resume: str = "", src: str = "source-1", **changes) -> dict:
        """Run the job in a fresh repository, like a new Colab runtime. Returns its verification on Drive."""
        self.repo = self.root / f"repo_{attempt_id}"
        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / "configs").mkdir()
        (self.repo / "scripts/gate_b3_train.py").write_text(FAKE_TRAINER)
        budget = "{required_gpu: L4, estimated_cu_per_hour: {L4: 2.75}, hard_max_cu: 5.5, max_runtime_s: 7200}"
        (self.repo / CONFIG).write_text(f"expected_dataset_hash: {DATASET_HASH}\nbudget: {budget}\n")
        values = {
            "B3_REPO_DIR": self.repo,
            "B3_DRIVE_CACHE": self.drive,
            "B3_CONFIG": CONFIG,
            "B3_RUN_NAME": RUN,
            "B3_ATTEMPT_ID": attempt_id,
            "B3_RESUME_ATTEMPT_ID": resume,
            "B3_SRC_TAR_SHA256": src,
            "B3_DATA_TAR_SHA256": self.data_sha256,
            "B3_MAX_RUNTIME_S": 7000,
            "B3_SHUTDOWN_MARGIN_S": 300,
            "FAIL_AT": fail_at,
            **changes,
        }
        for name, value in values.items():
            self.monkeypatch.setenv(name, str(value))
        code = job.main()
        result = json.loads((self.attempt(attempt_id) / "job_verification.json").read_text())
        assert (code == 0) == (result["run_status"] == "COMPLETED")
        return result

    def attempt(self, attempt_id: str) -> Path:
        return self.drive / "runs_b3/pilot" / f"{RUN}_{attempt_id}"

    def calls(self) -> list[str]:
        path = self.repo / "calls.txt"
        return path.read_text().split() if path.exists() else []


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    monkeypatch.chdir(tmp_path)  # The job changes the working folder; this restores it afterwards.
    monkeypatch.setattr(job, "install_packages", lambda env, work_deadline: None)
    monkeypatch.setattr(job, "run_project_tests", lambda env, work_deadline: None)
    monkeypatch.setattr(job, "read_gpu_name", lambda: "NVIDIA L4")
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    return Rig(tmp_path, monkeypatch)


def test_a_good_run_saves_everything_and_keeps_the_features(rig: Rig) -> None:
    result = rig.run("one")
    assert result["run_status"] == "COMPLETED" and not result["errors"] and not result["warnings"]
    assert result["all_final_artifacts_verified"] and result["drive_sync_verified"]
    assert rig.calls() == ["encode", "smoke", "train", "verify", "determinism"]
    assert all((rig.attempt("one") / name).exists() for name in (*job.REQUIRED_FILES, "determinism.json"))
    assert all(stage["completed"] for stage in result["stages"].values())

    again = rig.run("two")
    assert result["features_from_drive"] == [] and again["features_from_drive"] == ["train", "val"]
    features = rig.drive / "data_b3" / DATASET_HASH / "features"
    assert sorted(path.name for path in features.iterdir()) == ["train_plus_strip_12x3", "val_plus_strip_12x3"]


@pytest.mark.parametrize(
    ("fail_at", "status", "last_call"),
    [
        ("encode", "STARTUP_FAILED", "encode"),
        ("smoke", "SMOKE_FAILED", "smoke"),
        ("train", "TRAIN_FAILED", "train"),
        ("invalid", "INVALID_RUN", "train"),
        ("verify", "INVALID_RUN", "verify"),
    ],
)
def test_a_failure_stops_the_job_and_still_saves_the_reports(
    rig: Rig, fail_at: str, status: str, last_call: str
) -> None:
    result = rig.run("one", fail_at=fail_at)
    assert result["run_status"] == status and result["errors"] and rig.calls()[-1] == last_call
    assert result["drive_sync_verified"] and bool(result["missing_files"]) == (fail_at != "verify")
    assert (rig.attempt("one") / "smoke_report.json").exists() == (fail_at != "encode")


def test_a_failed_determinism_measurement_does_not_spoil_the_run(rig: Rig) -> None:
    result = rig.run("one", fail_at="determinism")
    assert result["run_status"] == "COMPLETED" and "determinism" in result["warnings"][0]


def test_determinism_is_skipped_without_enough_time(rig: Rig) -> None:
    result = rig.run("one", B3_MAX_RUNTIME_S=500)
    assert result["run_status"] == "COMPLETED" and "determinism" not in rig.calls()
    assert "not enough time" in result["warnings"][0]


def test_wrong_gpu_or_changed_dataset_is_refused_before_any_work(rig: Rig) -> None:
    rig.monkeypatch.setattr(job, "read_gpu_name", lambda: "NVIDIA L40S")
    assert "GPU mismatch" in rig.run("one")["errors"][0]
    rig.monkeypatch.setattr(job, "read_gpu_name", lambda: "NVIDIA L4")
    with rig.data_tar.open("ab") as file:
        file.write(b"x")
    result = rig.run("two")
    assert result["run_status"] == "STARTUP_FAILED" and "SHA-256 mismatch" in result["errors"][0]
    assert rig.calls() == []


def test_a_cut_off_attempt_continues_and_keeps_its_own_folder(rig: Rig) -> None:
    rig.run("one", fail_at="train")
    before = {p: p.read_bytes() for p in rig.attempt("one").rglob("*") if p.is_file()}
    result = rig.run("two", resume="one")
    assert result["run_status"] == "COMPLETED" and result["smoke_reused"] and "smoke" not in rig.calls()
    assert json.loads((rig.attempt("two") / "checkpoints/latest.json").read_text()) == {"update": 600}
    assert before == {p: p.read_bytes() for p in rig.attempt("one").rglob("*") if p.is_file()}


def test_control_1_is_repeated_when_the_source_code_changed(rig: Rig) -> None:
    rig.run("one", fail_at="train")
    result = rig.run("two", resume="one", src="source-2")
    assert not result["smoke_reused"] and "smoke" in rig.calls()


def test_continuing_needs_a_saved_checkpoint(rig: Rig) -> None:
    rig.run("one", fail_at="smoke")
    result = rig.run("two", resume="one")
    assert result["run_status"] == "STARTUP_FAILED" and "No saved checkpoint" in result["errors"][0]
    assert "train" not in rig.calls()


def test_an_attempt_id_is_used_once(rig: Rig) -> None:
    rig.run("one")
    (rig.root / "repo_one").rename(rig.root / "repo_old")
    with pytest.raises(FileExistsError):
        rig.run("one")


def test_a_failing_drive_is_reported(rig: Rig) -> None:
    real_copy = job._copy_atomic_verified

    def copy(source: Path, target: Path) -> str:
        if target.name == "report.json":
            raise RuntimeError("Drive is full")
        return real_copy(source, target)

    rig.monkeypatch.setattr(job, "_copy_atomic_verified", copy)
    result = rig.run("one")
    assert result["run_status"] == "SYNC_FAILED" and "Drive is full" in result["errors"][0]


# --- Packing ------------------------------------------------------------------------------------------------------


def test_dataset_archive_is_reproducible_and_never_holds_the_blind_split(rig: Rig, tmp_path: Path) -> None:
    second = pack_b3_pilot.pack_dataset(rig.dataset, rig.labels, tmp_path / "second.tar")
    assert second["sha256"] == rig.data_sha256 and second["n_files"] == 6
    job.unpack_dataset(tmp_path / "second.tar", rig.data_sha256, tmp_path / "unpacked")
    assert sorted(p.name for p in (tmp_path / "unpacked/splits").iterdir()) == ["train", "val"]
    with pytest.raises(ValueError, match="registered"):
        pack_b3_pilot.pack_dataset(rig.dataset, {**rig.labels, "val": "other"}, tmp_path / "third.tar")


def test_packing_fills_in_both_hashes_again_and_again(tmp_path: Path) -> None:
    lines = ['EXPECTED_SRC_TAR_SHA256 = "TODO"\n', 'EXPECTED_DATA_TAR_SHA256 = "TODO"  # data\n']
    notebook = tmp_path / "pilot.ipynb"
    notebook.write_text(json.dumps({"cells": [{"source": lines}]}, indent=1))
    for source, data in (("a1", "b1"), ("a2", "b2")):
        pack_b3_pilot.write_hashes(notebook, src_sha256=source, data_sha256=data)
        filled = json.loads(notebook.read_text())["cells"][0]["source"]
        assert filled == [f'EXPECTED_SRC_TAR_SHA256 = "{source}"\n', f'EXPECTED_DATA_TAR_SHA256 = "{data}"  # data\n']
