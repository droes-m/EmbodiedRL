"""Local dry-run tests for `scripts/run_b1_colab_smoke.sh` using a mocked `google-colab-cli 0.8.1` binary.

Verifies without touching any real Colab session (0 CU):
  1. Exact CLI syntax: `new -s`, `upload -s`, `exec -s --timeout ... -f scripts/colab_b1_smoke_job.py`,
     `download -s`, `stop -s`, `usage`.
  2. Uploaded source tarball contains `scripts/colab_b1_smoke_job.py` and `configs/gate_b1.yaml`
     with clean repo-relative paths (no leading `./`).
  3. Failure path: when `exec` fails, cleanup STILL rescues reports via `download -s` and stops the VM via `stop -s`.
  4. Failed-stop guard: when `stop -s` fails twice, the script prints `[CU GUARD ERROR]` and exits 99.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import tarfile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_SH = REPO_ROOT / "scripts" / "run_b1_colab_smoke.sh"


@pytest.fixture(autouse=True)
def _isolate_local_account_file(monkeypatch) -> None:
    monkeypatch.setenv("EXPECTED_GOOGLE_EMAIL", "")


def _make_mock_colab(tmp_path: Path, *, fail_exec: bool = False, fail_stop: bool = False) -> tuple[Path, Path]:
    log_path = tmp_path / "mock_colab_calls.jsonl"
    # Pre-create a fake report tarball that `download` will copy
    fake_tar = tmp_path / "fake_reports.tar.gz"
    status_file = tmp_path / "status.json"
    status_file.write_text(json.dumps({"ok": not fail_exec, "mock": True}) + "\n", encoding="utf-8")
    with tarfile.open(fake_tar, "w:gz") as tf:
        tf.add(status_file, arcname="b1_smoke_reports/status.json")

    mock_bin = tmp_path / "mock_colab"
    mock_bin.write_text(
        f"""#!/usr/bin/env python3
import json, shutil, sys, tarfile
from pathlib import Path

args = sys.argv[1:]
log_p = Path({str(log_path)!r})
cmd = args[0] if args else ""
entry = {{"cmd": cmd, "args": args}}

if cmd == "upload":
    # Inspect uploaded tarball members right away
    local_src = Path(args[3])
    with tarfile.open(local_src, "r:gz") as tf:
        entry["tar_members_sample"] = tf.getnames()[:30]
        entry["has_job_script"] = "scripts/colab_b1_smoke_job.py" in tf.getnames()
        entry["has_config"] = "configs/gate_b1.yaml" in tf.getnames()
        entry["has_readme"] = "RESEARCH.md" in tf.getnames()

with log_p.open("a", encoding="utf-8") as f:
    f.write(json.dumps(entry) + "\\n")

if cmd == "new":
    print("[mock-colab] Session READY.")
    sys.exit(0)
if cmd == "upload":
    print("[mock-colab] Uploaded.")
    sys.exit(0)
if cmd == "exec":
    print("[mock-colab] Executing remote script...")
    if {fail_exec!r}:
        print("[mock-colab] Simulated remote error!", file=sys.stderr)
        sys.exit(1)
    print("[mock-colab] Exec OK.")
    sys.exit(0)
if cmd == "download":
    dst = Path(args[4])
    shutil.copyfile({str(fake_tar)!r}, dst)
    print("[mock-colab] Downloaded.")
    sys.exit(0)
if cmd == "stop":
    if {fail_stop!r}:
        print("[mock-colab] Simulated stop failure!", file=sys.stderr)
        sys.exit(1)
    print("[mock-colab] Session stopped.")
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 350.00 compute units\\nUsage rate: 0.00/hr")
    sys.exit(0)
print(f"[mock-colab] Unexpected command: {{args}}", file=sys.stderr)
sys.exit(2)
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)
    return mock_bin, log_path


def test_b1_colab_runner_mock_success_flow(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "fake-test-value")
    mock_bin, log_path = _make_mock_colab(tmp_path, fail_exec=False, fail_stop=False)
    out_dir = tmp_path / "b1_out"
    proc = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--probe-only",
            "--max-runtime",
            "600",
            "--session",
            "test_b1_ok",
            "--out-dir",
            str(out_dir),
            "--colab-bin",
            str(mock_bin),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    calls = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]
    cmds = [c["cmd"] for c in calls]
    assert cmds == ["new", "upload", "exec", "download", "stop", "usage"]

    # Verify exact google-colab-cli 0.8.1 flag shapes
    assert calls[0]["args"] == ["new", "-s", "test_b1_ok", "--gpu", "L4"]
    assert calls[1]["has_job_script"] is True and calls[1]["has_config"] is True
    assert calls[1]["has_readme"] is True
    exec_args = calls[2]["args"]
    assert "-s" in exec_args and "test_b1_ok" in exec_args
    assert "--timeout" in exec_args and "660" in exec_args
    assert "-f" in exec_args and "scripts/colab_b1_smoke_job.py" in exec_args
    assert "B1_RUN_SMOKE=0" in exec_args
    assert not any(a.startswith("HF_TOKEN=") for a in exec_args)
    # Colab CLI 0.8.1 prepends environment assignments to the remote Python source.
    job = REPO_ROOT / "scripts" / "colab_b1_smoke_job.py"
    compile("import os\nos.environ['B1_RUN_SMOKE'] = '0'\n" + job.read_text(), str(job), "exec")
    assert any("reverse_frames" in a for a in exec_args)
    assert calls[4]["args"] == ["stop", "-s", "test_b1_ok"]
    assert (out_dir / "b1_smoke_reports" / "status.json").exists()


def test_b1_colab_runner_mock_exec_failure_still_rescues_and_stops(tmp_path) -> None:
    mock_bin, log_path = _make_mock_colab(tmp_path, fail_exec=True, fail_stop=False)
    out_dir = tmp_path / "b1_fail"
    proc = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--probe-only",
            "--session",
            "test_b1_fail",
            "--out-dir",
            str(out_dir),
            "--colab-bin",
            str(mock_bin),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    calls = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]
    cmds = [c["cmd"] for c in calls]
    # Even when exec fails, cleanup MUST rescue reports and stop the VM!
    assert "download" in cmds
    assert "stop" in cmds
    assert (out_dir / "b1_smoke_reports" / "status.json").exists()


def test_b1_colab_runner_mock_stop_failure_is_loud(tmp_path) -> None:
    mock_bin, log_path = _make_mock_colab(tmp_path, fail_exec=False, fail_stop=True)
    out_dir = tmp_path / "b1_stop_fail"
    proc = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--probe-only",
            "--session",
            "test_b1_stopfail",
            "--out-dir",
            str(out_dir),
            "--colab-bin",
            str(mock_bin),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 99
    assert "CU GUARD ERROR" in proc.stderr
    calls = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]
    assert [c["cmd"] for c in calls].count("stop") == 2


def test_b1_failed_report_download_still_stops_and_fails(tmp_path) -> None:
    mock_bin, log_path = _make_mock_colab(tmp_path)
    (tmp_path / "fake_reports.tar.gz").unlink()
    proc = subprocess.run(
        [
            "bash",
            str(RUNNER_SH),
            "--probe-only",
            "--session",
            "test_b1_no_reports",
            "--out-dir",
            str(tmp_path / "out"),
            "--colab-bin",
            str(mock_bin),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    calls = [json.loads(line)["cmd"] for line in log_path.read_text().splitlines()]
    assert proc.returncode != 0
    assert "download" in calls and "stop" in calls
