"""Hardened Remote Colab L4 Job Runner for Gate B2.1 Direct Action Policy.

Implements ALL Astra P0.6–P0.10 operational and scientific safeguards:
  - P0.7: Installs dependencies BEFORE importing any `embodied_rl` or `yaml` project modules,
          with the entire startup & execution wrapped inside one top-level `try/finally`.
  - P0.8: Exact whole-token `NVIDIA L4` detection (rejects L40S/T4/A100 unless explicitly reconfigured),
          ONE global monotonic deadline (`total_max_runtime_s = 4800s` = `4500s` work + `300s` sync/shutdown
          margin; worst-case <= 3.67 CU < 5.0 CU hard cap), and a real subprocess-group watchdog
          (`start_new_session=True` + `os.killpg` + non-blocking stdout drain thread).
  - P0.9: Unique `attempt_id`, `src_tar_sha256`, `config_sha256`, structured `run_status`
          (`COMPLETED`, `SMOKE_FAILED`, `TRAIN_FAILED`, `TIMEOUT`, `STARTUP_FAILED`, `SYNC_FAILED`),
          structural Control 1 detection from `smoke_control1_report.json`, full final-artifact
          completeness check, bounded Drive-sync retries, and non-zero exit code on `SYNC_FAILED`.
  - P0.10: Generation-based checkpoint sync (`checkpoints/gen_NNNN/` + atomic `latest_verified.json`),
           with Drive-resume disabled by default (`B2_ALLOW_DRIVE_RESUME=0`) and strictly verified
           against `latest_verified.json` SHA-256 hashes if explicitly opted in.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from typing import Any
import uuid


REQUIRED_FINAL_FILES: tuple[str, ...] = (
    "gate_b2_summary.json",
    "predictions_val_final.jsonl",
    "predictions_val_primary.jsonl",
    "batch_parity_val_final.json",
    "cost.json",
    "metrics.jsonl",
    "data_binding_verify.json",
    "canonical_verify.json",
    "b2_train_reports.tar.gz",
    "ckpt_best/projector.pt",
    "ckpt_best/motor_tokens.pt",
    "ckpt_best/motor_encoder.pt",
    "ckpt_best/action_decoder.pt",
    "ckpt_best/audit.json",
)

REQUIRED_BASELINES: tuple[str, ...] = (
    "no_image_fixed",
    "enhanced_rgb_ridge",
    "rgb_mlp_scorer",
    "vjepa_ridge",
    "vjepa_mlp_probe",
    "vjepa_spatial_3x3_mlp",
)


def find_baseline_report_errors(
    baselines: dict[str, Any], *, val_root_ids: set[str], n_val_roots: int, n_pairs: int, seed: int
) -> list[str]:
    """Check all baselines before training, so a bad reference cannot surface after the GPU budget is spent."""
    errors: list[str] = []
    expected_meta = {"n_train_pairs": n_pairs, "train_split": "train", "eval_split": "val", "seed": seed}
    for key, expected in expected_meta.items():
        if baselines.get(key) != expected:
            errors.append(f"{key}={baselines.get(key)!r}, expected {expected!r}")
    if len(val_root_ids) != n_val_roots:
        errors.append(f"val labels hold {len(val_root_ids)} roots, expected {n_val_roots}")
    for name in REQUIRED_BASELINES:
        per_root = (baselines.get(name) or {}).get("per_root_success") or {}
        if set(per_root) != val_root_ids:
            errors.append(f"{name}: per_root_success covers {len(per_root)} roots and does not match the val root set")
        elif not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in per_root.values()):
            errors.append(f"{name}: per_root_success has values outside [0, 1]")
    return errors


def match_exact_gpu_model(required_gpu: str, gpu_name: str) -> bool:
    """Whole-token GPU match so 'L4' matches 'NVIDIA L4, 23034 MiB' but REJECTS 'NVIDIA L40S'."""
    req = str(required_gpu).strip()
    if not req:
        return True
    # Match exact token boundary around the model name (not followed by alphanumeric like L40/L40S)
    pattern = rf"(?<![A-Za-z0-9]){re.escape(req)}(?![A-Za-z0-9])"
    return bool(re.search(pattern, gpu_name, flags=re.IGNORECASE))


def compute_safe_runtime_cap_s(
    b2_cfg: dict[str, Any],
    *,
    gpu_name: str,
    requested_total_runtime_s: int | None = None,
) -> dict[str, Any]:
    """Compute enforceable total & work deadlines from hard CU cap, GPU burn rate, and shutdown margin (P0.8).

    `effective_total_runtime_s` INCLUDES `shutdown_margin_s` (e.g., 4800s total = 4500s work + 300s margin),
    so `worst_case_cu_including_margin = (effective_total_runtime_s / 3600) * rate <= hard_max_cu`.
    """
    bcfg = b2_cfg.get("budget", {})
    req_gpu = str(bcfg.get("required_gpu", "L4"))
    hard_max_cu = float(bcfg.get("hard_max_cu", 5.0))
    target_cu = float(bcfg.get("target_cu", 3.0))
    shutdown_margin_s = int(bcfg.get("shutdown_margin_s", 300))
    rates = bcfg.get("estimated_cu_per_hour", {"L4": 2.75, "A100": 6.00})
    cfg_total_s = int(bcfg.get("max_runtime_s", 4800))

    if not match_exact_gpu_model(req_gpu, gpu_name):
        raise RuntimeError(
            f"GPU mismatch! Gate B2.1 requires exact '{req_gpu}', got '{gpu_name}'. "
            f"No automatic GPU fallback allowed without explicit budget recomputation."
        )

    matched_rate = None
    for key, val in rates.items():
        if match_exact_gpu_model(str(key), gpu_name):
            matched_rate = float(val)
            break
    if matched_rate is None or matched_rate <= 0.0:
        raise ValueError(f"No positive CU/hr burn rate configured for GPU '{gpu_name}' in {rates}")

    max_total_s_from_cu = int((hard_max_cu / matched_rate) * 3600.0)
    req_total_s = cfg_total_s if requested_total_runtime_s is None else int(requested_total_runtime_s)
    # P0-B2: strictly enforce YAML ceiling alongside caller override and CU cap
    effective_total_s = min(cfg_total_s, req_total_s, max_total_s_from_cu)
    effective_work_s = effective_total_s - shutdown_margin_s
    if effective_work_s <= 60:
        raise ValueError(
            f"Computed budget-safe work runtime too small ({effective_work_s}s) "
            f"for total={effective_total_s}s, margin={shutdown_margin_s}s, rate={matched_rate} CU/hr."
        )

    worst_case_cu = (effective_total_s / 3600.0) * matched_rate
    return {
        "gpu_name": gpu_name,
        "required_gpu": req_gpu,
        "cu_per_hour": matched_rate,
        "target_cu": target_cu,
        "hard_max_cu": hard_max_cu,
        "shutdown_margin_s": shutdown_margin_s,
        "max_total_s_from_cu_budget": max_total_s_from_cu,
        "effective_total_runtime_s": effective_total_s,
        "effective_work_runtime_s": effective_work_s,
        "worst_case_cu_including_margin": round(worst_case_cu, 3),
    }


def _process_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _kill_process_group(proc: subprocess.Popen[Any], pgid: int | None = None) -> None:
    """Terminate AND unconditionally SIGKILL any surviving member of `pgid` (even if parent exited on SIGTERM)."""
    eff_pgid = pgid
    if eff_pgid is None:
        try:
            eff_pgid = os.getpgid(proc.pid)
        except OSError:
            eff_pgid = None

    if eff_pgid is not None:
        try:
            os.killpg(eff_pgid, signal.SIGTERM)
        except OSError:
            pass
    else:
        try:
            proc.terminate()
        except OSError:
            pass

    deadline_kill = time.monotonic() + 2.0
    while time.monotonic() < deadline_kill:
        parent_done = proc.poll() is not None
        group_alive = _process_group_alive(eff_pgid) if eff_pgid is not None else (not parent_done)
        if parent_done and not group_alive:
            return
        time.sleep(0.05)

    # Unconditionally SIGKILL entire group if ANY child or parent still survives!
    if eff_pgid is not None:
        if _process_group_alive(eff_pgid):
            try:
                os.killpg(eff_pgid, signal.SIGKILL)
            except OSError:
                pass
        end_wait = time.monotonic() + 1.0
        while _process_group_alive(eff_pgid) and time.monotonic() < end_wait:
            time.sleep(0.05)
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass


def run_cmd_with_watchdog(
    cmd: list[str],
    *,
    env: dict[str, str],
    work_deadline: float,
    stage_timeout_s: float | None = None,
) -> None:
    """Run subprocess in its own process group with a REAL monotonic watchdog (cannot hang on stdout or SIGTERM-ignoring children!)."""
    rem = work_deadline - time.monotonic()
    if rem <= 0.0:
        raise TimeoutError(f"Global work deadline already expired ({rem:.1f}s left) before: {' '.join(cmd)}")
    eff_timeout = rem if stage_timeout_s is None else min(float(stage_timeout_s), rem)
    if eff_timeout <= 0.0:
        raise TimeoutError(f"Non-positive timeout ({eff_timeout:.2f}s) for: {' '.join(cmd)}")

    print(f"[remote-b2] (watchdog={eff_timeout:.1f}s) $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
        start_new_session=True,
    )
    # Record pgid immediately while process is alive (P0-B1)
    try:
        pgid: int | None = os.getpgid(proc.pid)
    except OSError:
        pgid = proc.pid
    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        _kill_process_group(proc, pgid)

    timer = threading.Timer(eff_timeout, _on_timeout)
    timer.daemon = True
    timer.start()

    def _drain_stdout() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()

    try:
        rc = proc.wait()
        # Even after normal parent exit or SIGTERM, reap any lingering group members on timeout
        if timed_out.is_set() and pgid is not None and _process_group_alive(pgid):
            _kill_process_group(proc, pgid)
        reader.join(timeout=2.0)
    finally:
        timer.cancel()

    if timed_out.is_set():
        raise TimeoutError(f"Command timed out after {eff_timeout:.1f}s: {' '.join(cmd)}")
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_atomic_verified(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.sync_tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    s_sha = _sha256_file(src)
    d_sha = _sha256_file(dst)
    if s_sha != d_sha:
        raise RuntimeError(f"Drive sync SHA-256 mismatch for {dst}: src={s_sha} != dst={d_sha}")
    return d_sha


def restore_verified_generation_checkpoint(drive_run_dir: Path, local_ckpt_latest: Path) -> dict[str, Any] | None:
    """Restore ONLY from a SHA-256 verified generation referenced by `checkpoints/latest_verified.json` (P0.10)."""
    ck_root = drive_run_dir / "checkpoints"
    latest_p = ck_root / "latest_verified.json"
    if not latest_p.exists():
        return None
    manifest = json.loads(latest_p.read_text(encoding="utf-8"))
    gen_name = str(manifest.get("generation") or "")
    files_map = manifest.get("files") or {}
    if not gen_name or not isinstance(files_map, dict) or not files_map:
        raise RuntimeError(f"Corrupt latest_verified.json in {ck_root}")
    gen_dir = ck_root / gen_name
    req_files = ["projector.pt", "motor_tokens.pt", "motor_encoder.pt", "action_decoder.pt", "audit.json", "trainer_state.pt"]
    if "motor_lora.pt" in files_map:
        req_files.append("motor_lora.pt")
    for fname in req_files:
        if fname not in files_map:
            raise RuntimeError(f"Generation {gen_name} missing required file entry '{fname}'")
        fp = gen_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Generation {gen_name} missing file on Drive: {fp}")
        actual = _sha256_file(fp)
        if actual != str(files_map[fname]):
            raise RuntimeError(
                f"Generation {gen_name} SHA-256 mismatch on {fname}: actual={actual} != manifest={files_map[fname]}"
            )
    if local_ckpt_latest.exists():
        shutil.rmtree(local_ckpt_latest)
    local_ckpt_latest.mkdir(parents=True, exist_ok=True)
    for fname in req_files:
        _copy_atomic_verified(gen_dir / fname, local_ckpt_latest / fname)
    return manifest


def _sync_b2_run_to_drive(local_run_dir: Path, drive_run_dir: Path) -> dict[str, str]:
    """Copy reports and modular B2 checkpoints to Drive with per-file SHA-256 verification."""
    verified_hashes: dict[str, str] = {}
    drive_run_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(local_run_dir.glob("*")):
        if p.is_file() and p.suffix in (".json", ".jsonl", ".gz"):
            verified_hashes[p.name] = _copy_atomic_verified(p, drive_run_dir / p.name)

    smoke_rep = local_run_dir / "smoke_control1" / "smoke_control1_report.json"
    if smoke_rep.exists():
        verified_hashes["smoke_control1/smoke_control1_report.json"] = _copy_atomic_verified(
            smoke_rep, drive_run_dir / "smoke_control1" / "smoke_control1_report.json"
        )

    ck_best = local_run_dir / "ckpt_best"
    if ck_best.exists():
        for fname in (
            "projector.pt",
            "motor_tokens.pt",
            "motor_encoder.pt",
            "action_decoder.pt",
            "motor_lora.pt",
            "audit.json",
        ):
            fp = ck_best / fname
            if fp.exists():
                rel = f"ckpt_best/{fname}"
                verified_hashes[rel] = _copy_atomic_verified(fp, drive_run_dir / rel)
    return verified_hashes


def _extract_tar_safe(tar_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        try:
            tf.extractall(dst_dir, filter="data")
        except TypeError:
            tf.extractall(dst_dir)


def restore_dataset_from_drive(
    drive_ds_dir: Path, ds_dir: Path, *, splits: tuple[str, ...], clip_mode: str
) -> None:
    """Restore the authoritative splits and their V-JEPA 2.1 caches from Drive (no re-encoding on the GPU)."""
    for sp in splits:
        tar_p = drive_ds_dir / f"splits_{sp}.tar"
        if not tar_p.exists():
            raise FileNotFoundError(f"Missing authoritative split archive on Drive: {tar_p}")
        if not (ds_dir / "splits" / sp / "labels.jsonl").exists():
            _extract_tar_safe(tar_p, ds_dir / "splits")

    drive_feat_dir = drive_ds_dir / "features"
    if not drive_feat_dir.exists():
        raise FileNotFoundError(f"Missing Drive V-JEPA feature caches: {drive_feat_dir}")
    for fdir in sorted(drive_feat_dir.iterdir()):
        if fdir.is_dir() and (fdir / "index.json").exists():
            meta = json.loads((fdir / "index.json").read_text(encoding="utf-8"))
            if meta.get("clip_mode") == clip_mode and meta.get("split") in splits:
                target = ds_dir / "features" / fdir.name
                if not (target / "index.json").exists():
                    shutil.copytree(fdir, target, dirs_exist_ok=True)


def main() -> int:
    # Start monotonic timer & stdlib-only context BEFORE any third-party/project imports (P0.7 + P0.8)
    t0 = time.monotonic()
    repo_dir = Path(os.environ.get("B2_REPO_DIR", "/content/EmbodiedRL"))
    drive_cache = Path(os.environ.get("B2_DRIVE_CACHE", "/content/drive/MyDrive/EmbodiedRL_B1"))
    config_rel = os.environ.get("B2_CONFIG", "configs/gate_b2.yaml")
    run_name = os.environ.get("B2_RUN_NAME", "b2.1_full_p250_s101")
    attempt_id = os.environ.get("B2_ATTEMPT_ID") or f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    src_tar_sha256 = os.environ.get("B2_SRC_TAR_SHA256", "")
    run_tests = os.environ.get("B2_RUN_TESTS", "1") == "1"
    skip_install = os.environ.get("B2_SKIP_INSTALL", "0") == "1"
    allow_drive_resume = os.environ.get("B2_ALLOW_DRIVE_RESUME", "0") == "1"
    require_b1_refs = os.environ.get("B2_REQUIRE_B1_REFS", "1") == "1"
    requested_total_s = int(os.environ["B2_MAX_RUNTIME_S"]) if os.environ.get("B2_MAX_RUNTIME_S") else 4800
    shutdown_margin_s = int(os.environ.get("B2_SHUTDOWN_MARGIN_S", "300"))

    # Preliminary fallback deadline before reading YAML (strictly narrowed once YAML + GPU rate are read)
    global_deadline = t0 + float(requested_total_s)
    work_deadline = global_deadline - float(shutdown_margin_s)

    local_run_dir = repo_dir / "runs" / "b2" / "train" / run_name
    local_run_dir.mkdir(parents=True, exist_ok=True)
    drive_run_dir = drive_cache / "runs_b2" / "train" / run_name

    config_path = repo_dir / config_rel
    config_sha256 = _sha256_file(config_path) if config_path.exists() else ""

    status: dict[str, Any] = {
        "ok": False,
        "run_status": "STARTUP_FAILED",
        "attempt_id": attempt_id,
        "run_name": run_name,
        "src_tar_sha256": src_tar_sha256,
        "config_sha256": config_sha256,
        "budget": None,
        "stages_completed": [],
        "error": None,
    }
    verification: dict[str, Any] = {
        "attempt_id": attempt_id,
        "run_name": run_name,
        "src_tar_sha256": src_tar_sha256,
        "config_sha256": config_sha256,
        "run_status": "STARTUP_FAILED",
        "training_ok": False,
        "checkpoint_verified": False,
        "all_final_artifacts_verified": False,
        "drive_sync_verified": False,
        "gate_b2_decision": None,
        "verified_files": {},
        "missing_final_files": [],
        "errors": [],
    }
    ds_cfg: dict[str, Any] | None = None
    sync_ok = False
    drive_run_claimed = False  # P0-A: NEVER touch existing drive_run_dir until explicitly claimed!

    try:
        os.chdir(repo_dir)
        sys.path.insert(0, str(repo_dir / "src"))
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{repo_dir / 'src'}:{env.get('PYTHONPATH', '')}"

        # 1. Install dependencies FIRST before importing mujoco/yaml/embodied_rl (P0.7)
        if not skip_install:
            run_cmd_with_watchdog(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "mujoco",
                    "peft",
                    "accelerate",
                    "safetensors",
                    "pyyaml",
                    "pytest",
                    "timm",
                    "einops",
                ],
                env=env,
                work_deadline=work_deadline,
                stage_timeout_s=240,
            )
            run_cmd_with_watchdog(
                [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."],
                env=env,
                work_deadline=work_deadline,
                stage_timeout_s=60,
            )
            status["stages_completed"].append("install")

        # 2. Safe project imports AFTER install
        from embodied_rl.b1.dataset import get_dataset_dir, verify_splits_against_canonical_reference
        from embodied_rl.b2.prompts import load_b2_config

        b2_cfg, ds_cfg = load_b2_config(config_path)
        local_run_dir = repo_dir / b2_cfg.get("runs_root", "runs/b2") / "train" / run_name
        local_run_dir.mkdir(parents=True, exist_ok=True)

        # 3. Exact GPU & dynamic CU budget guard (P0.8)
        gpu_override = os.environ.get("B2_GPU_NAME_OVERRIDE")
        if gpu_override:
            gpu_out = gpu_override.strip()
        else:
            gpu_out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                timeout=20,
            ).strip()
        budget_info = compute_safe_runtime_cap_s(
            b2_cfg,
            gpu_name=gpu_out,
            requested_total_runtime_s=requested_total_s,
        )
        status["budget"] = budget_info
        global_deadline = t0 + float(budget_info["effective_total_runtime_s"])
        work_deadline = t0 + float(budget_info["effective_work_runtime_s"])
        print(f"[remote-b2] Budget guard: {json.dumps(budget_info)}", flush=True)
        status["stages_completed"].append("budget_guard")

        # 4. Run Gate B2 unit & CUDA/PyTorch tests before spending training time
        if run_tests:
            run_cmd_with_watchdog(
                [sys.executable, "-m", "pytest", "-q", "tests/test_b2_policy.py"],
                env=env,
                work_deadline=work_deadline,
                stage_timeout_s=300,
            )
            status["stages_completed"].append("tests_b2")

        # 5. Guard against overwriting/mixing with an existing Drive run dir (P0-A & P0.10)
        # Claim ownership ONLY after verifying an empty directory or verified generation restore!
        if drive_run_dir.exists() and any(drive_run_dir.iterdir()):
            if not allow_drive_resume:
                raise RuntimeError(
                    f"Refusing to overwrite or mix with existing non-empty Drive run directory: {drive_run_dir}. "
                    f"Use a new B2_RUN_NAME or explicitly set B2_ALLOW_DRIVE_RESUME=1 to restore from verified generations."
                )
            restored_gen = restore_verified_generation_checkpoint(drive_run_dir, local_run_dir / "ckpt_latest")
            if restored_gen is None:
                raise RuntimeError(
                    f"B2_ALLOW_DRIVE_RESUME=1 set, but no verified checkpoints/latest_verified.json found in {drive_run_dir}."
                )
            print(f"[remote-b2] Restored verified generation: {restored_gen['generation']} (upd={restored_gen['global_update']})", flush=True)
            drive_run_claimed = True
        else:
            drive_run_dir.mkdir(parents=True, exist_ok=True)
            drive_run_claimed = True

        # 6. Restore authoritative 932a8ea02942 splits & `full` V-JEPA 2.1 caches from Drive (0 CU re-encoding!)
        ds_dir = get_dataset_dir(ds_cfg)
        restore_dataset_from_drive(
            drive_cache / "data_b1" / ds_dir.name,
            ds_dir,
            splits=("train", "val"),
            clip_mode=b2_cfg["training"].get("clip_mode", "full"),
        )
        status["stages_completed"].append("drive_restore")

        # 7. Canonical split verification (incl. action_success_matrix_sha256)
        ref_path = repo_dir / b2_cfg["canonical_reference_path"]
        ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
        cver = verify_splits_against_canonical_reference(ds_dir, ["train", "val"], ref_doc, require_exact_rgb=True)
        (local_run_dir / "canonical_verify.json").write_text(json.dumps(cver, indent=2), encoding="utf-8")
        if not cver["verified"]:
            raise RuntimeError(f"Canonical split verification FAILED: {cver['errors']}")
        status["stages_completed"].append("canonical_verify")

        # 8. Strict B1 reference check (fail loudly when required rather than silently skipping!)
        n_pairs = int(b2_cfg["training"]["n_pairs"])
        seed = int(b2_cfg["training"]["seed"])
        if n_pairs == 250:
            b1_base = drive_cache / "runs_b1" / "train" / "b1.1_full_p250_s101" / "baselines_val_p250_s101.json"
        else:
            # Simple baselines must see exactly the same train pairs as the policy, so refit them for other sizes.
            b1_base = local_run_dir / f"baselines_val_p{n_pairs}_s{seed}.json"
            run_cmd_with_watchdog(
                [
                    sys.executable,
                    "scripts/gate_b1.py",
                    "eval-val",
                    "--config",
                    str(b2_cfg["dataset_config"]),
                    "--split",
                    "val",
                    "--train-split",
                    "train",
                    "--seed",
                    str(seed),
                    "--n-pairs",
                    str(n_pairs),
                    "--baselines",
                    "--out-json",
                    str(b1_base),
                ],
                env=env,
                work_deadline=work_deadline,
                stage_timeout_s=600,
            )
            status["stages_completed"].append(f"baselines_p{n_pairs}")
        if b1_base.exists():
            val_labels_text = (ds_dir / "splits" / "val" / "labels.jsonl").read_text(encoding="utf-8")
            baseline_errors = find_baseline_report_errors(
                json.loads(b1_base.read_text(encoding="utf-8"))["baselines"],
                val_root_ids={str(json.loads(ln)["root_id"]) for ln in val_labels_text.splitlines() if ln.strip()},
                n_val_roots=int(b2_cfg["go_criteria"]["required_complete_roots"]),
                n_pairs=n_pairs,
                seed=seed,
            )
            if baseline_errors:
                raise RuntimeError(f"Baseline reference {b1_base.name} rejected before training: {baseline_errors}")
            status["stages_completed"].append("baselines_verified")
        b12_cost = drive_cache / "runs_b1" / "train" / "b1.2_rank_full_p250_s101" / "cost.json"
        cmd = [
            sys.executable,
            "scripts/gate_b2.py",
            "train",
            "--config",
            config_rel,
            "--run-name",
            run_name,
            "--out-dir",
            str(local_run_dir),
            "--drive-ckpt-sync-dir",
            str(drive_run_dir),
            "--attempt-id",
            attempt_id,
        ]
        if not allow_drive_resume:
            cmd.append("--no-resume")
        if os.environ.get("B2_SKIP_SMOKE", "0") == "1":
            if str(b2_cfg.get("model", {}).get("variant", "b2.1")) == "b2.2":
                raise RuntimeError("B2_SKIP_SMOKE=1 is forbidden for Gate B2.2 (Control 1 is mandatory for motor-LoRA).")
            cmd.append("--skip-smoke")
        if b1_base.exists():
            cmd.extend(["--b1-baselines", str(b1_base)])
        elif require_b1_refs:
            raise FileNotFoundError(f"Required B1 baselines reference missing on Drive: {b1_base}")
        if b12_cost.exists():
            cmd.extend(["--b12-cost", str(b12_cost)])
        elif require_b1_refs:
            raise FileNotFoundError(f"Required B1.2-Rank cost reference missing on Drive: {b12_cost}")

        # 9. Execute Gate B2 pilot under the strict work_deadline watchdog
        run_cmd_with_watchdog(cmd, env=env, work_deadline=work_deadline)
        status["stages_completed"].append("train_b2.1")

        # Check for clean operational early stop due to confirmed policy collapse at update 200 & 250 (Astra v4)
        collapse_p = local_run_dir / "collapse_guard_report.json"
        if collapse_p.exists() and json.loads(collapse_p.read_text(encoding="utf-8")).get("early_stop_policy_collapse") is True:
            status["ok"] = False
            status["run_status"] = "EARLY_STOP_POLICY_COLLAPSE"
            verification["training_ok"] = False
            verification["run_status"] = "EARLY_STOP_POLICY_COLLAPSE"
            verification["gate_b2_decision"] = "EARLY_STOP_POLICY_COLLAPSE"
        else:
            # Verify ALL required final reports exist locally before declaring COMPLETED
            req_final = list(REQUIRED_FINAL_FILES)
            if bool(b2_cfg.get("model", {}).get("motor_lora", {}).get("enabled", False)):
                req_final.append("ckpt_best/motor_lora.pt")
            missing_local = [rel for rel in req_final if rel != "b2_train_reports.tar.gz" and not (local_run_dir / rel).exists()]
            if missing_local:
                raise RuntimeError(f"Training returned rc=0 but required final artifacts are missing: {missing_local}")

            status["ok"] = True
            status["run_status"] = "COMPLETED"
            verification["training_ok"] = True
            verification["run_status"] = "COMPLETED"
            sdoc = json.loads((local_run_dir / "gate_b2_summary.json").read_text(encoding="utf-8"))
            verification["gate_b2_decision"] = sdoc.get("gate_b2_verdict", {}).get("decision")
            verification["verdicts"] = sdoc.get("verdicts")
    except TimeoutError as t_exc:
        status["run_status"] = "TIMEOUT"
        status["error"] = f"TimeoutError: {t_exc}"
        verification["run_status"] = "TIMEOUT"
        verification["errors"].append(status["error"])
        traceback.print_exc()
    except Exception as exc:
        # Structural Control 1 smoke detection (independent of subprocess exception wrapper text!)
        smoke_rep_p = local_run_dir / "smoke_control1" / "smoke_control1_report.json"
        smoke_failed_struct = False
        if smoke_rep_p.exists():
            try:
                srep = json.loads(smoke_rep_p.read_text(encoding="utf-8"))
                if srep.get("smoke_passed") is False:
                    smoke_failed_struct = True
            except Exception:
                pass
        if smoke_failed_struct:
            run_st = "SMOKE_FAILED"
        elif "canonical_verify" in status["stages_completed"]:
            run_st = "TRAIN_FAILED"
        else:
            run_st = "STARTUP_FAILED"
        status["run_status"] = run_st
        status["error"] = f"{type(exc).__name__}: {exc}"
        verification["run_status"] = run_st
        verification["errors"].append(status["error"])
        traceback.print_exc()
    finally:
        status["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        (local_run_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

        # Pack compact tarball of all reports + authoritative val/labels.jsonl
        tar_out = local_run_dir / "b2_train_reports.tar.gz"
        try:
            with tarfile.open(tar_out, "w:gz") as tf:
                for p in sorted(local_run_dir.glob("*")):
                    if p.is_file() and p.name != tar_out.name:
                        tf.add(p, arcname=f"b2_train_reports/{p.name}")
                smoke_rep = local_run_dir / "smoke_control1" / "smoke_control1_report.json"
                if smoke_rep.exists():
                    tf.add(smoke_rep, arcname="b2_train_reports/smoke_control1_report.json")
                if ds_cfg is not None:
                    try:
                        from embodied_rl.b1.dataset import get_dataset_dir as _gdd

                        val_lbl_auth = _gdd(ds_cfg) / "splits" / "val" / "labels.jsonl"
                        if val_lbl_auth.exists():
                            tf.add(val_lbl_auth, arcname="b2_train_reports/authoritative_val_labels.jsonl")
                    except Exception:
                        pass
        except Exception as tar_exc:
            verification["errors"].append(f"TarPackError: {tar_exc}")

        # Bounded Drive sync inside global_deadline (P0-A: unclaimed runs NEVER touch existing drive_run_dir!)
        sync_target_dir = (
            drive_run_dir
            if drive_run_claimed
            else (drive_cache / "runs_b2" / "failed_attempts" / f"{run_name}_{attempt_id}")
        )
        verification["drive_run_claimed"] = bool(drive_run_claimed)
        verification["sync_target_dir"] = str(sync_target_dir)

        def _do_sync_once() -> dict[str, str]:
            verified = _sync_b2_run_to_drive(local_run_dir, sync_target_dir)
            lora_req = bool((b2_cfg or {}).get("model", {}).get("motor_lora", {}).get("enabled", False))
            req_ck = [
                "ckpt_best/projector.pt",
                "ckpt_best/motor_tokens.pt",
                "ckpt_best/motor_encoder.pt",
                "ckpt_best/action_decoder.pt",
                "ckpt_best/audit.json",
            ]
            if lora_req:
                req_ck.append("ckpt_best/motor_lora.pt")
            req_fin = list(REQUIRED_FINAL_FILES) + (["ckpt_best/motor_lora.pt"] if lora_req else [])
            verification["verified_files"] = verified
            verification["checkpoint_verified"] = all(k in verified for k in req_ck)
            missing_fin = [k for k in req_fin if k not in verified]
            verification["missing_final_files"] = missing_fin
            verification["all_final_artifacts_verified"] = len(missing_fin) == 0
            verification["drive_sync_verified"] = ("b2_train_reports.tar.gz" in verified) and ("status.json" in verified)
            verification["elapsed_seconds"] = status["elapsed_seconds"]
            ver_local = local_run_dir / "job_verification.json"
            ver_local.write_text(json.dumps(verification, indent=2), encoding="utf-8")
            _copy_atomic_verified(ver_local, sync_target_dir / "job_verification.json")
            return verified

        last_sync_err: Exception | None = None
        for sync_try in range(1, 4):
            rem_sync = global_deadline - time.monotonic() - 10.0
            if rem_sync <= 1.0:
                last_sync_err = TimeoutError("Global deadline reached before Drive sync could complete.")
                break
            box: dict[str, Any] = {}

            def _sync_worker() -> None:
                try:
                    box["verified"] = _do_sync_once()
                except Exception as exc_inner:
                    box["error"] = exc_inner

            st_thr = threading.Thread(target=_sync_worker, daemon=True)
            st_thr.start()
            st_thr.join(timeout=rem_sync)
            if st_thr.is_alive():
                last_sync_err = TimeoutError(f"Drive sync stalled past remaining budget ({rem_sync:.1f}s).")
                print(f"[remote-b2] Drive sync attempt {sync_try}/3 timed out: {last_sync_err}", flush=True)
                break
            if "error" in box:
                last_sync_err = box["error"]
                print(f"[remote-b2] Drive sync attempt {sync_try}/3 failed: {last_sync_err}", flush=True)
                if time.monotonic() >= global_deadline - 12.0:
                    break
                time.sleep(min(3.0, max(0.2, global_deadline - time.monotonic() - 12.0)))
                continue
            sync_ok = bool(verification["drive_sync_verified"])
            last_sync_err = None
            break

        if not sync_ok:
            status["ok"] = False
            status["run_status"] = "SYNC_FAILED"
            verification["run_status"] = "SYNC_FAILED"
            verification["drive_sync_verified"] = False
            if last_sync_err is not None:
                verification["errors"].append(f"DriveSyncError: {last_sync_err}")
            try:
                (local_run_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
                (local_run_dir / "job_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
            except Exception:
                pass

    if not sync_ok:
        return 2
    if status["run_status"] == "COMPLETED" and verification["all_final_artifacts_verified"]:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
