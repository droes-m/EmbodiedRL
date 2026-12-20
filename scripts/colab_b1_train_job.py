"""Remote Colab Pro L4 job script for Gate B1 Week 3 (`encode_benchmark`, `train`, `eval_semantic`).

Hardened after adversarial Week 3 audit:
  - Inserts `/content/EmbodiedRL/src` onto `sys.path` and `PYTHONPATH` immediately (prevents `.pth` kernel reload bug).
  - Expects Google Drive to be mounted via `colab drivemount` BEFORE `colab exec`; fails loudly if missing (never
    silently drops Drive persistence and loses caches/checkpoints!).
  - Streams subprocess stdout/stderr line-by-line to `sys.stdout` (Jupyter iopub) with a hard deadline watchdog so
    live progress and failure tracebacks always appear in `colab_b1_train.log` and `status.json`.
  - Only syncs newly created splits/feature shards back to Drive using non-destructive atomic file replacement.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback


VALID_PHASES = ("encode_benchmark", "train", "gate_p", "eval_semantic")
REMOTE_STATUS_PATH = Path("/content/b1_train_remote.status")
REMOTE_LOG_PATH = Path("/content/b1_train_remote.log")


def _write_remote_status(state: str, *, run_name: str, extra: str = "") -> None:
    line = f"{state} pid={os.getpid()} run={run_name}"
    if extra:
        line = f"{line} {extra}"
    try:
        tmp = REMOTE_STATUS_PATH.with_suffix(".status.tmp")
        tmp.write_text(line + "\n", encoding="utf-8")
        tmp.replace(REMOTE_STATUS_PATH)
    except OSError:
        pass


def _maybe_auto_unassign(*, auto_unassign: bool, drive_synced: bool, delay_s: float = 8.0) -> bool:
    if not auto_unassign:
        return False
    if not drive_synced:
        print(
            "[CU Guard] Skipping auto-unassign because Drive sync was NOT verified; fetch manually & stop VM.",
            flush=True,
        )
        return False
    print(f"[CU Guard] Drive sync verified. Waiting {delay_s:.0f}s to flush Drive before runtime.unassign()...", flush=True)
    time.sleep(delay_s)
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print("[CU Guard] Calling google.colab.runtime.unassign() now (0 idle CUs).", flush=True)
        runtime.unassign()
        return True
    except Exception as exc:
        print(f"[CU Guard] Auto-unassign unavailable ({exc}); stop manually with `colab stop`.", flush=True)
        return False


def _run_guarded(cmd: list[str], *, env: dict[str, str], stage_timeout_s: int, deadline: float) -> None:
    """Stream child output live to Jupyter stdout with a hard deadline watchdog and tail error capture."""
    rem = deadline - time.monotonic()
    if rem <= 15.0:
        raise TimeoutError(f"Global runtime guard reached before stage: {' '.join(cmd)}")
    eff_timeout = min(float(stage_timeout_s), rem)
    print(f"[remote-b1-w3] (timeout={eff_timeout:.0f}s) $ {' '.join(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    timed_out = threading.Event()

    def _kill_on_timeout() -> None:
        timed_out.set()
        try:
            proc.terminate()
            time.sleep(3.0)
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass

    timer = threading.Timer(eff_timeout, _kill_on_timeout)
    timer.daemon = True
    timer.start()
    tail: deque[str] = deque(maxlen=40)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line.rstrip())
        rc = proc.wait()
    finally:
        timer.cancel()

    if timed_out.is_set():
        raise TimeoutError(f"Stage timed out after {eff_timeout:.0f}s: {' '.join(cmd)}\nTail:\n" + "\n".join(tail))
    if rc != 0:
        raise RuntimeError(f"Stage exited with code {rc}: {' '.join(cmd)}\nTail:\n" + "\n".join(tail))


def _sha256_file_job(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sync_tree_safe(src: Path, dst: Path, *, label: str, max_workers: int = 8, verify_sha256: bool = False) -> int:
    """Non-destructive incremental sync (copies only missing or changed files via atomic replace)."""
    if not src.exists():
        return 0
    t0 = time.perf_counter()
    dst.mkdir(parents=True, exist_ok=True)
    to_copy: list[tuple[Path, Path]] = []
    for root_str, _dirs, files in os.walk(src):
        root_p = Path(root_str)
        rel_dir = root_p.relative_to(src)
        (dst / rel_dir).mkdir(parents=True, exist_ok=True)
        for fname in files:
            if ".sync_tmp" in fname or ".tmp" in fname:
                continue
            item = root_p / fname
            target = dst / rel_dir / fname
            if target.exists():
                s_st = item.stat()
                t_st = target.stat()
                if t_st.st_size == s_st.st_size:
                    if verify_sha256:
                        if _sha256_file_job(item) == _sha256_file_job(target):
                            continue
                    elif int(t_st.st_mtime) >= int(s_st.st_mtime):
                        continue
            to_copy.append((item, target))

    if not to_copy:
        return 0

    def _copy_one(pair: tuple[Path, Path]) -> None:
        item, target = pair
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.sync_tmp"
        shutil.copy2(item, tmp)
        tmp.replace(target)

    total = len(to_copy)
    done = 0
    if max_workers > 1 and total > 4:
        with ThreadPoolExecutor(max_workers=min(max_workers, total)) as pool:
            for _ in pool.map(_copy_one, to_copy):
                done += 1
                if total >= 250 and (done % 250 == 0 or done == total):
                    print(
                        f"[remote-b1-w3/drive] ({label}) {done}/{total} files ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    else:
        for pair in to_copy:
            _copy_one(pair)
            done += 1
    print(
        f"[remote-b1-w3/drive] Synced {done} file(s) ({label}, {time.perf_counter() - t0:.1f}s): {src} -> {dst}",
        flush=True,
    )
    return done


def _verify_drive_account_guard(drive_root: Path, expected_sha: str) -> None:
    """Verify mounted Google Drive belongs to the expected personal account BEFORE touching Drive."""
    if not expected_sha:
        return
    guard_path = drive_root / ".drive_owner_guard.json"
    if not guard_path.exists():
        raise RuntimeError(
            f"WRONG GOOGLE DRIVE ACCOUNT! Missing {guard_path}. "
            "Refusing to read or write to Google Drive (did you sign into a work account in Chrome?)."
        )
    try:
        payload = json.loads(guard_path.read_text(encoding="utf-8"))
        actual_sha = str(payload.get("owner_sha256", "")).strip().lower()
    except Exception as exc:
        raise RuntimeError(f"WRONG GOOGLE DRIVE ACCOUNT! Unreadable {guard_path}: {exc}") from exc
    if actual_sha != expected_sha.strip().lower():
        raise RuntimeError(
            f"WRONG GOOGLE DRIVE ACCOUNT! Guard hash mismatch in {guard_path} "
            f"(got {actual_sha[:12]}..., expected {expected_sha[:12]}...). Refusing to touch Drive."
        )
    print(f"[Account Guard] Verified Google Drive owner marker: {guard_path}", flush=True)


def _pack_split_tar_to_drive(split_dir: Path, dst_tar: Path) -> None:
    """Store a split directory as one uncompressed .tar on Drive (10s restore vs 15m over FUSE)."""
    t0 = time.perf_counter()
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = Path("/tmp") / f"{dst_tar.name}.{os.getpid()}.tmp"
    with tarfile.open(local_tmp, "w") as tf:
        tf.add(split_dir, arcname=split_dir.name)
    drive_tmp = dst_tar.parent / f".{dst_tar.name}.tmp"
    shutil.copy2(local_tmp, drive_tmp)
    drive_tmp.replace(dst_tar)
    local_tmp.unlink(missing_ok=True)
    size_mb = dst_tar.stat().st_size / (1024 * 1024)
    print(
        f"[remote-b1-w3/drive] Packed fast split archive {dst_tar.name} ({size_mb:.1f} MB in {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


def _restore_dataset_from_drive(
    drive_ds: Path,
    local_ds: Path,
    split_mode_plan: list[tuple[str, list[str]]],
) -> None:
    """Fast tar-backed + mode-selective Drive->Local dataset restore (preserves 100% SHA-256 clip verification)."""
    if not drive_ds.exists():
        return
    t0 = time.perf_counter()
    splits_root = local_ds / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        local_sp = splits_root / sp
        if (local_sp / "labels.jsonl").exists():
            continue
        tar_p = drive_ds / f"splits_{sp}.tar"
        if tar_p.exists():
            t_sp = time.perf_counter()
            local_tar = Path("/tmp") / f"restore_splits_{sp}_{os.getpid()}.tar"
            shutil.copy2(tar_p, local_tar)
            with tarfile.open(local_tar, "r") as tf:
                tf.extractall(splits_root)
            local_tar.unlink(missing_ok=True)
            print(
                f"[remote-b1-w3/drive] Restored split '{sp}' from fast archive {tar_p.name} in {time.perf_counter() - t_sp:.1f}s",
                flush=True,
            )
        elif (drive_ds / "splits" / sp / "labels.jsonl").exists():
            _sync_tree_safe(
                drive_ds / "splits" / sp,
                local_sp,
                label=f"Drive->Local split/{sp} (one-time parallel migration)",
                max_workers=16,
            )
            _pack_split_tar_to_drive(local_sp, tar_p)

    # Restore ONLY the feature mode directories needed for this phase/clip_mode!
    drive_feats = drive_ds / "features"
    if drive_feats.exists():
        wanted_prefixes = tuple(f"{sp}_{m}_g" for sp, modes in split_mode_plan for m in modes)
        for sub in sorted(drive_feats.iterdir()):
            if sub.is_dir() and sub.name.startswith(wanted_prefixes):
                _sync_tree_safe(
                    sub,
                    local_ds / "features" / sub.name,
                    label=f"Drive->Local features/{sub.name}",
                    max_workers=8,
                )
    print(f"[remote-b1-w3/drive] Total dataset restore finished in {time.perf_counter() - t0:.1f}s", flush=True)


def _snapshot_tree_mtimes(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def _pack_reports(repo_dir: Path, run_dir: Path, status: dict) -> Path:
    out_tar = Path("/content/b1_train_reports.tar.gz")
    stage = Path("/content/b1_train_reports")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    (stage / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    keep_exts = {".json", ".jsonl", ".md", ".yaml"}
    if run_dir.exists():
        for f in run_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in keep_exts and f.stat().st_size < 25 * 1024 * 1024:
                rel = f.relative_to(run_dir)
                dst = stage / "run" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)

    for ds_dir in (repo_dir / "data" / "b1").glob("*"):
        if not ds_dir.is_dir():
            continue
        for pat in ("audit_*.json", "vjepa_probe_*.json", "benchmark_*.json", "canonical_verify*.json"):
            for f in ds_dir.glob(pat):
                dst = stage / "dataset" / ds_dir.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)

    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(stage, arcname="b1_train_reports")
    return out_tar


def _load_rclone_sync(repo_dir: Path):
    """Load `rclone_sync.py` directly (stdlib-only) without triggering `embodied_rl.b1.__init__` / `mujoco`."""
    import importlib.util

    mod_path = repo_dir / "src" / "embodied_rl" / "b1" / "rclone_sync.py"
    spec = importlib.util.spec_from_file_location("_b1_rclone_sync", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    t0 = time.perf_counter()
    max_runtime_s = float(os.environ.get("B1_MAX_RUNTIME_S", "3600"))
    deadline = time.monotonic() + max_runtime_s

    phase = os.environ.get("B1_PHASE", "encode_benchmark").strip()

    variant = os.environ.get("B1_VARIANT", "b1.1").strip()
    clip_mode = os.environ.get("B1_CLIP_MODE", "full").strip()
    n_pairs = os.environ.get("B1_N_PAIRS", "250").strip()
    seed = os.environ.get("B1_SEED", "101").strip()
    max_epochs = os.environ.get("B1_MAX_EPOCHS", "3").strip()
    run_tests = os.environ.get("B1_RUN_TESTS", "1").strip() == "1"
    train_encode_modes = os.environ.get("B1_TRAIN_ENCODE_MODES", "full repeat_last repeat_first").split()
    val_encode_modes = os.environ.get(
        "B1_VAL_ENCODE_MODES", "full repeat_last repeat_first shuffle_frames reverse_frames"
    ).split()
    drive_root_str = os.environ.get("B1_DRIVE_CACHE_DIR", "").strip()
    rclone_remote = os.environ.get("B1_RCLONE_REMOTE", "").strip()
    rclone_conf = os.environ.get("B1_RCLONE_CONF", "").strip()
    drive_guard_sha = os.environ.get("B1_DRIVE_GUARD_SHA256", "").strip()
    action_loss = os.environ.get("B1_ACTION_LOSS", "bce").strip().lower() or "bce"
    intermediate_val_pairs = os.environ.get("B1_INTERMEDIATE_VAL_PAIRS", "").strip()
    train_eval_pairs = os.environ.get("B1_TRAIN_EVAL_PAIRS", "").strip()
    loss_tag = "_rank" if action_loss == "rank" else ""
    default_run_name = f"{variant}{loss_tag}_{clip_mode}_p{n_pairs}_s{seed}"
    run_name = os.environ.get("B1_RUN_NAME", default_run_name).strip() or default_run_name
    source_train_run_name = os.environ.get("B1_SOURCE_TRAIN_RUN_NAME", run_name).strip() or run_name
    skip_untar = os.environ.get("B1_SKIP_UNTAR", "0").strip() == "1"
    auto_unassign = os.environ.get("B1_AUTO_UNASSIGN", "0").strip() == "1"
    run_semantic_eval = os.environ.get("B1_RUN_SEMANTIC_EVAL", "0").strip() == "1"
    strict_kv_parity = os.environ.get("B1_STRICT_KV_PARITY", "0").strip() == "1"
    run_baselines = os.environ.get("B1_RUN_BASELINES", "0").strip() == "1"

    use_rclone = bool(rclone_remote)

    # Separate phase namespaces so encode_benchmark / train / gate_p / eval_semantic NEVER overwrite each other!
    repo_dir = Path("/content/EmbodiedRL")
    run_dir = repo_dir / "runs" / "b1" / phase / run_name
    drive_root = Path(drive_root_str) if (drive_root_str and not use_rclone) else None
    drive_run_dir = (drive_root / "runs_b1" / phase / run_name) if drive_root is not None else None
    rclone_run_dir = f"{rclone_remote.rstrip('/')}/runs_b1/{phase}/{run_name}" if use_rclone else ""

    status: dict = {
        "ok": False,
        "phase": phase,
        "variant": variant,
        "clip_mode": clip_mode,
        "action_loss": action_loss,
        "n_pairs": n_pairs,
        "seed": seed,
        "run_name": run_name,
        "source_train_run_name": source_train_run_name,
        "max_runtime_s": max_runtime_s,
        "drive_backend": "rclone" if use_rclone else ("drivemount" if drive_root is not None else "none"),
        "gate_p_passed": None,
        "gate_p_failures": [],
        "stages_completed": [],
        "error": None,
    }

    try:
        if phase not in VALID_PHASES:
            raise ValueError(f"Invalid B1_PHASE='{phase}'; expected one of {VALID_PHASES}")
        # Fail loudly BEFORE paying for install/compute if Drive cache was requested without backend ready!
        if use_rclone:
            if not rclone_conf or not Path(rclone_conf).exists():
                raise RuntimeError(
                    f"B1_RCLONE_REMOTE='{rclone_remote}' requested, but rclone config '{rclone_conf}' is missing!"
                )
        elif drive_root is not None and not Path("/content/drive/MyDrive").exists():
            raise RuntimeError(
                f"B1_DRIVE_CACHE_DIR='{drive_root}' requested, but /content/drive/MyDrive is not mounted! "
                "Mount Drive via `colab drivemount -s <session> /content/drive` before `colab exec`."
            )
        if drive_root is not None:
            _verify_drive_account_guard(drive_root, drive_guard_sha)

        repo_dir.mkdir(parents=True, exist_ok=True)
        _write_remote_status("RUNNING", run_name=run_name, extra=f"phase={phase} stage=unpack")
        if not skip_untar:
            _run_guarded(
                ["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", str(repo_dir)],
                env=os.environ.copy(),
                stage_timeout_s=60,
                deadline=deadline,
            )
        os.chdir(repo_dir)
        src_path = str(repo_dir / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
        status["stages_completed"].append("unpack")

        if use_rclone:
            rc_mod = _load_rclone_sync(repo_dir)
            rc_mod.ensure_rclone_installed()
            rc_mod.verify_rclone_drive_owner_guard(rclone_remote, drive_guard_sha, config_path=rclone_conf)

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = f"{src_path}:{env.get('PYTHONPATH', '')}".rstrip(":")
        if use_rclone and rclone_conf:
            env["B1_RCLONE_CONF"] = rclone_conf
            env["RCLONE_CONFIG"] = rclone_conf

        _run_guarded(
            [sys.executable, "-m", "pip", "install", "-q", "mujoco", "peft", "accelerate", "safetensors", "pyyaml", "pytest", "timm", "einops"],
            env=env,
            stage_timeout_s=240,
            deadline=deadline,
        )
        _run_guarded(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."],
            env=env,
            stage_timeout_s=60,
            deadline=deadline,
        )
        status["stages_completed"].append("install")

        if run_tests:
            _run_guarded(
                [sys.executable, "-m", "pytest", "-q", "tests/test_b1_train_eval.py", "tests/test_b1_model.py"],
                env=env,
                stage_timeout_s=180,
                deadline=deadline,
            )
            status["stages_completed"].append("pytest")

        from embodied_rl.b1.dataset import get_dataset_dir, load_b1_config

        cfg = load_b1_config("configs/gate_b1.yaml")
        ds_dir = get_dataset_dir(cfg)
        if phase == "encode_benchmark":
            split_mode_plan = [("train", train_encode_modes), ("val", val_encode_modes)]
        else:
            split_mode_plan = [("train", [clip_mode]), ("val", [clip_mode])]

        # Fast tar-backed + mode-selective Drive->Local restore (rclone or mounted Drive FUSE)
        if use_rclone:
            from embodied_rl.b1.rclone_sync import (
                join_rclone_uri,
                restore_dataset_from_rclone,
                restore_verified_generation_from_rclone,
            )

            restore_dataset_from_rclone(
                join_rclone_uri(rclone_remote, "data_b1", ds_dir.name),
                ds_dir,
                split_mode_plan,
                config_path=rclone_conf,
            )
            restored_man = restore_verified_generation_from_rclone(
                rclone_run_dir, run_dir, variant=variant, config_path=rclone_conf
            )
            if restored_man is not None:
                print(
                    f"[remote-b1-w3/rclone] Restored verified checkpoint generation {restored_man['generation']} -> {run_dir}",
                    flush=True,
                )
            if phase in ("eval_semantic", "gate_p"):
                train_rclone_src = join_rclone_uri(rclone_remote, "runs_b1", "train", source_train_run_name)
                restored_man = restore_verified_generation_from_rclone(
                    train_rclone_src, run_dir, variant=variant, config_path=rclone_conf
                )
                if restored_man is not None:
                    print(
                        f"[remote-b1-w3/rclone] Restored verified train generation {restored_man['generation']} ({source_train_run_name}) -> {run_dir}",
                        flush=True,
                    )
            status["stages_completed"].append("drive_restore")
        elif drive_root is not None and drive_root.exists():
            from embodied_rl.b1.train import restore_verified_generation_from_drive

            _restore_dataset_from_drive(drive_root / "data_b1" / ds_dir.name, ds_dir, split_mode_plan)
            if drive_run_dir is not None and (drive_run_dir / "latest_manifest.json").exists():
                restored_man = restore_verified_generation_from_drive(drive_run_dir, run_dir, variant=variant)
                print(
                    f"[remote-b1-w3/drive] Restored verified checkpoint generation {restored_man['generation']} -> {run_dir}",
                    flush=True,
                )
            if phase in ("eval_semantic", "gate_p"):
                train_drive_src = drive_root / "runs_b1" / "train" / source_train_run_name
                if (train_drive_src / "latest_manifest.json").exists():
                    restored_man = restore_verified_generation_from_drive(train_drive_src, run_dir, variant=variant)
                    print(
                        f"[remote-b1-w3/drive] Restored verified train generation {restored_man['generation']} ({source_train_run_name}) -> {run_dir}",
                        flush=True,
                    )
            status["stages_completed"].append("drive_restore")

        missing_splits = [sp for sp in ("train", "val") if not (ds_dir / "splits" / sp / "labels.jsonl").exists()]
        if missing_splits:
            _run_guarded(
                [sys.executable, "scripts/gate_b1.py", "collect", "--config", "configs/gate_b1.yaml", "--split", *missing_splits, "--workers", "4"],
                env=env,
                stage_timeout_s=900,
                deadline=deadline,
            )
            status["stages_completed"].append("collect_" + "_".join(missing_splits))
            if use_rclone:
                from embodied_rl.b1.rclone_sync import join_rclone_uri, pack_split_tar_to_rclone

                for sp in missing_splits:
                    pack_split_tar_to_rclone(
                        ds_dir / "splits" / sp,
                        join_rclone_uri(rclone_remote, "data_b1", ds_dir.name, f"splits_{sp}.tar"),
                        config_path=rclone_conf,
                    )
            elif drive_root is not None:
                for sp in missing_splits:
                    _pack_split_tar_to_drive(
                        ds_dir / "splits" / sp,
                        drive_root / "data_b1" / ds_dir.name / f"splits_{sp}.tar",
                    )

        # P0.3: Verify restored remote splits match locally audited IDs, physics, offsets, labels, and zero leakage!
        canonical_ref = repo_dir / "configs" / "gate_b1_canonical_splits.json"
        if canonical_ref.exists():
            _run_guarded(
                [
                    sys.executable, "scripts/gate_b1.py", "verify-canonical",
                    "--config", "configs/gate_b1.yaml",
                    "--split", "train", "val",
                    "--reference", str(canonical_ref),
                    "--require-exact-rgb",
                    "--out-json", str(ds_dir / "canonical_verify.json"),
                ],
                env=env,
                stage_timeout_s=300,
                deadline=deadline,
            )
            status["stages_completed"].append("verify_canonical")

        # Snapshot existing feature shards so we ONLY sync back to Drive when new shards were actually encoded!
        feats_before = _snapshot_tree_mtimes(ds_dir / "features")

        for sp, modes in split_mode_plan:
            _run_guarded(
                [
                    sys.executable, "scripts/gate_b1.py", "encode",
                    "--config", "configs/gate_b1.yaml",
                    "--split", sp,
                    "--modes", *modes,
                    "--batch-size", "16",
                ],
                env=env,
                stage_timeout_s=1500,
                deadline=deadline,
            )
        status["stages_completed"].append("encode")

        feats_after = _snapshot_tree_mtimes(ds_dir / "features")
        if feats_after != feats_before:
            if use_rclone:
                from embodied_rl.b1.rclone_sync import join_rclone_uri, sync_tree_to_rclone

                sync_tree_to_rclone(
                    ds_dir / "features",
                    join_rclone_uri(rclone_remote, "data_b1", ds_dir.name, "features"),
                    config_path=rclone_conf,
                )
            elif drive_root is not None:
                _sync_tree_safe(
                    ds_dir / "features",
                    drive_root / "data_b1" / ds_dir.name / "features",
                    label="Local->Drive features",
                )

        if phase == "encode_benchmark":
            _run_guarded(
                [
                    sys.executable, "scripts/gate_b1.py", "benchmark",
                    "--config", "configs/gate_b1.yaml",
                    "--variant", variant,
                    "--train-split", "train",
                    "--val-split", "val",
                    "--out-json", str(ds_dir / f"benchmark_{variant}.json"),
                    "--strict-kv-parity",
                ],
                env=env,
                stage_timeout_s=900,
                deadline=deadline,
            )
            status["stages_completed"].append("benchmark")
        elif phase == "train":
            cmd = [
                sys.executable, "scripts/gate_b1.py", "train",
                "--config", "configs/gate_b1.yaml",
                "--variant", variant,
                "--clip-mode", clip_mode,
                "--action-loss", action_loss,
                "--train-split", "train",
                "--val-split", "val",
                "--seed", seed,
                "--max-epochs", max_epochs,
                "--run-dir", str(run_dir),
            ]
            if n_pairs and n_pairs.lower() != "all":
                cmd += ["--n-pairs", n_pairs]
            if intermediate_val_pairs:
                cmd += ["--intermediate-val-pairs", intermediate_val_pairs]
            if train_eval_pairs:
                cmd += ["--train-eval-pairs", train_eval_pairs]
            if strict_kv_parity:
                cmd += ["--strict-kv-parity"]
            if use_rclone:
                cmd += ["--drive-sync-dir", f"rclone:{rclone_remote.rstrip('/')}/runs_b1/{phase}"]
            elif drive_root is not None:
                cmd += ["--drive-sync-dir", str(drive_root / "runs_b1" / phase)]
            _run_guarded(cmd, env=env, stage_timeout_s=int(max_runtime_s), deadline=deadline)
            status["stages_completed"].append(f"train_{variant}")

            if run_baselines:
                bl_cmd = [
                    sys.executable, "scripts/gate_b1.py", "eval-val",
                    "--config", "configs/gate_b1.yaml",
                    "--split", "val",
                    "--train-split", "train",
                    "--seed", seed,
                    "--baselines",
                    "--out-json", str(run_dir / f"baselines_val_p{n_pairs}_s{seed}.json"),
                ]
                if n_pairs and n_pairs.lower() != "all":
                    bl_cmd += ["--n-pairs", n_pairs]
                _run_guarded(bl_cmd, env=env, stage_timeout_s=600, deadline=deadline)
                status["stages_completed"].append("eval_baselines")

            # Semantic transfer evaluation is OPT-IN (default OFF for first Phase 3C pilot!)
            ckpt_best = run_dir / "ckpt_best"
            if run_semantic_eval and ckpt_best.exists() and variant not in ("b1.1_code", "b1.1_ordered") and clip_mode == "full":
                for pmode in ("paraphrase", "unit_only", "semantic_transfer"):
                    ev_cmd = [
                        sys.executable, "scripts/gate_b1.py", "eval-val",
                        "--config", "configs/gate_b1.yaml",
                        "--split", "val",
                        "--variant", variant,
                        "--checkpoint", str(ckpt_best),
                        "--prompt-mode", pmode,
                        "--out-json", str(run_dir / f"eval_val_{pmode}.json"),
                    ]
                    if pmode == "semantic_transfer":
                        ev_cmd += ["--language-regression", "--unit-conflict", "--kv-parity"]
                    _run_guarded(ev_cmd, env=env, stage_timeout_s=600, deadline=deadline)
                    status["stages_completed"].append(f"eval_{pmode}")
        elif phase == "gate_p":
            ckpt_best = run_dir / "ckpt_best"
            if not ckpt_best.exists():
                raise FileNotFoundError(f"gate_p requires existing verified checkpoint at {ckpt_best}")
            gp_out_json = run_dir / "gate_p_val_eval.json"
            gp_cmd = [
                sys.executable, "scripts/gate_b1.py", "eval-val",
                "--config", "configs/gate_b1.yaml",
                "--split", "val",
                "--variant", variant,
                "--clip-mode", clip_mode,
                "--checkpoint", str(ckpt_best),
                "--prompt-mode", "train",
                "--kv-parity",
                "--kv-parity-pairs", "32",
                "--kv-parity-out", str(run_dir / "gate_p_kv_parity_val.json"),
                "--predictions-out", str(run_dir / "gate_p_predictions_val.jsonl"),
                "--obs-predictions-out", str(run_dir / "gate_p_obs_predictions_val.jsonl"),
                "--out-json", str(gp_out_json),
            ]
            # Always run eval-val to completion so ALL diagnostic reports are saved & synced to Drive BEFORE gating!
            _run_guarded(gp_cmd, env=env, stage_timeout_s=1200, deadline=deadline)
            from embodied_rl.b1.evaluate import evaluate_gate_p_criteria

            gp_eval_doc = json.loads(gp_out_json.read_text(encoding="utf-8"))
            gp_summary = evaluate_gate_p_criteria(gp_eval_doc.get("model_eval") or {})
            (run_dir / "gate_p_summary.json").write_text(json.dumps(gp_summary, indent=2) + "\n", encoding="utf-8")
            status["gate_p_passed"] = bool(gp_summary["gate_p_passed"])
            status["gate_p_failures"] = list(gp_summary["failures"])
            print(f"[remote-b1-w3/gate_p] Summary: {json.dumps(gp_summary, indent=2)}", flush=True)
            status["stages_completed"].append("gate_p")
        elif phase == "eval_semantic":
            ckpt_best = run_dir / "ckpt_best"
            if not ckpt_best.exists():
                raise FileNotFoundError(f"eval_semantic requires existing checkpoint at {ckpt_best}")
            for pmode in ("train", "paraphrase", "unit_only", "semantic_transfer"):
                ev_cmd = [
                    sys.executable, "scripts/gate_b1.py", "eval-val",
                    "--config", "configs/gate_b1.yaml",
                    "--split", "val",
                    "--variant", variant,
                    "--checkpoint", str(ckpt_best),
                    "--prompt-mode", pmode,
                    "--out-json", str(run_dir / f"eval_val_{pmode}.json"),
                ]
                if pmode == "semantic_transfer":
                    ev_cmd += ["--language-regression", "--unit-conflict", "--kv-parity"]
                _run_guarded(ev_cmd, env=env, stage_timeout_s=600, deadline=deadline)
                status["stages_completed"].append(f"eval_{pmode}")

        status["ok"] = True
    except Exception as exc:
        status["ok"] = False
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["traceback"] = traceback.format_exc()[-2000:]
        raise
    finally:
        status["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        tar_p = _pack_reports(repo_dir, run_dir, status)
        tar_sha = _sha256_file_job(tar_p)
        print(
            f"\n[remote-b1-w3] Packed {tar_p} ({tar_p.stat().st_size / 1024:.1f} KB, ok={status['ok']}, elapsed={status['elapsed_seconds']}s)",
            flush=True,
        )
        drive_synced = False
        checkpoint_verified = (phase != "train")
        verified_ckpt_files: dict[str, str] = {}
        verification_errors: list[str] = []
        if use_rclone and rclone_run_dir and rclone_conf and Path(rclone_conf).exists():
            try:
                rc_mod = _load_rclone_sync(repo_dir)
                rc_mod.verify_rclone_drive_owner_guard(rclone_remote, drive_guard_sha, config_path=rclone_conf)
                if run_dir.exists():
                    if phase == "train" and (run_dir / "ckpt_latest" / "projector.pt").exists():
                        man_sync = rc_mod.sync_checkpoint_generation_to_rclone(
                            run_dir, rclone_run_dir, variant=variant, config_path=rclone_conf
                        )
                        checkpoint_verified = bool(man_sync and man_sync.get("verified"))
                        verified_ckpt_files = dict(man_sync.get("verified_files") or {})
                    else:
                        rc_mod.sync_tree_to_rclone(run_dir, rclone_run_dir, config_path=rclone_conf)
                        if phase == "train":
                            checkpoint_verified = False
                            verification_errors.append("No ckpt_latest/projector.pt produced during train phase.")
                tar_ok, tar_detail = rc_mod.upload_file_and_verify_rclone(
                    tar_p, rc_mod.join_rclone_uri(rclone_run_dir, "b1_train_reports.tar.gz"), config_path=rclone_conf
                )
                if not tar_ok:
                    verification_errors.append(f"b1_train_reports.tar.gz rclone verify failed: {tar_detail}")
                if REMOTE_LOG_PATH.exists():
                    rc_mod.upload_file_and_verify_rclone(
                        REMOTE_LOG_PATH, rc_mod.join_rclone_uri(rclone_run_dir, "b1_train_remote.log"), config_path=rclone_conf
                    )
                drive_synced = bool(tar_ok and (checkpoint_verified if phase == "train" else True))

                ver_doc = {
                    "phase": phase,
                    "run_name": run_name,
                    "variant": variant,
                    "drive_backend": "rclone",
                    "training_ok": bool(status["ok"]),
                    "checkpoint_verified": bool(checkpoint_verified),
                    "drive_sync_verified": bool(drive_synced),
                    "gate_p_passed": status.get("gate_p_passed"),
                    "gate_p_failures": status.get("gate_p_failures", []),
                    "reports_tar_sha256": tar_sha,
                    "verified_checkpoint_files": verified_ckpt_files,
                    "errors": verification_errors,
                    "elapsed_seconds": status["elapsed_seconds"],
                }
                ver_local = (run_dir / "job_verification.json") if run_dir.exists() else Path("/tmp/job_verification.json")
                ver_local.write_text(json.dumps(ver_doc, indent=2) + "\n", encoding="utf-8")
                rc_mod.upload_file_and_verify_rclone(
                    ver_local, rc_mod.join_rclone_uri(rclone_run_dir, "job_verification.json"), config_path=rclone_conf
                )
                print(
                    f"[remote-b1-w3/rclone] Final verification on Drive: {rclone_run_dir} "
                    f"(training_ok={status['ok']}, ckpt_ok={checkpoint_verified}, drive_ok={drive_synced})",
                    flush=True,
                )
            except Exception as exc:
                verification_errors.append(f"Final rclone Drive sync exception: {exc}")
                print(f"[remote-b1-w3/rclone] WARN final Drive sync failed: {exc}", flush=True)
            finally:
                # Scrub ephemeral rclone config token from Colab VM disk before exit!
                try:
                    Path(rclone_conf).unlink(missing_ok=True)
                except Exception:
                    pass
        elif drive_root is not None and drive_run_dir is not None and Path("/content/drive/MyDrive").exists():
            try:
                _verify_drive_account_guard(drive_root, drive_guard_sha)
                drive_run_dir.mkdir(parents=True, exist_ok=True)
                if run_dir.exists():
                    if phase == "train" and (run_dir / "ckpt_latest" / "projector.pt").exists():
                        from embodied_rl.b1.train import _sync_dir_to_drive, verify_checkpoint_generation_sha256

                        man_sync = _sync_dir_to_drive(run_dir, drive_run_dir, variant=variant)
                        ver = verify_checkpoint_generation_sha256(run_dir, drive_run_dir, variant=variant)
                        checkpoint_verified = bool(man_sync and man_sync.get("verified") and ver["verified"])
                        verified_ckpt_files = dict(ver["verified_files"])
                        verification_errors.extend(ver["errors"])
                    else:
                        _sync_tree_safe(run_dir, drive_run_dir, label=f"Final Drive sync {phase}/{run_name}", verify_sha256=True)
                        if phase == "train":
                            checkpoint_verified = False
                            verification_errors.append("No ckpt_latest/projector.pt produced during train phase.")
                tmp_tar = drive_run_dir / ".b1_train_reports.tar.gz.tmp"
                dst_tar = drive_run_dir / "b1_train_reports.tar.gz"
                shutil.copy2(tar_p, tmp_tar)
                tmp_tar.replace(dst_tar)
                if REMOTE_LOG_PATH.exists():
                    tmp_log = drive_run_dir / ".b1_train_remote.log.tmp"
                    shutil.copy2(REMOTE_LOG_PATH, tmp_log)
                    tmp_log.replace(drive_run_dir / "b1_train_remote.log")
                if hasattr(os, "sync"):
                    os.sync()
                tar_ok = dst_tar.exists() and _sha256_file_job(dst_tar) == tar_sha
                if not tar_ok:
                    verification_errors.append("b1_train_reports.tar.gz SHA-256 mismatch on Drive")
                drive_synced = bool(tar_ok and (checkpoint_verified if phase == "train" else True))

                ver_doc = {
                    "phase": phase,
                    "run_name": run_name,
                    "variant": variant,
                    "training_ok": bool(status["ok"]),
                    "checkpoint_verified": bool(checkpoint_verified),
                    "drive_sync_verified": bool(drive_synced),
                    "gate_p_passed": status.get("gate_p_passed"),
                    "gate_p_failures": status.get("gate_p_failures", []),
                    "reports_tar_sha256": tar_sha,
                    "verified_checkpoint_files": verified_ckpt_files,
                    "errors": verification_errors,
                    "elapsed_seconds": status["elapsed_seconds"],
                }
                tmp_v = drive_run_dir / ".job_verification.json.tmp"
                tmp_v.write_text(json.dumps(ver_doc, indent=2) + "\n", encoding="utf-8")
                tmp_v.replace(drive_run_dir / "job_verification.json")
                if run_dir.exists():
                    (run_dir / "job_verification.json").write_text(json.dumps(ver_doc, indent=2) + "\n", encoding="utf-8")
                if hasattr(os, "sync"):
                    os.sync()
                print(
                    f"[remote-b1-w3/drive] Final verification on Drive: {drive_run_dir} "
                    f"(training_ok={status['ok']}, ckpt_ok={checkpoint_verified}, drive_ok={drive_synced})",
                    flush=True,
                )
            except Exception as exc:
                verification_errors.append(f"Final Drive sync exception: {exc}")
                print(f"[remote-b1-w3/drive] WARN final Drive sync failed: {exc}", flush=True)
        _write_remote_status(
            "DONE" if status["ok"] else "FAILED",
            run_name=run_name,
            extra=f"elapsed={status['elapsed_seconds']}s ckpt_ok={int(checkpoint_verified)} drive_synced={int(drive_synced)}",
        )
        _maybe_auto_unassign(auto_unassign=auto_unassign, drive_synced=bool(status["ok"] and drive_synced))


if __name__ == "__main__":
    main()
