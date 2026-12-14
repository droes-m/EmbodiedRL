"""Remote Colab Pro L4 job script for Gate B1 Week 3 (encode + benchmark + train + eval-val).

Supports persistent Google Drive cache synced to fast local `/content/` working storage with mandatory
SHA-256 verification on restore, per-stage timeouts, global `B1_MAX_RUNTIME_S` deadline, and `finally:`
report packing so diagnostics are always rescued before the CU Guard stops the VM.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback


def _run_guarded(cmd: list[str], *, env: dict[str, str], stage_timeout_s: int, deadline: float) -> None:
    rem = deadline - time.monotonic()
    if rem <= 15.0:
        raise TimeoutError(f"Global runtime guard reached before stage: {' '.join(cmd)}")
    eff_timeout = min(float(stage_timeout_s), rem)
    print(f"[remote-b1-w3] (timeout={eff_timeout:.0f}s) $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env, timeout=eff_timeout)


def _sync_tree(src: Path, dst: Path, *, label: str) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[remote-b1-w3/drive] Syncing {label}: {src} -> {dst}...", flush=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)


def _pack_reports(repo_dir: Path, run_dir: Path, status: dict) -> Path:
    out_tar = Path("/content/b1_train_reports.tar.gz")
    stage = Path("/content/b1_train_reports")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    (stage / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    # Pack lightweight reports (metrics, cost, run_meta, predictions, benchmark, audit, scorecard) — skip giant .pt files!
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
        for pat in ("audit_*.json", "vjepa_probe_*.json", "benchmark_*.json"):
            for f in ds_dir.glob(pat):
                dst = stage / "dataset" / ds_dir.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)

    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(stage, arcname="b1_train_reports")
    return out_tar


def main() -> None:
    t0 = time.perf_counter()
    max_runtime_s = float(os.environ.get("B1_MAX_RUNTIME_S", "3600"))
    deadline = time.monotonic() + max_runtime_s

    phase = os.environ.get("B1_PHASE", "benchmark")  # "encode_benchmark" | "train" | "eval_semantic"
    variant = os.environ.get("B1_VARIANT", "b1.1")
    clip_mode = os.environ.get("B1_CLIP_MODE", "full")
    n_pairs = os.environ.get("B1_N_PAIRS", "250")
    seed = os.environ.get("B1_SEED", "101")
    max_epochs = os.environ.get("B1_MAX_EPOCHS", "3")
    encode_modes = os.environ.get("B1_ENCODE_MODES", "full repeat_last repeat_first").split()
    drive_root_str = os.environ.get("B1_DRIVE_CACHE_DIR", "").strip()
    run_name = os.environ.get("B1_RUN_NAME", f"{variant}_{clip_mode}_p{n_pairs}_s{seed}")

    repo_dir = Path("/content/EmbodiedRL")
    run_dir = repo_dir / "runs" / "b1" / run_name
    drive_root = Path(drive_root_str) if drive_root_str else None

    status: dict = {
        "ok": False,
        "phase": phase,
        "variant": variant,
        "clip_mode": clip_mode,
        "n_pairs": n_pairs,
        "seed": seed,
        "run_name": run_name,
        "max_runtime_s": max_runtime_s,
        "stages_completed": [],
        "error": None,
    }

    try:
        repo_dir.mkdir(parents=True, exist_ok=True)
        _run_guarded(
            ["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", str(repo_dir)],
            env=os.environ.copy(),
            stage_timeout_s=60,
            deadline=deadline,
        )
        os.chdir(repo_dir)
        status["stages_completed"].append("unpack")

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONUNBUFFERED"] = "1"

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

        # Restore persistent Google Drive feature cache & checkpoints onto fast local /content disk (SHA-256 verified on load!)
        if drive_root is not None:
            if not Path("/content/drive/MyDrive").exists():
                print("[remote-b1-w3/drive] Mounting Google Drive...", flush=True)
                try:
                    from google.colab import drive  # type: ignore[import-not-found]

                    drive.mount("/content/drive", force_remount=False)
                except Exception as exc:
                    print(f"[remote-b1-w3/drive] WARN: Drive mount unavailable ({exc}); continuing on local disk.", flush=True)
                    drive_root = None
            if drive_root is not None and drive_root.exists():
                _sync_tree(drive_root / "data_b1", repo_dir / "data" / "b1", label="Drive->Local data/b1")
                _sync_tree(drive_root / "runs_b1" / run_name, run_dir, label=f"Drive->Local {run_name}")
                status["stages_completed"].append("drive_restore")

        # Ensure train & val splits exist locally (skip if already restored from Drive!)
        from embodied_rl.b1.dataset import get_dataset_dir, load_b1_config

        cfg = load_b1_config("configs/gate_b1.yaml")
        ds_dir = get_dataset_dir(cfg)
        missing_splits = [sp for sp in ("train", "val") if not (ds_dir / "splits" / sp / "labels.jsonl").exists()]
        if missing_splits:
            _run_guarded(
                [sys.executable, "scripts/gate_b1.py", "collect", "--config", "configs/gate_b1.yaml", "--split", *missing_splits, "--workers", "4"],
                env=env,
                stage_timeout_s=900,
                deadline=deadline,
            )
            status["stages_completed"].append("collect_" + "_".join(missing_splits))

        # Encode missing V-JEPA 2.1 caches in isolated subprocesses (safe resume + SHA-256 verified)
        modes_needed = encode_modes if phase == "encode_benchmark" else [clip_mode]
        for sp in ("train", "val"):
            _run_guarded(
                [
                    sys.executable, "scripts/gate_b1.py", "encode",
                    "--config", "configs/gate_b1.yaml",
                    "--split", sp,
                    "--modes", *modes_needed,
                    "--batch-size", "16",
                ],
                env=env,
                stage_timeout_s=1500,
                deadline=deadline,
            )
        status["stages_completed"].append("encode")

        if drive_root is not None:
            _sync_tree(ds_dir / "features", drive_root / "data_b1" / ds_dir.name / "features", label="Local->Drive features")
            _sync_tree(ds_dir / "splits", drive_root / "data_b1" / ds_dir.name / "splits", label="Local->Drive splits")

        if phase == "encode_benchmark":
            _run_guarded(
                [
                    sys.executable, "scripts/gate_b1.py", "benchmark",
                    "--config", "configs/gate_b1.yaml",
                    "--variant", variant,
                    "--train-split", "train",
                    "--val-split", "val",
                    "--out-json", str(ds_dir / f"benchmark_{variant}.json"),
                ],
                env=env,
                stage_timeout_s=600,
                deadline=deadline,
            )
            status["stages_completed"].append("benchmark")
        elif phase == "train":
            cmd = [
                sys.executable, "scripts/gate_b1.py", "train",
                "--config", "configs/gate_b1.yaml",
                "--variant", variant,
                "--clip-mode", clip_mode,
                "--train-split", "train",
                "--val-split", "val",
                "--seed", seed,
                "--max-epochs", max_epochs,
                "--run-dir", str(run_dir),
            ]
            if n_pairs and n_pairs.lower() != "all":
                cmd += ["--n-pairs", n_pairs]
            if drive_root is not None:
                cmd += ["--drive-sync-dir", str(drive_root / "runs_b1")]
            _run_guarded(cmd, env=env, stage_timeout_s=int(max_runtime_s), deadline=deadline)
            status["stages_completed"].append(f"train_{variant}")

            # Automatically run Experiment A semantic transfer + language regression on ckpt_best when prompt_mode is English!
            ckpt_best = run_dir / "ckpt_best"
            if ckpt_best.exists() and variant != "b1.1_code" and clip_mode == "full":
                _run_guarded(
                    [
                        sys.executable, "scripts/gate_b1.py", "eval-val",
                        "--config", "configs/gate_b1.yaml",
                        "--split", "val",
                        "--variant", variant,
                        "--checkpoint", str(ckpt_best),
                        "--prompt-mode", "semantic_transfer",
                        "--language-regression",
                        "--kv-parity",
                        "--out-json", str(run_dir / "eval_val_semantic_transfer.json"),
                    ],
                    env=env,
                    stage_timeout_s=600,
                    deadline=deadline,
                )
                status["stages_completed"].append("eval_semantic_transfer")
            if drive_root is not None:
                _sync_tree(run_dir, drive_root / "runs_b1" / run_name, label=f"Local->Drive {run_name}")

        status["ok"] = True
    except Exception as exc:
        status["ok"] = False
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["traceback"] = traceback.format_exc()[-2000:]
        raise
    finally:
        status["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        tar_p = _pack_reports(repo_dir, run_dir, status)
        print(
            f"\n[remote-b1-w3] Packed {tar_p} ({tar_p.stat().st_size / 1024:.1f} KB, ok={status['ok']}, elapsed={status['elapsed_seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
