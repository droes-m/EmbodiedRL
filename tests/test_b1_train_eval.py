"""Unit tests for Gate B1 Week 3: hard-negative sampling, semantic transfer, codes, bootstrap, freeze, and trainer."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import stat
import subprocess

import numpy as np
import pytest

from embodied_rl.b1.dataset import collect_split, load_b1_config
from embodied_rl.b1.evaluate import (
    aggregate_multiseed_evals,
    choose_action_index_deterministic,
    compute_adjacent_action_pair_accuracy,
    compute_paired_bootstrap,
    evaluate_b1_model_split,
    freeze_b1_selection,
    generate_b1_scorecard_md,
    select_end_review_examples,
    summarize_predictions_records,
    verify_freeze_lock,
    verify_predictions_with_mujoco,
)
from embodied_rl.b1.model import (
    GateB1QwenModel,
    build_arbitrary_action_code_map,
    format_action_question,
    format_cm_offset_phrase,
    format_observation_question,
    split_prompt_around_video_marker,
)
from embodied_rl.b1.train import (
    build_b1_training_examples,
    compute_warmup_cosine_lr_mult,
    select_nested_lateral_records,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "gate_b1.yaml"


def _synthetic_labels(n_pairs: int = 20) -> list[dict]:
    offsets = list(range(-144, 145, 6))
    labels: list[dict] = []
    for i in range(n_pairs):
        rid = f"tr_lat_{i:05d}"
        for sign, var in ((+1, "pos"), (-1, "neg")):
            # Put 3 consecutive winning offsets at distinct indices per direction & goal
            win_u = 34 if sign > 0 else 12
            win_l = 28 if sign > 0 else 18
            su = [j in (win_u, win_u + 1, win_u + 2) for j in range(49)]
            sl = [j in (win_l, win_l + 1, win_l + 2) for j in range(49)]
            labels.append(
                {
                    "root_id": rid,
                    "history_id": f"{rid}_{var}",
                    "split": "train",
                    "pair_kind": "lateral",
                    "variant": var,
                    "shape_name": "id_block",
                    "hidden_state": {"x": 0.0, "y": 0.0, "theta": 0.0, "vx": 0.0, "vy": 0.2 * sign, "omega": 0.0, "damp_rate": 0.5, "shape_name": "id_block"},
                    "obs_labels": {
                        "moving_up": sign > 0,
                        "fast_speed": (i % 2 == 0),
                        "rotating_cw": (None if i % 4 >= 2 else (i % 4 == 0)),
                    },
                    "action_offsets_mm": offsets,
                    "action_success": [su, sl],
                }
            )
    return labels


def test_b1_semantic_transfer_and_arbitrary_code_prompts() -> None:
    """Verify Experiment A (mm->cm semantic transfer) and Experiment B (deterministic shuffled K00..K48 codes)."""
    cfg = load_b1_config(CONFIG_PATH)

    # Experiment A: cm conversion & unseen wording
    assert format_cm_offset_phrase(0) == "zero centimetres sideways (stay centred)"
    assert format_cm_offset_phrase(48) == "4.8 centimetres towards the top"
    assert format_cm_offset_phrase(-30) == "3 centimetres towards the bottom"
    assert format_cm_offset_phrase(10) == "1 centimetre towards the top"

    q_sem_up = format_action_question(cfg, 48, "upper", prompt_mode="semantic_transfer")
    q_sem_lo = format_action_question(cfg, -36, "lower", prompt_mode="semantic_transfer")
    assert "4.8 centimetres towards the top" in q_sem_up
    assert "closest to the top edge" in q_sem_up
    assert "3.6 centimetres towards the bottom" in q_sem_lo
    assert "below the other one" in q_sem_lo
    assert "mm" not in q_sem_up and "upper green zone" not in q_sem_up

    q_obs_sem = format_observation_question(cfg, "direction", semantic_transfer=True)
    assert q_obs_sem != format_observation_question(cfg, "direction", semantic_transfer=False)

    # Experiment B: deterministic shuffled bijection over 49 offsets
    cmap1 = build_arbitrary_action_code_map(cfg)
    cmap2 = build_arbitrary_action_code_map(cfg)
    assert cmap1 == cmap2
    assert len(cmap1) == 49 and len(set(cmap1.values())) == 49
    # Must be shuffled (not monotonic K00..K48)
    sorted_vals = [cmap1[k] for k in sorted(cmap1.keys())]
    assert sorted_vals != [f"K{i:02d}" for i in range(49)]

    q_code = format_action_question(cfg, 48, "upper", prompt_mode="arbitrary_code")
    assert cmap1[48] in q_code and "Z1" in q_code and "48" not in q_code and "upward" not in q_code

    # Experiment B observation questions must ALSO be opaque codes (no English motion confound!)
    q_obs_code = format_observation_question(cfg, "direction", prompt_mode="arbitrary_code")
    assert "P1" in q_obs_code and "upward" not in q_obs_code and "block" not in q_obs_code


def test_b1_hard_negative_sampling_nested_subsets_and_identical_order() -> None:
    """Verify nested pair subsets, 50/50 obs/action balance, ~50% hard 6-12 mm negatives, and identical order across modes."""
    cfg = load_b1_config(CONFIG_PATH)
    labels = _synthetic_labels(n_pairs=40)

    # Nested subset guarantee: 10 ⊂ 25 ⊂ 40
    _, r10 = select_nested_lateral_records(labels, n_pairs=10)
    _, r25 = select_nested_lateral_records(labels, n_pairs=25)
    assert set(r10).issubset(set(r25)) and len(r10) == 10 and len(r25) == 25

    ex_en, st_en = build_b1_training_examples(labels, cfg, seed=101, epoch=0, n_pairs=40, prompt_mode="train")
    ex_cd, st_cd = build_b1_training_examples(labels, cfg, seed=101, epoch=0, n_pairs=40, prompt_mode="arbitrary_code")

    # Exact 50/50 action/obs balance
    assert st_en["n_action_examples"] == st_en["n_obs_examples"]
    assert st_en["n_action_examples"] == 40 * 2 * 2 * 2  # 40 pairs * 2 dirs * 2 goals * 2 samples

    # Hard negatives (6-12 mm) should be ~50% of sampled negatives
    bkts = st_en["neg_bucket_counts"]
    total_neg = bkts["hard_6_12mm"] + bkts["medium_18_48mm"] + bkts["uniform"]
    hard_frac = bkts["hard_6_12mm"] / total_neg
    assert 0.38 <= hard_frac <= 0.62, f"Expected ~50% hard negatives, got {hard_frac:.3f} ({bkts})"

    # Identical (history_id, kind, goal_idx, offset_mm, label) order between English & arbitrary_code!
    sig_en = [(e.history_id, e.kind, e.goal_idx, e.offset_mm, e.label) for e in ex_en]
    sig_cd = [(e.history_id, e.kind, e.goal_idx, e.offset_mm, e.label) for e in ex_cd]
    assert sig_en == sig_cd
    assert st_en["neg_bucket_counts"] == st_cd["neg_bucket_counts"]

    # LR warmup + cosine curve sanity
    assert compute_warmup_cosine_lr_mult(0, 200, 20) < 0.15
    assert compute_warmup_cosine_lr_mult(19, 200, 20) == pytest.approx(1.0)
    assert compute_warmup_cosine_lr_mult(200, 200, 20) == pytest.approx(0.1)


def test_b1_evaluation_adjacent_acc_bootstrap_freeze_and_mujoco_replay(tmp_path: Path) -> None:
    """Verify deterministic tie-break, adjacent 6mm precision, paired bootstrap, freeze-lock tamper guard, and MuJoCo replay."""
    cfg = load_b1_config(CONFIG_PATH)
    offsets = list(range(-144, 145, 6))

    # Tie-break must choose closest to 0 mm (index 24)
    assert choose_action_index_deterministic(np.zeros(49), offsets) == 24

    # Adjacent 6 mm action-pair accuracy
    succ = np.zeros(49, dtype=bool)
    succ[20:23] = True  # boundary pairs: (19,20) and (22,23) -> 2 boundary pairs
    scores = np.zeros(49)
    scores[20:23] = 1.0
    assert compute_adjacent_action_pair_accuracy(scores, succ) == (2, 2)
    scores[19] = 2.0  # beat winner at left boundary
    assert compute_adjacent_action_pair_accuracy(scores, succ) == (1, 2)

    # Analytical paired bootstrap on known roots (1.0 vs 0.5 -> exact +50.0 pp, CI95=[+50, +50])
    roots_a = {f"r{i}": 1.0 for i in range(40)}
    roots_b = {f"r{i}": 0.5 for i in range(40)}
    boot = compute_paired_bootstrap(roots_a, roots_b, n_resamples=2000, seed=42)
    assert boot["diff_pp"] == pytest.approx(50.0)
    assert boot["ci95_low_pp"] == pytest.approx(50.0)
    assert boot["p_diff_gt_zero"] == 1.0

    # Real MuJoCo replay verification + scorecard generation from predictions
    ds_dir = tmp_path / "ds_eval"
    collect_split(cfg, "dev", out_dir=ds_dir, img_size=64, render=False, max_pairs=2, workers=1)
    labels = [
        json.loads(ln)
        for ln in (ds_dir / "splits" / "dev" / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    lat = [r for r in labels if r["pair_kind"] == "lateral"]
    preds = []
    for r in lat:
        for g_idx, g_name in enumerate(["upper", "lower"]):
            # Oracle-like scores for upper, constant scores for lower
            sv = np.asarray(r["action_success"][g_idx], dtype=np.float64)
            sc = sv * 2.0 if g_idx == 0 else np.zeros(49)
            ci = choose_action_index_deterministic(sc, r["action_offsets_mm"])
            preds.append(
                {
                    "root_id": r["root_id"],
                    "history_id": r["history_id"],
                    "goal_idx": g_idx,
                    "goal_name": g_name,
                    "chosen_idx": ci,
                    "chosen_offset_mm": int(r["action_offsets_mm"][ci]),
                    "chosen_success": bool(r["action_success"][g_idx][ci]),
                    "oracle_success": bool(any(r["action_success"][g_idx])),
                    "scores_49": sc.tolist(),
                }
            )
    replay = verify_predictions_with_mujoco(cfg, preds, lat, max_verify=8)
    assert replay["all_matched"] is True and replay["n_replayed"] == 8

    summ = summarize_predictions_records(preds, lat)
    end_rev = select_end_review_examples(preds, lat, seed=101)
    md = generate_b1_scorecard_md(
        title="Test Scorecard",
        split_name="dev",
        qwen_summary=summ,
        baseline_summary=summ,
        bootstrap=compute_paired_bootstrap(summ["per_root_success"], summ["per_root_success"], n_resamples=500),
        end_review_examples=end_rev,
        out_path=tmp_path / "scorecard.md",
    )
    assert "Adjacent 6 mm Action-Pair Acc" in md and (tmp_path / "scorecard.md").exists()

    # Freeze lock: reject control runs (clip_mode != 'full' or variant == 'b1.1_code')
    run_ctrl = tmp_path / "run_ctrl"
    (run_ctrl / "ckpt_best").mkdir(parents=True)
    (run_ctrl / "ckpt_best" / "projector.pt").write_bytes(b"ctrl_w")
    (run_ctrl / "cost.json").write_text(
        json.dumps({"variant": "b1.1", "clip_mode": "repeat_last", "seed": 101, "best_val_task_success": 0.50}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="control run"):
        freeze_b1_selection(
            tmp_path / "locked_bad",
            cfg,
            qwen_run_dirs=[run_ctrl],
            strongest_cheap_baseline="enhanced_rgb_ridge",
            baseline_val_success=0.81,
        )

    # Freeze lock + portable relative paths (survives moving entire directory tree!) + tamper detection
    tree_a = tmp_path / "session_a"
    run_a = tree_a / "run_b11"
    (run_a / "ckpt_best").mkdir(parents=True)
    (run_a / "ckpt_best" / "projector.pt").write_bytes(b"weights_v1")
    (run_a / "cost.json").write_text(
        json.dumps({"variant": "b1.1", "clip_mode": "full", "seed": 101, "best_val_task_success": 0.88}),
        encoding="utf-8",
    )
    sel = freeze_b1_selection(
        tree_a / "locked",
        cfg,
        qwen_run_dirs=[run_a],
        strongest_cheap_baseline="enhanced_rgb_ridge",
        baseline_val_success=0.81,
    )
    assert sel["selected_qwen_variant"] == "b1.1"
    assert "checkpoint_relpath" in sel["selected_qwen_runs"][0]

    # Move entire tree to a new path -> relative resolution MUST still verify cleanly!
    tree_b = tmp_path / "session_b"
    shutil.move(str(tree_a), str(tree_b))
    verified = verify_freeze_lock(tree_b / "locked" / "selection.json", cfg)
    assert verified["selected_qwen_variant"] == "b1.1"
    assert Path(verified["selected_qwen_runs"][0]["resolved_checkpoint_dir"]).exists()

    # Tampering checkpoint after freeze MUST raise ValueError!
    (tree_b / "run_b11" / "ckpt_best" / "projector.pt").write_bytes(b"tampered_weights")
    with pytest.raises(ValueError, match="SHA-256 tampered"):
        verify_freeze_lock(tree_b / "locked" / "selection.json", cfg)

    # Multi-seed aggregation MUST match mean(per_root_success) exactly (no seed-0 contradiction!)
    se1 = {"seed": 101, "eval": {"task_metrics": {**summ, "overall_success": 0.80, "per_root_success": {"r0": 1.0, "r1": 0.6}}, "obs_metrics": {"direction": {"balanced_accuracy": 0.90, "n": 10}, "speed": {"balanced_accuracy": 0.80, "n": 10}, "rotation": {"balanced_accuracy": 0.80, "n": 10}}}}
    se2 = {"seed": 202, "eval": {"task_metrics": {**summ, "overall_success": 0.60, "per_root_success": {"r0": 0.6, "r1": 0.6}}, "obs_metrics": {"direction": {"balanced_accuracy": 0.80, "n": 10}, "speed": {"balanced_accuracy": 0.70, "n": 10}, "rotation": {"balanced_accuracy": 0.70, "n": 10}}}}
    q_agg, obs_agg = aggregate_multiseed_evals([se1, se2])
    assert q_agg["overall_success"] == pytest.approx(0.70)
    assert obs_agg["direction"]["balanced_accuracy"] == pytest.approx(0.85)


def test_b1_week3_colab_train_runner_mock_drivemount_and_cu_ledger(tmp_path: Path) -> None:
    """Verify run_b1_colab_train.sh invokes `colab drivemount` before `colab exec`, validates phase, and cleans up."""
    repo_root = Path(__file__).resolve().parents[1]
    runner_sh = repo_root / "scripts" / "run_b1_colab_train.sh"
    log_p = tmp_path / "mock_calls.jsonl"
    fake_tar = tmp_path / "fake_w3_reports.tar.gz"
    import tarfile

    stage = tmp_path / "b1_train_reports"
    stage.mkdir()
    (stage / "status.json").write_text('{"ok": true}\n', encoding="utf-8")
    with tarfile.open(fake_tar, "w:gz") as tf:
        tf.add(stage, arcname="b1_train_reports")

    mock_bin = tmp_path / "mock_colab"
    mock_bin.write_text(
        f"""#!{shutil.which("python3") or "/usr/bin/python3"}
import json, os, shutil, sys, tarfile
from pathlib import Path

args = sys.argv[1:]
cmd = args[0] if args else ""
entry = {{"cmd": cmd, "args": args}}
if cmd == "upload" and len(args) >= 4:
    with tarfile.open(args[3], "r:gz") as tf:
        names = tf.getnames()
        entry["has_train_job"] = "scripts/colab_b1_train_job.py" in names
        entry["has_readme"] = "RESEARCH.md" in names
        entry["has_notebook"] = "notebooks/gate_b1_week3.ipynb" in names
with Path({str(log_p)!r}).open("a", encoding="utf-8") as f:
    f.write(json.dumps(entry) + "\\n")
if cmd == "whoami":
    print("Auth provider: oauth2")
    print("Email:         " + os.environ.get("MOCK_COLAB_EMAIL", "personal@example.com"))
    sys.exit(0)
if cmd == "usage":
    print("Current balance: 340.50 compute units")
    sys.exit(0)
if cmd == "download":
    shutil.copy2({str(fake_tar)!r}, args[-1])
    sys.exit(0)
if cmd == "exec" and "scripts/colab_b1_detach_launcher.py" in args:
    print("[detach-b1] Gate B1 worker running in background: pid=4242 run=mock log=/content/b1_train_remote.log")
    print("TimeoutError: Timeout waiting for output: no message from the kernel for 15s.", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

    import os
    ledger_tmp = tmp_path / "cu_ledger.jsonl"
    env_sub = os.environ.copy()
    env_sub["CU_LEDGER_FILE"] = str(ledger_tmp)
    env_sub["EXPECTED_GOOGLE_EMAIL"] = "personal@example.com"
    env_sub["MOCK_COLAB_EMAIL"] = "personal@example.com"
    env_sub["DRIVE_GUARD_SHA256"] = "abc123guard"

    # Invalid phase must fail immediately before provisioning
    bad = subprocess.run(
        ["bash", str(runner_sh), "--phase", "typo_phase", "--colab-bin", str(mock_bin)],
        cwd=repo_root,
        env=env_sub,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    if log_p.exists():
        log_p.unlink()

    # Negative Account Guard test: wrong Colab email MUST block before `colab new`!
    env_wrong = env_sub.copy()
    env_wrong["MOCK_COLAB_EMAIL"] = "work@company.com"
    bad_acct = subprocess.run(
        [
            "bash",
            str(runner_sh),
            "--phase",
            "encode_benchmark",
            "--colab-bin",
            str(mock_bin),
        ],
        cwd=repo_root,
        env=env_wrong,
        capture_output=True,
        text=True,
    )
    assert bad_acct.returncode != 0
    assert "WRONG GOOGLE ACCOUNT" in bad_acct.stderr
    bad_calls = [json.loads(ln) for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [c["cmd"] for c in bad_calls] == ["whoami"]
    log_p.unlink()
    proc = subprocess.run(
        [
            "bash",
            str(runner_sh),
            "--phase",
            "encode_benchmark",
            "--drive-cache",
            "/content/drive/MyDrive/EmbodiedRL_B1",
            "--use-drivemount",
            "--out-dir",
            str(tmp_path / "w3_out"),
            "--colab-bin",
            str(mock_bin),
        ],
        cwd=repo_root,
        env=env_sub,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    ledger_row = json.loads(ledger_tmp.read_text(encoding="utf-8").strip())
    assert ledger_row["phase"] == "week3" and ledger_row["cu_before"] == pytest.approx(340.5)
    calls = [json.loads(ln) for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cmds = [c["cmd"] for c in calls]
    assert "drivemount" in cmds and cmds.index("drivemount") < cmds.index("exec")
    up_call = next(c for c in calls if c["cmd"] == "upload")
    assert up_call["has_train_job"] is True and up_call["has_readme"] is True and up_call["has_notebook"] is True
    assert "stop" in cmds
    # Verify colab_b1_train_job.py & colab_b1_detach_launcher.py compile cleanly with Colab CLI env prelude
    for rel_j in ("scripts/colab_b1_train_job.py", "scripts/colab_b1_detach_launcher.py"):
        job = repo_root / rel_j
        compile("import os\nos.environ['B1_PHASE'] = 'train'\n" + job.read_text(), str(job), "exec")

    # Verify lid-closed --detach mode: calls drivemount + detach launcher, enables B1_AUTO_UNASSIGN=1, does NOT stop VM!
    log_det = tmp_path / "mock_detach.jsonl"
    mock_det = tmp_path / "mock_colab_det"
    mock_det.write_text(
        mock_bin.read_text(encoding="utf-8").replace(repr(str(log_p)), repr(str(log_det))),
        encoding="utf-8",
    )
    mock_det.chmod(mock_det.stat().st_mode | stat.S_IEXEC)
    p_det = subprocess.run(
        [
            "bash",
            str(runner_sh),
            "--detach",
            "--phase",
            "train",
            "--variant",
            "b1.1",
            "--n-pairs",
            "250",
            "--drive-cache",
            "/content/drive/MyDrive/EmbodiedRL_B1",
            "--use-drivemount",
            "--out-dir",
            str(tmp_path / "w3_det"),
            "--colab-bin",
            str(mock_det),
        ],
        cwd=repo_root,
        env=env_sub,
        capture_output=True,
        text=True,
    )
    assert p_det.returncode == 0, f"stderr={p_det.stderr}\nstdout={p_det.stdout}"
    det_calls = [json.loads(ln) for ln in log_det.read_text(encoding="utf-8").splitlines() if ln.strip()]
    det_cmds = [c["cmd"] for c in det_calls]
    assert "drivemount" in det_cmds and "exec" in det_cmds
    assert "stop" not in det_cmds
    exec_call = next(c for c in det_calls if c["cmd"] == "exec")
    assert "scripts/colab_b1_detach_launcher.py" in exec_call["args"]
    assert "B1_AUTO_UNASSIGN=1" in exec_call["args"]

    # Verify fast tar-backed & mode-selective Drive->Local restore + valid lid-closed Colab notebook
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_b1_train_job", repo_root / "scripts" / "colab_b1_train_job.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    drive_ds = tmp_path / "drive_ds"
    for sp in ("train", "val"):
        (drive_ds / "splits" / sp / "clips").mkdir(parents=True)
        (drive_ds / "splits" / sp / "labels.jsonl").write_text('{"ok": true}\n', encoding="utf-8")
        (drive_ds / "splits" / sp / "clips" / "c0.npz").write_bytes(b"npz-bytes-" + sp.encode())
    for fname in ("train_full_g6_abc", "train_repeat_first_g6_def", "val_full_g6_ghi", "val_shuffle_frames_g6_jkl"):
        (drive_ds / "features" / fname).mkdir(parents=True)
        (drive_ds / "features" / fname / "index.json").write_text("{}", encoding="utf-8")

    local_ds1 = tmp_path / "local_ds1"
    mod._restore_dataset_from_drive(drive_ds, local_ds1, [("train", ["full"]), ("val", ["full"])])
    assert (local_ds1 / "splits" / "train" / "clips" / "c0.npz").read_bytes() == b"npz-bytes-train"
    assert (drive_ds / "splits_train.tar").exists() and (drive_ds / "splits_val.tar").exists()
    assert (local_ds1 / "features" / "train_full_g6_abc" / "index.json").exists()
    assert (local_ds1 / "features" / "val_full_g6_ghi" / "index.json").exists()
    assert not (local_ds1 / "features" / "train_repeat_first_g6_def").exists()
    assert not (local_ds1 / "features" / "val_shuffle_frames_g6_jkl").exists()

    # Second restore must unpack directly from splits_*.tar even if legacy splits/ tree is removed
    shutil.rmtree(drive_ds / "splits")
    local_ds2 = tmp_path / "local_ds2"
    mod._restore_dataset_from_drive(drive_ds, local_ds2, [("train", ["full"]), ("val", ["full"])])
    assert (local_ds2 / "splits" / "val" / "clips" / "c0.npz").read_bytes() == b"npz-bytes-val"

    # Verify Drive Account Guard rejects missing or mismatched .drive_owner_guard.json BEFORE touching Drive!
    wrong_drive = tmp_path / "wrong_work_drive"
    wrong_drive.mkdir()
    with pytest.raises(RuntimeError, match="WRONG GOOGLE DRIVE ACCOUNT"):
        mod._verify_drive_account_guard(wrong_drive, "deadbeef1234")
    (wrong_drive / ".drive_owner_guard.json").write_text('{"owner_sha256": "other_hash"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="WRONG GOOGLE DRIVE ACCOUNT"):
        mod._verify_drive_account_guard(wrong_drive, "deadbeef1234")
    (wrong_drive / ".drive_owner_guard.json").write_text('{"owner_sha256": "deadbeef1234"}', encoding="utf-8")
    mod._verify_drive_account_guard(wrong_drive, "deadbeef1234")

    nb = json.loads((repo_root / "notebooks" / "gate_b1_week3.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 3
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "gate_b1_week3.ipynb", "exec")


class _MockWordTokenizer:
    """Self-contained deterministic whitespace tokenizer for PyTorch unit tests (no cross-test package import)."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "Yes": 2, "No": 3}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.replace("\n", " \n ").split():
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab) + 10
            ids.append(self.vocab[tok])
        return ids


def test_b1_p0_p1_audit_regressions(tmp_path: Path) -> None:
    """Comprehensive pure-Python negative & positive regression tests for all Astra pre-flight P0 & P1 findings."""
    import importlib.util
    import sys
    import types

    from embodied_rl.b1.baselines import compute_auprc, summarize_vjepa_spatial_3x3
    from embodied_rl.b1.dataset import compute_canonical_split_digest, verify_splits_against_canonical_reference
    from embodied_rl.b1.model import build_ordered_action_code_map, format_cm_unit_only_phrase
    from embodied_rl.b1.train import (
        _sync_dir_to_drive,
        restore_verified_generation_from_drive,
        verify_checkpoint_generation_sha256,
    )

    cfg = load_b1_config(CONFIG_PATH)

    # 1) P1 AUPRC tie invariance (exact counterexample from Astra audit)
    assert compute_auprc(np.array([1, 0]), np.array([0.0, 0.0])) == pytest.approx(0.5)
    assert compute_auprc(np.array([0, 1]), np.array([0.0, 0.0])) == pytest.approx(0.5)
    assert compute_auprc(np.array([1, 0, 1, 0]), np.array([1.0, 0.5, 0.5, 0.0])) == pytest.approx(
        compute_auprc(np.array([1, 1, 0, 0]), np.array([1.0, 0.5, 0.5, 0.0]))
    )

    # 2) P1 Strict 4-decisions-per-root completeness guard
    labels = _synthetic_labels(n_pairs=2)
    incomplete_preds = [
        {
            "root_id": labels[0]["root_id"],
            "history_id": labels[0]["history_id"],
            "goal_idx": 0,
            "goal_name": "upper",
            "scores_49": [0.0] * 49,
        }
    ]
    with pytest.raises(ValueError, match="Incomplete root_ids"):
        summarize_predictions_records(incomplete_preds, labels, require_complete_roots=True)

    # 3) P1 Isolated Experiment A2 (unit_only) & ordered action code control (b1.1_ordered) + realized distance buckets
    assert format_cm_unit_only_phrase(48) == "4.8 cm upward"
    assert format_cm_unit_only_phrase(0) == "0 cm (keep centered)"
    q_a0 = format_action_question(cfg, 48, "upper", prompt_mode="train")
    q_a2 = format_action_question(cfg, 48, "upper", prompt_mode="unit_only")
    assert q_a2 == q_a0.replace("48 mm upward", "4.8 cm upward")
    ord_map = build_ordered_action_code_map(cfg)
    assert ord_map[-144] == "K00" and ord_map[0] == "K24" and ord_map[144] == "K48"
    ex_ord, st_ord = build_b1_training_examples(labels, cfg, seed=101, epoch=0, prompt_mode="ordered_code")
    assert "neg_actual_distance_counts" in st_ord
    assert any("K" in e.question for e in ex_ord if e.kind == "action")
    # Spatial 3x3 pooling shape check
    s3 = summarize_vjepa_spatial_3x3(np.zeros((4, 6, 6, 16), dtype=np.float16))
    assert s3.shape == (18, 16)

    # 4) P0.3 Canonical split digest & remote-vs-local identity verification (positive + hidden_state & manifest negatives!)
    ds_a = tmp_path / "ds_a"
    for sp in ("train", "val"):
        sp_dir = ds_a / "splits" / sp
        (sp_dir / "clips").mkdir(parents=True)
        lbls = _synthetic_labels(n_pairs=2)
        for idx_r, r in enumerate(lbls):
            r["root_id"] = f"{sp}_{r['root_id']}"
            r["history_id"] = f"{sp}_{r['history_id']}"
            r["hidden_state"] = {"y": 0.01 * idx_r, "vy": 0.2 if r["variant"] == "pos" else -0.2, "omega": 0.0}
            np.savez_compressed(sp_dir / "clips" / f"{r['history_id']}.npz", frames=np.zeros((8, 8, 8, 3), dtype=np.uint8), times_ms=np.arange(8, dtype=np.int32))
        (sp_dir / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in lbls) + "\n", encoding="utf-8")
        (sp_dir / "manifest.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "root_id": r["root_id"],
                        "history_id": r["history_id"],
                        "clip_file": f"clips/{r['history_id']}.npz",
                        "physics_hash": f"ph_{sp}_{idx_r}",
                        "clip_hash": f"ch_{sp}_{idx_r}",
                    }
                )
                for idx_r, r in enumerate(lbls)
            )
            + "\n",
            encoding="utf-8",
        )
    ref = {
        "splits": {
            "train": compute_canonical_split_digest(ds_a, "train"),
            "val": compute_canonical_split_digest(ds_a, "val"),
        }
    }
    ok_v = verify_splits_against_canonical_reference(ds_a, ["train", "val"], ref, require_exact_rgb=True)
    assert ok_v["verified"] is True

    # Negative 4a: Mutating hidden_state["vy"] += 100 MUST fail physics_sha256!
    t_lbl_p = ds_a / "splits" / "val" / "labels.jsonl"
    orig_lbl_txt = t_lbl_p.read_text(encoding="utf-8")
    mut_rows = [json.loads(ln) for ln in orig_lbl_txt.splitlines() if ln.strip()]
    mut_rows[0]["hidden_state"]["vy"] += 100.0
    t_lbl_p.write_text("\n".join(json.dumps(r) for r in mut_rows) + "\n", encoding="utf-8")
    bad_phys = verify_splits_against_canonical_reference(ds_a, ["train", "val"], ref, require_exact_rgb=True)
    assert bad_phys["verified"] is False and any("physics_sha256 mismatch" in e for e in bad_phys["errors"])
    t_lbl_p.write_text(orig_lbl_txt, encoding="utf-8")

    # Negative 4b: Deleting 1 manifest row MUST fail manifest/label equality & RGB coverage!
    t_man_p = ds_a / "splits" / "val" / "manifest.jsonl"
    orig_man_txt = t_man_p.read_text(encoding="utf-8")
    t_man_p.write_text("\n".join(orig_man_txt.splitlines()[:-1]) + "\n", encoding="utf-8")
    bad_man = verify_splits_against_canonical_reference(ds_a, ["train", "val"], ref, require_exact_rgb=False)
    assert bad_man["verified"] is False and any("manifest/labels history_id mismatch" in e for e in bad_man["errors"])
    t_man_p.write_text(orig_man_txt, encoding="utf-8")

    # Negative 4c: Mutating one label MUST fail labels_sha256!
    t_lbl_p.write_text(orig_lbl_txt.replace("true", "false", 1), encoding="utf-8")
    bad_v = verify_splits_against_canonical_reference(ds_a, ["train", "val"], ref, require_exact_rgb=False)
    assert bad_v["verified"] is False and any("labels_sha256 mismatch" in e for e in bad_v["errors"])

    # 5) P0.4 Generationed SHA-256 checkpoint sync, corrupt-flat recovery, & consecutive resume (no nested generations/)!
    src_run = tmp_path / "src_run"
    (src_run / "ckpt_latest").mkdir(parents=True)
    (src_run / "ckpt_latest" / "projector.pt").write_bytes(b"AAAA")
    (src_run / "ckpt_latest" / "trainer_state.pt").write_bytes(b"BBBB")
    (src_run / "ckpt_latest" / "audit.json").write_text('{"variant": "b1.1"}\n', encoding="utf-8")
    drive_run = tmp_path / "drive_run"
    man1 = _sync_dir_to_drive(src_run, drive_run, variant="b1.1")
    assert man1 is not None and man1["generation"] == "gen_0001" and man1["verified"] is True

    # Corrupt flat Drive copy with CCCC while verified gen_0001 still has AAAA -> restore MUST recover AAAA!
    (drive_run / "ckpt_latest" / "projector.pt").write_bytes(b"CCCC")
    restored_local1 = tmp_path / "restored_local1"
    rman1 = restore_verified_generation_from_drive(drive_run, restored_local1, variant="b1.1")
    assert rman1 is not None and rman1["generation"] == "gen_0001"
    assert (restored_local1 / "ckpt_latest" / "projector.pt").read_bytes() == b"AAAA"
    assert not (restored_local1 / "generations").exists()

    # Two consecutive resume+sync cycles MUST NOT nest generations/gen_0002/generations/!
    (restored_local1 / "ckpt_latest" / "projector.pt").write_bytes(b"DDDD")
    man2 = _sync_dir_to_drive(restored_local1, drive_run, variant="b1.1")
    assert man2 is not None and man2["generation"] == "gen_0002"
    assert not (drive_run / "generations" / "gen_0002" / "generations").exists()
    assert (drive_run / "generations" / "gen_0001" / "ckpt_latest" / "projector.pt").read_bytes() == b"AAAA"
    restored_local2 = tmp_path / "restored_local2"
    rman2 = restore_verified_generation_from_drive(drive_run, restored_local2, variant="b1.1")
    assert rman2 is not None and rman2["generation"] == "gen_0002"
    assert (restored_local2 / "ckpt_latest" / "projector.pt").read_bytes() == b"DDDD"
    man3 = _sync_dir_to_drive(restored_local2, drive_run, variant="b1.1")
    assert man3 is not None and man3["generation"] == "gen_0003"
    assert not (drive_run / "generations" / "gen_0003" / "generations").exists()

    # Negative: missing b1.2 LoRA adapter fails verification loudly
    bad_b12 = verify_checkpoint_generation_sha256(src_run, drive_run, variant="b1.2")
    assert bad_b12["verified"] is False
    # Negative: corrupted Drive file fails SHA-256 verification
    (drive_run / "ckpt_latest" / "projector.pt").write_bytes(b"XXXX")
    bad_corrupt = verify_checkpoint_generation_sha256(src_run, drive_run, variant="b1.1")
    assert bad_corrupt["verified"] is False and any("SHA-256 mismatch" in e for e in bad_corrupt["errors"])

    # 6) P0.4 Notebook fault-injection tests (fail-fast on rc=1, unverified Drive sync blocks unassign, runtime cap!)
    repo_root = Path(__file__).resolve().parents[1]
    nb = json.loads((repo_root / "notebooks" / "gate_b1_week3.ipynb").read_text(encoding="utf-8"))
    cell2_code = "".join(nb["cells"][2]["source"])

    def _run_nb_sim(*, job_rcs: list[int], write_verified: bool, total_cap_s: float = 5400.0) -> dict:
        sim_root = tmp_path / f"nb_sim_{len(job_rcs)}_{int(write_verified)}_{int(total_cap_s)}"
        drive_dir = sim_root / "drive_b1"
        drive_dir.mkdir(parents=True, exist_ok=True)
        guard_sha = "abababababababababababababababababababababababababababababababab"
        (drive_dir / ".drive_owner_guard.json").write_text(json.dumps({"owner_sha256": guard_sha}), encoding="utf-8")
        src_tar = drive_dir / "embodied_rl_src.tar.gz"
        import tarfile

        dummy_f = sim_root / "dummy.txt"
        dummy_f.write_text("ok", encoding="utf-8")
        with tarfile.open(src_tar, "w:gz") as tf:
            tf.add(dummy_f, arcname="dummy.txt")

        unassign_called = []
        launched_jobs = []
        fake_colab = types.ModuleType("google.colab")
        fake_colab.drive = types.SimpleNamespace(mount=lambda _p: None)
        fake_colab.runtime = types.SimpleNamespace(unassign=lambda: unassign_called.append(True))
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab

        def _fake_check_output(_cmd, **_kw):
            return "NVIDIA L4, 23034 MiB"

        def _fake_run(cmd, **kw):
            env = kw["env"]
            launched_jobs.append(env["B1_RUN_NAME"])
            rc = job_rcs[len(launched_jobs) - 1]
            ver_dir = drive_dir / "runs_b1" / env["B1_PHASE"] / env["B1_RUN_NAME"]
            ver_dir.mkdir(parents=True, exist_ok=True)
            (ver_dir / "job_verification.json").write_text(
                json.dumps(
                    {
                        "training_ok": rc == 0,
                        "checkpoint_verified": write_verified,
                        "drive_sync_verified": write_verified,
                    }
                ),
                encoding="utf-8",
            )
            return types.SimpleNamespace(returncode=rc)

        # Redirect /content paths inside notebook code to sim_root for clean isolated execution
        patched_code = cell2_code.replace("/content/embodied_rl_src.tar.gz", str(sim_root / "src.tar.gz")).replace(
            "/content/EmbodiedRL", str(sim_root / "repo")
        )
        ns = {
            "DRIVE_CACHE": str(drive_dir),
            "DRIVE_GUARD_SHA256": guard_sha,
            "SRC_TAR_ON_DRIVE": str(src_tar),
            "REQUIRED_GPU": "L4",
            "TOTAL_MAX_RUNTIME_S": total_cap_s,
            "AUTO_UNASSIGN_WHEN_ALL_VERIFIED": True,
            "RUN_TESTS_ON_FIRST_JOB": False,
            "JOBS": [
                {"phase": "train", "variant": "b1.1", "clip_mode": "full", "n_pairs": 250, "seed": 101, "max_runtime_s": 1200},
                {"phase": "train", "variant": "b1.2", "clip_mode": "full", "n_pairs": 250, "seed": 101, "max_runtime_s": 1200},
            ][: len(job_rcs)],
        }
        old_g = sys.modules.get("google")
        old_gc = sys.modules.get("google.colab")
        old_co = subprocess.check_output
        old_run = subprocess.run
        old_sleep = __import__("time").sleep
        sys.modules["google"] = fake_google
        sys.modules["google.colab"] = fake_colab
        subprocess.check_output = _fake_check_output  # type: ignore[assignment]
        subprocess.run = _fake_run  # type: ignore[assignment]
        __import__("time").sleep = lambda _s: None
        err = None
        try:
            exec(compile(patched_code, "gate_b1_week3.ipynb", "exec"), ns)
        except Exception as exc:
            err = exc
        finally:
            if old_g is None:
                sys.modules.pop("google", None)
            else:
                sys.modules["google"] = old_g
            if old_gc is None:
                sys.modules.pop("google.colab", None)
            else:
                sys.modules["google.colab"] = old_gc
            subprocess.check_output = old_co  # type: ignore[assignment]
            subprocess.run = old_run  # type: ignore[assignment]
            __import__("time").sleep = old_sleep
        return {"err": err, "launched": launched_jobs, "unassigned": bool(unassign_called)}

    # Case A: Job 1 fails (rc=1) -> Job 2 MUST NOT run AND runtime.unassign() MUST NOT fire!
    r_fail1 = _run_nb_sim(job_rcs=[1, 0], write_verified=True)
    assert isinstance(r_fail1["err"], RuntimeError)
    assert len(r_fail1["launched"]) == 1
    assert r_fail1["unassigned"] is False

    # Case B: Job 1 exits 0 but checkpoint verification on Drive failed -> MUST block unassign!
    r_unver = _run_nb_sim(job_rcs=[0], write_verified=False)
    assert isinstance(r_unver["err"], RuntimeError)
    assert r_unver["unassigned"] is False

    # Case C: Overall notebook runtime cap exceeded -> raises TimeoutError & blocks unassign!
    r_cap = _run_nb_sim(job_rcs=[0], write_verified=True, total_cap_s=10.0)
    assert isinstance(r_cap["err"], TimeoutError)
    assert len(r_cap["launched"]) == 0
    assert r_cap["unassigned"] is False

    # Case D: All jobs succeed AND verified on Drive -> calls runtime.unassign()!
    r_ok = _run_nb_sim(job_rcs=[0, 0], write_verified=True)
    assert r_ok["err"] is None
    assert len(r_ok["launched"]) == 2
    assert r_ok["unassigned"] is True


def test_b1_torch_unified_101_kv_cache_and_eval_parity(tmp_path: Path) -> None:
    """PyTorch test (runs on Colab): verifies FP32 projector parity, 4-quadrant KV-cache check, A4 unit conflict, and resume guard."""
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from embodied_rl.b1.evaluate import evaluate_unit_conflict_control
    from embodied_rl.b1.train import _load_trainer_checkpoint, _save_trainer_checkpoint

    cfg = load_b1_config(CONFIG_PATH)
    tok = _MockWordTokenizer()
    tiny_llm = Qwen2ForCausalLM(
        Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, use_cache=False)
    )
    wrapper = GateB1QwenModel.from_config(
        cfg, d_vis=16, variant="b1.1", device="cpu", llm_override=tiny_llm, tokenizer_override=tok, projector_init_seed=10101
    )
    # Isolated projector_init_seed produces bit-identical projector weights across variants!
    wrapper_ord = GateB1QwenModel.from_config(
        cfg, d_vis=16, variant="b1.1_ordered", device="cpu", llm_override=tiny_llm, tokenizer_override=tok, projector_init_seed=10101
    )
    for p1, p2 in zip(wrapper.projector.parameters(), wrapper_ord.projector.parameters(), strict=True):
        assert torch.equal(p1, p2)

    labels = _synthetic_labels(n_pairs=2)
    rng = np.random.default_rng(9)
    feats = {r["history_id"]: rng.standard_normal((4, 6, 6, 16)).astype(np.float16) for r in labels}

    # Verify identical projected visual embeddings & exact 101-question KV-cache parity across all 4 dir x goal quadrants!
    kv_json = tmp_path / "kv_parity_ep1.json"
    rep = evaluate_b1_model_split(
        wrapper,
        cfg,
        feats,
        labels,
        split_name="dev",
        prompt_mode="semantic_transfer",
        predictions_path=tmp_path / "preds.jsonl",
        run_kv_parity_check=True,
        n_kv_parity_pairs=2,
        kv_parity_out_path=kv_json,
        strict_kv_parity=True,
    )
    assert rep["n_histories_evaluated"] == 4
    kvp = rep["kv_cache_action_parity"]
    assert kvp is not None and kv_json.exists()
    assert kvp["n_decisions_checked"] == 8  # 2 pairs x 2 dirs x 2 goals!
    assert kvp["quadrant_counts"] == {"neg_lower": 2, "neg_upper": 2, "pos_lower": 2, "pos_upper": 2}
    assert kvp["argmax_match_rate"] == 1.0
    assert kvp["success_to_fail_flips"] == 0
    assert kvp["max_logit_diff"] < 1e-4
    assert kvp["parity_passed"] is True

    # Verify Experiment A4 unit-conflict control runs cleanly
    uc = evaluate_unit_conflict_control(wrapper, cfg, feats, labels)
    assert "unit_conflict_accuracy" in uc

    # Verify strict resume compatibility guard rejects mismatched training horizon / seed!
    opt = torch.optim.AdamW(wrapper.parameter_groups(lr_projector=1e-4))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    ckpt_res = _save_trainer_checkpoint(
        wrapper, opt, sched, tmp_path / "ckpt_res", {"variant": "b1.1", "seed": 101, "planned_total_updates": 750}
    )
    with pytest.raises(ValueError, match="Resume compatibility mismatch"):
        _load_trainer_checkpoint(wrapper, opt, sched, ckpt_res, expected_meta={"variant": "b1.1", "seed": 101, "planned_total_updates": 250})
    with pytest.raises(ValueError, match="missing in saved checkpoint"):
        _load_trainer_checkpoint(wrapper, opt, sched, ckpt_res, expected_meta={"variant": "b1.1", "seed": 101, "planned_total_updates": 750, "clip_mode": "full"})

    # Verify strict b1.2 missing-LoRA fail & audit variant mismatch guard
    ckpt_b11 = wrapper.save_checkpoint(tmp_path / "ckpt_b11_guard")
    wrapper_b12 = GateB1QwenModel.from_config(
        cfg, d_vis=16, variant="b1.1_code", device="cpu", llm_override=tiny_llm, tokenizer_override=tok
    )
    with pytest.raises(ValueError, match="variant mismatch"):
        wrapper_b12.load_checkpoint(ckpt_b11)


def test_b1_rclone_sync_and_colab_runner_zero_popup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero-popup rclone Drive sync: owner guard, generationed hash verification, corrupt-flat immunity, and runner bypass of drivemount."""
    import hashlib
    import os
    import stat
    import subprocess
    import sys
    import tarfile

    from embodied_rl.b1.rclone_sync import (
        restore_dataset_from_rclone,
        restore_verified_generation_from_rclone,
        sync_checkpoint_generation_to_rclone,
        upload_file_and_verify_rclone,
        verify_rclone_drive_owner_guard,
    )

    remote_root_fs = tmp_path / "mock_drive_fs"
    remote_root_fs.mkdir()
    mock_rclone = tmp_path / "mock_rclone"
    mock_rclone.write_text(
        f"""#!{sys.executable}
import fnmatch, hashlib, os, shutil, sys
from pathlib import Path

ROOT = Path({str(remote_root_fs)!r})

def resolve(spec: str) -> Path:
    if ":" in spec:
        _, rel = spec.split(":", 1)
        return ROOT / rel.lstrip("/")
    return Path(spec)

args = sys.argv[1:]
# Strip --config <p>
clean = []
i = 0
while i < len(args):
    if args[i] == "--config":
        i += 2
        continue
    clean.append(args[i])
    i += 1

cmd = clean[0]
rest = clean[1:]

if cmd == "cat":
    p = resolve(rest[0])
    if not p.is_file():
        sys.stderr.write("not found\\n")
        sys.exit(3)
    sys.stdout.buffer.write(p.read_bytes())
elif cmd == "lsf":
    dirs_only = "--dirs-only" in rest
    files_only = "--files-only" in rest
    target = [x for x in rest if not x.startswith("--")][0]
    p = resolve(target)
    if not p.exists():
        sys.exit(3)
    for item in sorted(p.iterdir()):
        if dirs_only and not item.is_dir():
            continue
        if files_only and not item.is_file():
            continue
        print(item.name + ("/" if item.is_dir() else ""))
elif cmd == "copyto":
    src, dst = resolve(rest[0]), resolve(rest[1])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
elif cmd == "copy":
    excludes = []
    pos = []
    j = 0
    while j < len(rest):
        if rest[j] == "--exclude":
            excludes.append(rest[j + 1])
            j += 2
        elif rest[j] in ("--transfers", "--checkers"):
            j += 2
        else:
            pos.append(rest[j])
            j += 1
    src, dst = resolve(pos[0]), resolve(pos[1])
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(src).as_posix()
        if any(fnmatch.fnmatch(rel, pat) or (pat.endswith("/**") and rel.startswith(pat[:-3] + "/")) for pat in excludes):
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, out)
elif cmd == "hashsum":
    algo = rest[0]
    target = resolve(rest[1])
    if target.is_file():
        h = hashlib.new(algo, target.read_bytes()).hexdigest()
        print(f"{{h}}  {{target.name}}")
    elif target.is_dir():
        for item in sorted(target.rglob("*")):
            if item.is_file():
                rel = item.relative_to(target).as_posix()
                h = hashlib.new(algo, item.read_bytes()).hexdigest()
                print(f"{{h}}  {{rel}}")
    else:
        sys.exit(3)
else:
    sys.stderr.write(f"unsupported mock rclone cmd: {{cmd}}\\n")
    sys.exit(2)
""",
        encoding="utf-8",
    )
    mock_rclone.chmod(mock_rclone.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("B1_RCLONE_BIN", str(mock_rclone))

    fake_conf = tmp_path / "fake_rclone.conf"
    fake_conf.write_text("[embodied_gdrive]\ntype = drive\n", encoding="utf-8")

    # 1) Owner guard rejects missing & mismatched owner_sha256, accepts exact JSON owner_sha256
    guard_sha = "abababababababababababababababababababababababababababababababab"
    guard_bytes = json.dumps({"owner_sha256": guard_sha}).encode("utf-8") + b"\n"
    with pytest.raises(RuntimeError, match="Missing Google Drive owner marker"):
        verify_rclone_drive_owner_guard("embodied_gdrive:EmbodiedRL_B1", guard_sha, config_path=fake_conf)

    drive_root = remote_root_fs / "EmbodiedRL_B1"
    drive_root.mkdir(parents=True)
    (drive_root / ".drive_owner_guard.json").write_bytes(b'{"owner_sha256": "wrong"}\n')
    with pytest.raises(RuntimeError, match="WRONG GOOGLE DRIVE ACCOUNT"):
        verify_rclone_drive_owner_guard("embodied_gdrive:EmbodiedRL_B1", guard_sha, config_path=fake_conf)

    (drive_root / ".drive_owner_guard.json").write_bytes(guard_bytes)
    assert verify_rclone_drive_owner_guard("embodied_gdrive:EmbodiedRL_B1", guard_sha, config_path=fake_conf) == guard_sha

    # 2) Generationed checkpoint sync + corrupt-flat immunity + remote generation corruption detection
    src_run = tmp_path / "src_run"
    (src_run / "ckpt_latest").mkdir(parents=True)
    (src_run / "ckpt_latest" / "projector.pt").write_bytes(b"AAAA")
    (src_run / "ckpt_latest" / "trainer_state.pt").write_bytes(b"BBBB")
    (src_run / "ckpt_latest" / "audit.json").write_text('{"variant": "b1.1"}\n', encoding="utf-8")
    (src_run / "metrics.jsonl").write_text('{"step": 100}\n', encoding="utf-8")

    remote_run = "embodied_gdrive:EmbodiedRL_B1/runs_b1/train/b1.1_full_p250_s101"
    m1 = sync_checkpoint_generation_to_rclone(src_run, remote_run, variant="b1.1", config_path=fake_conf)
    assert m1["generation"] == "gen_0001" and m1["verified"] is True

    # Corrupt flat copy on Drive -> restore MUST recover AAAA from gen_0001!
    remote_run_fs = drive_root / "runs_b1" / "train" / "b1.1_full_p250_s101"
    (remote_run_fs / "ckpt_latest" / "projector.pt").write_bytes(b"CCCC")
    rest1 = tmp_path / "rest1"
    rm1 = restore_verified_generation_from_rclone(remote_run, rest1, variant="b1.1", config_path=fake_conf)
    assert rm1 is not None and rm1["generation"] == "gen_0001"
    assert (rest1 / "ckpt_latest" / "projector.pt").read_bytes() == b"AAAA"
    assert not (rest1 / "generations").exists()

    # Second generation gen_0002 without nested generations/
    (rest1 / "ckpt_latest" / "projector.pt").write_bytes(b"DDDD")
    m2 = sync_checkpoint_generation_to_rclone(rest1, remote_run, variant="b1.1", config_path=fake_conf)
    assert m2["generation"] == "gen_0002"
    assert not (remote_run_fs / "generations" / "gen_0002" / "generations").exists()

    # Corrupt gen_0002 on Drive -> restore MUST fail with SHA-256 corruption error!
    (remote_run_fs / "generations" / "gen_0002" / "ckpt_latest" / "projector.pt").write_bytes(b"XXXX")
    with pytest.raises(RuntimeError, match="SHA-256 corruption"):
        restore_verified_generation_from_rclone(remote_run, tmp_path / "rest_bad", variant="b1.1", config_path=fake_conf)

    # 3) Single-file upload + verify
    rep_f = tmp_path / "report.tar.gz"
    rep_f.write_bytes(b"report-payload-123")
    ok_u, sha_u = upload_file_and_verify_rclone(
        rep_f, "embodied_gdrive:EmbodiedRL_B1/runs_b1/train/b1.1_full_p250_s101/report.tar.gz", config_path=fake_conf
    )
    assert ok_u is True and sha_u == hashlib.sha256(b"report-payload-123").hexdigest()

    # 4) Fast tar + mode-selective dataset restore
    ds_remote_fs = drive_root / "data_b1" / "932a8ea02942"
    (ds_remote_fs / "features" / "train_full_g6_111").mkdir(parents=True)
    (ds_remote_fs / "features" / "train_full_g6_111" / "index.json").write_text("{}", encoding="utf-8")
    (ds_remote_fs / "features" / "train_repeat_last_g6_222").mkdir(parents=True)
    (ds_remote_fs / "features" / "train_repeat_last_g6_222" / "index.json").write_text("{}", encoding="utf-8")
    tmp_sp = tmp_path / "mk_sp" / "train"
    tmp_sp.mkdir(parents=True)
    (tmp_sp / "labels.jsonl").write_text('{"ok": true}\n', encoding="utf-8")
    with tarfile.open(ds_remote_fs / "splits_train.tar", "w") as tf:
        tf.add(tmp_sp, arcname="train")

    local_ds = tmp_path / "local_ds_rclone"
    restore_dataset_from_rclone(
        "embodied_gdrive:EmbodiedRL_B1/data_b1/932a8ea02942",
        local_ds,
        [("train", ["full"])],
        config_path=fake_conf,
    )
    assert (local_ds / "splits" / "train" / "labels.jsonl").exists()
    assert (local_ds / "features" / "train_full_g6_111" / "index.json").exists()
    assert not (local_ds / "features" / "train_repeat_last_g6_222").exists()

    # 5) Verify run_b1_colab_train.sh SKIPS `colab drivemount` when --rclone-conf is present!
    repo_root = Path(__file__).resolve().parent.parent
    log_rc = tmp_path / "mock_colab_rclone.jsonl"
    mock_colab = tmp_path / "mock_colab_rc"
    mock_colab.write_text(
        f"""#!{sys.executable}
import json, sys, tarfile
from pathlib import Path
log_p = Path({str(log_rc)!r})
args = sys.argv[1:]
cmd = args[0] if args else ""
with log_p.open("a", encoding="utf-8") as f:
    f.write(json.dumps({{"cmd": cmd, "args": args}}) + "\\n")
if cmd == "whoami":
    print("Email: test.personal@example.com")
elif cmd == "usage":
    print("Current balance: 340.00 compute units")
elif cmd == "download":
    dst = Path(args[-1])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:gz") as tf:
        pass
""",
        encoding="utf-8",
    )
    mock_colab.chmod(mock_colab.stat().st_mode | stat.S_IEXEC)
    env_rc = os.environ.copy()
    env_rc["EXPECTED_GOOGLE_EMAIL"] = "test.personal@example.com"
    env_rc["DRIVE_GUARD_SHA256"] = guard_sha
    env_rc["CU_LEDGER_FILE"] = str(tmp_path / "cu_rc.jsonl")
    p_rc = subprocess.run(
        [
            "bash",
            str(repo_root / "scripts" / "run_b1_colab_train.sh"),
            "--phase",
            "train",
            "--variant",
            "b1.1",
            "--drive-cache",
            "/content/drive/MyDrive/EmbodiedRL_B1",
            "--rclone-conf",
            str(fake_conf),
            "--out-dir",
            str(tmp_path / "rc_out"),
            "--colab-bin",
            str(mock_colab),
        ],
        cwd=repo_root,
        env=env_rc,
        capture_output=True,
        text=True,
    )
    assert p_rc.returncode == 0, f"stderr={p_rc.stderr}\nstdout={p_rc.stdout}"
    rc_calls = [json.loads(ln) for ln in log_rc.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rc_cmds = [c["cmd"] for c in rc_calls]
    assert "drivemount" not in rc_cmds, f"drivemount MUST be skipped when rclone config is active! calls={rc_cmds}"
    uploads = [c["args"] for c in rc_calls if c["cmd"] == "upload"]
    assert any("/tmp/.embodied_rclone.conf" in u for u in uploads)
    exec_args = next(c["args"] for c in rc_calls if c["cmd"] == "exec")
    assert "B1_RCLONE_REMOTE=embodied_gdrive:EmbodiedRL_B1" in exec_args
    assert "B1_RCLONE_CONF=/tmp/.embodied_rclone.conf" in exec_args


def test_b1_ranking_updates_and_eval_diagnostics() -> None:
    """Verify pairwise ranking batch builder (shared template per pair, unsolvable BCE fallback) and new eval diagnostics."""
    from embodied_rl.b1.evaluate import (
        _compute_best_threshold_bacc,
        _compute_roc_auc,
        compute_adjacent_action_pair_wlt,
        evaluate_gate_p_criteria,
    )
    from embodied_rl.b1.train import build_b1_ranking_updates

    cfg = load_b1_config(CONFIG_PATH)
    labels = _synthetic_labels(n_pairs=6)
    # Make one history/goal unsolvable so we verify single-class fallback stays is_ranking_pair=False!
    labels[0]["action_success"][1] = [False] * len(labels[0]["action_success"][1])

    batches1, st1 = build_b1_ranking_updates(labels, cfg, seed=101, epoch=0, eff_bs=16)
    batches2, _ = build_b1_ranking_updates(labels, cfg, seed=101, epoch=0, eff_bs=16)
    assert batches1 == batches2
    assert st1["action_loss_type"] == "rank"
    assert st1["single_class_goal_cases"] >= 1
    assert st1["n_ranking_pairs"] == st1["n_action_units"] - st1["single_class_goal_cases"]
    assert st1["n_action_examples"] == st1["n_obs_examples"]

    n_rank_seen = 0
    n_single_seen = 0
    for b in batches1:
        assert len(b.action_units) <= 4
        assert len(b.obs_examples) <= 8
        for u in b.action_units:
            assert u.first.history_id == u.second.history_id
            assert u.first.goal_idx == u.second.goal_idx
            # Same prompt template wording for both candidates (only the offset phrase differs!)
            # Strip offset number/direction substring -> prefix/suffix structure matches
            assert (u.first.question.split("?")[0].endswith("zone") == u.second.question.split("?")[0].endswith("zone"))
            if u.is_ranking_pair:
                assert u.first.label == 1.0 and u.second.label == 0.0
                n_rank_seen += 1
            else:
                assert u.first.label == u.second.label
                n_single_seen += 1
    assert n_rank_seen == st1["n_ranking_pairs"] and n_single_seen == st1["single_class_goal_cases"]

    # Adjacent wins/losses/ties breakdown
    w, l, t = compute_adjacent_action_pair_wlt(
        np.array([1.0, 1.0, 2.0, 0.5]),
        np.array([False, True, True, False]),
    )
    assert (w, l, t) == (1, 0, 1)  # (0,1) is tie, (2,3) is win!

    # Threshold-free obs calibration diagnostic separates shifted threshold from noise + exact ROC-AUC
    yt = np.array([False, False, False, True, True, True])
    ys_shifted = np.array([-6.0, -5.8, -5.5, -4.0, -3.5, -3.0])  # all < 0 -> bacc@0 = 0.5, best_thresh = 1.0!
    best_bacc, best_th = _compute_best_threshold_bacc(yt, ys_shifted)
    assert best_bacc == 1.0 and best_th is not None and -5.5 < best_th < -4.0
    assert _compute_roc_auc(yt, ys_shifted) == 1.0
    assert _compute_roc_auc(yt, np.zeros_like(ys_shifted)) == 0.5

    # P1.1 Regression: Ranking builder MUST select 100.0% IDENTICAL (history_id, goal_idx, offset_mm, label) actions as BCE across epochs!
    labels_250 = _synthetic_labels(n_pairs=250)
    for ep_i in (0, 1, 2):
        bce_exs, _ = build_b1_training_examples(labels_250, cfg, seed=101, epoch=ep_i, n_pairs=250)
        rk_batches, _ = build_b1_ranking_updates(labels_250, cfg, seed=101, epoch=ep_i, n_pairs=250, eff_bs=16)
        bce_act_set = sorted(
            (e.history_id, e.goal_idx, e.offset_mm, e.label) for e in bce_exs if e.kind == "action"
        )
        rk_act_set = sorted(
            (e.history_id, e.goal_idx, e.offset_mm, e.label)
            for b in rk_batches
            for u in b.action_units
            for e in (u.first, u.second)
        )
        assert rk_act_set == bce_act_set, f"Action selection drifted between BCE and Rank in epoch {ep_i}!"

    # P0.3 Regression: Enforceable scientific Gate P criteria (all 7 checks + negative cases)
    good_eval = {
        "task_metrics": {
            "n_complete_roots": 200,
            "n_decisions": 800,
            "overall_success": 0.14,
            "top1_tie_rate": 0.02,
            "median_top1_top2_margin": 0.05,
        },
        "kv_cache_action_parity": {
            "n_decisions_checked": 128,
            "quadrant_counts": {"neg_lower": 32, "neg_upper": 32, "pos_lower": 32, "pos_upper": 32},
            "argmax_match_rate": 0.9844,
            "success_to_fail_flips": 0,
            "max_logit_diff": 0.01,
        },
    }
    gp_ok = evaluate_gate_p_criteria(good_eval)
    assert gp_ok["gate_p_passed"] is True and gp_ok["failures"] == []

    # Test every Gate P failure condition individually
    bad_cases = [
        ("top1_tie_rate", lambda d: d["task_metrics"].__setitem__("top1_tie_rate", 0.10)),
        ("argmax_match_rate", lambda d: d["kv_cache_action_parity"].__setitem__("argmax_match_rate", 0.9765)),
        ("success_to_fail_flips", lambda d: d["kv_cache_action_parity"].__setitem__("success_to_fail_flips", 1)),
        ("n_complete_roots", lambda d: d["task_metrics"].__setitem__("n_complete_roots", 199)),
        ("n_decisions", lambda d: d["task_metrics"].__setitem__("n_decisions", 796)),
        ("kv_decisions", lambda d: d["kv_cache_action_parity"].__setitem__("n_decisions_checked", 124)),
        ("quadrant_counts", lambda d: d["kv_cache_action_parity"]["quadrant_counts"].__setitem__("pos_upper", 31)),
    ]
    for cname, mutator in bad_cases:
        copy_ev = json.loads(json.dumps(good_eval))
        mutator(copy_ev)
        gp_bad = evaluate_gate_p_criteria(copy_ev)
        assert gp_bad["gate_p_passed"] is False and len(gp_bad["failures"]) >= 1, f"Gate P missed failure: {cname}"

    # P0.1 + P0.3 Real Notebook Regression: Verify VALID_PHASES includes 'gate_p' AND real notebook JOBS blocks Job 2 when Gate P fails!
    import importlib.util
    import sys
    import tarfile
    import types

    repo_root = Path(__file__).resolve().parent.parent
    spec_j = importlib.util.spec_from_file_location("colab_b1_train_job_chk", repo_root / "scripts" / "colab_b1_train_job.py")
    assert spec_j is not None and spec_j.loader is not None
    mod_j = importlib.util.module_from_spec(spec_j)
    spec_j.loader.exec_module(mod_j)
    assert "gate_p" in mod_j.VALID_PHASES

    nb = json.loads((repo_root / "notebooks" / "gate_b1_week3.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell1_code, cell2_code = code_cells[0], code_cells[1]

    import tempfile

    def _run_real_nb_gate_p(*, gate_p_passed: bool) -> dict:
        with tempfile.TemporaryDirectory(prefix="nb_gate_p_") as td:
            sim_root = Path(td)
            drive_dir = sim_root / "drive"
            drive_dir.mkdir(parents=True)
            guard_sha = "abababababababababababababababababababababababababababababababab"
            (drive_dir / ".drive_owner_guard.json").write_text(json.dumps({"owner_sha256": guard_sha}), encoding="utf-8")
            src_tar = drive_dir / "embodied_rl_src.tar.gz"
            with tarfile.open(src_tar, "w:gz") as tf:
                pass
            launched: list[tuple[str, str]] = []
            unassigned: list[bool] = []
            fake_colab = types.ModuleType("google.colab")
            fake_colab.drive = types.SimpleNamespace(mount=lambda _p: None)
            fake_colab.runtime = types.SimpleNamespace(unassign=lambda: unassigned.append(True))
            fake_colab.userdata = types.SimpleNamespace(get=lambda _name: guard_sha)  # The Colab secret.
            fake_google = types.ModuleType("google")
            fake_google.colab = fake_colab

            def _fake_run(_cmd, **kw):
                env = kw["env"]
                ph = env["B1_PHASE"]
                rn = env["B1_RUN_NAME"]
                assert ph in mod_j.VALID_PHASES
                launched.append((ph, rn))
                vdir = drive_dir / "runs_b1" / ph / rn
                vdir.mkdir(parents=True, exist_ok=True)
                vdoc = {
                    "training_ok": True,
                    "checkpoint_verified": True,
                    "drive_sync_verified": True,
                    "gate_p_passed": gate_p_passed if ph == "gate_p" else None,
                    "gate_p_failures": ([] if gate_p_passed else ["top1_tie_rate=0.51 >= 0.1"]) if ph == "gate_p" else [],
                }
                (vdir / "job_verification.json").write_text(json.dumps(vdoc), encoding="utf-8")
                return types.SimpleNamespace(returncode=0)

            ns: dict = {}
            exec(compile(cell1_code.replace("RUN_GATE_P = False", "RUN_GATE_P = True"), "gate_b1_week3.ipynb", "exec"), ns)
            ns["DRIVE_CACHE"] = str(drive_dir)
            ns["SRC_TAR_ON_DRIVE"] = str(src_tar)
            ns["RUN_TESTS_ON_FIRST_JOB"] = False
            patched2 = cell2_code.replace("/content/embodied_rl_src.tar.gz", str(sim_root / "src.tar.gz")).replace(
                "/content/EmbodiedRL", str(sim_root / "repo")
            )
            old_g, old_gc = sys.modules.get("google"), sys.modules.get("google.colab")
            old_co, old_run, old_sleep = subprocess.check_output, subprocess.run, __import__("time").sleep
            sys.modules["google"], sys.modules["google.colab"] = fake_google, fake_colab
            subprocess.check_output = lambda *_a, **_k: "NVIDIA L4, 23034 MiB"  # type: ignore[assignment]
            subprocess.run = _fake_run  # type: ignore[assignment]
            __import__("time").sleep = lambda _s: None
            err = None
            try:
                exec(compile(patched2, "gate_b1_week3.ipynb", "exec"), ns)
            except Exception as exc:
                err = exc
            finally:
                if old_g is None:
                    sys.modules.pop("google", None)
                else:
                    sys.modules["google"] = old_g
                if old_gc is None:
                    sys.modules.pop("google.colab", None)
                else:
                    sys.modules["google.colab"] = old_gc
                subprocess.check_output = old_co  # type: ignore[assignment]
                subprocess.run = old_run  # type: ignore[assignment]
                __import__("time").sleep = old_sleep
            return {"err": err, "launched": launched, "unassigned": bool(unassigned)}

    # Gate P technically succeeds (rc=0, Drive synced) but scientifically FAILS -> MUST block Job 2 AND unassign cleanly!
    res_gp_fail = _run_real_nb_gate_p(gate_p_passed=False)
    assert isinstance(res_gp_fail["err"], RuntimeError) and "GATE P FAILED" in str(res_gp_fail["err"])
    assert len(res_gp_fail["launched"]) == 1 and res_gp_fail["launched"][0][0] == "gate_p"
    assert res_gp_fail["unassigned"] is True

    # Gate P passes -> Job 2 (B1.1-Rank) proceeds and unassigns cleanly!
    res_gp_ok = _run_real_nb_gate_p(gate_p_passed=True)
    assert res_gp_ok["err"] is None
    assert len(res_gp_ok["launched"]) == 2
    assert res_gp_ok["launched"][0][0] == "gate_p" and res_gp_ok["launched"][1][0] == "train"
    assert res_gp_ok["unassigned"] is True

    # Goal-swap and top1-tie diagnostics in summarize_predictions_records
    labels2 = _synthetic_labels(n_pairs=2)
    preds = []
    for r in labels2:
        for g_idx, g_name in enumerate(("upper", "lower")):
            # Identical flat scores for both goals -> 100% same action + 100% top1 tie rate!
            preds.append(
                {
                    "root_id": r["root_id"],
                    "history_id": r["history_id"],
                    "goal_idx": g_idx,
                    "goal_name": g_name,
                    "scores_49": [0.25] * 49,
                }
            )
    summ = summarize_predictions_records(preds, labels2)
    assert summ["goal_swap_same_action_rate"] == 1.0
    assert summ["top1_tie_rate"] == 1.0
    assert summ["median_top1_top2_margin"] == 0.0
    assert summ["adjacent_action_pair_wlt"][0] == 0 and summ["adjacent_action_pair_wlt"][2] > 0


def test_b1_torch_fp32_yes_no_head_and_ranking_trainer(tmp_path: Path) -> None:
    """PyTorch test (runs on Colab CUDA/CPU): verifies FP32 Yes/No projection parity (logits + grads) & B1.1-Rank training + resume."""
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from embodied_rl.b1.train import train_b1_variant

    cfg = load_b1_config(CONFIG_PATH)
    tok = _MockWordTokenizer()
    tiny_llm = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            use_cache=False,
        )
    )
    wrapper = GateB1QwenModel.from_config(
        cfg, d_vis=16, variant="b1.1", device="cpu", llm_override=tiny_llm, tokenizer_override=tok, projector_init_seed=10101
    )

    # 1) Verify direct FP32 Yes/No projection matches full FP32 lm_head on BOTH logits AND projector gradients!
    torch.manual_seed(7)
    vis = torch.randn(2, 4, 6, 6, 16)
    qs = [
        format_action_question(cfg, 48, "upper", prompt_mode="train", template_idx=0),
        format_action_question(cfg, -48, "lower", prompt_mode="train", template_idx=0),
    ]
    wrapper.projector.zero_grad(set_to_none=True)
    sc_fast = wrapper.score_binary(vis, qs, include_vision=True)
    sc_fast.sum().backward()
    grads_fast = [p.grad.detach().clone() for p in wrapper.projector.parameters()]

    # Reference: run full tiny_llm(..., use_cache=False).logits in FP32
    wrapper.projector.zero_grad(set_to_none=True)
    emb_dtype = tiny_llm.get_input_embeddings().weight.dtype
    vis_emb = wrapper._project_visual_features(vis, emb_dtype)
    seqs = []
    lens = []
    for i, q in enumerate(qs):
        p_ids, s_ids = split_prompt_around_video_marker(tok, q, n_visual_tokens=vis_emb.shape[1], max_seq_len=wrapper.max_seq_len)
        parts = ([wrapper._embed_tokens(p_ids)] if p_ids else []) + [vis_emb[i]] + ([wrapper._embed_tokens(s_ids)] if s_ids else [])
        seqs.append(torch.cat(parts, dim=0))
        lens.append(int(seqs[-1].shape[0]))
    max_l = max(lens)
    inp = torch.zeros((2, max_l, 64), dtype=emb_dtype)
    mask = torch.zeros((2, max_l), dtype=torch.long)
    for i, sq in enumerate(seqs):
        inp[i, : lens[i]] = sq
        mask[i, : lens[i]] = 1
    pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    out_ref = tiny_llm(inputs_embeds=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
    b_idx = torch.arange(2)
    l_pos = torch.tensor([l - 1 for l in lens], dtype=torch.long)
    sc_ref = out_ref.logits[b_idx, l_pos, wrapper.yes_token_id].float() - out_ref.logits[b_idx, l_pos, wrapper.no_token_id].float()
    sc_ref.sum().backward()
    grads_ref = [p.grad.detach().clone() for p in wrapper.projector.parameters()]

    assert float((sc_fast.detach() - sc_ref.detach()).abs().max().item()) < 1e-5
    for gf, gr in zip(grads_fast, grads_ref, strict=True):
        assert float((gf - gr).abs().max().item()) < 1e-5

    # 1b) CUDA/BF16 numerical precision test (runs on Colab L4): confirms FP32 Yes/No head matches FP32 lm_head on BF16 hidden states!
    if torch.cuda.is_available():
        tiny_cuda = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=512,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                use_cache=False,
            )
        ).to(device="cuda", dtype=torch.bfloat16)
        wrap_cu = GateB1QwenModel.from_config(
            cfg, d_vis=16, variant="b1.1", device="cuda", llm_override=tiny_cuda, tokenizer_override=tok, projector_init_seed=10101
        )
        with torch.inference_mode():
            h_bf16 = torch.randn((16, 64), device="cuda", dtype=torch.bfloat16) * 3.0
            sc_fp32_fast = wrap_cu._project_yes_no_fp32(h_bf16)
            lm_h = tiny_cuda.get_output_embeddings()
            full_fp32 = torch.nn.functional.linear(h_bf16.float(), lm_h.weight.float(), lm_h.bias.float() if lm_h.bias is not None else None)
            sc_fp32_ref = full_fp32[:, wrap_cu.yes_token_id] - full_fp32[:, wrap_cu.no_token_id]
            assert float((sc_fp32_fast - sc_fp32_ref).abs().max().item()) < 1e-4

    # 2) Verify end-to-end B1.1-Rank training + mid-epoch resume + raw obs predictions + train_sub eval!
    ds_root = tmp_path / "ds_rank"
    from embodied_rl.b1.dataset import get_dataset_dir

    ds_dir = get_dataset_dir(cfg, out_dir=ds_root)
    rng = np.random.default_rng(13)
    for sp in ("train", "val"):
        sp_dir = ds_dir / "splits" / sp
        sp_dir.mkdir(parents=True)
        lbls = _synthetic_labels(n_pairs=4)
        for r in lbls:
            r["root_id"] = f"{sp}_{r['root_id']}"
            r["history_id"] = f"{sp}_{r['history_id']}"
        (sp_dir / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in lbls) + "\n", encoding="utf-8")
        (sp_dir / "manifest.jsonl").write_text(
            "\n".join(json.dumps({"root_id": r["root_id"], "history_id": r["history_id"]}) for r in lbls) + "\n",
            encoding="utf-8",
        )
        from embodied_rl.b1.vision import resolve_vision_cache_dir

        cdir = resolve_vision_cache_dir(cfg, sp, out_dir=ds_root, clip_mode="full")
        cdir.mkdir(parents=True)
        arr = rng.standard_normal((len(lbls), 4, 6, 6, 16)).astype(np.float16)
        shard_p = cdir / "shard_0000.npz"
        np.savez(shard_p, features=arr, history_ids=np.asarray([r["history_id"] for r in lbls]))
        import hashlib

        s_sha = hashlib.sha256(shard_p.read_bytes()).hexdigest()
        (cdir / "index.json").write_text(
            json.dumps(
                {
                    "cache_key": cdir.name,
                    "split": sp,
                    "clip_mode": "full",
                    "n_time": 4,
                    "pool_grid": 6,
                    "d_vis": 16,
                    "n_visual_tokens": 144,
                    "total_clips": len(lbls),
                    "shards": {"shard_0000.npz": {"sha256": s_sha, "n_clips": len(lbls)}},
                }
            ),
            encoding="utf-8",
        )

    cfg_small = json.loads(json.dumps(cfg))
    cfg_small["training"]["micro_batch"] = 4
    cfg_small["training"]["grad_accum"] = 2  # eff_bs = 8 -> 2 action units + 4 obs per update -> 4 updates/epoch
    cfg_small["training"]["kv_parity_eval_pairs"] = 2

    run_dir = tmp_path / "rank_run"
    # Stop mid-epoch at update 2, then resume to complete 2 full epochs!
    train_b1_variant(
        cfg_small,
        variant="b1.1",
        clip_mode="full",
        action_loss_type="rank",
        train_split="train",
        val_split="val",
        n_pairs=4,
        seed=101,
        max_epochs=2,
        max_updates=2,
        intermediate_val_pairs=2,
        train_eval_pairs=2,
        run_dir=run_dir,
        out_dir=ds_root,
        llm_override=tiny_llm,
        tokenizer_override=tok,
    )
    cost = train_b1_variant(
        cfg_small,
        variant="b1.1",
        clip_mode="full",
        action_loss_type="rank",
        train_split="train",
        val_split="val",
        n_pairs=4,
        seed=101,
        max_epochs=2,
        intermediate_val_pairs=2,
        train_eval_pairs=2,
        run_dir=run_dir,
        out_dir=ds_root,
        llm_override=tiny_llm,
        tokenizer_override=tok,
    )
    assert cost["action_loss_type"] == "rank" and cost["best_epoch"] == 2
    assert (run_dir / "obs_predictions_val_ep2.jsonl").exists()
    assert (run_dir / "kv_parity_val_ep2.json").exists()
    assert not (run_dir / "kv_parity_val_ep1.json").exists()  # skipped on fast intermediate epoch!
    ep_rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ep_ends = [r for r in ep_rows if r.get("event") == "epoch_end"]
    assert len(ep_ends) == 2
    assert ep_ends[0]["val_is_full_split"] is False and ep_ends[1]["val_is_full_split"] is True
    assert ep_ends[1]["loss_action_rank"] is not None and ep_ends[1]["train_pair_accuracy"] is not None
    assert ep_ends[1]["train_sub_task_success"] is not None and ep_ends[1]["val_goal_swap_same_action"] is not None
