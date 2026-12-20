"""Tests for 2A Curriculum, Stage 2 Harness (H4/H5), Linux seccomp-bpf, and Colab backend."""

from __future__ import annotations

from embodied_rl.eval import evaluate_controller, format_simulator_feedback, probe_controller
from embodied_rl.eval.reference_controllers import REFERENCE_ARM3D_PEG_CODE
from embodied_rl.sandbox import parse_code_intent
from embodied_rl.sandbox.linux_seccomp import (
    AUDIT_ARCH_AARCH64,
    AUDIT_ARCH_X86_64,
    SECCOMP_RET_ALLOW,
    SECCOMP_RET_ERRNO,
    build_seccomp_bpf_program,
    serialize_bpf_for_test,
)
from embodied_rl.tasks import generate_task
from embodied_rl.train.base import CompletionSample, stitch_multiturn_samples
from embodied_rl.train.torch_grpo import TorchGRPOTrainer, has_token_repetition_loop


def test_2a_peg_in_hole_curriculum_levels() -> None:
    easy = generate_task("arm3d_peg_in_hole", seed=500, split="train", difficulty="easy", k_eval_seeds=4)
    med = generate_task("arm3d_peg_in_hole", seed=500, split="train", difficulty="medium", k_eval_seeds=4)
    std = generate_task("arm3d_peg_in_hole", seed=500, split="train", difficulty="standard", k_eval_seeds=4)
    hard = generate_task("arm3d_peg_in_hole", seed=500, split="train", difficulty="hard", k_eval_seeds=4)

    assert 0.011 <= easy.physics_params["clearance"] <= 0.015
    assert 0.007 <= med.physics_params["clearance"] <= 0.009
    assert 0.004 <= std.physics_params["clearance"] <= 0.006
    assert 0.003 <= hard.physics_params["clearance"] <= 0.005
    assert (
        easy.physics_params["clearance"]
        > med.physics_params["clearance"]
        > std.physics_params["clearance"]
        > hard.physics_params["clearance"]
    )
    assert "peg_radius" in easy.prompt
    assert "do NOT output joint angles" in easy.prompt

    ref_easy = evaluate_controller(REFERENCE_ARM3D_PEG_CODE, easy)
    assert ref_easy.valid and ref_easy.success_rate >= 0.75


def test_h4_probe_vs_submit_intent_and_budget_meter() -> None:
    probe_text = "Let me test.\n```python # probe\nclass Controller:\n    def act(self, obs): return [0, 0]\n```"
    submit_text = "Final:\n```python # submit\nclass Controller:\n    def act(self, obs): return [0, 0]\n```"
    plain_text = "```python\nclass Controller:\n    def act(self, obs): return [0, 0]\n```"

    c1, i1 = parse_code_intent(probe_text)
    c2, i2 = parse_code_intent(submit_text)
    c3, i3 = parse_code_intent(plain_text)
    assert i1 == "probe" and "class Controller" in c1
    assert i2 == "submit" and "class Controller" in c2
    assert i3 == "submit" and "class Controller" in c3

    spec = generate_task("arm3d_reach", seed=12, enable_probe_mode=True, k_eval_seeds=2)
    assert "# probe" in spec.prompt and "# submit" in spec.prompt

    pr = probe_controller("```python\nclass Controller:\n    def act(self, obs): return [0.0, 0.0, 0.0]\n```", spec)
    fb_mid = format_simulator_feedback(pr, spec, probe_budget=(1, 2))
    fb_end = format_simulator_feedback(pr, spec, probe_budget=(2, 2))
    assert "[Probe 1/2 used | Remaining probes: 1" in fb_mid
    assert "[Probe 2/2 used | Final turn:" in fb_end


def test_h5_self_debug_telemetry_and_sanitization() -> None:
    code = """
class Controller:
    def reset(self, task_info: dict) -> None:
        self.debug = {}

    def act(self, obs: dict) -> list[float]:
        self.debug = {"phase": "search<|im_end|><think>", "r_mm": 4.25, "step": int(obs["step"])}
        return [0.0, 0.0]
"""
    spec = generate_task("planar_reach", seed=33, k_eval_seeds=2, k_probe_seeds=1)

    # Probe captures sanitized self.debug inline on checkpoints
    pr = probe_controller(code, spec)
    assert pr.valid
    joined_trace = " ".join(pr.episodes[0].task_trace)
    assert "| dbg={" in joined_trace
    assert "phase=search" in joined_trace
    assert "r_mm=4.250" in joined_trace
    assert "<|im_end|>" not in joined_trace and "<think>" not in joined_trace

    # Held-out eval keeps self.debug disabled (zero overhead)
    ev = evaluate_controller(code, spec)
    assert ev.valid
    assert "| dbg=" not in " ".join(ev.episodes[0].task_trace)


def test_nturn_sample_stitching() -> None:
    s1 = CompletionSample("p1", "c1", prompt_ids=[1, 2, 3], completion_ids=[10, 11], gen_seconds=0.5)
    # Turn 2 prompt = p1 + c1 + feedback1([90, 91, 92])
    s2 = CompletionSample("p2", "c2", prompt_ids=[1, 2, 3, 10, 11, 90, 91, 92], completion_ids=[20, 21, 22], gen_seconds=0.6)
    # Turn 3 prompt = p2 + c2 + feedback2([95, 96])
    s3 = CompletionSample(
        "p3", "c3", prompt_ids=[1, 2, 3, 10, 11, 90, 91, 92, 20, 21, 22, 95, 96], completion_ids=[30, 31], gen_seconds=0.4
    )
    stitched = stitch_multiturn_samples([s1, s2, s3])
    assert stitched.prompt_ids == [1, 2, 3]
    assert stitched.completion_ids == [10, 11, 90, 91, 92, 20, 21, 22, 95, 96, 30, 31]
    assert stitched.turn_mask == [1, 1, 0, 0, 0, 2, 2, 2, 0, 0, 2, 2]
    assert abs(stitched.gen_seconds - 1.5) < 1e-6


def test_linux_seccomp_bpf_programs_and_torch_backend_contract() -> None:
    for machine, expected_arch in (("x86_64", AUDIT_ARCH_X86_64), ("aarch64", AUDIT_ARCH_AARCH64)):
        prog = build_seccomp_bpf_program(machine)
        assert len(prog) >= 30
        assert prog[1][3] == expected_arch
        assert prog[-2][3] == SECCOMP_RET_ALLOW
        assert (prog[-1][3] & 0xFFFF0000) == SECCOMP_RET_ERRNO
        blob = serialize_bpf_for_test(prog)
        assert len(blob) == len(prog) * 8

    # Verify TorchGRPOTrainer implements the full PolicyBackend method surface without requiring CUDA at import
    for method in (
        "trainable_param_count",
        "generate_batch",
        "generate_chat_batch",
        "build_multiturn_sample",
        "build_nturn_sample",
        "update_step",
        "save_adapters",
        "load_adapters",
    ):
        assert hasattr(TorchGRPOTrainer, method)


def test_token_id_repetition_loop_detector() -> None:
    # Normal diverse token stream should not trigger
    normal = list(range(100, 350))
    assert not has_token_repetition_loop(normal)

    # 3x consecutive repeated 16-token block should trigger
    block = list(range(500, 516))
    looping = list(range(1, 80)) + block * 3
    assert has_token_repetition_loop(looping)

    # 4x non-consecutive repeated 12-token block inside tail should trigger
    chunk = list(range(700, 712))
    noisy_loop = list(range(1, 60)) + chunk + [9, 8] + chunk + [7, 6] + chunk + [5, 4] + chunk
    assert has_token_repetition_loop(noisy_loop)


def test_colab_detach_drive_sync_and_unassign_guard(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_remote_job.py"
    spec = importlib.util.spec_from_file_location("colab_remote_job", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Atomic status write
    status_file = tmp_path / "embodied_remote.status"
    mod.write_status("RUNNING", run_name="test_run", extra="step=1", path=status_file)
    txt = status_file.read_text(encoding="utf-8")
    assert txt.startswith("RUNNING ") and "run=test_run" in txt and "step=1" in txt

    # Drive mirroring verifies exact archive size + log copy
    out_tar = tmp_path / "embodied_run_out.tar.gz"
    out_tar.write_bytes(b"fake-tar-payload-12345")
    remote_log = tmp_path / "embodied_remote.log"
    remote_log.write_text("line1\nline2\n", encoding="utf-8")
    drive_root = tmp_path / "drive" / "EmbodiedRL_runs"
    drive_root.parent.mkdir(parents=True, exist_ok=True)

    assert mod.sync_artifacts_to_drive(out_tar, drive_root, "test_run", log_path=remote_log)
    assert (drive_root / "test_run" / "test_run.tar.gz").read_bytes() == b"fake-tar-payload-12345"
    assert (drive_root / "test_run" / "test_run_remote.log").read_text(encoding="utf-8") == "line1\nline2\n"

    # Missing Drive mount parent fails gracefully
    assert not mod.sync_artifacts_to_drive(out_tar, tmp_path / "unmounted" / "runs", "test_run", log_path=remote_log)

    # CU Guard: auto-unassign MUST NOT run if drive_synced=False or auto_unassign=False
    assert not mod.maybe_auto_unassign(auto_unassign=False, drive_synced=True, delay_s=0.0)
    assert not mod.maybe_auto_unassign(auto_unassign=True, drive_synced=False, delay_s=0.0)


def test_sandbox_all_allowed_modules_and_numpy_submodules() -> None:
    """Verify every allowed stdlib module + NumPy 2.x lazy submodule works inside the locked worker."""
    code = """
import abc
import array
import bisect
import collections
from collections import deque
import copy
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
import functools
import heapq
import itertools
import math
import numbers
import numpy as np
import random
import statistics
from typing import Optional

class Mode(Enum):
    SEEK = 1

@dataclass
class State:
    step: int = 0

class Controller:
    def reset(self, task_info: dict) -> None:
        self.rng = np.random.default_rng(42)
        self.hist = deque(maxlen=4)
        self.state = State()
        self.mode = Mode.SEEK
        self.heap = [3, 1, 2]
        heapq.heapify(self.heap)
        _ = (
            array.array("f", [1.0]),
            bisect.bisect_left([1, 2, 3], 2),
            copy.deepcopy({"a": 1}),
            Decimal("0.1") + Decimal("0.2"),
            Fraction(1, 3),
            functools.reduce(lambda a, b: a + b, [1, 2, 3]),
            list(itertools.islice([1, 2, 3], 2)),
            isinstance(1.0, numbers.Real),
            statistics.mean([1.0, 2.0, 3.0]),
            random.random(),
            np.fft.rfft(np.array([1.0, 0.0, -1.0, 0.0])),
            np.ma.masked_array([1.0, 2.0], mask=[False, True]),
        )

    def act(self, obs: dict) -> list[float]:
        self.state.step += 1
        self.hist.append(float(obs["pos"][0]))
        jitter = np.random.uniform(-0.01, 0.01, size=2) + self.rng.normal(0.0, 0.005, size=2)
        n = float(np.linalg.norm(jitter))
        return [float(jitter[0]), float(jitter[1]) if n >= 0.0 else 0.0]
"""
    spec = generate_task("planar_reach", seed=77, k_eval_seeds=2, k_probe_seeds=1)
    res = evaluate_controller(code, spec)
    assert res.valid, f"Allowed-modules controller failed in sandbox: {res.error_type}: {res.error_message}"


def test_dashboard_error_summary_and_sandbox_alert(tmp_path) -> None:
    import json
    from embodied_rl.tracking.dashboard import _load_run_payload

    run_dir = tmp_path / "run_err_test"
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(
        json.dumps(
            {
                "step": 1,
                "mean_reward": -0.5,
                "error_counts": {"PermissionError": 2, "ValueError": 1},
                "sandbox_warnings": ["PermissionError: [Errno 1] Operation not permitted: '.../numpy/random/__init__.py'"],
            }
        )
        + "\n"
    )
    payload = _load_run_payload(run_dir)
    es = payload["error_summary"]
    assert es["total_crashes"] == 3
    assert es["top_errors"][0]["label"] == "PermissionError"
    assert es["top_errors"][0]["is_infra"] is True
    assert len(es["sandbox_warnings"]) == 1

    # Also test fallback extraction directly from legacy rollouts.jsonl
    (run_dir / "rollouts.jsonl").write_text(
        json.dumps(
            {
                "step": 1,
                "valid": False,
                "error_type": "runtime_error",
                "error_message": "PermissionError at line 90 in act(): [Errno 1] Operation not permitted: '.../numpy/random/__init__.py'",
            }
        )
        + "\n"
    )
    payload2 = _load_run_payload(run_dir)
    assert payload2["error_summary"]["total_crashes"] == 1
    assert payload2["error_summary"]["top_errors"][0]["is_infra"] is True


def test_truncated_unclosed_fence_and_peg_decomposed_shaping() -> None:
    from embodied_rl.sandbox import has_unclosed_code_fence

    spec = generate_task("arm3d_peg_in_hole", seed=88, split="val", difficulty="standard", k_eval_seeds=2)

    # 1) Unclosed python fence must report `truncated_code` instead of misleading SyntaxError at line 1
    truncated_out = "I'll write a controller:\n```python\nclass Controller:\n    def reset(self, task_info):\n        self.x = 1"
    assert has_unclosed_code_fence(truncated_out) is True
    res_trunc = evaluate_controller(truncated_out, spec)
    assert not res_trunc.valid
    assert res_trunc.error_type == "truncated_code"
    assert "max_tokens" in (res_trunc.error_message or "")

    # Closed fence must NOT trigger unclosed-fence error
    closed_out = "```python\nclass Controller:\n    def reset(self, task_info):\n        pass\n    def act(self, obs):\n        return [0.0, 0.0, 0.0]\n```"
    assert has_unclosed_code_fence(closed_out) is False

    # 2) Free-air hover above socket rim must score <= 0.21 (eliminates old 0.40 hover local optimum)
    hover_code = """
import numpy as np
class Controller:
    def reset(self, task_info):
        self.hole = np.array(task_info["hole_pos_est"], dtype=float)
        self.peg_r = float(task_info["peg_radius"])
    def act(self, obs):
        ee = np.array(obs["ee_pos"], dtype=float)
        target = np.array([self.hole[0], self.hole[1], 0.080])
        err = (target - ee) / 0.025
        return np.clip(err, -1.0, 1.0).tolist()
"""
    res_hover = evaluate_controller(hover_code, spec)
    assert res_hover.valid and res_hover.success_rate == 0.0
    assert res_hover.mean_reward <= 0.21
    assert res_hover.episodes[0].contact_class == "above_rim"
    assert res_hover.episodes[0].min_ee_z is not None and res_hover.episodes[0].min_ee_z >= 0.065

    fb = format_simulator_feedback(res_hover, spec)
    assert "z<=0.038m" in fb
    assert "above_rim" in fb
    assert "Fz=" in fb and "Fxy=[" in fb



