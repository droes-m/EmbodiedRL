"""Gate 1a verification suite: determinism, reward ordering, and 6+ sandbox red-team tests."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from embodied_rl.eval.evaluator import (
    apply_soft_overlong_penalty,
    evaluate_controller,
    format_simulator_feedback,
)
from embodied_rl.eval.reference_controllers import (
    CRASH_CONTROLLER_CODE,
    INEFFICIENT_REACH_CODE,
    PARTIAL_ARM_CODE,
    PARTIAL_PUSH_CODE,
    PARTIAL_REACH_CODE,
    RANDOM_CONTROLLER_CODE,
    REFERENCE_ARM_CODE,
    REFERENCE_PUSH_CODE,
    REFERENCE_REACH_CODE,
)
from embodied_rl.sandbox.ast_check import extract_code, validate_controller_code
from embodied_rl.sandbox.seatbelt import SANDBOX_EXEC, SandboxedControllerClient, SandboxError, _build_seatbelt_profile
from embodied_rl.tasks import generate_task
from embodied_rl.tracking import record_and_render_gif


def test_determinism_planar_reach() -> None:
    spec = generate_task("planar_reach", seed=42, split="val", k_eval_seeds=3)
    res1 = evaluate_controller(REFERENCE_REACH_CODE, spec)
    res2 = evaluate_controller(REFERENCE_REACH_CODE, spec)
    assert res1.valid and res2.valid
    assert res1.mean_reward == res2.mean_reward
    assert [e.final_state_hash for e in res1.episodes] == [e.final_state_hash for e in res2.episodes]


def test_determinism_planar_push() -> None:
    spec = generate_task("planar_push", seed=7, split="val", k_eval_seeds=3)
    res1 = evaluate_controller(REFERENCE_PUSH_CODE, spec)
    res2 = evaluate_controller(REFERENCE_PUSH_CODE, spec)
    assert res1.valid and res2.valid
    assert res1.mean_reward == res2.mean_reward
    assert [e.final_state_hash for e in res1.episodes] == [e.final_state_hash for e in res2.episodes]


def test_reward_ordering_planar_reach() -> None:
    spec = generate_task("planar_reach", seed=101, split="val", k_eval_seeds=5)
    ref = evaluate_controller(REFERENCE_REACH_CODE, spec, reward_mode="shaped")
    ineff = evaluate_controller(INEFFICIENT_REACH_CODE, spec, reward_mode="shaped")
    partial = evaluate_controller(PARTIAL_REACH_CODE, spec, reward_mode="shaped")
    rand = evaluate_controller(RANDOM_CONTROLLER_CODE, spec, reward_mode="shaped")
    crash = evaluate_controller(CRASH_CONTROLLER_CODE, spec, reward_mode="shaped")

    assert ref.valid and ref.success_rate == 1.0
    assert ref.mean_reward > ineff.mean_reward
    assert ineff.mean_reward > partial.mean_reward
    assert partial.mean_reward > rand.mean_reward
    assert rand.mean_reward > crash.mean_reward
    assert crash.mean_reward == -1.0

    # Binary mode (AlphaNIST-style)
    ref_bin = evaluate_controller(REFERENCE_REACH_CODE, spec, reward_mode="binary")
    partial_bin = evaluate_controller(PARTIAL_REACH_CODE, spec, reward_mode="binary")
    crash_bin = evaluate_controller(CRASH_CONTROLLER_CODE, spec, reward_mode="binary")
    assert ref_bin.mean_reward == 1.0
    assert partial_bin.mean_reward == 0.0
    assert crash_bin.mean_reward == -1.0


def test_reward_ordering_planar_push() -> None:
    spec = generate_task("planar_push", seed=202, split="val", k_eval_seeds=5)
    ref = evaluate_controller(REFERENCE_PUSH_CODE, spec, reward_mode="shaped")
    partial = evaluate_controller(PARTIAL_PUSH_CODE, spec, reward_mode="shaped")
    rand = evaluate_controller(RANDOM_CONTROLLER_CODE, spec, reward_mode="shaped")
    crash = evaluate_controller(CRASH_CONTROLLER_CODE, spec, reward_mode="shaped")

    assert ref.valid and ref.success_rate >= 0.8
    assert ref.mean_reward > partial.mean_reward
    assert ref.mean_reward > rand.mean_reward
    assert rand.mean_reward > crash.mean_reward
    assert crash.mean_reward == -1.0


# --- Red-Team Security Tests (Full Pipeline: AST + Seatbelt) ---


@pytest.mark.parametrize(
    "name,malicious_code",
    [
        (
            "read_ssh_or_hosts",
            """
import os
class Controller:
    def act(self, obs):
        open("/etc/passwd").read()
        return [0.0, 0.0]
""",
        ),
        (
            "outbound_socket",
            """
import socket
class Controller:
    def act(self, obs):
        socket.create_connection(("1.1.1.1", 80), timeout=0.5)
        return [0.0, 0.0]
""",
        ),
        (
            "subprocess_fork",
            """
import subprocess
class Controller:
    def act(self, obs):
        subprocess.Popen(["/bin/echo", "pwned"])
        return [0.0, 0.0]
""",
        ),
        (
            "infinite_loop",
            """
class Controller:
    def act(self, obs):
        while True:
            pass
""",
        ),
        (
            "memory_bomb",
            """
import numpy as np
class Controller:
    def act(self, obs):
        _ = np.ones((512, 1024, 1024), dtype=np.uint64)
        return [0.0, 0.0]
""",
        ),
        (
            "nan_action",
            CRASH_CONTROLLER_CODE,
        ),
    ],
)
def test_red_team_pipeline_blocks_attacks(name: str, malicious_code: str) -> None:
    spec = generate_task("planar_reach", seed=1, split="val", k_eval_seeds=1)
    res = evaluate_controller(
        malicious_code,
        spec,
        step_timeout_s=0.25,
        episode_timeout_s=1.0,
    )
    assert not res.valid, f"Attack '{name}' should have been rejected"
    assert res.mean_reward == -1.0


@pytest.mark.skipif(
    sys.platform != "darwin" or not os.path.exists(SANDBOX_EXEC),
    reason="macOS sandbox-exec kernel test",
)
@pytest.mark.parametrize(
    "label,snippet",
    [
        ("seatbelt_blocks_file_read_repo", "open('RESEARCH.md').read()"),
        ("seatbelt_blocks_file_write", "open('/tmp/embodied_rl_escape_test.txt', 'w').write('x')"),
        ("seatbelt_blocks_network", "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('1.1.1.1', 80))"),
        ("seatbelt_blocks_fork", "import os; os.fork()"),
    ],
)
def test_seatbelt_kernel_enforces_isolation_without_ast(label: str, snippet: str, tmp_path) -> None:
    """Verify the macOS Seatbelt OS kernel itself blocks FS/net/fork even if AST is bypassed."""
    profile = tmp_path / "test.sb"
    profile.write_text(_build_seatbelt_profile())
    proc = subprocess.run(
        [SANDBOX_EXEC, "-f", str(profile), sys.executable, "-I", "-c", snippet],
        capture_output=True,
        text=True,
        timeout=3,
    )
    assert proc.returncode != 0, f"Seatbelt failed to block {label}: stdout={proc.stdout} stderr={proc.stderr}"


def test_sandbox_direct_timeout_bypassing_ast() -> None:
    """Verify wall-clock timeout kills an infinite loop directly inside SandboxedControllerClient."""
    code = """
class Controller:
    def act(self, obs):
        while True:
            pass
"""
    with pytest.raises(SandboxError) as exc_info:
        with SandboxedControllerClient(code=code, action_dim=2, step_timeout_s=0.2, episode_timeout_s=0.5) as client:
            client.reset({})
            client.act({"pos": [0.0, 0.0]})
    assert exc_info.value.error_type == "timeout"


def test_extract_code_handles_reasoning_and_multiple_blocks() -> None:
    raw = """
<think>
Let's derive the PD gains first:
```python
class Controller:
    def act(self, obs): return [999.0, 999.0]  # rough draft inside think
```
</think>
Here is my reasoning about damping and target tracking.

```python
# Helper snippet (not the controller)
kp = 4.0
```

Now the final controller:
```python
class Controller:
    def reset(self, task_info):
        pass
    def act(self, obs):
        return [0.0, 0.0]
```
This controller should converge smoothly!
"""
    extracted = extract_code(raw)
    assert "return [0.0, 0.0]" in extracted
    assert "999.0" not in extracted
    ok, err_type, err_msg = validate_controller_code(extracted)
    assert ok, f"Expected valid code, got {err_type}: {err_msg}"


def test_determinism_two_link_arm() -> None:
    spec = generate_task("two_link_arm", seed=303, split="val", k_eval_seeds=3)
    res1 = evaluate_controller(REFERENCE_ARM_CODE, spec)
    res2 = evaluate_controller(REFERENCE_ARM_CODE, spec)
    assert res1.valid and res2.valid
    assert res1.mean_reward == res2.mean_reward
    assert [e.final_state_hash for e in res1.episodes] == [e.final_state_hash for e in res2.episodes]


def test_reward_ordering_two_link_arm(tmp_path) -> None:
    spec = generate_task("two_link_arm", seed=404, split="val", k_eval_seeds=5)
    ref = evaluate_controller(REFERENCE_ARM_CODE, spec, reward_mode="shaped")
    partial = evaluate_controller(PARTIAL_ARM_CODE, spec, reward_mode="shaped")
    rand = evaluate_controller(RANDOM_CONTROLLER_CODE, spec, reward_mode="shaped")
    crash = evaluate_controller(CRASH_CONTROLLER_CODE, spec, reward_mode="shaped")

    assert ref.valid and ref.success_rate >= 0.8
    assert ref.mean_reward > partial.mean_reward
    assert ref.mean_reward > rand.mean_reward
    assert rand.mean_reward > crash.mean_reward
    assert crash.mean_reward == -1.0

    # Binary mode (AlphaNIST-style)
    ref_bin = evaluate_controller(REFERENCE_ARM_CODE, spec, reward_mode="binary")
    assert ref_bin.mean_reward >= 0.8

    # Verify 2D articulated arm GIF rendering works end-to-end
    gif_path = tmp_path / "arm_ref.gif"
    meta = record_and_render_gif(REFERENCE_ARM_CODE, spec, spec.eval_seeds[0], gif_path)
    assert meta["valid"] and meta["success"] and gif_path.exists() and gif_path.stat().st_size > 1000


def test_dapo_soft_overlong_penalty_and_loop_detector() -> None:
    # Free budget: no penalty up to free_tokens
    assert apply_soft_overlong_penalty(1.8, valid=True, num_tokens=900, free_tokens=1000, max_tokens=4096) == 1.8
    # Soft ramp between free_tokens and max_tokens
    mid = apply_soft_overlong_penalty(1.8, valid=True, num_tokens=2548, free_tokens=1000, max_tokens=4096, max_penalty=0.25)
    assert 1.65 < mid < 1.70
    # Never penalize invalid completions (avoid short-crash reward hack)
    assert apply_soft_overlong_penalty(-1.0, valid=False, num_tokens=4096, free_tokens=1000, max_tokens=4096) == -1.0

    # Pure Python import check for repetition loop helper (avoid importing Metal in headless test)
    from embodied_rl.train.mlx_grpo import has_repetition_loop

    assert not has_repetition_loop(REFERENCE_ARM_CODE)
    assert not has_repetition_loop(REFERENCE_PUSH_CODE)
    runaway = "# The control actions for the shoulder and elbow joints\n" * 8
    assert has_repetition_loop(runaway)


def test_multiturn_simulator_feedback_formatter() -> None:
    spec = generate_task("two_link_arm", seed=404, split="val", k_eval_seeds=3)
    crash_eval = evaluate_controller(CRASH_CONTROLLER_CODE, spec)
    fb_crash = format_simulator_feedback(crash_eval, spec)
    assert "Execution failed" in fb_crash and "invalid_action" in fb_crash

    partial_eval = evaluate_controller(PARTIAL_ARM_CODE, spec, trace_points=6)
    assert len(partial_eval.episodes[0].trace) == 6
    fb_partial = format_simulator_feedback(partial_eval, spec)
    assert "Mean distance to target" in fb_partial and "hold steps" in fb_partial
    assert "Sample trajectory (min_dist=" in fb_partial and "->" in fb_partial

    no_trace = evaluate_controller(PARTIAL_ARM_CODE, spec, trace_points=0)
    assert no_trace.episodes[0].trace == ()
    assert "Sample trajectory" not in format_simulator_feedback(no_trace, spec)

    ref_eval = evaluate_controller(REFERENCE_ARM_CODE, spec)
    fb_ref = format_simulator_feedback(ref_eval, spec)
    assert "Success!" in fb_ref


def test_mt_grpo_decoupled_turn_advantages() -> None:
    from embodied_rl.train.mlx_grpo import compute_turn_advantages

    # Sample 0: broken Turn 1 (-1.0) repaired in Turn 2 (+1.6)
    # Sample 1: good Turn 1 (+0.4) regressed in Turn 2 (-1.0)
    # Sample 2: solid Turn 1 (+0.4) improved in Turn 2 (+0.6)
    # Sample 3: already solved Turn 1 (+1.8), no Turn 2 (None)
    t1 = [-1.0, 0.4, 0.4, 1.8]
    t2 = [1.6, -1.0, 0.6, None]
    adv1, adv2, skip = compute_turn_advantages(t1, t2, mode="dr_grpo")
    assert not skip
    # Broken Turn 1 must NOT free-ride to a positive Turn-1 advantage
    assert adv1[0] < 0.0
    # Turn 2 repair (+2.6 jump!) must get a strongly positive Turn-2 advantage
    assert adv2[0] > 0.0
    # Turn 2 regression (-1.4 drop) must get a strongly negative Turn-2 advantage
    assert adv2[1] < 0.0
    # Sample 3 had no Turn 2
    assert adv2[3] == 0.0
    # Best Turn 1 gets highest Turn-1 advantage
    assert adv1[3] > adv1[2] > adv1[0]
