"""Task specification and evaluation result data contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


TaskFamily = Literal["planar_reach", "planar_push", "two_link_arm", "arm3d_reach", "arm3d_peg_in_hole"]
TaskSplit = Literal["train", "val", "test_id", "test_ood"]
TaskDifficulty = Literal["easy", "medium", "standard", "hard"]


@dataclass(frozen=True)
class TaskSpec:
    """Immutable specification of a parametric physical control task."""

    task_id: str
    family: TaskFamily
    split: TaskSplit
    seed: int
    physics_params: dict[str, float]
    obs_schema: dict[str, str]
    action_dim: int
    max_steps: int
    hold_steps: int
    success_threshold: float
    eval_seeds: tuple[int, ...]
    prompt: str
    probe_seeds: tuple[int, ...] = ()


@dataclass(frozen=True)
class EpisodeResult:
    """Result of evaluating a controller on a single environment seed."""

    seed: int
    valid: bool
    reward: float
    success: bool
    steps_taken: int
    initial_distance: float
    min_distance: float
    final_distance: float
    mean_action_norm: float
    mean_action_jerk: float
    hold_count: int
    trace: tuple[tuple[int, float, float], ...] = ()
    final_state_hash: str = ""
    error_type: str | None = None
    error_message: str | None = None
    speed_at_min_dist: float = 0.0
    saturation_rate: float = 0.0
    max_raw_action: float = 0.0
    limit_hit_rate: float = 0.0
    oscillation_count: int = 0
    contact_steps: int = 0
    peak_force_n: float = 0.0
    task_trace: tuple[str, ...] = ()
    debug_logs: tuple[str, ...] = ()
    min_ee_z: float | None = None
    contact_class: str = ""


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated evaluation result across all K eval_seeds for a task."""

    task_id: str
    valid: bool
    mean_reward: float
    success_rate: float
    episodes: tuple[EpisodeResult, ...] = field(default_factory=tuple)
    error_type: str | None = None
    error_message: str | None = None
    debug_logs: tuple[str, ...] = ()
