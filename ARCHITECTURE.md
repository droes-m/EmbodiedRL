# EmbodiedRL — Revised Technical Proposal & PoC Architecture

> **Next experiment · 2026-12-14** — [Gate B1 implementation plan (NL)](docs/GATE_B1_IMPLEMENTATIEPLAN.md). Architecture B connects frozen V-JEPA 2.1 to pretrained Qwen3-4B. The proposal below describes the earlier code synthesis track.

> **Status:** Phase 0 Architecture Proposal (Pre-Implementation)  
> **Companion Document:** [RESEARCH.md](file:///Users/serso/Documents/repos/personal/EmbodiedRL/RESEARCH.md)  
> **Design Philosophy:** Minimal abstractions, strict trust boundaries, deterministic simulation, backend-agnostic RL training (Apple Silicon MLX locally → NVIDIA GPU clusters without rewriting simulation or evaluation).

---

## 1. Architectural Principles

1. **Simulator & Evaluator Never Share a Process with Untrusted Code:** Generated controller code runs in an OS/VM-isolated worker process and exchanges only serialized observations and bounded action vectors over an IPC pipe. It cannot inspect or mutate MuJoCo state, rewards, or held-out tasks.
2. **Backend-Agnostic Core:** Task generation, physics simulation, sandboxed execution, reward computation, and experiment logging are pure Python + MuJoCo + NumPy. Only the `PolicyTrainer` module knows about **MLX** (locally) or **PyTorch/TRL/verl** (on future GPU nodes).
3. **Closed-Loop Control First:** Prompts ask the model to synthesize a stateful Python `Controller` class (`reset(task_spec)` / `act(obs)`) evaluated across $K \ge 3$ randomized initial conditions per rollout, preventing open-loop trajectory memorization.
4. **Gate-Driven Incrementalism:** No component is built ahead of its Decision Gate. Every phase has quantitative pass/fail exit criteria.

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Host["Trusted Host Process (Python / uv)"]
        TG["Task Generator\n(Parametric MJCF + Seeds)"]
        PT["Policy & RL Trainer\n(MLX QLoRA Dr. GRPO / RLOO\nor Future GPU Backend)"]
        EV["Independent Evaluator\n(Gated Hierarchical Reward)"]
        ET["Experiment Tracker\n(JSONL + Parquet + Checkpoints)"]
        SIM["Headless Physics Simulator\n(MuJoCo CPU Workers)"]
        VAULT["Held-Out Eval Vault\n(Versioned, Read-Only Split)"]
    end

    subgraph Sandbox["Untrusted Execution Boundary\n(sandbox-exec Seatbelt / Apple container microVM)"]
        CTRL["Generated Controller Code\n(Python + NumPy only,\nNo Net, No FS Write, rlimits)"]
    end

    TG -->|"TaskSpec + Prompt"| PT
    PT -->|"G Candidate Controllers"| EV
    TG -->|"Parametric Env Config + K Seeds"| SIM
    EV -->|"Launch Isolated Worker"| CTRL
    SIM -->|"Serialized obs dict (IPC Pipe)"| CTRL
    CTRL -->|"Bounded action float[] (IPC Pipe)"| SIM
    SIM -->|"Final Trajectory & Metrics"| EV
    EV -->|"Scalar Rewards + Diagnostics"| PT
    PT -->|"Metrics, Prompts, Weights"| ET
    EV -->|"Per-Rollout Logs & Errors"| ET
    VAULT -.->|"Phase 2–5 Held-Out Eval Only"| EV
```

---

## 3. Core Component Specifications & Interfaces

Keep interfaces intentionally small (plain Python `dataclasses` and `Protocol`s—no heavy plugin registries or framework boilerplate).

### 3.1 Task Generator (`embodied_rl/tasks/`)
Produces deterministic, parameterized physical tasks and corresponding prompts.

```python
@dataclass(frozen=True)
class TaskSpec:
    task_id: str                 # e.g. "planar_push_v1"
    family: str                  # "reach", "push", "obstacle_push", "pick_place"
    split: Literal["train", "val", "test_id", "test_ood"]
    seed: int
    physics_params: dict[str, float]   # mass, friction, damping, gravity, link_lengths
    obs_schema: dict[str, str]         # documented observation keys & shapes
    action_dim: int
    max_steps: int
    eval_seeds: tuple[int, ...]        # K >= 3 randomized initial states per rollout
    prompt: str                        # formatted system + user prompt
```

- **Curriculum & Task Tiers:**
  - **Tier 0 (Phases 1–3, Calibration & RL PoC):**
    1. `PlanarReach`: 2-DoF point-mass or 2-link planar arm reaching randomized 2D targets under varying damping/mass.
    2. `PlanarPush`: 2-DoF pusher moving a puck of randomized mass/friction to a randomized target zone.
    3. `ObstacleReach`: Reaching/pushing around randomized static cylindrical obstacles.
  - **Tier 1 (Phases 4–5, Composition, Contact & Generalization):**
    4. `MultiTargetSort`: Sequentially pushing two distinct objects to separate goal regions (tests stateful FSM logic).
    5. `CartPoleSwingUp` / `PendulumStabilize`: Underactuated dynamics (tests energy pumping + stabilization).
    6. `PlanarPegInHole` *(AlphaNIST-inspired)*: Contact-rich tight-clearance insertion in MuJoCo with randomized clearances and orientations (bridges Tier 0 reaching/pushing toward NIST-style assembly).
    7. `ArmPickPlace3D` / `NISTAssembly3D` *(Phase 5–6)*: 3D MuJoCo / Gymnasium-Robotics Fetch-style manipulation or MuJoCo `assembly-nist` tasks with optional kinematic/impedance helper APIs.

### 3.2 Controller Contract (Generated Code Interface)
Every generated completion must define a `Controller` class (extracted from a fenced `python` block):

```python
class Controller:
    def reset(self, task_info: dict) -> None:
        """Called once per episode with public task metadata (goal, limits)."""
        ...

    def act(self, obs: dict) -> list[float]:
        """Called every control step. Returns bounded action in [-1.0, 1.0]^d."""
        ...
```

- **Allowed imports inside sandbox:** `math`, `numpy`, `collections`, `dataclasses`, `typing` (enforced via AST pre-check *and* OS sandbox filesystem restriction).
- **Determinism:** Randomness inside controllers is discouraged; if used, seeded per episode.

### 3.3 Sandboxed Execution Layer (`embodied_rl/sandbox/`)
Enforces a two-layer security boundary:

1. **Layer 1 (Fast Static AST Gate on Host):** Rejects syntax errors, missing `Controller` class, disallowed imports (`os`, `sys`, `subprocess`, `socket`, `ctypes`, `importlib`, `builtins` introspection), or oversized code (>8 KB) in <1 ms before spawning a worker.
2. **Layer 2 (OS / VM Isolation):**
   - **Local Default (`SeatbeltSandbox`):** Spawns a short-lived Python worker under `/usr/bin/sandbox-exec -f worker.sb`:
     - `(deny default)`
     - `(deny network*)`
     - `(deny file-write*)`
     - Read-only access limited strictly to the Python interpreter, stdlib, and `numpy` wheel directory (zero access to workspace, `~`, `/tmp` secrets, or held-out eval files).
     - POSIX `resource.setrlimit`: memory cap (`512 MB`), CPU time cap (`2.0 s` per episode), process count (`RLIMIT_NPROC=0`).
   - **Hardened Option (`ContainerSandbox`):** Runs the exact same IPC worker inside **Apple's `container` microVM** (macOS 26 `Virtualization.framework`) or **Docker** (`--network=none --read-only --cap-drop=ALL --memory=512m --cpus=1`). Swappable via a single config flag (`sandbox_backend: "seatbelt" | "docker" | "apple_container"`).
3. **IPC Protocol:** Length-prefixed binary/JSON messages over `stdin`/`stdout` pipes:
   - Host → Worker: `{"cmd": "reset", "task_info": ...}` then `{"cmd": "act", "obs": ...}` per step.
   - Worker → Host: `{"action": [...]}` (validated for finite floats, exact dimension, clipped to `[-1, 1]`).
   - Any timeout, crash, NaN/Inf, or protocol violation immediately terminates the worker and records a structured error category (`syntax_error`, `import_violation`, `runtime_error`, `timeout`, `invalid_action`).

### 3.4 Physics Simulator (`embodied_rl/sim/`)
- **Engine:** Native `mujoco` (CPU, arm64 on macOS / x86_64 on Linux), strictly headless.
- **Parallelism:** `concurrent.futures.ProcessPoolExecutor` across 4–8 CPU workers on the M5 (leaving GPU exclusively to MLX).
- **Determinism Verification:** Fixed `dt`, fixed MuJoCo integrator (`RK4` or `Euler`), explicit `np.random.Generator(PCG64(seed))` per episode.

### 3.5 Independent Evaluator & Reward Function (`embodied_rl/eval/`)
Computes rewards **solely from trusted MuJoCo `MjData` state** across $K$ randomized `eval_seeds`:

$$R(\text{controller}, \text{task}) = \frac{1}{K} \sum_{k=1}^{K} r_k$$

Where each episode reward $r_k \in [-1.0, 2.0]$ follows the **gated hierarchical structure**:
- **Invalid / Crash / Timeout / Violation:** $r_k = -1.0$
- **Valid Execution (Incomplete):** $r_k = 0.5 \cdot \text{clip}\!\left(1 - \frac{d_{\text{final}}}{d_{\text{init}}},\, 0,\, 1\right) \in [0.0, 0.5]$
- **Verified Completion** (goal condition satisfied continuously for $N_{\text{hold}}$ consecutive steps):
  $$r_k = 1.5 + 0.5 \cdot \left(0.5 \cdot \eta_{\text{time}} + 0.5 \cdot \eta_{\text{energy}}\right) \in [1.5, 2.0]$$
  where $\eta_{\text{time}}, \eta_{\text{energy}} \in [0, 1]$ reward faster settling and lower control effort, **strictly gated on task completion**.

### 3.6 Policy & RL Trainer (`embodied_rl/train/`)
Decoupled behind a minimal backend interface:

```python
class PolicyBackend(Protocol):
    def generate_group(self, prompts: list[str], n: int, gen_cfg: GenConfig) -> list[list[Completion]]: ...
    def update_dr_grpo(self, batch: list[RolloutGroup], rl_cfg: RLConfig) -> TrainMetrics: ...
    def update_sft(self, examples: list[SFTExample], sft_cfg: SFTConfig) -> TrainMetrics: ...
    def save_checkpoint(self, path: Path) -> None: ...
    def load_checkpoint(self, path: Path) -> None: ...
```

- **Local Implementation (`MLXBackend`):**
  - Built on `mlx` + `mlx-lm` (4-bit QLoRA, $r=16$, $\alpha=32$, gradient checkpointing enabled).
  - Primary RL candidate: **`inductiveML/mlxrl`** (supports Dr. GRPO, DAPO, RLOO, GiGPO, and adapter-disabled KL reference policy in a single process).
  - Contingency: If `mlxrl` fails Gate 1b smoke testing on macOS 26 / M5, implement a self-contained ~300-line `mlx_dr_grpo.py` directly on `mlx-lm` primitives (batched KV-cached generation + token log-prob forward + Dr. GRPO loss + AdamW on LoRA parameters).
- **Future GPU Scaling (Google Colab Pro / Cloud GPU):**
  - Keep local iteration strictly `< 4B` models (0 Colab CUs) until the pipeline and RL recipe are locally validated (Gates 1–3).
  - Once proven, swap only the `PolicyBackend` to a CUDA backend (`TRLBackend` / `VerlBackend`) for Google Colab Pro (~200 CUs/mo) or dedicated GPU runs, with zero changes to `tasks/`, `sim/`, `sandbox/`, `eval/`, or `tracking/`.

### 3.7 Experiment Tracker & Local Live Dashboard (`embodied_rl/tracking/`)
Lightweight, zero-infrastructure local logging + live browser monitoring (no cloud accounts required):
- One immutable directory per run: `runs/<timestamp>_<exp_name>_<git_sha>/` (gitignored alongside `checkpoints/`, `renders/`, and `videos/`).
- Stores:
  - `config.yaml` (full hyperparameters, model ID, quantization, seeds, environment version hash)
  - `metrics.jsonl` (step-level reward, success rate, valid code rate, KL, loss, tok/s, sim eps/s, peak RSS/Metal memory, wall-clock time)
  - `rollouts.parquet` (prompts, generated code, error codes, per-seed rewards — auditable for reward hacking)
  - `eval_media/` (lightweight per-checkpoint MuJoCo rollout videos/GIFs on fixed validation seeds for visual sanity-checking)
  - `checkpoints/` (LoRA adapter weights every $N$ steps)
- **Local Live Dashboard:** Minimal local web dashboard (auto-refreshing from `metrics.jsonl` + `eval_media/`) displaying auto-scaled training curves (reward, success rate, validity, KL, step latency, peak RAM) alongside per-checkpoint rollout videos.
- **Training Safety Protocol:** Every training script exposes `--dry-run` (1 step) to verify RAM and throughput before requesting explicit user confirmation for multi-step GPU runs on the M5 Mac.

---

## 4. Proposed Repository Layout

```text
EmbodiedRL/
├── pyproject.toml              # uv-managed dependencies (core + optional [mlx], [gpu], [dev])
├── RESEARCH.md                 # Phase 0 literature & feasibility findings
├── ARCHITECTURE.md             # This technical proposal
├── configs/                    # Versioned experiment configs (YAML/TOML)
├── src/embodied_rl/
│   ├── tasks/                  # Parametric MJCF generators, TaskSpec, prompt templates
│   ├── sim/                    # Headless MuJoCo runner & deterministic wrappers
│   ├── sandbox/                # AST validator, Seatbelt (.sb) & Container IPC workers
│   ├── eval/                   # Independent hierarchical rewards & reference controllers
│   ├── train/                  # PolicyBackend protocol, MLXBackend (Dr. GRPO / RLOO / SFT)
│   ├── tracking/               # JSONL/Parquet logger, memory & throughput profiler
│   └── benchmarks/             # Held-out ID/OOD eval suite + general coding retention check
├── tests/                      # Determinism tests, reward unit tests, sandbox red-team tests
└── scripts/                    # CLI entry points for Gates 1–5
```

---

## 5. Experimental & Generalization Protocol (Phases 2–5)

### 5.1 Controlled Comparisons (Phase 4)
All methods are evaluated on identical held-out task splits and compared at **matched total simulator rollouts** and **matched inference budgets**:

| Method | Training Cost | Inference Cost | Scientific Question Answered |
|---|---|---|---|
| **Baseline (Zero-Shot)** | 0 | $N=1$ (greedy) | Raw small-model physical coding capability |
| **Best-of-N** | 0 | $N=8, 16$ | How much gain comes purely from test-time search? |
| **Rejection-Sampling SFT (RFT)** | Offline LoRA SFT on top-scoring valid rollouts | $N=1$ | Does simple supervised distillation match online RL? |
| **Online RL (Dr. GRPO / RLOO — Shaped)** | Online QLoRA updates with gated hierarchical reward + dynamic sampling | $N=1$ | Does online credit assignment beat RFT & Best-of-N? |
| **Online RL (Dr. GRPO / RLOO — Binary, AlphaNIST-style)** | Online QLoRA updates with strictly binary task reward (`-1` invalid / `0` fail / `1` success) | $N=1$ | Does pure binary RLVR match or beat shaped rewards while eliminating shaping hacks? |
| **Multi-Turn RL (Optional)** | GiGPO with 2–3 execution feedback turns | 2–3 turns | Does learning from simulator tracebacks beat single-turn RL? |

### 5.2 Generalization & Retention Matrix (Phase 5)
1. **In-Distribution (ID):** Unseen initial poses and targets from training task families.
2. **Physics Shift (OOD-Dynamics):** Mass ×0.3–3.0, friction ×0.2–3.0, damping shifts, Gaussian observation noise ($\sigma \in \{0.01, 0.05\}$).
3. **Compositional / Unseen Task Families (OOD-Task):** Held-out task families never seen during RL (e.g., trained on `PlanarReach` + `PlanarPush`, tested on `ObstaclePush` + `MultiTargetSort`).
4. **Embodiment Shift (OOD-Embodiment):** Different link lengths / 2-link → 3-link arm or point-mass → articulated arm.
5. **General Capability Retention:** Fixed subset of general Python coding tasks (e.g., 50 MBPP/HumanEval problems) before and after RL to verify no catastrophic forgetting.

---

## 6. Gate-Driven Implementation Roadmap

| Phase | Gate | Concrete Deliverables | Quantitative Exit Criteria (Go / No-Go) | Est. Local Effort |
|---|---|---|---|---|
| **Phase 1** | **Gate 1: Local Feasibility & Integrity** | `uv` project setup; 2 parametric MuJoCo tasks (`PlanarReach`, `PlanarPush`); reference/random/adversarial controllers; `SeatbeltSandbox` IPC worker; 5-step MLX QLoRA training smoke test. | • ≥ 50 sim episodes/sec on M5 CPU workers<br>• 100% deterministic replay across seeds<br>• 100% pass on 6 sandbox red-team tests<br>• Reference > Partial > Random > Adversarial reward ordering<br>• 5-step MLX QLoRA update on 1.7B runs with <12 GB RAM and zero `NaN`s | ~1–2 days |
| **Phase 2** | **Gate 2: Small-Model Baseline & Signal** | Benchmark `Qwen3-1.7B`, `Qwen3-4B`, `Qwen2.5-Coder-3B-Instruct`, `SmolLM3-3B` (greedy + $N=16$ sampled) + thinking vs. non-thinking ablation. | • Select 1–2 models achieving ≥ 60% valid Python execution, 10%–70% `pass@16`, and non-zero reward variance on ≥ 50% of tasks.<br>• *Pivot rule:* If all fail (<5%), simplify observation/action abstraction or add SFT warm-start. If all saturate (>90%), escalate to Tier 1 tasks. | ~1–2 days |
| **Phase 3** | **Gate 3: Minimal RL Proof of Concept** | Connect `MLXBackend` (Dr. GRPO / RLOO + dynamic sampling) to simulator; run 100–200 RL steps on selected 1.7B–4B model with checkpointing & logging. | • Verified weight updates & checkpoint reload<br>• Numerically stable training (no collapse/NaN)<br>• Statistically meaningful reward & success gain on fixed held-out validation split<br>• Audited top rollouts confirm no reward hacking | ~2–3 days |
| **Phase 4** | **Gate 4: Controlled Baselines** | Compute-matched comparison: Baseline vs. Best-of-N vs. RFT vs. Dr. GRPO (3 seeds on local M5 for 1.7B–3B, or migrate `PolicyBackend` to 1× GPU for 4B–7B). | • Clear, reproducible table of success rate, reward, wall-clock, and rollout budget.<br>• Determine whether online RL outperforms RFT and equal-budget Best-of-N. | ~3–5 days |
| **Phase 5** | **Gate 5: Generalization & Retention** | Evaluate trained checkpoints on OOD-Dynamics, OOD-Task, OOD-Embodiment, and general coding retention benchmark. | • Quantified ID vs. OOD generalization gap.<br>• Verified retention (or documented degradation) on general Python coding. | ~2–3 days |
| **Phase 6** | **Extended Research (Optional)** | Multi-turn RL (GiGPO), automatic curriculum/GenSim task synthesis, skill libraries, Gymnasium-Robotics / HumanoidBench, GPU scaling. | Triggered only if Gates 4 & 5 show genuine generalization beyond memorization. | Open-ended |
