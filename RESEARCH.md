# EmbodiedRL — Phase 0: Literature & Feasibility Research

> **Status:** Phase 0 Research Report (Updated with Phase 1–5 Empirical Findings — see [EXPERIMENTS.md](file:///Users/serso/Documents/repos/personal/EmbodiedRL/EXPERIMENTS.md))  
> **Date:** December 2026  
> **Target Local Hardware:** MacBook Air (Apple M5, 10 CPU cores, 24 GB Unified Memory, macOS 26.5.2)

## Epistemic Labeling Convention

Throughout this document, claims are explicitly labeled to separate established evidence from projections:

- **`[Verified Fact]`** — Directly observed on the local machine or verified from official documentation / primary technical specifications.
- **`[Literature Result]`** — Empirical finding reported in a peer-reviewed paper or primary preprint.
- **`[Assumption]`** — Working engineering assumption required for estimation; must be checked before scaling.
- **`[Hypothesis]`** — Scientific or architectural hypothesis to be tested via the Gate 1–5 experiments.

---

## Executive Summary

EmbodiedRL asks whether **reinforcement learning with verifiable simulator rewards (RLVR)** can train a **small open-weight language model** to synthesize executable robot control code, and whether this improves general physical reasoning beyond memorization or inference-time search.

Key findings from Phase 0 research:

1. **The exact paradigm is now actively validated in 2026 literature, which both de-risks feasibility and sharpens the novelty bar.** Most notably, **CaP-X / CaP-RL** (Fu et al., 2026, `arXiv:2603.22435`) `[Literature Result]` directly applies GRPO with verifiable simulator rewards to train `Qwen2.5-Coder-7B` to write robot manipulation code across Robosuite, LIBERO-PRO, and BEHAVIOR, demonstrating sim-to-real transfer. **RHO** (Elmaaroufi et al., 2026, `arXiv:2606.16458`) `[Literature Result]` demonstrates tool-enabled coding agents optimizing multi-file robot control repositories via execution feedback.
2. **EmbodiedRL's strongest novel niche** is *not* proving that frontier or 7B models can script high-level pick-and-place primitives (CaP-X already showed this), but rather:
   - Studying **low-level closed-loop Python controllers** (`Controller.act(obs) -> action`) where the LLM must reason about dynamics, stability, feedback gains, and geometry rather than calling pre-built motion primitives.
   - Conducting a **strictly compute-matched ablation** of RL (GRPO / Dr. GRPO / RLOO) vs. Best-of-N vs. Rejection-Sampling SFT on **small models (1.5B–4B)**.
   - Explicitly measuring **out-of-distribution physical generalization** (mass, friction, geometry, sensor noise, unseen task families, embodiment shifts) and **general coding retention**.
3. **Local feasibility on MacBook Air M5 (24 GB) is viable for 1.5B–4B 4-bit QLoRA RL, but tight for 7B+.** `[Verified Fact]` The local machine has an Apple M5 (10 CPU cores, 24 GB unified memory, ~153 GB/s memory bandwidth, GPU Neural Accelerators in every GPU core). `[Assumption]` After macOS overhead (~6–8 GB), ~16–18 GB remains available for MLX + simulator workers. Running 4-bit QLoRA GRPO on a 1.5B–4B model is feasible locally for proof-of-concept runs (hundreds of steps), while 7B+ models or multi-seed sweeps will require migrating the training backend to a dedicated GPU.
4. **Recommended initial stack:**
   - **Models to benchmark (Gate 2):** `Qwen3.5-4B`, `Qwen3.5-2B`, `Gemma-4-E4B` (and/or `Gemma-4-E2B`), `Phi-4-mini` (~3.8B), and `Qwen3-1.7B` / `Qwen2.5-Coder-3B-Instruct` as standard-transformer baselines (all native MLX 4-bit available; do not commit to one prior to Gate 2).
   - **Simulator:** **MuJoCo** (native arm64 CPU, deterministic, headless) starting with a **custom parametric MuJoCo task suite** (2D/3D point-mass, planar arm, cart-pole/pendulum, pushing, pick-and-place) with a clean path to **Gymnasium-Robotics** and **HumanoidBench**.
   - **Training Backend:** **MLX** (`mlx-lm` + `inductiveML/mlxrl` or a minimal custom ~300-line MLX GRPO/Dr. GRPO loop) rather than PyTorch MPS + TRL (which suffers from missing ATen MPS ops and allocator instability on macOS).
   - **Execution Isolation:** Two-layer defense — fast **macOS `sandbox-exec`** worker processes (for high-throughput local development) with an upgrade path to **Apple's native `container` CLI** (microVM-per-container via `Virtualization.framework` on macOS 26) or Docker (`--network=none --read-only`) for strict VM-level isolation.

---

## 1. Literature Review & Prior Art

### 1.1 Code-as-Policies and LLM-Generated Robot Control

| Work | Venue / Year | Primary Source | Core Mechanism | Relevance to EmbodiedRL |
|---|---|---|---|---|
| **Code as Policies (CaP)** (Liang et al.) | ICRA 2023 (preprint 2022) | `arXiv:2209.07753` | Few-shot prompted LLMs compose perception and control primitive APIs into executable Python policies. | `[Literature Result]` Foundational proof that LLMs can synthesize interpretable, spatially reasoned robot programs without task-specific policy training. |
| **Voyager** (Wang et al.) | TMLR 2024 (preprint 2023) | `arXiv:2305.16291` | Open-ended embodied agent in Minecraft that iteratively writes, executes, debugs, and stores reusable code skills using environment feedback. | `[Literature Result]` Demonstrates iterative code-skill accumulation and execution-driven self-correction, though via prompting (no weight updates). |
| **Eureka** (Ma et al.) | ICLR 2024 (preprint 2023) | `arXiv:2310.12931` | Evolutionary search where an LLM writes reward-function code, which trains an inner-loop RL policy in Isaac Gym; fitness guides next-generation reward code. | `[Literature Result]` Proves LLMs can optimize physical control via evolutionary code search; differs from EmbodiedRL because Eureka outputs *reward functions* for a separate neural policy rather than *direct controllers* or LLM weight updates. |
| **GenSim** (Wang et al.) | ICLR 2024 (preprint 2023) | `arXiv:2310.01361` | Uses LLMs to automatically synthesize diverse simulation tasks (code + asset layouts) to train generalizable robotic policies. | `[Literature Result]` Directly informs EmbodiedRL's **Task Generator** (Section 4.7) for scaling task diversity and avoiding single-environment memorization. |
| **RoboCodeX** (Mu et al.) | ICML 2024 | `arXiv:2402.16117` | Tree-structured multimodal code generation decomposing instructions into object-centric manipulation units with affordance/safety constraints. | `[Literature Result]` Highlights structured decomposition for manipulation code; relies on prompting/SFT rather than RLVR on the code generator. |
| **RL-GPT** (Liu et al.) | NeurIPS 2024 | `arXiv:2402.19299` | Dual-level agent deciding which sub-tasks to code via CaP and which low-level continuous skills to delegate to an RL policy. | `[Literature Result]` Key architectural insight: pure high-level scripting struggles with contact-rich dynamics, motivating investigation of closed-loop feedback code vs. hybrid control. |
| **CaP-X (CaP-Gym, CaP-Bench, CaP-Agent0, CaP-RL)** (Fu et al.) | Preprint 2026 | `arXiv:2603.22435` | Standardized benchmark (Robosuite, LIBERO-PRO, BEHAVIOR) + **CaP-RL**, which post-trains `Qwen2.5-Coder-7B` with GRPO using verifiable simulator rewards. | `[Literature Result]` **Closest existing work to EmbodiedRL.** Directly validates the `LLM -> Code -> Simulator -> GRPO` loop and shows sim-to-real transfer to a Franka Panda arm. |
| **RHO: Your Coding Agent is Secretly a Roboticist** (Elmaaroufi et al.) | Preprint 2026 | `arXiv:2606.16458` | Robotics Harness Optimization: tool-enabled coding agents iteratively search/edit multi-file robot policy repositories using simulator feedback; deployed zero-shot with no runtime LLM. | `[Literature Result]` Strongest inference-time / agentic-search baseline. Underscores why EmbodiedRL must benchmark RL against inference-time search (Best-of-N / iterative debugging). |
| **AlphaNIST** (NVIDIA & UW) | Preprint 2026 | `arXiv:2610.13354` ([alpha-nist.github.io](https://alpha-nist.github.io/)) | Large-scale RL in Isaac Lab using **strictly binary task rewards** (no shaping, no demos, no motion primitives) solves all 20 tight-clearance tasks on NIST Assembly Task Board #1, discovering emergent contact-rich strategies. | `[Literature Result]` Strong motivation to test **pure binary rewards vs. shaped rewards** in EmbodiedRL (Phase 4 ablation) and to include **NIST-inspired contact-rich insertion/assembly tasks** (e.g., MuJoCo peg-in-hole / `assembly-nist`) in Phases 5–6. |
| **RAX: Scaling Online Exploration for Robot Agents** (Huang, Abbeel, Ermon, Torralba, Song, Du et al.) | Preprint 2026 | `arXiv:2610.22496` ([html](https://arxiv.org/html/2610.22496v1)) | Cognitive architecture (inspired by Sutton's OaK) where a **frozen frontier coding agent** (Claude Code / Codex in Docker via MCP) explores robots online with zero teleop demos, hand-engineered action primitives, or value functions, storing learning externally in a persistent **Programs + Notes + Verified Skills** workspace. | `[Literature Result]` Strongest demonstration of **frozen-weight test-time exploration** via an embodiment-agnostic code harness (discovering emergent active perception / contact probing and safety guardrails). Sharpens EmbodiedRL's complementary thesis: internalizing physical reasoning into **small `1.7B–4B` policy weights via RLVR** for low-turn inference, while motivating structured cross-turn **probe notes** and a RAX-style exploration baseline / cold-start bridge in Phase 6. |

### 1.2 RLVR, Policy Optimization for Code Generation, and Critic-Free RL

| Work / Method | Primary Source | Key Idea | Relevance to EmbodiedRL |
|---|---|---|---|
| **DeepSeekMath / DeepSeek-R1 (GRPO)** | `arXiv:2402.03300`, `arXiv:2501.12948` | Group Relative Policy Optimization drops the value/critic network by sampling a group of $G$ completions per prompt and computing group-normalized advantages from verifiable rewards. | `[Literature Result]` Eliminating the critic halves memory requirements—critical for 24 GB Apple Silicon—and matches verifiable simulator outcomes naturally. |
| **RLOO (REINFORCE Leave-One-Out)** (Ahmadian et al.) | ACL 2024 (`arXiv:2402.14740`) | Uses leave-one-out mean reward within a sample group as an unbiased variance-reducing baseline for REINFORCE. | `[Literature Result]` Simpler and often competitive with PPO/GRPO without clipping hyperparameters; strong lightweight baseline. |
| **Dr. GRPO (GRPO Done Right)** (Liu et al.) | Preprint 2025 (`arXiv:2503.20783`) | Removes GRPO's response-length bias (dividing by token count) and per-group std-dev normalization bias, preventing models from inflating incorrect response length. | `[Literature Result]` Directly relevant to code generation where verbose boilerplate or comments can be spuriously favored by vanilla GRPO. |
| **DAPO** (Yu et al.) | Preprint 2025 (`arXiv:2503.14476`) | Decoupled clip (`clip-higher`), dynamic sampling (skipping zero-variance all-pass/all-fail groups), token-level policy gradient loss, and overlong reward shaping. | `[Literature Result]` Dynamic sampling is particularly useful when a small model fails 100% of rollouts on hard physical tasks, avoiding wasted zero-gradient updates. |
| **GR2PO** | Preprint 2025/2026 | Extends critic-free group-relative return normalization to continuous robot control in physics simulators. | `[Literature Result]` Demonstrates critic-free group optimization directly in physics control domains (distinct from code-generating LLMs). |
| **ReCode** | Preprint 2025/2026 | Reasoning-reinforced code generation combining process-level signals with hard execution gates to curb reward hacking. | `[Literature Result]` Supports gating shaped physical rewards on clean execution and schema validity. |

---

## 2. Novelty & Positioning: What Distinguishes EmbodiedRL?

Because **CaP-X / CaP-RL** (`arXiv:2603.22435`), **RHO** (`arXiv:2606.16458`), and **RAX** (`arXiv:2610.22496`) already exist in 2026, EmbodiedRL must clearly define what it **reuses** versus what is **genuinely novel**:

- **What is already established (do not claim as novel):**
  - That an LLM can generate Python robot control code (`Code as Policies`).
  - That GRPO with simulator rewards can improve a 7B coding model on manipulation benchmarks (`CaP-RL`).
  - That multi-turn agentic search and online exploration by frozen frontier models over code + external memory (*Programs / Notes / Skills*) with simulator feedback produces strong controllers and emergent active perception (`CaP-Agent0`, `RHO`, `RAX`).
- **What EmbodiedRL can uniquely contribute `[Hypothesis]`:**
  1. **Low-Level Closed-Loop Control Code & Policy Weight Internalization (vs. High-Level Primitives or Frozen-Weight Exploration):** CaP-X primarily composes high-level manipulation primitives (`move_to`, `grasp`), while RHO and RAX keep frontier LLM weights frozen and pay high test-time exploration compute via external files/skills. EmbodiedRL directly tests whether RLVR teaches small open-weight LLMs (`1.7B–4B`) to internalize *closed-loop dynamical control* (`act(obs) -> action`) inside their policy weights for fast `1–3` turn synthesis, requiring genuine physical reasoning (PD damping, momentum, contact geometry, active tactile probing, phase transitions).
  2. **Rigorous Compute-Matched Baselines for Small Models (1.5B–4B):** Comparing **RL (Dr. GRPO / RLOO)** against **Best-of-N**, **Rejection-Sampling SFT (RFT)**, and **Iterative SFT** under *equal total simulator evaluations and FLOPs*—testing whether online RL actually beats simpler offline distillation at small scale.
  3. **Controlled Physical Generalization & Embodiment Transfer:** Systematically separating in-distribution interpolation from out-of-distribution generalization (shifted mass/friction/gravity, sensor noise, unseen task combinations, new robot kinematics) and tracking **general coding retention** (e.g., HumanEval/MBPP subset) to test for catastrophic forgetting vs. transfer.
  4. **Accessible, Portable Open-Source Stack:** A minimal, reproducible codebase that runs locally on Apple Silicon (MLX + MuJoCo) for rapid scientific iteration and swaps only the trainer backend to scale to NVIDIA GPUs.

---

## 3. Technical Comparisons & Recommendations

Every major design choice below documents: **Alternatives Considered**, **Recommendation**, **Rationale & Evidence**, **Uncertainties**, and **How to Test**.

### 3.1 Language Model Selection

#### Alternatives Considered

| Model Family | Candidate Sizes | License `[Verified Fact]` | Coding / Reasoning Profile | 4-bit Weights Size (approx.) | Native MLX Support |
|---|---|---|---|---|---|
| **Qwen3.5** | 2B (~2.3B), 4B | Apache 2.0 | Hybrid Gated DeltaNet + attention, native VLM+text, 256K context; leading sub-5B logic, reasoning & MLX throughput `[Literature Result]` | ~1.4 / ~2.6 GB (~3.3 / ~5.2 GB runtime w/ ctx) | Yes (`mlx-lm` / `mlx-vlm`, `mlx-community`) |
| **Gemma 4 (Edge)** | E2B, E4B (effective 2B/4B) | Gemma Terms of Use | Strong structural coding correctness & syntax adherence; native text/image/audio `[Literature Result]` | ~4.7 / ~6.4 GB runtime (4-bit incl. embeddings/ctx) | Yes (`mlx-lm` / `mlx-vlm`; verify Q/K norm & LoRA kernels) |
| **Phi-4-mini** | ~3.8B | MIT | Standard dense transformer; strong math & algorithmic Python density `[Literature Result]` | ~2.3 GB | Yes (`mlx-community`) |
| **Qwen3** | 0.6B, 1.7B, 4B, 8B | Apache 2.0 (dense Qwen3) | Standard transformer; strong math/code + native toggleable `<think>` reasoning mode `[Literature Result]` | ~0.4 / 1.1 / 2.5 / 4.8 GB | Yes (`mlx-community`) |
| **Qwen2.5-Coder** | 0.5B, 1.5B, 3B, 7B | Apache 2.0 (0.5B/1.5B/7B); Qwen Research License (3B — verify exact HF card before commercial use) | Dedicated code pretraining; strong Python syntax & API adherence `[Literature Result]` | ~0.4 / 1.0 / 1.9 / 4.4 GB | Yes (`mlx-community`) |
| **SmolLM3** | ~3B | Apache 2.0 | Hugging Face small reasoning model trained on web+math+code with thinking mode `[Literature Result]` | ~1.9 GB | Yes (`mlx-community`) |
| **Gemma 3 / Gemma 4** | Gemma-3-4B, Gemma-4-E4B | Gemma Terms of Use (permissive with acceptable-use terms) | Strong instruction following; Gemma-4-E4B optimized for edge latency `[Literature Result]` | ~2.5–3.0 GB | Yes (`mlx-lm` / `mlx-vlm`) |
| **Llama 3.2** | 1B, 3B | Llama 3.2 Community License | Good instruction following, weaker raw coding than Qwen-Coder/Qwen3 `[Literature Result]` | ~0.7 / 1.9 GB | Yes (`mlx-community`) |

#### Recommendation
**Do not commit to a single model prior to Gate 2.** Benchmark a **5-model sub-5B candidate slate** (all **instruction-tuned** first, with an optional base-model check later):
1. `Qwen3.5-4B` (Apache 2.0; top sub-5B all-rounder for logic, coding, and MLX speed via hybrid attention)
2. `Qwen3.5-2B` (~2.3B, Apache 2.0; faster inner-loop RL iteration, lower memory footprint, native multimodal upgrade path)
3. `Gemma-4-E4B` (or `Gemma-4-E2B`; very strong structural coding correctness — verify MLX QLoRA training support in Gate 1)
4. `Phi-4-mini` (~3.8B, MIT; strong math/algorithmic reasoning on a clean standard transformer architecture)
5. `Qwen3-1.7B` or `Qwen2.5-Coder-3B-Instruct` (standard-transformer control without hybrid linear attention, useful if hybrid recurrent states complicate GRPO backward passes in MLX)

#### Rationale & Evidence
- `[Verified Fact]` With 24 GB unified memory on MacBook Air M5 (~16–18 GB usable by MLX), 4-bit quantized **1.7B–4B** models leave sufficient headroom for KV caches across $G=4\text{–}8$ group rollouts, LoRA optimizer states, and activation memory during backward passes.
- `[Assumption]` A 7B–8B model in 4-bit (~4.5–5.0 GB weights) *can* run inference comfortably on 24 GB, but GRPO backward passes over long code completions (1024+ tokens) risk memory pressure/swapping.
- `[Hypothesis]` **Instruction-tuned models** are strongly preferred over base models for Phase 1–3 because zero-shot format compliance (emitting valid Python functions matching a strict API signature) is a prerequisite for non-zero reward variance in RLVR.

#### Uncertainties
- Whether 1.7B–3B models produce enough *non-zero reward variance* on closed-loop control tasks without an SFT warm-start.
- Whether enabling `<think>` chain-of-thought (Qwen3, SmolLM3) helps physical reasoning enough to justify 2–4× longer rollout generation times.

#### How to Test
- **Gate 2 Benchmark:** Evaluate all 4 candidate models (greedy + $N=16$ sampled at $T=0.8$) on 20 deterministic Phase 1 tasks. Measure: syntax validity %, runtime crash rate, mean/max reward, `pass@1` vs `pass@16`, reward standard deviation across samples, tokens/sec, and peak RAM.

---

### 3.2 Physics Simulation

#### Alternatives Considered

| Simulator | Native Apple Silicon (arm64) | Headless Execution | Determinism | Speed on M5 | Ecosystem & Humanoid Path |
|---|---|---|---|---|---|
| **MuJoCo (native C/Python)** | Yes (official arm64 wheels) `[Verified Fact]` | Native, zero-GL headless `[Verified Fact]` | High (deterministic CPU physics) | Very high (thousands of steps/sec per core; scales across 10 CPU cores) `[Assumption]` | Direct path to Gymnasium-Robotics, robosuite, HumanoidBench, and MJX on GPU. |
| **Gymnasium-Robotics** | Yes (MuJoCo-backed) | Yes | High | High | Standard Fetch/ShadowHand/PointMaze tasks; good for Tier 1 benchmarks. |
| **robosuite** | Yes (MuJoCo-backed) | Yes (offscreen/disabled renderer) | High | Moderate–High | Used by CaP-X; heavier scene setup than minimal custom MuJoCo XMLs. |
| **Genesis** | Yes (Metal backend `gs.metal`) `[Verified Fact]` | Yes | Moderate (GPU floating-point non-determinism possible) | Very high for batched rollouts on Metal `[Literature Result]` | Newer ecosystem; Metal backend shares GPU with MLX (contention risk during training). |
| **PyBullet** | Yes (compiles on arm64) | Yes (`p.DIRECT`) | High | Moderate | Aging codebase; less accurate contact physics than MuJoCo. |
| **HumanoidBench** | Yes (MuJoCo-backed) | Yes | High | Lower (complex 20+ DoF models) | Too hard/slow for Phase 1–3; great Phase 6 target. |

#### Recommendation
Use **native MuJoCo (CPU)** as the physics engine, paired with a **custom, minimal parametric MuJoCo task suite** for Phases 1–4, designed with a Gymnasium-compatible interface so **Gymnasium-Robotics / robosuite / HumanoidBench** can be plugged in for Phase 5–6.

#### Rationale & Evidence
- `[Verified Fact]` MuJoCo ships official macOS arm64 wheels, runs strictly headlessly without OpenGL/Metal display contexts, and is deterministic across runs on CPU.
- `[Assumption]` Running MuJoCo on the **10 CPU cores** avoids GPU/Metal contention with **MLX** (which uses the M5 GPU), allowing clean profiling and even overlapped rollout evaluation.
- `[Hypothesis]` Standard benchmarks like robosuite or HumanoidBench are either too complex for a 1.7B–4B model to get non-zero initial reward (causing reward sparsity) or require heavy visual/IK scaffolding. Starting with parametric MuJoCo MJCF environments (e.g., 2D planar reacher, 2-link arm reaching/pushing, cart-pole swing-up/balancing, 3-DoF puck pushing with obstacles, simple pick-and-place) lets us **calibrate task difficulty directly to Gate 2** and randomize physical parameters (mass, damping, friction, link lengths, gravity) trivially in XML/model structs.
- **Portability:** MuJoCo Python environments run identically on Linux x86_64 GPU servers with zero rewrites.

#### Uncertainties
- Exact episodes/sec throughput on M5 across 8 parallel Python worker processes (must be measured in Gate 1).
- Whether Genesis (`gs.metal`) would become advantageous later if evaluating thousands of randomized physical seeds per candidate controller.

#### How to Test
- **Gate 1 Throughput Benchmark:** Build 2 minimal MuJoCo environments (e.g., `PlanarPush` and `TwoLinkReach`), run 1,000 episodes single-threaded and across 4/8 CPU workers, and verify determinism (identical final state hash across repeated seeds) and episodes/sec.

---

### 3.3 Controller Representation

#### Alternatives Considered
1. **Direct motor/joint commands from the LLM each step** — Token-by-token control is far too slow (10–50 Hz control vs. LLM latency) and conflates trajectory memorization with physical reasoning.
2. **Sequences of high-level motion primitives (`pick(obj)`, `place(pos)`)** — Well-studied by CaP and CaP-X; hides physics/dynamics inside hand-engineered primitives.
3. **Stateless Python function `act(obs: dict) -> np.ndarray`** — Clean, fast, zero hidden state; struggles with multi-phase tasks (e.g., approach → align → push → stop).
4. **Stateful Python controller class (`Controller` with `reset(task_info)` and `act(obs)`)** — Supports finite-state machines, integral/derivative terms, velocity estimation, and multi-stage logic while still outputting direct low-level actions (or optional PD/IK helper calls).
5. **Code that trains a neural network policy** — Slow inner loop (seconds to minutes per rollout), making online RL over LLM weights impractical locally.

#### Recommendation
Use a **stateful Python controller class** implementing a strict, minimal contract:

```python
class Controller:
    def reset(self, task_spec: dict) -> None: ...
    def act(self, obs: dict) -> list[float]: ...  # bounded continuous action in [-1, 1]^d
```

Start with **structured numerical observations** (joint positions, joint velocities, end-effector pose, object poses/velocities, target pose, contact boolean/forces) and **no camera images**. Provide only pure math libraries (`math`, `numpy`) in Tier 0, and optionally expose well-documented kinematic helpers (e.g., `jacobian_ik` or `pd_target`) in Tier 1 manipulation tasks.

#### Rationale & Evidence
- `[Hypothesis]` A stateful `Controller` class is the minimal representation capable of expressing PID/PD control, impedance logic, obstacle avoidance potential fields, and multi-stage finite-state machines—capturing genuine physical/control reasoning without hiding all physics behind high-level primitives.
- `[Assumption]` Structured numerical observations eliminate visual perception confounds in Phases 1–4, letting us isolate *physical reasoning and controller synthesis* first.
- `[Literature Result]` Both CaP (`arXiv:2209.07753`) and RHO (`arXiv:2606.16458`) show that executing synthesized Python code at simulation frequency (no LLM in the inner control loop) yields orders-of-magnitude higher rollout efficiency than step-by-step LLM control.

#### Uncertainties
- Whether 1.7B–4B models can reliably write stable closed-loop `act(obs)` controllers for 3D manipulation without an IK/end-effector velocity abstraction.

#### How to Test
- In Gate 2, compare two action-space abstractions on the same MuJoCo arm task: (a) raw joint torques/velocities vs. (b) end-effector delta-pose / PD-position targets. Pick the abstraction that yields a healthy 10%–60% baseline success rate (avoiding both 0% collapse and 100% saturation).

---

### 3.4 Reinforcement Learning Strategy & Baselines

#### Alternatives Considered
- **GRPO** (DeepSeek-R1): Critic-free, group-normalized advantage. Known length-bias and std-dev scaling issues on small groups `[Literature Result]`.
- **Dr. GRPO** (`arXiv:2503.20783`): Fixes GRPO's length and difficulty biases by removing token-length division and std-dev normalization.
- **DAPO** (`arXiv:2503.14476`): Adds decoupled clipping (`clip-higher`) and dynamic sampling (skipping all-same-reward prompts).
- **RLOO** (`arXiv:2402.14740`): Simple unbiased leave-one-out REINFORCE baseline; very stable with small group sizes ($G=4\text{–}8$).
- **PPO**: Requires a value/critic network (~2× memory overhead), poorly suited for 24 GB unified memory.
- **Non-RL Baselines (Mandatory Controls):**
  - **Best-of-N** (pure inference-time compute).
  - **Rejection-Sampling SFT (RFT)** / **Iterative SFT** (generate $N$ rollouts, keep top-scoring valid controllers, run supervised LoRA fine-tuning).
  - **Evolutionary Search** (optional Phase 4/6 comparison, akin to Eureka/RHO).

#### Recommendation
1. **Primary RL Algorithm:** Start with **Dr. GRPO** (or **RLOO** as a minimal sanity check) with **DAPO-style dynamic sampling** (skipping batches where all $G$ completions have identical reward) and **4-bit QLoRA** (rank $r=16$, targeting attention + MLP projections).
2. **Single-turn first, Multi-turn second:** Validate single-turn (`Prompt -> Controller Code -> Simulator Reward`) in Phase 3 before introducing multi-turn feedback (`Prompt -> Code -> Error/Trace -> Revised Code`, e.g., via GiGPO) in Phase 4.
3. **Mandatory Baselines:** Always evaluate **Base/Instruct Baseline**, **Best-of-N**, and **Rejection-Sampling SFT (RFT)** under the *exact same simulator evaluation budget* before claiming RL superiority.

#### Rationale & Evidence
- `[Literature Result]` Critic-free methods (GRPO, Dr. GRPO, RLOO) cut peak memory roughly in half compared to PPO and are the dominant paradigm in 2025–2026 RLVR code generation (including `CaP-RL`).
- `[Literature Result]` Dr. GRPO avoids rewarding longer, bloated Python scripts when rewards are negative or noisy, which is a common failure mode in vanilla GRPO for code.
- `[Assumption]` **QLoRA (4-bit base + bf16/fp16 LoRA adapters)** is essential on 24 GB unified memory because it lets the *same base model* serve as both the active policy (adapters enabled) and the KL reference policy (adapters disabled), avoiding a second copy of model weights in RAM.

#### Uncertainties
- Whether QLoRA rank 16 has enough capacity for physical reasoning improvements, or whether full-precision LoRA (on 1.7B) / full fine-tuning (on GPU later) is significantly better.
- Whether KL penalty $\beta$ should be small (e.g., $0.01\text{–}0.04$) or zero (as in some DAPO/Dr. GRPO setups) to prevent general coding degradation.

#### How to Test
- **Gate 3 Smoke Test:** Run 50–100 Dr. GRPO / RLOO steps on a single parametric task family; verify non-zero gradient norms, decreasing/stable KL, checkpoint save/reload equivalence, and measurable validation reward lift.
- **Gate 4 Controlled Experiment:** Run compute-matched Baseline vs. Best-of-N vs. RFT vs. Dr. GRPO across 3 random seeds.

---

### 3.5 Training Backend (Apple Silicon + GPU Portability)

#### Alternatives Considered

| Backend | Apple Silicon Support | GRPO / RLVR Support | Memory Efficiency (24 GB) | GPU Migration Path |
|---|---|---|---|---|
| **MLX + `mlx-lm` + `inductiveML/mlxrl`** | Native Metal, zero-copy UMA, M5 Neural Accelerators `[Verified Fact]` | Built-in GRPO, Dr. GRPO, DAPO, RLOO, GiGPO (multi-turn) via `EnvFactory`, QLoRA with adapter-disabled ref policy `[Verified Fact]` | Excellent (single-process, 4-bit QLoRA + shared KV/base weights) | Trainer-only swap to TRL / verl / OpenRLHF on NVIDIA GPUs. |
| **MLX + `adeelahmad/mlx-guided-grpo`** | Native Metal `[Verified Fact]` | GRPO with curriculum & `<think>` recovery `[Verified Fact]` | Good | Trainer-only swap. |
| **MLX + custom thin loop (~300 LOC on `mlx-lm`)** | Native Metal `[Verified Fact]` | Exact control over Dr. GRPO / RLOO loss, logging, and custom simulator rollout interface | Excellent | Cleanest separation; zero third-party RL bugs. |
| **PyTorch MPS + Hugging Face TRL (`GRPOTrainer`)** | Partial/fragile: missing ATen MPS kernels, backward `NaN`s, no FlashAttention/paged AdamW, poor UMA allocator `[Verified Fact]` | Full TRL feature set (on CUDA) | Poor on MPS (frequent OOMs on 24 GB) | Native on CUDA GPUs. |

#### Recommendation
- **Do NOT use PyTorch MPS + TRL on macOS.**
- **For local Apple Silicon training:** Evaluate **`inductiveML/mlxrl`** first in Gate 1/3 (it directly supports `uv`, QLoRA, Dr. GRPO, DAPO, RLOO, and multi-turn GiGPO with adapter-disabled reference policies on `mlx-lm`). Keep a **thin, repository-owned MLX trainer interface** so that if `mlxrl` has any API friction or bugs, we can fall back to a ~300-line custom MLX Dr. GRPO/RLOO loop on top of `mlx-lm` without changing any simulation, evaluation, or prompt code.
- **For future GPU scaling:** Decouple the trainer via a clean `PolicyBackend` / rollout-batch interface so migrating to Linux/NVIDIA only swaps the trainer module (e.g., to Hugging Face TRL or `verl` + vLLM).

#### Rationale & Evidence
- `[Verified Fact]` PyTorch MPS lacks key ATen operators and memory-efficient attention kernels required by TRL's `GRPOTrainer`, frequently crashing or falling back to CPU.
- `[Verified Fact]` MLX is natively engineered for Apple Silicon's unified memory and Metal 4 / M5 GPU Neural Accelerators. Reusing a single quantized base model with toggled LoRA adapters for the reference policy saves ~2–5 GB of RAM.

#### Uncertainties
- Exact stability and version compatibility of `inductiveML/mlxrl` with the latest `mlx` / `mlx-lm` releases on macOS 26.5.2 / M5 (must be verified empirically in a Gate 1 smoke test).

#### How to Test
- **Gate 1 Training Smoke Test:** Install `mlx`, `mlx-lm`, and `mlxrl` in a fresh `uv` environment; run a 5-step dummy reward GRPO/RLOO update on `Qwen3-1.7B` (4-bit QLoRA) and verify peak memory, step latency, weight mutation, and numerical stability (no `NaN`s).

---

### 3.6 Reward Design & Anti-Hacking

#### Alternatives Considered
1. **Purely binary sparse reward (`1.0` if task solved, `0.0` otherwise)** — Immune to shaping hacks, but causes zero-gradient collapse if a small model succeeds on <5% of rollouts.
2. **Unconstrained dense reward (sum of distance, velocity, energy)** — Prone to reward hacking (e.g., hovering near target without completing, exploiting numerical integration, or gaming time penalties).
3. **Lexicographic / Gated Hierarchical Reward (Recommended)** — Combines strict execution gates with bounded progress shaping and a large terminal success bonus.

#### Recommendation
Use a **gated, bounded hierarchical reward** normalized to `[-1.0, 2.0]` (or `[0.0, 1.0]` per stage), evaluated **strictly outside** the untrusted controller process:

- **Tier A — Validity Gate:**
  - Syntax error / disallowed import / missing interface / timeout / NaN action → `-1.0` (hard stop).
  - Clean execution across all evaluation seeds → `0.0` base.
- **Tier B — Bounded Progress Shaping (`[0.0, 0.5]`):**
  - Strictly bounded, monotone progress metric (e.g., `0.5 * (1 - d_final / d_initial)` clamped to `[0, 0.5]`), computed *only* from final/sustained physical state to avoid oscillation farming.
- **Tier C — Verified Task Completion (`+1.0`) + Efficiency/Robustness Bonus (`[0.0, 0.5]`):**
  - `+1.0` only when the physical success criterion holds continuously for $k$ consecutive steps (e.g., 10 steps / 0.2s) across randomized initial seeds.
  - Up to `+0.5` bonus (gated on task completion!) for low control effort, smoothness, and fast settling time.

#### Rationale & Evidence
- `[Literature Result]` ReCode and RLVR literature show that gating shaping rewards on hard execution validity and terminal verification prevents models from exploiting intermediate metrics.
- `[Hypothesis]` Evaluating each candidate controller across $K \ge 3$ randomized initial conditions (seeds) per rollout penalizes fragile open-loop memorization and rewards genuine closed-loop feedback.

#### Uncertainties
- Optimal weighting between Tier B progress and Tier C completion so that partial progress guides early learning without stalling in local optima.
- Whether **pure binary rewards** (as validated at scale by **AlphaNIST**, `arXiv:2610.13354`) outperform gated shaped rewards once a small model achieves a non-zero initial pass rate (>5–10%), by completely eliminating shaping-induced reward hacking.

#### How to Test
- **Phase 1 Reward Unit-Test Suite:** Before any LLM is connected, verify that on every task:
  `Reference PD/FSM Controller > Partial Controller > Deliberately Inefficient Controller > Random Controller > Adversarial/Crash Controller`.
- **Phase 4 Reward Ablation (AlphaNIST-inspired):** Directly compare **Pure Binary RLVR** (`-1.0` invalid, `0.0` valid fail, `1.0` verified success) against **Gated Hierarchical Shaped Reward** under matched rollout budgets.

---

### 3.7 Execution Isolation & Security on macOS

#### Alternatives Considered

| Isolation Mechanism | Security Boundary | Startup / Per-Rollout Latency | Native macOS Arm64 Support | Local Availability `[Verified Fact]` |
|---|---|---|---|---|
| **Python `subprocess` + `timeout` + AST filter** | **Weak** (not a security boundary; Python sandbox escapes are trivial) | ~30–50 ms | Yes | Available |
| **macOS `sandbox-exec` (Seatbelt kernel policy) + `rlimit` + IPC** | **Strong OS-kernel boundary** (blocks all network, blocks host FS reads/writes outside scratch dir, blocks process spawning) | ~30–50 ms (or <1 ms with persistent sandboxed worker) | Native macOS kernel | `/usr/bin/sandbox-exec` verified present |
| **Apple `container` CLI (macOS 26 `Virtualization.framework`)** | **Hardware microVM boundary** (dedicated Linux guest kernel per container) `[Verified Fact]` | ~0.5–1.5s cold start; <1 ms/eval with a pooled worker inside microVM | Native macOS 26 Apple Silicon | Not yet installed (`container not found`); installable via Apple's open-source release |
| **Docker (`--network=none --read-only --pids-limit --memory`)** | **Linux VM + container boundary** (Docker Desktop/Colima/OrbStack VM) | ~0.3–1s cold; <1 ms/eval with pooled worker | Yes (Linux arm64 containers) | `/usr/local/bin/docker` verified present |
| **WebAssembly (Pyodide / Wasmtime)** | **Strong memory-safe sandbox** | Fast (~10 ms) | Yes | Limited native C-extension support (MuJoCo cannot run inside Wasm easily without splitting sim & controller via IPC) |

#### Recommendation
Use a **split-process architecture** where the **physics simulator and evaluator ALWAYS run in the trusted host/evaluator process**, and **only the untrusted controller code** runs inside an isolated sandbox communicating solely via length-prefixed JSON/MessagePack over stdin/stdout (or Unix pipe):
- **Phase 1–3 Local Default (Fast & Kernel-Enforced):** Run each controller evaluation in a **fresh `sandbox-exec` process** with a deny-default Seatbelt profile (zero network, zero filesystem write, read-only access strictly to Python stdlib + NumPy, `RLIMIT_AS` memory cap, `RLIMIT_CPU` wall/CPU timeout, `RLIMIT_NPROC=0`).
- **Hardened / Production Local & CI Option:** Run the exact same controller worker protocol inside **Apple's `container` microVM** (macOS 26) or **Docker** (`--network=none --read-only --cap-drop=ALL --memory=512m --cpus=1`). Because the simulator stays outside the controller sandbox, the controller container only needs `python:3.12-slim` + `numpy` (no MuJoCo inside the untrusted sandbox!), keeping images tiny and ensuring **generated code can never inspect or mutate simulator state, physics parameters, or hidden evaluation tasks**.

#### Rationale & Evidence
- `[Verified Fact]` Separating the controller process from the MuJoCo simulator process eliminates an entire class of reward-hacking attacks: even if untrusted code achieves arbitrary Python execution inside its sandbox, it only receives serialized `obs` dicts and returns `action` float arrays—it physically has no memory reference to `mujoco.MjModel`, `MjData`, or the evaluator.
- `[Assumption]` IPC overhead for a 200-step episode (200 small JSON/msgpack round-trips over a local pipe) is ~5–15 ms total, negligible compared to LLM rollout generation (~2–10 seconds).

#### Uncertainties
- Whether `sandbox-exec` deprecation warnings or macOS 26 SIP updates impose any profile quirks with `uv`-managed Python binaries (must be verified in Gate 1).

#### How to Test
- **Gate 1 Security Red-Team Test:** Run adversarial controller scripts attempting: (1) reading `~/.ssh` or workspace files, (2) opening outbound TCP/UDP sockets, (3) fork-bombing, (4) allocating 4 GB RAM, (5) infinite loops, (6) mutating `obs` or inspecting stack frames. Assert all are blocked/terminated cleanly and return reward `-1.0`.

---

## 4. Hardware Feasibility & Computational Estimates

### 4.1 Verified Local Hardware Profile

- `[Verified Fact]` **Chip:** Apple M5 (10 CPU cores; base M5 GPU with 8 or 10 cores featuring per-core Neural Accelerators).
- `[Verified Fact]` **Unified Memory:** 24 GB (`25,769,803,776` bytes); base M5 memory bandwidth is **153 GB/s** (LPDDR5X-9600).
- `[Verified Fact]` **OS & Tooling:** macOS 26.5.2 (Build 25F84), `uv` (`/opt/homebrew/bin/uv`), `docker` (`/usr/local/bin/docker`), `sandbox-exec` (`/usr/bin/sandbox-exec`).
- `[Assumption]` **Thermal Envelope:** MacBook Air is fanless; sustained 100% GPU+CPU training runs (>10–15 minutes) will incur thermal throttling (~15–30% throughput reduction). Experiments should be checkpointed frequently and budgeted in 15–60 minute blocks.

### 4.2 Unified Memory Budget (24 GB Ceiling)

`[Assumption]` macOS typically reserves ~6–8 GB for OS/desktop/wired overhead, leaving **~16–18 GB** usable for MLX Metal buffers + Python processes.

| Model Size (4-bit QLoRA) | Base Weights (4-bit) | LoRA + AdamW States ($r=16$) | KV Cache + Activations ($G=4$, 1024 ctx) | Simulator Workers (4 CPU procs) | Estimated Peak Total | Local Feasibility on 24 GB |
|---|---|---|---|---|---|---|
| **1.5B–1.7B** (e.g., Qwen3-1.7B) | ~1.1 GB | ~0.3 GB | ~1.5–2.5 GB | ~0.6 GB | **~3.5–4.5 GB** | **Comfortable** (fast iteration, supports $G=8$) |
| **3B–4B** (e.g., Qwen3-4B / Qwen2.5-Coder-3B) | ~1.9–2.5 GB | ~0.5–0.7 GB | ~2.5–4.5 GB | ~0.6 GB | **~5.5–8.3 GB** | **Feasible** (sweet spot for PoC; use $G=4\text{–}8$ with grad checkpointing) |
| **7B–8B** (e.g., Qwen2.5-Coder-7B) | ~4.4–4.8 GB | ~1.0–1.2 GB | ~5.0–8.0 GB | ~0.6 GB | **~11.0–14.6 GB** | **Tight / Risky** (viable for inference/Best-of-N; GRPO backward pass risks swapping on 24 GB) |

### 4.3 Analytical Throughput & Wall-Clock Estimates

> **Note:** The numbers below are **`[Assumption]` analytical estimates** derived from the 153 GB/s memory bandwidth ceiling and M5 Neural Accelerator prefill characteristics. They **must be replaced by measured benchmarks in Gate 1 & Gate 2**.

- **Decode Speed (Memory-Bandwidth Bound):** Theoretical upper bound $\approx \text{Bandwidth} / \text{ModelBytes}$, with ~50–65% real-world MLX utilization:
  - 1.7B 4-bit (~1.1 GB): **~70–90 tok/s** single-stream (higher effective tok/s with batched $G=4\text{–}8$ rollouts).
  - 3B–4B 4-bit (~2.0–2.5 GB): **~35–55 tok/s** single-stream; batched $G=4$ rollouts ~90–140 aggregate tok/s.
- **Per-Step RL Wall-Clock Estimate (3B–4B QLoRA, $B=2$ prompts/step, $G=4$ rollouts/prompt = 8 completions × 512 tokens = 4,096 generated tokens/step):**
  - Rollout generation (batched): ~30–45 seconds.
  - Simulator evaluation (8 controllers × 3 seeds = 24 MuJoCo episodes across 4–8 CPU workers): **~1–3 seconds** (confirming rollout generation dominates, as anticipated in Section 9).
  - Forward + backward + optimizer update (QLoRA with gradient checkpointing): ~10–20 seconds.
  - **Total per RL step:** **~45–70 seconds** (~50–80 steps/hour).
  - **200-step PoC RL run:** **~2.5–4 hours** locally on MacBook Air M5 (well within overnight/afternoon feasibility; faster on 1.7B at ~1–1.5 hours).

### 4.4 GPU Migration Threshold

Local M5 training is sufficient for **Gates 1, 2, 3, and small-scale Gate 4 (1.7B–4B)**. Migrate to a single rented GPU (e.g., 1× RTX 4090 24 GB / A100 80 GB / H100 80 GB using vLLM + TRL/verl) when:
- Scaling to **7B–14B models**,
- Running **multi-seed (>3 seeds) full Gate 4–5 ablations** across >500 RL steps, or
- Expanding to **multi-turn RL / visual observations / HumanoidBench**.

---

## 5. Unresolved Design Decisions, Risks & Feasibility Experiments

### 5.1 Key Unresolved Decisions & Risks

| Risk / Decision | Severity | Why It Matters | Resolution Experiment |
|---|---|---|---|
| **Small-model zero-reward collapse** | High | If 1.7B–4B models score 0% on closed-loop control, GRPO has zero gradient signal. | Gate 2 baseline sweep across 4 models + 2 action abstractions. If needed, simplify Tier 0 tasks or use SFT warm-start. |
| **CoT (`<think>`) vs. Direct Code** | Medium | Thinking tokens may improve physical math but 3× rollout latency on M5. | Gate 2 ablation: Qwen3 with `enable_thinking=True` vs `False`. |
| **`mlxrl` stability on M5 / macOS 26** | High | Young open-source MLX RL repos can break across MLX versions or leak Metal memory. | Gate 1 5-step training smoke test; fallback to custom ~300-line `mlx-lm` Dr. GRPO loop. |
| **RL vs. RFT (Rejection-Sampling SFT)** | High | If iterative SFT matches GRPO at lower compute/complexity, RL may not be justified at 1.7B–4B scale. | Gate 4 compute-matched comparison (equal simulator rollouts). |
| **Reward hacking / open-loop memorization** | High | Controller could hardcode time-indexed actions for a fixed initial state instead of reading `obs`. | Evaluate every controller on $K \ge 3$ randomized initial states + adversarial reward unit tests in Phase 1. |
| **Fanless thermal throttling** | Medium | Sustained training on MacBook Air may degrade step speed over multi-hour runs. | Log step latency & wall-clock drift during Gate 3; checkpoint every 10–25 steps. |

### 5.2 Proposed Micro-Experiments (Before Scaling)

1. **Experiment 0A — Simulator & Sandbox Throughput (Gate 1a):**
   - Implement 2 minimal MuJoCo tasks (`PlanarReach`, `PlanarPush`) + `sandbox-exec` split-process IPC runner.
   - *Pass criterion:* ≥ 50 episodes/sec across CPU workers, 100% deterministic replay, 100% pass on 6 adversarial sandbox red-team tests, reference controller reward > 1.5 vs. random < 0.2.
2. **Experiment 0B — MLX RL Smoke Test (Gate 1b):**
   - Run 5 QLoRA Dr. GRPO/RLOO steps on `Qwen3-1.7B` (4-bit) with synthetic rewards on the M5.
   - *Pass criterion:* Peak memory < 12 GB, zero `NaN`s, verified LoRA weight delta, clean checkpoint reload.
3. **Experiment 0C — 4-Model Zero-Shot Capability & Variance Probe (Gate 2):**
   - Benchmark `Qwen3-1.7B`, `Qwen3-4B`, `Qwen2.5-Coder-3B-Instruct`, and `SmolLM3-3B` on 20 randomized instances of `PlanarReach` and `PlanarPush` ($N=16$ samples/task).
   - *Pass criterion:* At least one model achieves ≥ 60% valid Python execution, non-trivial success (10%–70% `pass@16`), and non-zero reward variance across samples on ≥ 50% of prompts.

---

## 6. Primary Sources & References

1. Liang, J., et al. (2022/2023). *Code as Policies: Language Model Programs for Embodied Control.* ICRA 2023. [arXiv:2209.07753](https://arxiv.org/abs/2209.07753)
2. Wang, G., et al. (2023). *Voyager: An Open-Ended Embodied Agent with Large Language Models.* [arXiv:2305.16291](https://arxiv.org/abs/2305.16291)
3. Ma, Y. J., et al. (2023/2024). *Eureka: Human-Level Reward Design via Coding Large Language Models.* ICLR 2024. [arXiv:2310.12931](https://arxiv.org/abs/2310.12931)
4. Wang, L., et al. (2023/2024). *GenSim: Generating Robotic Simulation Tasks via Large Language Models.* ICLR 2024. [arXiv:2310.01361](https://arxiv.org/abs/2310.01361)
5. Mu, Y., et al. (2024). *RoboCodeX: Multimodal Code Generation for Robotic Behavior Synthesis.* ICML 2024. [arXiv:2402.16117](https://arxiv.org/abs/2402.16117)
6. Liu, S., et al. (2024). *RL-GPT: Integrating Reinforcement Learning and Code-as-policy.* NeurIPS 2024. [arXiv:2402.19299](https://arxiv.org/abs/2402.19299)
7. Ahmadian, A., et al. (2024). *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs (RLOO).* ACL 2024. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)
8. DeepSeek-AI. (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
9. Yu, Q., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.* [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
10. Liu, Z., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO).* [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
11. Fu, et al. (2026). *CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation.* [arXiv:2603.22435](https://arxiv.org/abs/2603.22435)
12. Elmaaroufi, et al. (2026). *RHO: Your Coding Agent is Secretly a Roboticist.* [arXiv:2606.16458](https://arxiv.org/abs/2606.16458)
13. NVIDIA & University of Washington. (2026). *AlphaNIST: Emergent Assembly Skills from Binary Task Rewards.* [arXiv:2610.13354](https://arxiv.org/abs/2610.13354) / [alpha-nist.github.io](https://alpha-nist.github.io/)
14. Huang, R., Abbeel, P., Ermon, S., Torralba, A., Song, D., Du, Y., et al. (2026). *Scaling Online Exploration for Robot Agents (RAX).* [arXiv:2610.22496](https://arxiv.org/abs/2610.22496)
15. Apple MLX & `mlx-lm`: [github.com/ml-explore/mlx](https://github.com/ml-explore/mlx), [github.com/ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm)
16. `inductiveML/mlxrl`: [github.com/inductiveML/mlxrl](https://github.com/inductiveML/mlxrl)
17. Apple Containerization (`container` CLI): [github.com/apple/container](https://github.com/apple/container)
18. DeepMind MuJoCo: [github.com/google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
