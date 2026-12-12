# EmbodiedRL — Empirical Results & Engineering Research Log

> **Hardware:** MacBook Air M5 (Apple M5, 10 CPU cores, 24 GB Unified Memory, 153 GB/s bandwidth, macOS 26.5.2, Python 3.12.13, `mujoco==4.1.0`, `mlx==0.32.5`, `mlx-lm==0.32.2`)  
> **Companion Documents:** [RESEARCH.md](file:///Users/serso/Documents/repos/personal/EmbodiedRL/RESEARCH.md) · [ARCHITECTURE.md](file:///Users/serso/Documents/repos/personal/EmbodiedRL/ARCHITECTURE.md)

---

## 1. Gate 1 — Local Simulation, Sandbox & MLX Feasibility (PASSED)

### 1.1 Simulator Throughput & Sandbox Integrity (Gate 1a)
- **Determinism:** 100% bit-identical MuJoCo `qpos`/`qvel` SHA-256 hashes across repeated seeds on `PlanarReach`, `PlanarPush`, and `TwoLinkArm`.
- **Execution Isolation:** Two-layer boundary (Layer 1 static AST gate + Layer 2 macOS `sandbox-exec` deny-default Seatbelt profile blocking all network, writes, forks, and host FS reads outside Python/NumPy + POSIX `rlimits` + split-process JSON IPC). **11/11 red-team security tests blocked** (including 4 direct OS-kernel tests bypassing AST).
- **Measured M5 Throughput (`scripts/bench_gate1a.py`):**
  - `PlanarReach`: **688.5 eps/s** (1-core raw), **1,791.2 eps/s** (8-core raw), **152.6 eps/s** (8 workers with full `sandbox-exec` + IPC; 72 episodes in 0.47s).
  - `PlanarPush`: **99.8 eps/s** (1-core raw), **415.1 eps/s** (8-core raw), **84.4 eps/s** (8 workers with full `sandbox-exec` + IPC; 72 episodes in 0.85s).
- **Reward Sanity (`shaped` + AlphaNIST-style `binary`):** Strict ordering verified (`Reference > Inefficient > Partial > Random > Crash = -1.0`) across all 3 Tier 0/1 families (`TwoLinkArm` Reference IK+PD = `1.890` / 100% succ vs Partial `0.280` vs Random `0.013`).

### 1.2 MLX QLoRA Training Feasibility (Gate 1b)
- **`mlx-community/Qwen3.5-2B-4bit` (Hybrid Gated DeltaNet):** Fast inference (**85.1 tok/s**), **blocked for MLX training** — `mlx-lm==0.32.2` raises `ValueError: [Primitive::vjp] Not implemented for CustomKernel` on the Gated DeltaNet Metal kernel. (Viable on PyTorch/CUDA Colab Pro in BF16 LoRA.)
- **`mlx-community/Qwen3-1.7B-4bit` (Standard Transformer):** 1-step Dr. GRPO dry-run passed at **83.3 tok/s**, 5.60s backward, **4.78 GB peak Metal RAM**, zero `NaN`s, verified LoRA weight delta & safetensors round-trip.
- **`mlx-community/Qwen2.5-Coder-3B-Instruct-4bit` (Standard Transformer):** Passed at **49.9 tok/s**, 9.19s backward, **6.16 GB peak Metal RAM**.

---

## 2. Gate 2 — Zero-Shot `<4B` Model Benchmarks & Sandbox Calibration

Initial zero-shot runs revealed three self-inflicted sandbox/interface traps (`@dataclass` crash from missing `sys.modules["__controller__"]`, missing no-op `print`, and `obs` vectors delivered as JSON `list` instead of `np.ndarray`). Fixing these immediately lifted valid code rates with zero GPU cost (`Qwen3-1.7B` `planar_reach` valid: `33.3% → 58.3%`, up to `100%` once `np.ndarray` was exposed).

| Model | Speed | Peak Metal | `planar_reach` (`valid` / `max_r`) | `two_link_arm` (`valid` / `max_r` / `var_prompts`) |
|---|---:|---:|---|---|
| **`Qwen3-1.7B-4bit`** | **83–90 tok/s** | **1.5 GB** | **58.3%** / **1.827** | **50.0%** / `+0.181` / **100%** |
| **`Qwen2.5-Coder-3B-Instruct-4bit`** | 37–49 tok/s | 2.1 GB | 25.0% / `0.476` | 25.0% / **`+0.339`** / 50% |

**Decision:** Selected `Qwen3-1.7B-4bit` for local M5 RL iteration (1.7× faster, 2× higher valid rate, 100% non-zero reward variance).

---

## 3. Gate 3, Gate 4 & Gate 5 — Single-Task RL (`planar_reach`)

### 3.1 Gate 3 Proof of Concept (`runs/20261211_105954_gate3_reach_30s`, 30 steps, 26m, 6.43 GB RAM)
- Held-out `val` (4 tasks × 3 seeds): **Step 0 `-1.000` (0%) → Step 10 `+0.013` (0%, learns valid syntax) → Step 20 & 25 `+0.980` (42% full task completion)**.
- Code audit confirmed genuine closed-loop proportional control with **zero reward hacking**.

### 3.2 Gate 4 Controlled A/B Comparison (`runs/20261211_113431_gate4_ab`, 6 `test_id` + 6 `test_ood` tasks)

| Method | Inference Budget | `test_id` Reward | `test_id` Succ | `test_id` Valid | `test_ood` Reward | `test_ood` Succ | `test_ood` Valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_greedy` | $N=1$ | `-1.000` | 0.0% | 0.0% | `-1.000` | 0.0% | 0.0% |
| `best_of_4` | $N=4$ | `+0.105` | 0.0% | 100.0% | `-0.445` | 0.0% | 50.0% |
| `best_of_8` | $N=8$ | `+0.197` | 0.0% | 100.0% | `-0.037` | 0.0% | 83.3% |
| `rft_sft` *(top-20 × 2 ep)* | $N=1$ | **`+0.655`** | **16.7%** | **100.0%** | `+0.580` | 11.1% | **100.0%** |
| **`online_dr_grpo`** *(step 25)* | $N=1$ | `+0.652` | **16.7%** | **100.0%** | **`+0.725`** | **22.2%** | **100.0%** |

- **Finding:** Weight updates decisively beat `Best-of-8` at 8× lower inference cost. `RFT` matches `Dr. GRPO` in-distribution (note: RFT trained on rollouts generated *during* online RL), while **`online_dr_grpo` achieves 2× higher OOD-physics success rate** (`22.2%` vs `11.1%`).

### 3.3 Gate 5 Unseen Task-Family Transfer & Coding Retention (`runs/20261211_120320_gate5_transfer_retention`)

| Model | Unseen `planar_push` (`valid%` / `reward` / `succ%`) | General Python Retention (12 unit tests) |
|---|---:|---:|
| `baseline` | 0.0% / `-1.000` / 0.0% | 7/12 (58%) |
| `rft_sft` *(trained on `reach`)* | **100.0%** / `0.000` / 0.0% | 7/12 (58%) |
| `online_dr_grpo` *(trained on `reach`)* | 0.0% / `-1.000` / 0.0% | **9/12 (75%)** |

- **Finding:** Zero catastrophic forgetting on general Python (`KL = 0.02` anchor holds). However, single-task RL overfits to `planar_reach`'s observation keys and does not transfer zero-shot to `planar_push` — directly motivating **Multi-Task RL** and **Multi-Turn RL**.

---

## 4. Deep Engineering & Research Audits (4 Subagent Studies)

### 4.1 MLX Apple M5 Performance Audit (Implemented & Verified)
1. **Checkpointed Chunked `lm_head` (`chunk_size=256`):** Eliminates the `[L, 151936]` fp32 logits memory spike (`loss_diff = 0.00e+00`, `max_grad_diff = 0.00e+00`), cutting 2,048-token backward peak Metal RAM from >6.8 GB down to **2.50 GB** (3.47s).
2. **Batched Generation via `mlx_lm.generate.BatchGenerator` + Mid-Batch `gen.remove([uid])` Loop Guard:** Shifts `G=4` decode from sequential `B=1` (~42–50 tok/s) to batched **115–171 aggregate tok/s** (~2.5×–3.4× faster) while dynamically evicting runaway comment repetition loops without interrupting sibling rollouts.
3. **Training-Only Gated `grad_checkpoint` (`>2048` tok threshold, LoRA layers only) + Frozen Bottom-Layer Reuse (`h_frozen` across `layers[0:12]`):** Removes ~98k unnecessary checkpoint calls/step during decode and cuts 43% of redundant backbone forward FLOPs between `ref_lp` and `cur_lp` (bit-exact gradients).
4. **Measured End-to-End Speedup:** 30-step Multi-Task 4096-tok run dropped from **67m16s → 31m34s (2.13× real wall-clock speedup)** on a thermally warmed fanless MacBook Air M5.
5. **Avoided Traps:** `kv_bits=4/8` (unsupported in `BatchKVCache`, slower <5k tokens), unpadded `mx.compile` (recompilation thrash), batched backward over `G=4` (padding waste), and 4-bit LoRA fusion (off-policy drift).

### 4.2 Deep Failure-Mode & Multi-Turn RLVR Audit (`two_link_arm`, 124 Rollouts)
Across 124 `two_link_arm` rollouts (30/124 valid, 0/124 solved, max raw reward `0.4201`):
- **0/30 valid controllers** used `acos` IK or Jacobian-transpose `J^T F` (top-scoring rollouts sent Cartesian `[dx, dy]` directly as `[torque_1, torque_2]`).
- **0/30** applied negative joint velocity damping `-Kd * qd` (19/30 ignored `qd`, 5/30 applied *positive* feedback `+Kd * qd`).
- **18/30** confused `obs["step"] < hold_steps` with consecutive in-goal hold steps.
- **Root causes identified:**
  1. Missing 2-line URDF kinematics/sign convention in `two_link_arm` prompt + omitted `link_lengths` in `task_info` docs.
  2. `enable_thinking=False` hardcoded in `mlx_grpo.py`, starving `Qwen3-1.7B` of algebraic scratchpad space.
  3. **Flat Multi-Turn Credit Assignment Flaw:** Uniform `0.15*r1 + 0.85*r2` rewards broken Turn-1 code repaired in Turn 2 and punishes valid Turn-1 code when Turn 2 regresses (empirically observed in `20261211_164509` Step 4: `t1v=75% → valid=25%`).
- **Recommended Fixes (MT-GRPO / GiGPO-inspired):**
  1. Add 2-line URDF kinematics spec to `two_link_arm` prompt + expose `--enable-thinking` toggle + probe `pass@K` (if still `0%` on raw torques, use Stage-1 Joint-PD angle targets or 15–20 example cold-start SFT).
  2. Decouple Turn-1 and Turn-2 advantages via `turn_mask ∈ {0, 1, 2}`:
     - Turn 1: `R1 = r1 + 0.2 * r2` (centered across all $G$)
     - Turn 2: `R2 = 0.5 * r2 + 0.5 * (r2 - r1)` (rewards final quality + genuine repair delta `r2 - r1`)
     - Independent per-turn DAPO overlong penalty + separate `turn2_completion` logging.

### 4.3 Google Colab Pro (~200 CUs/Month) Scaling Plan & Linux Sandbox
- **CUDA Backend Recommendation:** CleanRL-style **`TorchGRPOTrainer`** (~380 LOC: PyTorch + PEFT + colocated `vLLM` with `enable_sleep_mode=True` and `/dev/shm` LoRA hot-reload <100 ms), behind a lazy `PolicyBackend` Protocol in `src/embodied_rl/train/base.py` so **95%+ of EmbodiedRL runs identically on M5 and Colab Pro**.
- **`Qwen3.5-2B/4B` on CUDA:** PyTorch/CUDA backward works via Triton/FLA kernels, but requires **BF16 LoRA (`load_in_4bit=False`)** because 4-bit QLoRA severely degrades hybrid Gated DeltaNet layers. Use **`Qwen3-4B`** first for rock-solid parity, then test `Qwen3.5-4B` BF16 LoRA.
- **Linux Execution Isolation in Colab:** `bubblewrap`, `unshare`, `firejail`, and nested Docker **fail** in Colab (no `CAP_SYS_ADMIN`). Working zero-dependency 3-layer equivalent: (1) existing AST gate + stripped env, (2) UID/GID drop to `nobody` + `RLIMIT_NPROC=0`/`RLIMIT_CPU`/`RLIMIT_DATA`, (3) pure-Python `ctypes` **`seccomp-bpf` denylist** (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` blocking `socket`, `connect`, `openat`, `fork`, `clone`, `execve` after `import numpy`).
- **Estimated 100-Step 2-Turn RL Budget (measured ~8.1k tok/step at `G=4`, ~16.2k at `G=8`):**
  - **L4 (24 GB, ~3.8 CU/hr) — best CU efficiency:** `Qwen3-4B` (`G=8`) ≈ **7–10 CUs/run** (~2 hr) → **~16–24 runs / 200 CUs**.
  - **A100 (40/80 GB, ~12.5 CU/hr) — best for BF16 `Qwen3.5-4B` / `7B`:** `Qwen3.5-4B` (`G=8`) ≈ **9–15 CUs/run** (~45–60 min) → **~11–18 runs / 200 CUs**.
  - **Mandatory CU guard:** `finally: runtime.unassign()` + Google Drive HF cache & checkpoint persistence.

### 4.4 Tier 2 Proposal: 3D MuJoCo Arm, AlphaNIST Insertion & Headless 3D Rendering
- **3D Robot Arm:** Self-contained parametric **4-DoF pure-MJCF arm** (no external CAD/STL bloat) with **3D operational-space impedance (`[dx, dy, dz]` → host DLS-IK → finite-stiffness `<position>` motors)** + real 3D wrist `<force>` sensor (`obs["ee_force"]`).
  - **Empirically benchmarked on M5 (`mujoco==4.1.0`):** **186.9 eps/s single-core** (187k physics steps/s) with a 4-wall contact socket and DLS-IK.
- **Curriculum Progression:**
  1. Tier 1.5: `PlanarPegInHole` (2D U-slot + contact force + noisy slot estimate; validates AlphaNIST binary reward).
  2. Tier 2a: `Arm3DReach` (4-DoF 3D arm under gravity).
  3. Tier 2b: `Arm3DPegInHole` (4-wall tight-clearance socket 2–6 mm + ±1.5 cm noisy `hole_pos_est` + `ee_force`, requiring closed-loop tactile search under **AlphaNIST binary reward**).
- **Headless 3D-GIF Rendering on macOS:** Default `mujoco.Renderer` (`CGLPFAAccelerated`) and `mujoco.mjrf` crash without WindowServer. Verified working fallback: ~30-line **`SafeCGLContext` (`CGLPFAAllowOfflineRenderers`)** + `MjrContext`/`mjr_render`/`mjr_readPixels` → Pillow animated `.gif` (**12–100 KB**, 0 changes to dashboard, 0% impact on training CPU).

---

## 5. Tier 2 Implementation & Verification (4-DoF 3D Arm + Headless 3D GIFs)

Implemented and verified in `src/embodied_rl/sim/envs.py`, `src/embodied_rl/tasks/generator.py`, `src/embodied_rl/tracking/render.py`, `src/embodied_rl/eval/reference_controllers.py`, and `tests/test_tier2_3d.py` (**25/25 pytest passing**):

- **4-DoF 3D Robot Arm (`_BaseArm3DEnv`):** Pure-MJCF arm (`implicitfast`, `cone="elliptic"`, `gravcomp="1"`, finite-stiffness `<position>` servos, DLS-IK maintaining upright peg orientation `q2+q3+q4=0`), world-frame contact force sensing (`obs["ee_force"]` computed via `mj_contactForce` on `peg_geom`, zero in free air, >2 N upward reaction on rim hit).
- **Tasks:**
  - `arm3d_reach`: 3D reaching across randomized arm link lengths, link mass, and joint damping (`action_dim=3`).
  - `arm3d_peg_in_hole` (AlphaNIST-inspired): Flat-bottom cylindrical peg (`r=1.5 cm`), 4-wall tight-clearance socket (`4–6 mm` ID, `3–5 mm` OOD), bounded XY perception noise (`12–17 mm` ID, `14–21 mm` OOD). Forces genuine closed-loop tactile search.
- **10-Seed Verification Results (Apple M5 CPU, sandboxed Seatbelt execution):**

| Task | Split | Tactile/PD Reference | Naive / Partial Baseline | Random 3D | Throughput (1-core) |
|---|---|---|---|---|---|
| `arm3d_reach` | `val` (ID) | **+1.856 (100%)** | +0.250 (0%) | +0.055 | 6,941 steps/s (127.8 ep/s) |
| `arm3d_reach` | `test_ood` | **+1.858 (100%)** | +0.250 (0%) | +0.030 | 6,747 steps/s (129.8 ep/s) |
| `arm3d_peg_in_hole` | `val` (ID) | **+1.732 (90%)** | +0.385 (0%) | +0.000 | 7,803 steps/s (103.9 ep/s) |
| `arm3d_peg_in_hole` | `test_ood` | **+1.689 (90%)** | +0.375 (0%) | +0.005 | 9,633 steps/s (79.8 ep/s) |

- **3-Tier 3D Offscreen GIF Renderer (`OffscreenMuJoCoRenderer`):**
  1. Native `mujoco.Renderer` (`camera="iso"`, `320×240` → **0.24 s/GIF**, `234–416 KB`).
  2. Automatic macOS headless fallback (`_SafeCGLContext` with `CGLPFAAllowOfflineRenderers`, no `CGLPFAAccelerated`).
  3. Zero-OpenGL 2D PIL emergency fallback.

---

## 6. Agent Harness Research & Staged Upgrade Roadmap (Subagent 5)

Synthesized recent embodied/coding-agent harness literature (**Microsoft FreeHand**, **RHO `arXiv:2606.16458`**, **CaP-X / CaP-RL `arXiv:2603.22435`**, **SWE-agent ACI**, **Eureka / Voyager / RL-GPT**, **SkyRL / ToolRL / Prime `verifiers` / Meta-Harness**) and audited EmbodiedRL's current harness.

### Core Design Principle
> **"Minimal Prescription, Maximum Observability, Graduated Freedom."**
- Never prescribe *how* to solve the control law (cage); maximize factual physical observability and give the agent clean, bounded self-debugging affordances matched to model scale (crutch → freedom).

### Five Bottlenecks Audited in Current Harness
1. **Missing static "Robot & Physics Datasheet":** Static conventions (gravity, workspace/joint bounds, actuator scales, `stable_speed_limit` in `task_info`, `obs["step"]` vs consecutive hold counter) were partially omitted.
2. **Lossy Turn-1→2 feedback:** Averaging across seeds hides bimodal failures; `planar_push` trace omitted pusher-puck distance/contact; `two_link_arm` omitted joint angles/limits; `evaluator.py` silently clipped actions without reporting saturation `%` or `max |raw_u|`.
3. **Self-inflicted debugging cages:** `worker.py` silently discards `print()` and strips line numbers / offending source lines from runtime tracebacks.
4. **Seed-overfitting loophole (REaaS violation):** Turn-1 feedback currently runs on the **exact same `eval_seeds`** used to grade Turn 2. Must split disjoint `probe_seeds` (feedback/debug only) vs. held-out `eval_seeds` (reward/grading only, fresh sandbox worker).
5. **Scaling friction (>100 LOC 3D controllers):** Full rewrites on Turn 2 risk regressions on longer 3D contact/search controllers.

### Staged Harness Roadmap (A/B Verified)
- **Stage 1 (Implemented & Verified, 29/29 pytest):**
  - **H1:** Compact ~60-tok static Robot Datasheet + `stable_speed_limit` in `task_info` + `<controller>` line-numbered tracebacks with offending code line (host paths stripped).
  - **H2:** Physics-agnostic failure telemetry (per-seed one-liner, raw action `sat%` & `max_raw_u`, joint/wall `limit_hit%`, `min_dist` + `speed@min_dist`, oscillation count, task-aware worst-seed checkpoints).
  - **H3:** Disjoint `probe_seeds` vs. `eval_seeds` split (RHO-REaaS isolation: both Turn-2 trigger and feedback use strictly `probe_seeds`) + bounded `print()` capture (max 6 lines / 320 chars, first/mid/last reservoir, sanitized against chat-template tokens, active on `probe_seeds` only).
- **Stage 2 (Colab Pro 4B–8B, Tier 2):**
  - **H4:** Agent-chosen `# probe` vs. `# submit` loop (up to 3–4 turns) + FreeHand budget meter, trained end-to-end with turn-decoupled MT-GRPO.
  - **H5:** Optional `self.debug` checkpoint dict aligned with MuJoCo contact timestamps (`first_contact_step`, `peak_force_N`, `z_depth`).
  - **H6:** Linter-guarded `SEARCH/REPLACE` patching for >100 LOC controllers + self-authored skill buffer (Phase 6).

---

## 7. Gate 2 Zero-Shot Calibration on Tier 2 3D Arm (`runs/gate2_20261212_172459`)

Single-turn zero-shot (`max_tokens=1536`, `2 val tasks × (1 greedy + 4 sampled)`, `enable_thinking=False`) with Stage 1 Harness:

| Model | Task | Greedy Valid (Reward) | Sampled Valid | Sampled Success | `pass@4` | `max_r` | Within-Prompt Std | Speed / Peak RAM |
|---|---|---|---|---|---|---|---|---|
| `Qwen3-1.7B-4bit` | `arm3d_reach` | **2/2** (`+0.152`, `+0.126`) | 0.0% | 0.0% | 0.0% | -1.000 | 0.000 | 85.8 tok/s / 1.56 GB |
| `Qwen3-1.7B-4bit` | `arm3d_peg_in_hole` | **2/2** (`+0.056`, `+0.061`) | 25.0% | 0.0% | 0.0% | +0.003 | 0.250 | 85.8 tok/s / 1.56 GB |
| `Qwen3-4B-4bit` | `arm3d_reach` | 0/2 (`@dataclass` bug) | **50.0%** | **12.5%** | **50.0%** | **+1.879** | **0.733** | 37.6 tok/s / 2.80 GB |
| `Qwen3-4B-4bit` | `arm3d_peg_in_hole` | 0/2 (`np.hypot` 3-arg bug) | 12.5% | 0.0% | 0.0% | +0.030 | 0.223 | 37.6 tok/s / 2.80 GB |

### Key Diagnostic Findings
1. **`Qwen3-4B-4bit` already passes Gate 2 on 3D `arm3d_reach` zero-shot** (`pass@4 = 50%`, `max_r = +1.879`, `var_prompts = 100%`, `std = 0.733`) — strong immediate GRPO learning signal!
2. **Root cause of ~40% of zero-shot crashes (12/36):** Mentioning `dataclasses` in the prompt without stating `Controller()` takes no `__init__` args caused both 1.7B and 4B to decorate `Controller` with `@dataclass` and require constructor args (`TypeError: Controller.__init__() missing N required positional arguments`) or use mutable `np.ndarray` defaults. Fixed immediately in `generator.py` Required Interface.
3. **H1 line-numbered tracebacks immediately paid off:** Every `Qwen3-4B-4bit` error on `arm3d_peg_in_hole` was a trivial 1-line runtime bug (`KeyError: 'force_threshold'`, `np.hypot(dx, dy, dz)` 3-arg TypeError, missing attr) pinpointed to exact line & source snippet — ideal fuel for 2-turn MT-GRPO (`--turns 2`).

---

## 8. Tier 2 3D Multi-Task MT-GRPO Run (`runs/20261212_175419_tier2_3d_4b_t2_20s`)

First full 20-step 2-turn MT-GRPO run on `mlx-community/Qwen3-4B-4bit` (`arm3d_reach` + `arm3d_peg_in_hole`, `G=4`, `max_tokens=2048`, `free_tokens=800`, `eval_every=5`, `val_tasks=4`, Stage 1 Agent Harness H1–H3 with strict `probe_seeds` vs. `eval_seeds` isolation):

- **Compute & Stability:** Duration **1h16m20s** (0 Colab CUs), **10.61 GB peak Metal RAM** (flat across all 20 steps, zero leaks), `skip=0`, 8 isometric **3D MuJoCo GIFs** rendered to dashboard (`eval_media/`).
- **Held-Out Validation Progression (`val_tasks=4`: 2× `arm3d_reach`, 2× `arm3d_peg_in_hole`):**

| Step | `val_r` | `val_succ` | `val_valid` | `val_t1_r` | `val_repair` | Notable 3D Eval Rollout |
|---|---|---|---|---|---|---|
| 0 (Base) | -0.493 | 0% | 50% | -0.493 | 0% | `arm3d_reach`: `+0.013` |
| 5 | -0.500 | 0% | 50% | -0.500 | 0% | `arm3d_reach`: `+0.000` |
| **10 (Best)** | **+0.920** | **50%** | **100%** | **+0.420** | **50%** | **`arm3d_reach`: `+1.815` (SOLVED!)** |
| 15 | +0.208 | 0% | 100% | +0.208 | 25% | `arm3d_peg_in_hole`: **`+0.403`** |
| 20 | +0.315 | 0% | 100% | +0.244 | 50% | `arm3d_peg_in_hole`: **`+0.405`** |

- **Training Progression (Steps 1–10 vs. Steps 11–20):**
  - `arm3d_reach`: `valid 50% → 85%` (`t1_valid 45% → 80%`), `raw_r -0.077 → +0.333`, `succ 20.0% → 21.7%` (peak step 17: `r=+0.707`, `100% valid`).
  - `arm3d_peg_in_hole`: `valid 50% → 65%`, `Turn-2 repair 15% → 30%`, `raw_r -0.397 → -0.191`, `max_r +0.392 → +0.421`.
- **Honest Failure Autopsy on `arm3d_peg_in_hole` (`0%` solve, `max_r = +0.421`):**
  1. **Rim local optimum (shaped reward plateau):** Moving straight to `hole_pos_est` (`z=0.065`) gives `+0.40`, while exploratory lateral spiral motion doesn't increase reward until the peg drops into the 4–6 mm hole. With 0% zero-shot solves (`G=4`), online RL never saw a `+1.8` insertion trajectory to reinforce.
  2. **Diagnosis vs. implementation gap:** In Turn 2, `Qwen3-4B` accurately read our H2 telemetry (`peak_F=49.1N`, `z=0.065`, `oscillations=119`) and *explained in prose* that it needed tactile rim-contact search, but still wrote placeholder code driving straight to `hole_pos_est` without actually offsetting XY on `ee_force[2] > thresh`.
  3. **Multi-task KL spike at Step 10 (`KL=0.498, gn=0.369`):** A noisy gradient step on `arm3d_peg_in_hole` momentarily perturbed `arm3d_reach` validation (`+0.920 → +0.208 → +0.315`). Next improvements: gradient clipping / `kl_beta` tuning + either **curriculum / warm-start SFT (5–10 tactile search examples)** or **larger `G=8` / Colab Pro L4** for `arm3d_peg_in_hole` exploration.
