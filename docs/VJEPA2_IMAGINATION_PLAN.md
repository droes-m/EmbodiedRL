# EmbodiedRL × V-JEPA 2.1 — Code-Conditioned Imagination World Model (Level 2 Plan)

> **Core Thesis:** A language model writing robot control code should be able to **imagine what its code will look like in the physical world before executing it**, execute it, and **compare reality against its own imagination** in a calibrated latent video space (`V-JEPA 2.1`).

---

## 1. Scientific Context & Verified 2025–2026 Grounding

This design builds directly on four primary empirical findings from 2025–2026:

1. **V-JEPA 2 & V-JEPA 2.1** (`arXiv:2506.09985`, `arXiv:2603.14482`, `facebookresearch/vjepa2`, MIT / Apache-2.0):
   - Frozen `V-JEPA 2.1 ViT-L` (~300M params, **~0.65 GB BF16**) trained with *Dense Predictive Loss* and *Deep Self-Supervision* achieves **+20 points** real-robot grasping gain over V-JEPA 2-AC and preserves fine local 3D geometry.
   - Fits comfortably alongside `Qwen3-4B` on a single **24 GB Colab Pro L4** (~11–13 GB inference; ~19 GB peak training with phased ~150 ms CPU offload).
2. **Horizon Limits of Latent World Models** (`arXiv:2609.39235`, Meta-World MuJoCo & BridgeData V2):
   - Action-conditioned JEPA predictors rank actions reliably only for **5–10 control steps**, collapsing beyond 16–53 steps even at 81× predictor scale.
   - Pairing a short-horizon JEPA world model with a higher-level planner lifts success from **23% → 76%**. In our system, **`Qwen3-4B` writes the 300-step Python controller** (solving the horizon limit), while **V-JEPA 2.1 models the visual-physical consequences**.
3. **Appearance Confounders in Latent Surprise** (`arXiv:2611.01815`, NeurIPS 2026 Workshop):
   - Raw uncalibrated V-JEPA prediction error can be confounded by lighting/texture shifts or static frames.
   - **Mandatory safeguard:** Every Gate 1 benchmark includes a **lighting/appearance-jitter control split** and compares normalized relative residuals (`||z_real - z_hat|| / (||z_real - z_prev|| + eps)`) rather than naive raw L1 alone.
4. **Why No Raw Projector-to-LLM (`88.5M` pair trap):**
   - V-JEPA 2's Video-QA projector required **88.5M** video-text pairs (`arXiv:2506.09985`). Instead of training an ungrounded visual-to-LLM projector from scratch, **Level 2 predicts V-JEPA 2.1 video latents *from* `Qwen3-4B` code representations** (aligned in spirit with VL-JEPA, `arXiv:2512.10942`), which is directly supervised by every simulated rollout we execute!

---

## 2. Level 2 Architecture: Code-Conditioned Imagination + Action-Conditioned Control

```mermaid
flowchart LR
    subgraph DREAM["1. IMAGINE (Before Acting)"]
        C["Qwen3-4B Hidden State\n(Generated Controller Code)\n+ Initial Frame z_0"] --> HEAD["Model 2A: 20M Code-to-JEPA\nImagination Head"]
        HEAD --> ZHAT_C["Predicted Video Trajectory\nz_hat_code(t1, t2, ..., tK)"]
    end

    subgraph ACT["2. ACT & WATCH (MuJoCo / Real Camera)"]
        C -->|"Execute in Sandbox"| SIM["3D MuJoCo Arm\n(iso + socket_closeup + wrist_cam\n@ 5 Hz, 256x256)"]
        SIM -->|"Frozen V-JEPA 2.1 ViT-L"| ZREAL["True Video Latents\nz_real(t1, t2, ..., tK)"]
    end

    subgraph COMPARE["3. COMPARE & LEARN"]
        ZHAT_C --> ERR["Calibrated Imagination Error\n+ Spatial Patch Localization\n+ Latent Goal Distance"]
        ZREAL --> ERR
        ERR -->|"Self-supervised update"| HEAD
        ERR -->|"Camera-only diagnosis\nfor Turn-2 repair / RLVR"| C
    end
```

### Head-to-Head Comparison Built into Gate 1 (Zero Extra Data)
Because `scripts/collect_vjepa_dataset.py` records **both** the exact `controller_code` **and** the executed 5 Hz `(frames, macro_actions)` on every episode, Gate 1 trains and compares **two models on identical cached `V-JEPA 2.1 ViT-L` latents**:

- **Model 2A — Direct Code-to-JEPA Imagination Head (Pure Level 2):**
  - Input: initial visual latent $z_0$ + pooled/cross-attended `Qwen3-4B` hidden states of the Python controller code.
  - Output: predicted future V-JEPA 2.1 trajectory $\hat{z}_{\text{code}}(t_1, \dots, t_K)$ (e.g., $K = 8$ keyframes spanning 0–6s) + predicted outcome head (success / rim-snag / stall / overshoot).
  - *Capability:* Pre-execution mental simulation — score/reject bad candidate controllers in ~50 ms **before the robot moves**.
- **Model 2B — Action-Conditioned JEPA Predictor (Control / Fallback):**
  - Input: $(z_t, a_t)$ where $a_t = \sum_{10\text{ steps}} \Delta\text{xyz}$ (5 Hz macro-action).
  - Output: $\hat{z}_{t+1}$ trained with 1-step + 3-step rollout L1 loss (~20M causal Transformer).
  - *Capability:* Step-level physical anomaly & contact-snag localization without privileged force sensors.

---

## 3. Mandatory Anti-Cheating & Camera Prerequisites

1. **Close-Up Camera Geometry (`src/embodied_rl/sim/envs.py`):**
   - `iso` (~1.0 m away) renders a 4–6 mm peg clearance as only 1–2 pixels at `256×256`.
   - Added mocap-attached **`socket_closeup`** (~20 cm from socket/target rim → 4–6 mm clearance spans ~7–10 pixels) plus **`wrist_cam`** (eye-in-hand) with **zero physics change** (`state_hash()` bit-identical).
2. **Counterfactual Bug Pairs (Anti-Keyword-Cheating Test):**
   - A naive `Code → Video` model could cheat by memorizing surface keywords (`"spiral" → success`).
   - `scripts/collect_vjepa_dataset.py` generates **matched counterfactual pairs** on the exact same `(task_seed, physics_params)` — e.g.:
     - `ref_tactile` (solves peg-in-hole) vs. `cf_inverted_dz` (identical code with `+dz` sign flip — flies upward!)
     - `ref_tactile` vs. `cf_no_search` (identical code with lateral search disabled — snags on socket rim!)
     - `ref_reach` vs. `cf_overgain` (identical code with 8× unstable gain — oscillates wildly!)
   - **Hard requirement:** Model 2A must distinguish counterfactual pairs on unseen seeds — proving physical code understanding rather than keyword matching.
3. **Appearance-Randomization Control (`arXiv:2611.01815`):**
   - Re-renders held-out episodes with randomized light position/diffuse intensity and floor RGB tint while keeping physics identical. Calibrated surprise must fire on **rim snags**, NOT lighting changes.

---

## 4. Phased Decision Gates & Colab Pro L4 Budget (`~16–24 CUs` Total)

| Gate | Objective | Compute Budget (L4) | Hard GO / NO-GO Criteria |
|---|---|---|---|
| **Gate 0 (Local M5)** | `socket_closeup` + `wrist_cam` cameras + `scripts/collect_vjepa_dataset.py` verified with `--dry-run` & `pytest` | **0 CUs** (local) | Bit-identical physics determinism; crisp `256×256` multi-view frames; counterfactual pairs show distinct outcomes (`reward_delta >= 1.0`). |
| **Gate 1 (Colab L4)** | Collect 2,000 episodes (harvested LLM rollouts + parametric + counterfactuals), cache `V-JEPA 2.1 ViT-L` latents, train **Model 2A** vs **Model 2B** vs **DINOv2-L** vs **Pixel-Diff** | **~2–3 CUs** (~45 min) | **2B GO:** 3-step rollout L1 beats persistence by `>=40%`; rim-snag AUROC `>=0.85` with `<10%` degradation under lighting jitter. **2A GO:** Counterfactual pair ranking accuracy `>=75%` and pre-execution failure AUROC `>=0.80` on unseen code. |
| **Gate 2 (Colab L4)** | Zero-shot camera-only Turn-2 diagnosis + pre-execution Best-of-4 "dream filtering" on frozen `Qwen3-4B` (hiding privileged `ee_force`/`hole_pos`) | **~3–5 CUs** | V-JEPA 2.1 visual imagination beats Pixel-Diff by `>=+15%` Turn-2 repair under randomized lighting and recovers `>=60%` of the gap to privileged MuJoCo telemetry; Model 2A dream-filter beats random selection by `>=+15%`. |
| **Gate 3 (Colab L4)** | Closed-loop MT-GRPO (`Qwen3-4B` BF16 LoRA) + online self-supervised `Imagination Head` updates using phased CPU offload (~19 GB peak VRAM) | **~10–15 CUs** | Matches `>=85%` of privileged-telemetry `test_ood` success using strictly camera-based feedback, with zero reward hacking (RLVR rewards remain strictly task-grounded on `eval_seeds`). |
