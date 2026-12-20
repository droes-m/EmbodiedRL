# EmbodiedRL × V-JEPA 2 / 2.1 — Camera- & Embodiment-Agnostic Code-Conditioned World Model (Level 2 Plan)

> **Superseded · 2026-12-14** — Follow the [Gate B1 implementation plan (NL)](GATE_B1_IMPLEMENTATIEPLAN.md). Keep this document for historical context. Skip the old Gate 1 run, Model 2A and the `rim_snag` benchmark. Architecture B puts pretrained Qwen3-4B at the centre of visual decision-making.

> **Core Thesis:** A language model writing robot control code should be able to **imagine what its code will look like in the physical world before executing it**, execute it, and **compare reality against its own imagination** in a calibrated latent video space (`V-JEPA 2 / 2.1`) — **agnostic to camera angle, number of camera views ($C \ge 1$), and robot embodiment**.

---

## 1. Scientific Context & Verified 2025–2026 Grounding

This design builds directly on four primary empirical findings from 2025–2026 (plus an internal adversarial audit):

1. **V-JEPA 2 & V-JEPA 2.1** (`arXiv:2506.09985`, `arXiv:2603.14482`, `facebookresearch/vjepa2`, MIT / Apache-2.0):
   - Frozen `V-JEPA 2 ViT-L` (`facebook/vjepa2-vitl-fpc64-256`, native HF `transformers`) and `V-JEPA 2.1 ViT-L` (`vjepa2_1_vit_large_384`, PyTorch Hub; +20 pts grasping gain via Dense Predictive Loss) occupy only **~0.65 GB BF16** — fitting cleanly alongside `Qwen3-4B` on a single **24 GB Colab Pro L4** (~19 GB peak training with phased CPU offload).
   - **Causal Motion Encoding (Audit P0-5):** Rather than static frame duplicates `[f_t, f_t]` (which strip V-JEPA's temporal advantage) or full-clip encoding (which leaks future frames because `VJEPA2RopeAttention` is non-causal), we feed **causal 2-frame motion pairs `[f_{max(0, t-1)}, f_t]`** with `do_center_crop=False` so every frame token carries genuine optical motion with **strict zero future leakage**.
2. **Horizon Limits of Latent World Models** (`arXiv:2609.39235`, Meta-World MuJoCo & BridgeData V2):
   - Action-conditioned JEPA predictors plan reliably only over **5–10 control steps**, collapsing beyond 16–53 steps. Pairing a short-horizon JEPA world model with a higher-level planner lifts success from **23% → 76%**. Here, **`Qwen3-4B` plans the 300-step Python controller**, while **V-JEPA models the visual-physical consequences**.
3. **Appearance Confounders in Latent Surprise** (`arXiv:2611.01815`, NeurIPS 2026 Workshop):
   - Raw global V-JEPA prediction error can be confounded by lighting/texture shifts or static frames.
   - **Mandatory safeguard:** Gate 1 evaluates strictly **1-to-1 paired held-out `val_clean` vs. `val_appearance_ctrl`** (zero train overlap, randomizing `<headlight>`, directional light, floor tint, AND mild per-frame illumination flicker) plus **camera-pose jitter (`±2.5 cm`, `±3.5°`)**.
4. **Why No Raw Projector-to-LLM (`88.5M` pair trap):**
   - Instead of training a data-hungry visual-to-LLM projector (`arXiv:2506.09985`), **Level 2 predicts multi-view V-JEPA video latents *from* `Qwen3-4B` code representations** (aligned with VL-JEPA `arXiv:2512.10942`), self-supervised by every simulated rollout we execute.

---

## 2. Camera-Count & Camera-Angle Agnostic Architecture

To ensure the world model transfers seamlessly across arbitrary camera setups (`C = 1, 2, 3, ...` cameras at arbitrary angles — just like embodiment agnosticism):

- **Realistic Default Multi-Camera Setup (`--cameras wrist_cam side_cam` or `wrist_cam iso`):**
  - `wrist_cam` (*eye-in-hand*, attached to the robot wrist): captures high-resolution XY alignment directly along the peg tip — 100% realistic on real hardware (DROID / ALOHA / SO-101).
  - `side_cam` (fixed table-level orthogonal view) & `iso` (fixed overview): capture true Z-height and rim contact without monocular depth ambiguity.
  - `socket_closeup` (mocap-attached oracle view) is kept strictly as an optional upper-bound diagnostic camera.
- **Set-Based Multi-View Fusion (Zero Hardcoded Camera Count):**
  - Every available camera $c \in \{1, \dots, C\}$ produces 5 spatial-quadrant tokens `z_{t,c} ∈ R^{5 × D_v}` (global + 2×2 grid).
  - Shared projection weights + spatial-quadrant embeddings (NO fixed camera-slot index!) allow **permutation-invariant cross-view attention** across any number of views $C \ge 1$.
  - **Camera-pose jitter** during training (`±2.5 cm`, `±3.5°` on fixed cameras) prevents overfitting to any fixed angle, and Gate 1 tests **unseen camera subsets** (e.g., trained on `{wrist_cam, side_cam, iso}`, tested on 1 view or held-out angle).

```mermaid
flowchart LR
    subgraph DREAM["1. IMAGINE (Before Acting — Arbitrary C Views)"]
        C["Qwen3-4B Physical-Prompt Hidden State\n(Generated Controller Code)\n+ Initial Set {z_{0,c}} (c=1..C)"] --> HEAD["Model 2A: Set-Attention\nCode-to-JEPA Imagination Head"]
        HEAD --> ZHAT_C["Per-View Imagined Video\nz_hat_code(t1..tK, c=1..C)"]
    end

    subgraph ACT["2. ACT & WATCH (Multi-Camera 5 Hz)"]
        C -->|"Decoupled Sim -> Render"| SIM["3D MuJoCo Arm\n(wrist_cam + side_cam + iso\n@ 5 Hz, 256x256 / 384x384)"]
        SIM -->|"Causal [f_{t-1}, f_t]\nFrozen V-JEPA 2 / 2.1"| ZREAL["True Multi-View Latents\nz_real(t1..tK, c=1..C)"]
    end

    subgraph COMPARE["3. COMPARE & DIAGNOSE"]
        ZHAT_C --> ERR["Calibrated Imagination Error\n(Model 2A + Model 2B-Free)\n+ Linear Snag Probe (2B-Full)"]
        ZREAL --> ERR
        ERR -->|"Self-supervised update"| HEAD
        ERR -->|"Camera-only diagnosis\nfor Turn-2 repair / RLVR"| C
    end
```

---

## 3. Anti-Leakage & Anti-Paradox Experimental Safeguards (Audit P0-1 to P0-5)

1. **Zero Code Leakage in Model 2A (Audit P0-1):**
   - Procedural controller + surgical-mutation generator creates **250+ distinct Python programs** (varying gains, damping, phase thresholds, search spirals, helper structures, and 8 distinct bug families) PLUS any harvested real `Qwen3-4B` rollouts (`--llm-bank`).
   - Strict **`code_sha256` held-out split** (`val_unseen_code`): NO controller program in `val_unseen_code` ever appears in `train`!
   - Mandatory **Random-Code-Embedding Sanity Check:** replacing `Qwen3-4B` embeddings with random Gaussian vectors per `code_sha256` MUST score `~0.50` AUROC / `~50%` pair ranking on `val_unseen_code`.
   - Mandatory **`z_hat.detach()` Visual-Imagination Probe:** verifies that imagined latents `z_hat` themselves encode physical outcomes rather than a text-only shortcut bypassing visual imagination.
2. **Zero Leakage in `appearance_ctrl` (Audit P0-2):**
   - `appearance_ctrl` episodes are generated **exclusively as 1-to-1 paired duplicates of held-out `val` episodes** (asserting 0 overlap with `train`) with randomized `<headlight>`, directional light, floor tint, camera-pose jitter, and per-frame illumination flicker.
3. **Solving the "Trained-on-Snags" Paradox in Model 2B (Audit P0-3):**
   - **Model 2B-Full** (trained on ALL transitions): evaluates **3-step rollout L1 accuracy** (sliding causal windows `L=5` with positional encoding) + a **linear snag probe** on frozen `(z_t, z_{t+1}, a_t)`.
   - **Model 2B-Free** (trained strictly on **free-space non-contact** transitions `in_contact == 0 and rim_snag == 0`): ALWAYS imagines unobstructed downward motion when `a_z < 0`, guaranteeing a sharp, persistent surprise spike on real rim snags!
4. **Symmetric, Contact-Verified Snag Evaluation (Audit P1-1):**
   - `rim_snag = 1` strictly requires **real contact force** (`||ee_force|| > 1.0 N` or `Fz > 0.5 N`) while stalled near the rim under `a_z < -0.10` (zero mid-air false positives).
   - Both V-JEPA calibrated surprise and Pixel-Diff are evaluated symmetrically (both ungated and `down_cmd`-gated).

---

## 4. Phased Decision Gates & Colab Pro L4 Budget (`~16–24 CUs` Total)

| Gate | Objective | Budget (L4) | Hard GO / NO-GO Criteria |
|---|---|---|---|
| **Gate 0 (Local M5)** | Multi-camera (`wrist_cam`, `side_cam`, `iso`), `512×512` framebuffer, procedural 250+ code generator, decoupled sim-then-render, zero-leakage tests | **0 CUs** | All unit tests pass; 0 `code_sha256` overlap in `unseen_code`; 0 train overlap in `appearance_ctrl`; camera-count-agnostic forward passes (`C=1, 2, 3`). |
| **Gate 1 (Colab L4)** | Collect 1,500–2,000 multi-view episodes on-VM, cache causal `V-JEPA 2` / `V-JEPA 2.1` vs `DINOv2-L` latents, train **Model 2A**, **Model 2B-Full**, **Model 2B-Free** | **~2–3 CUs** (~45 min) | **2B-Full GO:** 3-step rollout L1 beats persistence by `>=40%`. **2B-Free GO:** rim-snag AUROC `>=0.85` (beating Pixel-Diff under flicker) with `<=0.10` drop on paired `appearance_ctrl`. **2A GO (on `unseen_code`!):** counterfactual pair ranking `>=75%`, pre-exec AUROC `>=0.80`, random-code sanity `~0.50`. |
| **Gate 2 (Colab L4)** | Zero-shot camera-only Turn-2 diagnosis + pre-execution Best-of-4 "dream filtering" on frozen `Qwen3-4B` (hiding privileged `ee_force`/`hole_pos`) | **~3–5 CUs** | V-JEPA camera-only diagnosis beats Pixel-Diff by `>=+15%` Turn-2 repair under randomized lighting/camera jitter and recovers `>=60%` of the gap to privileged MuJoCo telemetry. |
| **Gate 3 (Colab L4)** | Closed-loop MT-GRPO (`Qwen3-4B` BF16 LoRA) + online self-supervised `Imagination Head` updates with phased CPU offload (~19 GB peak VRAM) | **~10–15 CUs** | Matches `>=85%` of privileged-telemetry `test_ood` success using strictly camera-based feedback, with zero reward hacking (RLVR rewards stay task-grounded on `eval_seeds`). |
