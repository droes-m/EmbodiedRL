# Gate B2 — Modulair Implementatieplan (`B2.1` Direct Action Policy)

**Versie:** v1.1 (aangescherpt na Astra’s pre-implementatiereview — alle 5 P0-punten verwerkt) · **Datum:** 15 december 2026  
**Aansluitend op:** Astra’s Gate B1 → Gate B2 review, Astra’s pre-implementatiereview en [GATE_B1_WEEK3_PLAN.md](GATE_B1_WEEK3_PLAN.md).  
**Status:** Implementatie in aanbouw (lokaal geverifieerd vóór laatste Astra-review; nog geen Drive-upload of Colab-run).

---

## 1. Centrale onderzoeksvraag & langetermijn-architectuurvisie

> **Onderzoeksvraag (Gate B2):** *Kan een pretrained taaltransformer (`Qwen/Qwen3-4B`) met een visuele inputprojector en een rechtstreeks getrainde motorische output-head fysieke controle leren met beperkte robotdata, terwijl zijn bestaande taal- en semantische kennis behouden blijft en meetbare transfer naar ongeziene opdrachten mogelijk maakt?*

### 1.1 Waarom we B1 stoppen en overstappen naar B2
Gate B1 (`Gate P`, `B1.1-Rank`, `B1.2-Rank`) bewees twee cruciale zaken:
1. **De visuele koppeling werkt voor perceptie:** bevroren `Qwen/Qwen3-4B` + `VisualProjector` op frozen V-JEPA 2.1 haalt `99,75%` bewegingsrichting (`ROC-AUC 1,000`), `99,50%` rotatie (`ROC-AUC 1,000`) en `0,755` snelheids-ROC-AUC.
2. **De binaire `Yes/No`-actie-interface is fundamenteel ongeschikt:** zelfs met top-8 LoRA en pairwise ranking blijft `B1.2-Rank` steken op `19,63%` cached (`14,06%` uncached op de KV-pariteitssubset), onder de triviale 2-getallen richtingsregel (`24,75%`), met nul aantoonbaar doelvoordeel (`-0,75 pp` bij doelwissel) en nul aantoonbare videospecificiteit binnen richting (`19,63%` vs `19,69%` gepermuteerd). Bovendien dwingt 49× los scoren tot een KV-cachepad dat in BF16 slechts `32,81%` argmax-pariteit haalt.

**Beslissing:**
- **KILL:** binaire `Yes/No`-actieselectie, 49 losse tekstprompts per beslissing, en KV-prefix-cache voor actieselectie.
- **BEHOUD:** MuJoCo Intercept-taak (exact dezelfde canonieke 250-paren train / 200-paren val splits), frozen V-JEPA 2.1 (`932a8ea02942` Drive-caches, **0 CU her-encoding**), en pretrained `Qwen/Qwen3-4B` als centrale ruggengraat.
- **GO:** **Gate B2.1 — Frozen Qwen Direct Action Policy** met één forward pass (`use_cache=False`), directe 49-actie-supervisie + continue auxiliary offsetregressie, en een strikt modulaire dual-stream architectuur.

### 1.2 Oorzaak & definitieve fix van de kleine reproduceerbaarheidsafwijking uit B1 (Sectie 1.3)
We hebben de `1–3` adjacent-action-afwijking uit Astra’s review (`832` vs `829` voor B1.1-Rank; `804` vs `803` voor B1.2-Rank; `6,7934%` vs `6,80%`) direct opgespoord:
- `configs/gate_b1_canonical_splits.json` gebruikt de **autoritaire Colab `linux/x86_64` MuJoCo 4.1.0** splits (`val labels_sha256 = 7e6f481268886e6c...`), waarop álle remote baselines, V-JEPA-caches en B1-runs zijn berekend.
- Het lokale bestand `data/b1/932a8ea02942/splits/val/labels.jsonl` op macOS ARM64 verschilde op 4/39.200 grens-trajecten door `≤ 1 ULP` (`4e-17 rad`) FMA-verschil tussen ARM64 en x86_64 (`labels_sha256 = d7cbe9a63ac57d5f...`).
- **Fix vóór Gate B2.1:**
  1. Voeg een expliciete `action_success_matrix_sha256` toe aan `compute_canonical_split_digest()` en `canonical_verify.json` (hash over de gesorteerde `(root_id, history_id, variant, goal_idx, action_offsets_mm, action_success[49])` binaire matrix).
  2. Synchroniseer de autoritaire x86_64 `splits/val/labels.jsonl` (en `splits/train/labels.jsonl`) vanaf Drive naar lokaal én neem de exacte `val_action_success_matrix_sha256` op in elke B2-evaluatierapportage, zodat lokale herberekeningen door Astra **0/39.200** afwijkingen hebben.

---

## 2. Modulaire Dual-Stream Architectuur (nu klein, later schaalbaar)

We ontwerpen `src/embodied_rl/b2/` bewust modulair in **vier strikt gescheiden componenten**, zodat Gate B2.1 een goedkope, zuivere single-pass pilot blijft zonder dat we toekomstige features voortijdig bouwen — terwijl elk uitbreidingspunt architecturaal schoon vastligt.

```text
                       ┌─────────────────────────────────────────────┐
                       │          MuJoCo RGB-video (8×384×384)       │
                       └──────────────────────┬──────────────────────┘
                                              ▼
                                   Frozen V-JEPA 2.1 (cached)
                                        (B, 4, 6, 6, 1024)
                                              │
                                              ▼
                       ┌─────────────────────────────────────────────┐
                       │ [Module 1] VisualProjector (FP32, 1,88M)    │
                       │  LayerNorm -> Linear(512) -> GELU -> (2560) │
                       │  + factorized (time, row, col) embeddings   │
                       └──────────────────────┬──────────────────────┘
                                              │ (B, 144, 2560)
                                              │
     Natural-language instruction             │       [Module 2] MotorTokenBank (FP32)
     "Push the moving block so it             │       • B2.1: 1× [ACTION_QUERY] (2.560 p)
      crosses the upper green zone."          │       • Later: <MOTOR_START>, <MOTOR_END>,
                  │                           │                <OBSERVE>, <TASK_DONE>
                  ▼                           ▼                │
     ┌─────────────────────────────────────────────────────────┴──────────┐
     │  inputs_embeds = [PREFIX] [144 VIDEO] [INSTRUCTION] [ACTION_QUERY] │
     └────────────────────────────────────────┬───────────────────────────┘
                                              ▼
     ┌────────────────────────────────────────────────────────────────────┐
     │ [Module 3] Pretrained Qwen/Qwen3-4B (BF16, 36 frozen lagen,        │
     │            use_cache=False, 0 trainbare params in B2.1)            │
     └────────────────────┬─────────────────────────────────┬─────────────┘
                          │                                 │
          (Taalpad — 100% intact)              (Motorpad — afzonderlijk)
                          │                                 │
                          ▼                                 ▼
         Original frozen `lm_head`             Post-norm hidden state h ∈ ℝ²⁵⁶⁰
         (vocab 151.936 ongewijzigd;           op exacte [ACTION_QUERY]-positie
          0,000000 drift in B2.1)                           │
                                                            ▼
                                       ┌──────────────────────────────────┐
                                       │ [Module 4a] MotorLatentEncoder   │
                                       │  FP32: LayerNorm(2560) ->        │
                                       │        Linear(2560, 256) -> GELU │
                                       │  Output: gedeelde z_motor ∈ ℝ²⁵⁶ │
                                       └────────────────┬─────────────────┘
                                                        │
                                                        ▼
                                       ┌──────────────────────────────────┐
                                       │ [Module 4b] Swappable            │
                                       │             RobotActionDecoder   │
                                       │                                  │
                                       │ • B2.1 (nu): Intercept1DDecoder  │
                                       │   ├─ Linear(256, 49) -> logits   │
                                       │   └─ Linear(256, 1)  -> μ̂_norm   │
                                       │ • Later (niet nu):               │
                                       │   ├─ MultiDofRobotDecoder(dof)   │
                                       │   └─ SemanticCatalogDecoder(e_i) │
                                       └──────────────────────────────────┘
```

### 2.1 Hoe de 5 langetermijneisen schoon zijn ingebouwd (zonder B2.1 zwaarder te maken)

| Langetermijneis | Architecturale voorziening in `b2/` | Wat we **nu** bouwen (B2.1) | Wat we bewust **nog niet** bouwen |
|---|---|---|---|
| **1. Behoud originele tekstuitgang van Qwen** | We roepen `resize_token_embeddings()` **niet** aan en raken `embed_tokens` en `lm_head` **niet** aan. Alle nieuwe motorische tokens leven in een aparte `MotorTokenBank`. `GateB2QwenPolicy.forward_text_logits()` blijft rechtstreeks beschikbaar. | Automatische regressietest: `max_abs_diff == 0.0` op `lm_head` text-only logits vóór vs. na training. | Co-training op tekst + motoriek tegelijk. |
| **2. Afzonderlijke motorische uitgang naast tekstuitgang** | Twee expliciete methodes op `GateB2QwenPolicy`: `forward_motor(...)` (leest post-norm hidden state op de motor-query-positie) en `forward_text_logits(...)` (gebruikt ongewijzigde `lm_head`). | `forward_motor()` + `forward_text_logits()`. | Joint text+motor decoding loop. |
| **3. Gedeelde motorische representatie + verwisselbare robot-decoders** | Harde scheiding tussen `MotorLatentEncoder` (`h ∈ ℝ²⁵⁶⁰ → z_motor ∈ ℝ²⁵⁶`) en een `RobotActionDecoder` protocol (`decode(z_motor, context=None) -> MotorOutput`). Checkpoints slaan `motor_encoder.pt` en `action_decoder.pt` als gescheiden state dicts op met `decoder_type` in metadata. | `MotorLatentEncoder` + `Intercept1DActionDecoder` (`49` logits + `1` continue regressie). | Concrete 6-DoF / 7-DoF / bimanual decoders en `SemanticCatalogActionDecoder` (pas na GO op B2.1). |
| **4. Latere autoregressieve motor tokens (`<MOTOR_START>`, `<MOTOR_END>`, `<OBSERVE>`, `<TASK_DONE>`)** | `MotorTokenBank` beheert een benoemde embedding-tabel (`nn.ParameterDict` of vaste `CONTROL_TOKEN_REGISTRY`), en de sequentie-assembler accepteert een lijst van getypeerde segmenten (`TextSegment`, `VisualSegment`, `MotorTokenSegment`). | Enkel `ACTION_QUERY` actief (`1` vector van `2.560` floats, RMS-gekalibreerd op Qwens `embed_tokens`). | `<MOTOR_START>`, `<MOTOR_END>`, `<OBSERVE>`, `<TASK_DONE>` gewichten, mode-classifier en autoregressieve motor-loop. |
| **5. Latere multistep closed-loop controle met V-JEPA feedback** | Sequentie-assembler ondersteunt structureel een lijst van `(VisualSegment, TextSegment)`-beurten met expliciete segmentposities, zonder hard-coded aanname van exact 1 video in de onderliggende assembler. | B2.1 roept de assembler aan met exact 1 `[VIDEO]`, 1 `[INSTRUCTION]`, 1 `[ACTION_QUERY]`. | Multi-turn episode-buffers, closed-loop MuJoCo stepping tijdens inference, en re-encoding van nieuwe frames. |

### 2.2 Strikte anti-shortcut-invarianten (Astra Sectie 6.2)
Om uit te sluiten dat de nieuwe `MotorLatentEncoder` + `Intercept1DActionDecoder` de taak oplost buiten Qwen om:
1. **Geen skip-verbinding** van V-JEPA naar `MotorLatentEncoder` of `Intercept1DActionDecoder`.
2. **Geen numerieke `goal_id` of `goal_embedding`** als extra input voor de head — het doel komt uitsluitend binnen als natuurlijke Engelse tekst via Qwens bevroren `embed_tokens`.
3. **Geen ground-truth positie/snelheid/rotatie** als input.
4. **Geen observatie-loss** (`loss_obs = 0.0`) tijdens B2.1, zodat 100% van de gradiënt en capaciteit naar fysieke actieselectie gaat.

### 2.3 Exacte parameter- en precisiebegroting (B2.1)

| Component | Precisie | Trainbare parameters | Initialisatie | LR |
|---|---|---:|---|---:|
| `Qwen/Qwen3-4B` (36 lagen + `embed_tokens` + `lm_head`) | BF16 | **0** (100% frozen) | Pretrained `Qwen/Qwen3-4B` | — |
| `VisualProjector` (`LN -> 512 -> GELU -> 2560` + `t/r/c` emb) | FP32 | `1.881.088` | RMS-gekalibreerd op `embed_tokens` (nieuwe seed-init) | `1e-4` |
| `MotorTokenBank` (`1 × ACTION_QUERY`, dim `2560`) | FP32 | `2.560` | Normal met `std = target_rms` (exact gelijk aan Qwen text-RMS) | `3e-4` |
| `MotorLatentEncoder` (`LayerNorm(2560) -> Linear(2560, 256) -> GELU`) | FP32 | `660.736` | Standaard PyTorch + `LayerNorm(1, 0)` | `3e-4` |
| `Intercept1DActionDecoder` (`Linear(256, 49)` + `Linear(256, 1)`) | FP32 | `12.850` | Standaard PyTorch (`bias = 0`) | `3e-4` |
| **Totaal trainbaar in B2.1** | **FP32** | **`2.557.234`** (`0,064%` van Qwen3-4B) | Volledig reproduceerbaar op `seed=101` | — |

*Precisiepad:* `VisualProjector` en `MotorTokenBank` draaien onder `autocast(enabled=False)` in FP32 en worden één keer naar `emb_dtype` (BF16 op CUDA) gecast bij het bouwen van `inputs_embeds`. De post-norm hidden state `h` op de `[ACTION_QUERY]`-positie wordt geëxtraheerd en onder `autocast(enabled=False)` in **FP32** door `MotorLatentEncoder` en `Intercept1DActionDecoder` gevoerd. `use_cache=False` staat **altijd** uit (zowel tijdens training als evaluatie).

---

## 3. Prompts, Data-alignment & Paired-Goal Trainingsregime

### 3.1 Doelgeconditioneerde prompts (zonder actie-offsets)
We gebruiken Qwens standaard chat-template (`enable_thinking=False`) met `VIDEO_MARKER` (`<|b1_video|>`) op exact dezelfde plaats als in B1, gevolgd door de doelopdracht en direct daarna de `[ACTION_QUERY]`-embedding (geen extra generatietekst):

| Prompt-modus | Gebruik | Sjabloon / Doelbeschrijving |
|---|---|---|
| `train` (`A0`) | Training & primaire val | Template 0: `"Push the moving block so it crosses the {zone_phrase}."`<br>Template 1: `"Intercept the block and send it through the {zone_phrase}."`<br>`upper`: `"upper green zone"` · `lower`: `"lower green zone"` |
| `A1a / A1b / A1c` | **Uitsluitend eval** (Controle 3 — 3 symmetrische zero-shot A1-condities) | `A1a` synoniemen (`top/bottom green target`) · `A1b` ruimtelijke relatie (`the target above/below the other one`) · `A1c` beeldreferentie (`the target nearest the top/bottom edge`) — gelijke zinstructuur voor beide doelen, tokenlengtes gelogd |
| `goal_code` *(voorbereid in config, niet in B2.1-run)* | Latere taal-vs-code ablatie | `"Execute the push for {zone_phrase}."` (`upper: "target Z1"`, `lower: "target Z2"`) |

*Sequentielengte:* `~10` prefix + `144` video + `~20` instructie + `1` `[ACTION_QUERY]` ≈ **`175` tokens** (`max_seq_len = 256`).

### 3.2 Paired-goal microbatching & harde trainingshorizon (`750` updates)
- **Dataset:** exact dezelfde canonieke `train` subset van **250 paren = 500 unieke geschiedenissen** (`1.000` beslissingen/epoch) en volledige `val` van **200 paren = 400 geschiedenissen** (`800` beslissingen), `seed = 101`.
- **Paired-goal groepering (Astra Sectie 6.3):**
  - Elke epoch schudt de 500 geschiedenissen deterministisch (per epoch-seed).
  - Iedere microbatch van `4` beslissingen bestaat uit **2 geschiedenissen × beide doelen (`upper` en `lower`)**: `[h_a upper, h_a lower, h_b upper, h_b lower]`.
  - Met `grad_accum = 4` bevat elke optimizerupdate exact **8 geschiedenissen × 2 doelen = 16 beslissingen**.
  - Zo ziet élke gradientstap exact dezelfde 144 visuele tokens met tegengestelde doelen en verschillende succesverdelingen.
  - Templatekeuze (`0` of `1`) wordt per geschiedenis gedeeld tussen `upper` en `lower` binnen een microbatch, zodat het enige verschil tussen de twee gepaarde beslissingen de doelzone-tekst is!
- **Harde trainingshorizon:**
  - Exact **`750` optimizerupdates** (`12.000` beslissingen = exact `12,0` effectieve epochs over `500` geschiedenissen × `2` doelen, via een continue epoch-stream zonder geschiedenissen weg te gooien; effectieve epoch wordt continu gerapporteerd als `step * 16 / 1000`).
  - **Optimizer:** `AdamW` (`weight_decay = 1e-2`, `grad_clip = 1.0`), `lr_projector = 1e-4`, `lr_motor_head = 3e-4` (incl. `ACTION_QUERY`).
  - **LR-schema:** lineaire warmup over `5%` van `750` = `38` updates (`max(20, round(0.05 * 750))`), gevolgd door cosine decay naar `0`.

### 3.3 Hybride loss & correcte masking van onoplosbare beslissingen
Voor elke beslissing met 49-actie binaire grondwaarheid $y \in \{0, 1\}^{49}$ en succesverzameling $S = \{i : y_i = 1\}$:
- Als $|S| = 0$ (onoplosbaar, ~5,4% van de beslissingen): `valid_mask = 0` (draagt `0` bij aan zowel $\mathcal{L}_{\mathrm{action}}$ als $\mathcal{L}_{\mathrm{offset}}$, maar blijft **wel** volledig meetellen in evaluatie-task-success).
- Als $|S| > 0$:
  1. **Listwise soft-target cross-entropy over alle 49 acties:**
     $$q_i = \frac{y_i}{|S|}, \qquad \mathcal{L}_{\mathrm{action}} = -\sum_{i=1}^{49} q_i \log \mathrm{softmax}(z)_i$$
  2. **Auxiliary continue offsetregressie:**
     $$\mu^* = \frac{1}{|S|} \sum_{i \in S} a_i, \qquad \mathcal{L}_{\mathrm{offset}} = \mathrm{SmoothL1}\!\left(\hat{\mu}_{\mathrm{norm}},\, \frac{\mu^*}{144.0};\, \beta = 0.1\right)$$
  3. **Gecombineerde loss:**
     $$\mathcal{L} = \mathcal{L}_{\mathrm{action}} + 0.5\,\mathcal{L}_{\mathrm{offset}}$$
- **Accumulatie-normalisatie:** over de 4 microbatches van één optimizerupdate delen we de som van per-sample verliezen door het exacte aantal geldige (oplosbare) beslissingen $N_{\mathrm{valid}} \in [1, 16]$ in die update (en slaan de optimizerstep veilig over als $N_{\mathrm{valid}} = 0$), zodat een onoplosbare beslissing de weging van de andere beslissingen niet vertekent.
- **Actiekeuze bij evaluatie:** altijd deterministische `argmax` over de 49 actielogits $z$ (met identieke tie-break op kleinste $|a_i|$ als in B1). De regressie-uitgang `round_to_grid(144.0 * μ̂_norm)` wordt **afzonderlijk** als diagnostische metric gerapporteerd — nooit achteraf gecombineerd met de logits.

---

## 4. Drie ingebouwde controles & harde GO/NO-GO-poorten

### 4.1 Controle 1 — Technische koppeling & batch-invariantie (verplicht vóór de echte pilot)
Draait eerst op GPU binnen dezelfde Colab-job, en **reset daarna volledig modelinitialisatie en optimizer** (op `seed = 101`) vóór de echte 750-update training start. Als één check faalt, stopt de job onmiddellijk, synchroniseert de diagnostiek naar Drive en roept `runtime.unassign()` aan (geen 3 CU verspild):

| # | Controle | Eis |
|---|---|---|
| 1 | Overfit op vaste 32 oplosbare trainingsbeslissingen (16 geschiedenissen × beide doelen, max 120 updates) | **`overfit_task_success ≥ 90,0%`** (`≥ 29/32`) |
| 2 | Gradiënt-audit op eerste update | Strikt eindige, niet-nul gradiënten op `VisualProjector`, `ACTION_QUERY`, `MotorLatentEncoder` en `Intercept1DActionDecoder` |
| 3 | Freeze- & dual-stream-audit | `llm_trainable_params == 0` én **`max_abs_diff == 0.0`** op text-only `lm_head`-logits (6 regressievragen) vóór vs. na overfit |
| 4 | Checkpoint save → reload-equivalentie | `max_logit_diff ≤ 1e-5` én `argmax_match == 100%` na herladen vanaf schijf |
| 5 | Batchgrootte-invariantie (`batch_size=1` vs `batch_size=4` op vaste 64 val-beslissingen = 16 paren × 2 doelen) | **`64/64` exacte argmax-overeenkomst** (`100%`) |
| 6 | Volledige reset vóór echte pilot | Verse initialisatie op `seed=101` en nieuwe optimizer geverifieerd via parameter-digest |

*(Noot op freeze-audit: `compute_frozen_llm_weight_digest()` berekent een **volledige streaming SHA-256 over alle frozen Qwen-parameters** in hun oorspronkelijke raw dtype in begrensde CPU-chunks, gecombineerd met een exacte `0.0` text-only `lm_head` logit-driftcontrole op 6 regressievragen.)*

**Definitieve numerieke batchcontrole (P0.2, ná update 750):** herhaalt `bs=1` vs `bs=4` over **alle 800 unieke validatiebeslissingen** met exacte gehele drempels (`n_matched >= 792`, `|n_succ_bs4 - n_succ_bs1| <= 4`, nul duplicaatsleutels). Deze definitieve controle bepaalt mede de GO-status.

### 4.2 Controle 2 — Fysieke taakmetrics (tussentijds & primair)
- **Tussentijds** (updates `250` en `500`, d.w.z. epoch 4 en 8): vaste 32-paren `train_sub` (128 beslissingen) en 32-paren `val_sub` (128 beslissingen).
- **Primair** (update `750`, epoch 12): volledige **200 val-roots / 800 beslissingen** + vaste 32-paren `train_sub`.
- **Gerapporteerde metrics:**
  - `overall_success` (49-logit `argmax`, primair) + `regression_head_success` (afzonderlijk gediagnosticeerd).
  - `both_goals_disjoint_success` (`357` geschiedenissen), `both_directions_disjoint_success` (`357` paren).
  - `adjacent_action_pair_acc` (`w/l/t`), `auprc`, `mean_abs_error_to_nearest_success_mm`, `median_abs_error_to_nearest_success_mm`.
  - `top1_tie_rate`, `median_top1_top2_margin`, `median_score_span`.
  - `latency_ms_per_decision` (met expliciete `torch.cuda.synchronize()`).
  - Volledige `predictions_val_final.jsonl` (alle 800 beslissingen met 49 logits, `pred_offset_mm_reg`, gekozen actie en succes) + `cost.json` + `metrics.jsonl` (met per-step `loss_action`, `loss_offset`, `train_batch_acc`, `proj_grad_norm`, `head_grad_norm`, `action_token_grad_norm`, `gradient_clip_fraction`).

### 4.3 Controle 3 — Tegenfeitelijke interventies & semantische nul-shot transfer (op update `750`, volledige `val`)
1. **Doelwissel-counterfactual:** evalueer voorspelde `upper`-acties tegen `lower`-labels en omgekeerd. Bereken `goal_swap_advantage_pp = correct - swapped`, `10.000×` paired bootstrap 95%-BI over 200 roots, en richting-nauwkeurigheid op de `357` disjuncte doelen (`shifted_right_direction / shifted_total`).
2. **Richtingwissel-counterfactual:** wissel binnen elke root `pos` ↔ `neg` voorspellingen; rapporteer `dir_swap_advantage_pp` + 95%-BI.
3. **Permutatietest binnen `(richting, doel)` (P0.1):** volledige `200×200` succesmatrix $M_{ij} = \frac14 \sum_{d,g} Y_{i,d,g}(a_{j,d,g})$ **inclusief diagonaal** ($S_{\mathrm{actual}} = \frac{1}{N}\sum_i M_{ii}$, $S_{\mathrm{perm}} = \frac{1}{N^2}\sum_{i,j} M_{ij}$, $\Delta_{\mathrm{video}} = S_{\mathrm{actual}} - S_{\mathrm{perm}}$). Rapporteer:
   - `10.000×` Monte Carlo gewone permutaties met empirische $p = (1 + \#\{S_\pi \ge S_{\mathrm{actual}}\}) / 10001$,
   - én `10.000×` **joint-root bootstrap** waarbij dezelfde geresamplede root-indices voor zowel rijen als kolommen van $M$ worden gebruikt (`M[idx, idx].mean() - M[np.ix_(idx, idx)].mean()`).
4. **Drie symmetrische ongeziene formuleringen (`A1a`, `A1b`, `A1c`) + `A0 t1`:** afzonderlijk gerapporteerd met Qwen-tokenlengtes (`A1a=169`, `A1b=171`, `A1c=171` — exact `0` tokenverschil tussen `upper` en `lower` binnen elke conditie).
5. **Paired bootstrap tegen referenties (10.000×, `seed=42`, 200 roots):** tegen `B1.2-Rank` (`19,63%`), `No-image fixed` (`12,75%`), `V-JEPA MLP` (`60,25%`), `V-JEPA Ridge` (`68,75%`), en `Enhanced RGB Ridge` (`84,38%`).

### 4.4 Programmatische harde GO/NO-GO-criteria (`evaluate_gate_b2_criteria()`, P0.5)
Volledige 9-prioriteiten beslissingsboom op **ongeronde** metrics (gehele tellingen voor finale batch-invariantie):

| Prioriteit | Voorwaarde | Beslissing |
|---:|---|---|
| 1 | Mislukte dataverificatie/hashes, ontbrekende of niet-eindige metrics (incl. `train_sub`), tekstdrift/`lm_head`-afwijking, `< 750` echte updates, incomplete roots/beslissingen of duplicaatsleutels | `INVALID_RUN` |
| 2 | Definitieve full-800 batchcontrole faalt (`n_matched < 792` of `|Δsucc| > 4`) | `INVALID_NUMERICS` |
| 3 | Alle harde criteria slagen (`val ≥ 60%`, `both_goals_disj ≥ 35%`, `adj ≥ 65%`, `goal_swap ≥ 20 pp` & CI > 0, `video_spec ≥ 15 pp` & CI > 0) | `GO_B2_SEMANTIC` |
| 4 | `train_sub ≥ 85%` én `val < 45%` | `OVERFIT_DIAGNOSIS` |
| 5 | `val < 30%` én `train_sub < 40%` | `KILL_FROZEN_COUPLING` |
| 6 | Onvoldoende doelintegratie (`goal_swap < 20 pp`, CI ≤ 0, of `both_goals_disj < 25%`) | `NO_GO_GOAL_INTEGRATION` |
| 7 | Onvoldoende videospecificiteit (`video_spec < 15 pp` of CI ≤ 0) | `NO_GO_VIDEO_INTEGRATION` |
| 8 | `50% ≤ val < 60%` met gezonde doel- & video-integratie én `adj ≥ 55%` (`conditional_b22_min_adjacent_pair_acc` in YAML) | `CONDITIONAL_GO_B2_2` |
| 9 | Alle overige grensgevallen | `NO_GO_REVIEW_REQUIRED` |

*(Pre-flight controle op de echte autoritaire 250 trainingsparen over 750 updates: `n_empty_updates = 0`, `n_empty_microbatches = 0`, minimum aantal geldige beslissingen per update = `11/16`.)*

---

## 5. Concrete bestandsstructuur & hergebruik

We laten `src/embodied_rl/b1/` **volledig intact** (alle 30 bestaande B1-tests blijven groen en reproduceerbaar) en bouwen Gate B2 als schone zuster-module die de bewezen infrastructuur (`VisualProjector`, `vision.py`, `dataset.py`, `compute_paired_bootstrap`, Drive-sync & verificatie) hergebruikt:

| Bestand | Verantwoordelijkheid |
|---|---|
| `configs/gate_b2.yaml` | Alle vooraf vastgelegde B2.1-hyperparameters, prompt-templates (`train`, `paraphrase`, `goal_code`), loss-gewichten (`0.5`, `beta=0.1`), budgetcap (`3 CU` streef / `5 CU` hard), en harde GO-drempels. Verwijst naar exact dezelfde `932a8ea02942` dataset. |
| `src/embodied_rl/b1/dataset.py` *(kleine toevoeging)* | Voeg expliciete `action_success_matrix_sha256` toe aan `compute_canonical_split_digest()` en `verify_splits_against_canonical_reference()` (backward-compatible). |
| `src/embodied_rl/b2/__init__.py` | Publieke exports. |
| `src/embodied_rl/b2/interfaces.py` | `MotorTokenBank`, `MotorLatentEncoder`, `RobotActionDecoder` protocol, `Intercept1DActionDecoder`, `MotorOutput` dataclass, en gedocumenteerde segment-types (`TextSegment`, `VisualSegment`, `MotorTokenSegment`) voor toekomstige multi-turn / autoregressieve motor-tokens. |
| `src/embodied_rl/b2/prompts.py` | Doel-only prompt-formatters (`train`, `paraphrase`, `goal_code`) + chat-template splitsing rond `VIDEO_MARKER`. |
| `src/embodied_rl/b2/model.py` | `GateB2QwenPolicy`: laadt ongewijzigde `Qwen/Qwen3-4B` (frozen in `B2.1`, optionele LoRA-hook voor later `B2.2`), hergebruikt `build_visual_projector()`, biedt `forward_motor()` (`use_cache=False`) én `forward_text_logits()`, volledige parameter-audit en modulaire checkpoint-save/load (`projector.pt`, `motor_tokens.pt`, `motor_encoder.pt`, `action_decoder.pt`, `meta.json`). |
| `src/embodied_rl/b2/train.py` | Paired-goal dataloader (`750` exacte updates), gemaskeerde hybride loss (`listwise CE + 0.5 * SmoothL1`), `run_b2_coupling_smoke()` (Controle 1 met volledige reset), `train_b2_policy()` met generatie-checkpoints & crash-resume. |
| `src/embodied_rl/b2/evaluate.py` | Single-pass batched evaluatie (`use_cache=False`), Controle 1 batch-invariantie (`bs=1` vs `bs=4`), Controle 2 fysieke metrics + regressie-diagnostiek, Controle 3 tegenfeitelijke interventies (doelwissel, richtingwissel, 10.000× permutatie, `A1` parafrase, text-only drift), `evaluate_gate_b2_criteria()`, en paired bootstraps. |
| `scripts/gate_b2.py` | CLI-subcommando’s `smoke`, `train`, `eval`. |
| `scripts/colab_b2_train_job.py` & `notebooks/gate_b2_pilot.ipynb` | Geharde Colab-runner (hergebruikt GPU-guard, `.drive_owner_guard.json` account-guard, canonieke Drive-verificatie met `action_success_matrix_sha256`, blokkerende Controle-1 smoke gate, SHA-256 checkpoint-verificatie vóór `runtime.unassign()`, harde runtime-deadline). |
| `tests/test_b2_policy.py` | Volledige lokale én CUDA-compatibele regressietests (zie Sectie 6). |

---

## 6. Testplan vóór de eerste Colab-run (0 CU lokaal + CUDA-test in Colab)

1. **Pure-Python / NumPy tests (lokaal op Mac):**
   - `prompts.py`: geen actie-offsets in B2-prompts, deterministische template-sharing tussen gepaarde doelen.
   - `dataset.py`: `action_success_matrix_sha256` detecteert zelfs 1 bit-flip in `action_success[400, 2, 49]`.
   - `train.py`: paired-goal microbatch-invariant (elke microbatch van 4 bevat exact 2 geschiedenissen × `{upper, lower}`), exact `750` updates = `12.000` beslissingen zonder duplicaten binnen een epoch, exacte loss-masking bij `|S| = 0` (inclusief volledig onoplosbare microbatch zonder NaN).
   - `evaluate.py`: analytische unittests voor doelwissel-advantage, richtingwissel, 10.000× root-permutatie (exact 0 voordeel op constante-offset voorspellingen, exact +80 pp op perfecte video-afhankelijke voorspellingen), `mean_abs_error_to_nearest_success_mm`, en alle 8 drempels van `evaluate_gate_b2_criteria()`.
2. **Kleine-Qwen3 PyTorch tests (lokaal CPU + bij start op Colab GPU):**
   - `llm_trainable_params == 0` en `max_abs_diff == 0.0` op `forward_text_logits()` vóór vs. na gradient-updates.
   - Anti-shortcut checks: verschillende doeltekst (zelfde video) produceert verschillende `z_motor` en logits; verschillende video (zelfde doeltekst) produceert verschillende `z_motor` en logits.
   - `batch_size=1` vs `batch_size=4` (en `batch_size=8`) invariantie (`max_diff < 1e-5` op FP32 CPU; `argmax_match >= 99%` op CUDA BF16).
   - Checkpoint save → reload bit-identieke motor-logits + modulaire decoder-swap sanity check.
   - Crash & resume op update-grens (`update 3 -> resume -> update 6` identiek aan ononderbroken `update 6`).
   - Notebook-simulatie: falende Controle 1 blokkeert echte 750-update training, synchroniseert diagnostiek en geeft `clean_gate_stop_verified = True`.

---

## 7. Raming van doorlooptijd & CU-verbruik (enkel Gate B2.1)

Doordat alle 8 V-JEPA 2.1 caches (`932a8ea02942`) al geverifieerd op Google Drive staan en evaluatie nu nog maar **1 forward pass per beslissing** doet (i.p.v. 49+3 = 52 per beslissing in B1):

| Onderdeel | Colab L4 (~2,7 CU/u) | Colab A100 (~5–6 CU/u) |
|---|---:|---:|
| Setup, Drive-restore (splits + `full` V-JEPA caches), tests | ~4–6 min | ~3–5 min |
| Controle 1 (overfit 32 beslissingen + reload + `bs=1 vs 4` check + reset) | ~3–5 min | ~2–3 min |
| Echte training (`750` updates = `12.000` forwards, `use_cache=False`, `L ≈ 175`) | ~22–30 min | ~12–16 min |
| 2× tusseneval (128 besl.) + primaire `val` (800 besl.) + `A1` parafrase (800 besl.) | ~3–5 min | ~2–3 min |
| Counterfactuals (CPU), Drive SHA-256 sync & `runtime.unassign()` | ~2–3 min | ~2–3 min |
| **Totaal geschat** | **~34–49 min (~1,6–2,2 CU)** | **~21–30 min (~1,8–3,0 CU)** |

- **Streefbudget:** `3,0 CU` · **Harde bovengrens:** `5,0 CU` op **exact NVIDIA L4** (`4.800 s` totaal = `4.500 s` werkdeadline + `300 s` gereserveerde sync-/afsluitmarge; worst-case `~3,67 CU` bij `2,75 CU/u`; geen automatische GPU-fallback).
- **Blinde testsets (`test_id`, `test_ood`):** blijven strikt gesloten.

---

## 8. Open reviewpunten voor Astra vóór we beginnen met bouwen

1. **Modulaire scheiding (`MotorTokenBank` + `MotorLatentEncoder` + `RobotActionDecoder`):** is de scheiding schoon genoeg om B2.1 eenvoudig en shortcut-vrij te houden, terwijl `lm_head` 100% onaangeraakt blijft en latere `B2-Semantic` / multi-DoF / autoregressieve motor-tokens direct passen?
2. **SmoothL1 `β = 0.1` (≈ 14,4 mm) en weging `0.5`:** is `β = 0.1` een goede schaal voor `μ* / 144.0` gezien de gemiddelde succesvensterbreedte (~21 mm), of liever `β = 0.05` (≈ 7,2 mm, één rasterstap)?
3. **Permutatie-CI op root-niveau:** in Controle 3 vergelijken we elke root $r$'s werkelijke succes met het exacte verwachte succes onder permutatie over de overige 199 roots $r' \neq r$ (met behoud van `(richting, doel)`), naast de 10.000× Monte Carlo-permutatietest. Sluit die definitie exact aan op jouw GO-criterium (`ondergrens paired 95%-BI > 0 pp`)?
4. **Template-sharing binnen paired-goal microbatch:** beide doelen (`upper`, `lower`) van dezelfde geschiedenis krijgen in een microbatch exact hetzelfde instructiesjabloon (`0` of `1`) zodat het contrast puur de doelzone-tekst is. Akkoord?
5. **Eerste GPU-keuze:** L4 (~1,6–2,2 CU, ~40 min) of A100 (~2,0–3,0 CU, ~25 min)?

---

## 9. Registratie vóór de run: B2.2-Scale (16 december 2026)

**Vraag:** hoe goed wordt de B2.2 v4-architectuur met alle 1.000 trainingsparen en 1.500 updates?

| Onderdeel | B2.2 v4 | B2.2-Scale |
|---|---|---|
| Trainingsparen | 250 | 1.000 (volledige `train`) |
| Updates | 750 | 1.500 (6 epochs) |
| Officiële actie-uitgang | classificatie (`argmax`) | regressie (`evaluation.primary_decoder: regression`) |
| Eenvoudige baselines | getraind op 250 paren | opnieuw getraind op dezelfde 1.000 paren |
| Qwen3-4B | versie niet gelogd | vaste commit `1cfa9a72…` |
| Losses, RMS-cap 1,5, learning rates, GO-drempels | — | ongewijzigd |

- **Config:** `configs/gate_b2_2_scale.yaml`, seed 101. **Notebook:** `notebooks/gate_b2_2_scale.ipynb`.
- **Vergelijking met v4:** v4 officieel 49,5 % (classificatie). Dezelfde v4-voorspellingen via regressie: 58,0 % (achteraf berekend). Vergelijk Scale met 58,0 %, anders telt de wissel van uitgang mee als leerwinst.
- **Wat deze run niet aantoont:** data en updates veranderen samen, dus een winst is niet aan één van beide toe te schrijven. Eén seed zegt niets over de spreiding tussen seeds.
- **Adjacent-pair-criterium (≥ 65 %):** bij regressie volgt de rangschikking uit de afstand tot de voorspelde offset. Dat geeft voor v4 79,7 % in plaats van 73,0 %. Beide varianten staan in `decoder_variants`.
- **Looptijd:** verwacht ~4.300 s (~3,3 CU). Plafond 5.700 s (~4,35 CU), onder de harde grens van 5,0 CU.
- **Blinde testsets (`test_id`, `test_ood`):** blijven gesloten.

### 9.1 Uitkomst lezen (vastgelegd na Astra's preflight, vóór de run)

De officiële GO-drempels blijven gelden. Deze tabel helpt alleen bij de interpretatie van het regressiesucces.

| Regressiesucces | Interpretatie |
|---|---|
| < 50 % | Duidelijke terugval, optimalisatie onderzoeken |
| 50–58 % | Geen aangetoonde schaalwinst |
| 58–60 % | Beperkte vooruitgang |
| 60–70 % | Interessante vooruitgang, mits de overige gates slagen |
| 70–80 % | Sterk resultaat voor deze architectuur |
| > 80 % | Zeer sterk, vergelijking met de nieuwe RGB-baselines wordt cruciaal |

- **Winst tegenover v4:** beslis op de gepaarde root-bootstrap van `scripts/compare_b2_runs.py` (v4-regressie tegenover Scale-regressie, zelfde 200 validatieroots). Is de ondergrens van het 95 %-interval niet boven 0, dan is er geen aangetoonde winst.
- **Zelfde modelgewichten:** hetzelfde script vergelijkt de volledige Qwen-digest met die van v4 (`dbfcecbc…`).
- **Twee aparte uitkomsten:** `verdicts.motor_control` en `verdicts.semantic_transfer`. De gate-naam `GO_B2_SEMANTIC` is historisch en bewijst geen semantische transfer.
- **Voorspellingen:** `predictions_val_final.jsonl` bevat ruwe modeluitvoer, met `chosen_success` volgens classificatie. `predictions_val_primary.jsonl` bevat de officiële acties.
- **Collapse-guard:** gebruikt de officiële uitgang. Een regressie die net rond een rastergrens blijft hangen, kan twee acties afwisselen en zo onder de grens van 95 % blijven. `regression_offset_std_mm` maakt dat zichtbaar.
- **Controle 1:** de overfitdrempel blijft op classificatie, zoals in v4. De regressiescore wordt ernaast gerapporteerd en de regressie-uitgang moet ook exact herhaalbaar zijn.
- **Daarna:** ook bij een hoge score blijft het doel in deze taak bijna een vaste verschuiving. De volgende stap is de taak met variabele doelen.

### 9.2 Gate B2-Performance: meting vóór de taal-tegen-code-runs

**Uitgevoerd op 16 december 2026.** Gekozen: P4 met microbatch 8 × 2. Zie `GATE_B2_PERFORMANCE_RESULTATEN.md`.

De benchmark start pas na B2.2-Scale. Hij meet alleen snelheid en geheugen en zegt niets over de kwaliteit van de policy.
Alle varianten starten met dezelfde gewichten en zien dezelfde beslissingen in dezelfde volgorde.

| Variant | Trainingsstap | Microbatch × accumulatie |
| --- | --- | --- |
| P0 | Code uit het B2.2-Scale-archief | 4 × 4 |
| P1 | Eén gebundelde GPU-uitlezing per update | 4 × 4 |
| P2 | Zoals P1 | 8 × 2 |
| P3 | Zoals P1 | 16 × 1 |
| P4 | Zoals P1, met gedeelde videoverwerking | 4 × 4, 8 × 2 en 16 × 1 |
| P0 opnieuw | Meet de ruis tussen twee gelijke runs | 4 × 4 |

Elke variant draait 5 opwarmupdates en 20 gemeten updates. Daarna volgt één update met de diagnostiek van de echte training, buiten de
tijdmeting, omdat die meer geheugen vraagt.

**Geldigheid.** Zonder een geslaagde P0 én "P0 opnieuw" is de benchmark ongeldig. Bij een andere variant telt geheugentekort als uitkomst.

**Tijdwinst.** We kiezen op de voorzichtige winst: de traagste meting van een variant tegenover de snelste P0. Verschillen de P0-metingen meer
dan 5%, dan meet de benchmark de snelste bruikbare varianten en P0 opnieuw, in omgekeerde volgorde.

**Numerieke controle vooraf, op de getrainde B2.2-Scale-gewichten.** Elke batchindeling wordt over 64 trainingsbeslissingen vergeleken met één
beslissing per keer, zoals in de officiële evaluatie. De gewichten veranderen daarbij niet.

| Maat | Grens |
| --- | --- |
| Verschil in regressie-uitvoer, 95e percentiel | 0,3 mm |
| Verschil in regressie-uitvoer, maximum | 0,6 mm |
| Relatief gradiëntverschil, slechtste update | 2% |
| Cosinusafstand tussen gradiënten, slechtste update | 0,001 |
| Invloed van een ander doel of een andere video (P4) | 1e-5 op de logits |

De gewone microbatches van P0 wijken in BF16 zelf ook af: in B2.2-Scale gaf batch 4 tegenover batch 1 tot 2,76 mm verschil. Daarom mag een
variant ook tot 1,5 keer de afwijking van P0 zelf gaan. Voor de isolatie geldt die verruiming niet.

Vóór de metingen draaien de P4-tests met een klein model op de GPU van Colab, in FP32 (grens 1e-4 per parameter) en in BF16 (grens 2% voor de
hele gradiënt). De eerste poging op 16 december 2026 stopte daar: de test rekende door autocast in BF16, maar gebruikte de FP32-grens. Het gemeten
verschil was 0,16%. Bij P4 tellen de doelen hun gradiënten voor de gedeelde video in BF16 op, dus P4 wijkt iets meer af dan gewone batches.

**Keuzeregels**, vastgelegd vóór de meting:

- **P1** vervangt P0 als de gewichten niet meer afwijken dan twee keer "P0 opnieuw" en P1 gemiddeld niet meer dan 5% trager is.
- **P2 of P3** vraagt minstens 10% winst en een geslaagde numerieke controle.
- **P4** vraagt minstens 20% winst, 5 procentpunt meer dan de snelste bruikbare variant zonder gedeelde video, en geslaagde isolatie.
- Elke keuze behalve P0 houdt minstens 15% GPU-geheugen vrij.
- Een complexere variant wint alleen bij minstens 5 procentpunt extra winst. Anders blijft de eenvoudigste.
- De benchmark doet een voorstel. Alle zes taal-tegen-code-runs krijgen daarna exact dezelfde technische instellingen.

Voor de checkpoints, het bevroren taalmodel en de evaluatie geldt:

- De officiële evaluatie blijft op batchgrootte 1, met een aparte sequentie per beslissing.
- De volledige SHA-256 van het bevroren taalmodel blijft rond LoRA-injectie, smoke en training, en bij hervatten. Een tussentijds
  checkpoint mag naar de laatste volledige hash verwijzen als een controlesom op de GPU gelijk is. `audit.json` vermeldt dat als
  `reference_to_last_full_sha256`. De controlesom mist wijzigingen die elkaar opheffen, zoals twee verwisselde waarden. Wijkt de
  controlesom af, dan stopt de training en wordt er geen checkpoint geschreven.
- De benchmark meet hoelang een volledige hash duurt. Daarna beslissen we of elk hervatbaar checkpoint die krijgt.
- De training stopt vóór de optimizerstap als een loss, voorspelling of gradiënt niet eindig is.
- Activation checkpointing is geen variant: Hugging Face slaat het over omdat het bevroren taalmodel in eval-modus blijft.

**Gedeelde videoverwerking (P4).** Het taalmodel verwerkt elke video één keer. Daarachter staan alle doelen van die geschiedenis als
aparte takken: `[PREFIX] [VIDEO] [DOEL 1] [ACTION_QUERY] [DOEL 2] [ACTION_QUERY]`. Een attentiemasker zorgt dat een doel alleen de
video en zichzelf ziet. Wiskundig is dat dezelfde berekening als aparte sequenties; afrondingsverschillen blijven mogelijk.
De optie `training.shared_visual_prefix` staat standaard uit en geldt alleen voor de training en Control 1-updates.
