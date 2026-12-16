# Gate B1 — Week 3 Implementatieplan (`train.py` & `evaluate.py`)

**Versie:** v1.0 · **Datum:** 14 december 2026 · **Architectuur B (`Qwen/Qwen3-4B` + frozen V-JEPA 2.1)**  
**Aansluitend op:** [GATE_B1_IMPLEMENTATIEPLAN.md](GATE_B1_IMPLEMENTATIEPLAN.md) en Astra’s Week 3-review.

---

## 1. Stand van zaken na Week 2

- **Gate 1 (V-JEPA 2.1 op 70 ms / 100 Hz) — GO (`runs/b1/b1_smoke_reports/932a8ea02942/vjepa_probe_dev.json`):**
  - Bewegingsrichting `100,0%`, draairichting `93,8%`, snelheid `82,1%`, tijdsomkering-flip `100,0%` (`128/128`), winst boven `repeat_first` `+37,5 pp` (`+32,0 pp` op volledige 144 tokens) en instorting bij `shuffle_frames` (`57,0%`).
  - Simpele probes op exact dezelfde V-JEPA-features halen slechts **55,5%** (Ridge) en **39,8%** (MLP) op actiekeuze, terwijl het simulatororakel **93,0%** en Enhanced RGB Ridge **84,0%** haalt.
- **Gate 2 (Technische koppeling op L4):**
  - `b1.1` (100% bevroren `Qwen/Qwen3-4B`, 1,88M projector-params) haalt **100,0%** (`32/32`) trainingsaccuracy bij update 53, `reload_max_diff = 0.000000`, `10,45 GB` gereserveerde VRAM op 24 GB L4, en `0,645 s` voor 49 acties via KV-cache.
  - **Belangrijke technische lessen verwerkt in Week 3:**
    1. Lineaire LR-warmup (5% van updates, min 20 updates) + cosine decay voorkomt de vroege loss-piek uit de smoke-curve (`updates 1–16`).
    2. KV-cache-equivalentie wordt in Week 3 niet alleen op logits/kansen gecontroleerd, maar rechtstreeks op **gekozen actie en werkelijk MuJoCo-taaksucces** op een vaste dev-subset.
    3. Alle timingmetingen gebruiken expliciete `torch.cuda.synchronize()`.
    4. `dev` (`seed 1401`, 64 paren) had `8,99 pp` ruimte tegenover Enhanced RGB Ridge (`10,4 pp` gemiddeld over `1401` + `1402`). We documenteren dit expliciet en voeren de definitieve mechanische haalbaarheidscontrole uit op een aparte, vooraf vastgelegde aanvullende ontwikkelset (zonder benchmark-aanpassing op `val`/`test`).

---

## 2. Centrale wetenschappelijke vraag & nieuwe Week 3-experimenten

> **Hoofdvraag:** *Hoeveel van de bestaande intelligentie in pretrained `Qwen/Qwen3-4B` kunnen we daadwerkelijk hergebruiken voor fysieke robotbeslissingen vanuit video?*

We trainen **geen** nieuwe transformer vanaf nul. Elke variant start vanaf exact dezelfde originele `Qwen/Qwen3-4B`-gewichten. Naast de hoofdvergelijking (`B1.1` vs `B1.2` vs sterke goedkope baselines) voegen we twee gerichte, goedkope experimenten toe die direct testen of Qwens **bestaande semantische kennis** bijdraagt:

### Experiment A — Semantische transfer (zero-shot tijdens evaluatie)
Getraind op standaard Engelse opdrachten; geëvalueerd op ongeziene formuleringen én **eenhedenconversie** (`mm → cm`):

| Tijdens training | Uitsluitend tijdens evaluatie (`semantic_transfer`) |
|---|---|
| `upper green zone` | `the green target closest to the top edge` |
| `lower green zone` | `the target below the other one` |
| `48 mm upward` | `4.8 centimetres towards the top` |
| `0 mm (keep centered)` | `zero centimetres sideways (stay centred)` |
| `Is the block moving upward in the image?` | `Is the object travelling towards the top of the image?` |

We meten het **werkelijke MuJoCo-taaksucces** onder (1) bekende formuleringen, (2) parafrases met mm, en (3) semantische transfer met cm-conversie en nieuwe doelbeschrijvingen.

### Experiment B — Betekenisvolle taal versus arbitraire codes (`b1.1_code`)
Een extra pilotvariant op exact dezelfde pretrained `Qwen/Qwen3-4B`, met identieke geschiedenissen, labels, hard-negative selectie en trainingsbudget:

| Variant | Voorbeeldprompt |
|---|---|
| `b1.1` | `Move the pusher 48 mm upward, then push forward. Will the block cross the upper green zone?` |
| `b1.1_code` | `Execute action K32 for target Z1. Will the action succeed?` |

Elke van de 49 offsets krijgt een vaste, deterministisch geschudde code (`K00..K48`) en elk doel een vaste code (`Z1`, `Z2`). Als betekenisvolle taal bij weinig data (bijv. 100–500 geschiedenissen) aantoonbaar beter scoort, ondersteunt dit de hypothese dat Qwens voorgetrainde taalstructuur fysieke actiecontrole versnelt.

---

## 3. Hard-Negative Actieselectie & Precisie-evaluatie

Uit analyse van de 12.544 dev-actiecombinaties bleek slechts **6,72%** succesvol (mediaan 3 van 49 offsets) en ligt slechts **8,84%** van uniforme negatieve acties binnen 12 mm van een winnende actie.

### 3.1 Trainingsselectie (`build_b1_training_examples`)
Per `(history_id, goal)` selecteren we deterministisch (gefixeerd per `seed` en identiek hergebruikt voor alle modellen en MLP-baselines):
- **1 positieve actie** (uniform uit de winnende offsets, indien aanwezig).
- **1 negatieve actie** volgens vaste moeilijkheidsverdeling:
  - **50% hard negatives:** mislukte offset op **6–12 mm** afstand van een succesvolle offset.
  - **25% medium negatives:** mislukte offset op **18–48 mm** afstand van een succesvolle offset.
  - **25% uniform random negatives:** willekeurige mislukte offset uit de overige acties.
  - **Deterministische fallback:** als een bucket leeg is (bijv. geen medium/hard negatieven), val achtereenvolgens terug op de dichtstbijzijnde niet-lege bucket (of bij volledig onoplosbare / volledig succesvolle situaties: 2 voorbeelden uit de beschikbare klasse) en log de exacte bucket-aantallen per epoch.
- **50% observatie / 50% actie per epoch**, met gebalanceerde observatiefamilies (`direction`, `speed`, `rotation`; rotatie uitsluitend voor `rotating_cw is not None`).

### 3.2 Strengere validatiemetrics (`evaluate.py`)
Naast taaksucces, AUPRC en gepaarde metrics (`both_directions`, `both_goals`, `disjoint_only`) meten we:
1. **Naburige actie-discriminatie (`adjacent_action_pair_acc`):** op elk aangrenzend paar `(a_i, a_{i+1})` op 6 mm afstand waar precies één actie slaagt, hoe vaak scoort het model de winnende actie strikt hoger?
2. **Sterkste enkelbeeldcontrole:** zowel `b1.1_repeat_last` als **`b1.1_repeat_first`** (plus interventies `repeat_last`, `repeat_first`, `shuffle_frames`, `reverse_frames` en doelwissel op `val`).
3. **KV-cache actie- & succes-equivalentie:** op een vaste subset van `dev`/`val` vergelijken we gecachte vs. niet-gecachte scores op exacte **argmax-overeenkomst**, **verschil in taaksucces**, en **aantal omgeslagen successen→mislukkingen**.
4. **Taalregressie-check:** score- en logitdrift op een vaste tekst-only set (zonder visuele prefix) t.o.v. de oorspronkelijke `Qwen/Qwen3-4B`.

---

## 4. Architectuur van de Week 3-code

| Bestand | Verantwoordelijkheid |
|---|---|
| `configs/gate_b1.yaml` | Uitgebreid met `prompts.semantic_transfer`, `prompts.arbitrary_codes`, `training.warmup_ratio`, `training.hard_negative_ratios`, en `training.eval_subset_kv_check`. |
| `src/embodied_rl/b1/model.py` | Prompt-formatters voor semantische transfer & arbitraire codes; `score_unified_history_with_prefix_cache()` (één prefix-pass voor alle 49 `upper` + 49 `lower` + 3 obs = 101 vragen); expliciete `torch.cuda.synchronize()` bij timing. |
| `src/embodied_rl/b1/train.py` | `build_b1_training_examples()` (hard-negative sampling + gedeelde seed-bank), `train_b1_variant()` (warmup+cosine, VRAM/NaN/grad guards, `ckpt_latest/` resume, `ckpt_best/` op `val_task_success`, `metrics.jsonl` + `cost.json`), `benchmark_throughput()` (20 updates + 50-history eval met CUDA sync). |
| `src/embodied_rl/b1/evaluate.py` | `evaluate_b1_model_split()` (unified KV-cache, `predictions.jsonl`, `adjacent_action_pair_acc`, semantische transfer, KV-cache action-parity check, taalregressie), `evaluate_b1_baselines()` (`No-Image Fixed`, `Enhanced RGB Ridge`, `RGB MLP Scorer`, `V-JEPA MLP Probe`), `compute_paired_bootstrap()` (10.000× op `root_id`), `freeze_selection()` (`selection.json`), `generate_scorecard_md()` (incl. 3 eindreview-voorbeelden). |
| `scripts/gate_b1.py` | Subcommando's `train`, `benchmark`, `eval-val`, `freeze`, `evaluate`. |
| `scripts/run_b1_colab_train.sh` & `scripts/colab_b1_train_job.py` | Colab L4 orchestratie met optionele **Google Drive persistente cache** (sync naar lokale Colab-disk `/content/` voor snelle I/O + SHA-256 herverificatie bij elk herstel, sync van checkpoints na elke eval, automatische `runs/b1/cu_ledger.jsonl` logging, harde runtime- & CU-guard). |
| `tests/test_b1_train_eval.py` | Deterministische hard-negative tests, semantische transfer & code-mapping tests, 101-vragen unified KV-cache parity, crash-resume test, bootstrap op analytische paren (`0 / 0.5 / 1`), freeze-lock integriteit en scorecard-reproductie uit `predictions.jsonl`. |

---

## 5. Gefaseerde uitvoering & herziene Week 3-begroting (op basis van echte L4-metingen)

### 5.1 Gedocumenteerde mechanische afwijking (zonder benchmark-aanpassing op `val`/`test`)
Op de aanvullende 512-paren ontwikkelset (`seed 1403`, 50.176 trajecten) haalt het orakel **93,31%** tegenover **84,38%** voor Enhanced RGB Ridge (**8,93 pp** ruimte t.o.v. de oorspronkelijke 10 pp-eis; op de pilot `train 250 paren -> val 200 paren` is de ruimte **9,75 pp**: `94,63%` vs. `84,88%`). We passen de benchmark niet meer aan na inzage van `val`, documenteren deze mechanische afwijking expliciet, en gebruiken Gate B1 als wetenschappelijke proef voor visuele koppeling en semantische taaltransfer.

### 5.2 Herziene L4-raming (`8,74 ex/s` train, `0,921 hist/s` val, ~`2,73 CU/uur`)
- **1 pilotrun zonder semantische eval** (`n_pairs=250`, 500 hist, 3 epochs + 3× volledige 400-hist `val` + 128-beslissingen KV-pariteit): **~48–55 min (~2,2–2,6 CU)**.
- **1 pilotrun met semantische eval (`A0–A4`)**: **~65–75 min (~3,0–3,4 CU)**.
- **1 volledige run (`n_pairs=1000`, 2.000 hist, 3 epochs + val)**: **~115–125 min (~5,2–5,8 CU)**.
- **Colab-uitvoering:** onbeheerde Background Execution met gesloten browser vereist **Colab Pro+**; op **Colab Pro / Google AI Pro** draaien we één bewaakte job per keer met wakkere Mac en actieve browserverbinding, inclusief fail-fast queue, totale runtime-deadline, en SHA-256 geverifieerde Drive-checkpointgeneraties vóór `runtime.unassign()`.

### 5.3 Aanbevolen volgorde & budget (40 CU Week 3-plafond)

| Fase | Scope | Werkelijk / Herziene raming | Poort vóór volgende fase |
|---|---|---:|---|
| **3A — Data & Audit** | `collect` + `audit` van `train` (1.000 paren), `val` (200 paren) + canonieke SHA-256 referentie (`configs/gate_b1_canonical_splits.json`) | **0 CU** (klaar) | Zero-leakage PASS, canonieke fysica/label-hashes vastgelegd |
| **3B — Persistente cache, doorvoer & P0.1/P0.2 pariteit** | Alle 8 V-JEPA 2.1 caches op Drive (`splits_*.tar`) + hercontrole FP32-projector KV-pariteit op 32 paren (128 beslissingen, alle 4 kwadranten) | **~2,2 CU** (`1,87 CU` besteed + `~0,3 CU` pariteitscheck) | `argmax_match ≥ 98%`, `success→fail flips = 0`, canonieke Drive-verificatie PASS |
| **3C — Bewaakte B1.1-pilot + controles (500 hist, seed 101)** | Volgorde: `B1.1 full` → `B1.1 repeat_first` → `B1.1 repeat_last` → (indien koppeling slaagt) `B1.2 LoRA`, semantische eval uit (`OFF`) | **~10–11 CU** (~2,5 CU × 4) | **Gate 3 (Val):** dir ≥ 90%, speed/rot ≥ 75%, ≥ +10 pp vs sterkste enkelbeeldcontrole (`repeat_first`) |
| **3D — Geïsoleerde taalhypothese (`A0–A4` & `B`)** | Geïsoleerde **Experiment A** matrix (`A0 train`, `A1 paraphrase`, `A2 unit_only`, `A3 semantic_transfer`, `A4 unit_conflict` `±6/±12 mm vs cm`) + **Experiment B** (`b1.1_ordered` + `b1.1_code`) | **~6 CU** | Direct bewijs van semantische & eenhedentransfer los van ruimtelijke ordening |
| **3E — Gerichte opschaling (2.000 hist)** | Winnende variant(en) uit 3C over 3 seeds (`101, 202, 303`, ~16–18 CU per 3-seed-variant) → `freeze` (`selection.json`) | **~18–20 CU** | Locked `selection.json` op `val` vóór blinde test (met matching-seed MLP-baselines) |
| **Reserve** | Uitsluitend herstel/verificatie | **~2–3 CU** | — |
| **Totaal Week 3** | | **≤ 40 CU** | Hard plafond (2e 3-seed-variant bij 2.000 hist schuift zo nodig naar Week 4-budget) |

*(De blinde evaluatie op `test_id` + `test_ood` en de optionele `B1.3` future-prediction head volgen in Week 4 binnen het aparte 35 CU-plafond.)*
