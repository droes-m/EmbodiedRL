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

## 5. Gefaseerde uitvoering & 40 CU Week 3-plafond

| Fase | Scope | Richtbudget | Poort vóór volgende fase |
|---|---|---:|---|
| **3A — Data & Audit** | `collect` + `audit` van `train` (1.000 paren), `val` (200 paren) en aanvullende dev-check | **0 CU** | Zero-leakage, orakel ≥ 90%, gedocumenteerde headroom |
| **3B — Persistente cache & doorvoer** | Encode `train`+`val` (`full`, `repeat_last`, `repeat_first` + val-interventies; ~2,2 GiB op Drive + lokale disk met SHA-256) + 20-update & 50-history CUDA-synced benchmark | **2 CU** | Gemeten voorbeelden/s, eval-snelheid, VRAM ≥ 2 GiB marge, KV-cache actie-equivalentie bewezen |
| **3C — Pilot (500 geschiedenissen, seed 101)** | `B1.1` vs `B1.2` vs `B1.1_repeat_last` vs `B1.1_repeat_first` + baselines | **4 CU** | **Gate 3 (Val):** dir ≥ 90%, speed/rot ≥ 75%, ≥ +10 pp vs sterkste enkelbeeldcontrole (`repeat_first`/`repeat_last`) |
| **3D — Taalhypothese-pilots** | **Experiment A** (zero-shot semantische transfer incl. `mm → cm`) + **Experiment B** (`B1.1_code` met arbitraire codes) | **3 CU** | Direct bewijs of Qwens taalpretraining bijdraagt |
| **3E — Definitieve vergelijking (2.000 hist, 3 seeds)** | `B1.1` + `B1.2` + sterkste controles over seeds `101, 202, 303` → `freeze` (`selection.json`) | **22 CU** | Locked `selection.json` op `val` vóór blinde test |
| **3F — Aanvullende leercurve** | Extra punten (`100`, `500` geschiedenissen) indien binnen budget | **5 CU** | Volledige datakromme |
| **Reserve** | Uitsluitend herstel/verificatie | **4 CU** | — |
| **Totaal Week 3** | | **40 CU** | Hard plafond |

*(De blinde evaluatie op `test_id` + `test_ood` en de optionele `B1.3` future-prediction head volgen in Week 4 binnen het aparte 35 CU-plafond.)*
