# EmbodiedRL — Complete Gids van Begin tot Einde

> **Volgende experiment · 14 december 2026** — Het [implementatieplan voor Gate B1](GATE_B1_IMPLEMENTATIEPLAN.md) beschrijft hoe pretrained Qwen3-4B beelden via frozen V-JEPA 2.1 leert gebruiken. Deze gids behandelt de bestaande route via Python-controllers.

> *“Learning Physical Intelligence through Code and Reinforcement Learning”*  
> Een volledig, nuchter handboek over **wat** we aan het bouwen zijn, **waarom** we elke technische keuze hebben gemaakt, **hoe** alle ML- en systeemtechnieken werken (van GRPO en LoRA tot MuJoCo, `seccomp-bpf` en FP8 vLLM), en **wat** onze experimenten tot nu toe eerlijk hebben bewezen.

---

## 1. De Grote Gedachte: Waarom EmbodiedRL?

De meeste moderne robotica-AI werkt met een **VLA-model** (*Vision-Language-Action*): een groot neuraal netwerk kijkt elke fractie van een seconde naar camerabeelden en spuugt direct rauwe motorcommando’s uit (bijv. 50 keer per seconde 7 gewrichtshoeken). Dat is krachtig, maar heeft grote nadelen: het vergt enorme hoeveelheden menselijke robotdemonstraties, is traag tijdens inferentie, moeilijk te debuggen en slecht te verifiëren.

**EmbodiedRL onderzoekt een fundamenteel andere hypothese:**

> *Kan fysieke robotintelligentie getraind worden als een extra Reinforcement Learning-domein voor een algemeen taalmodel — net zoals wiskunde en softwareontwikkeling — door het model **uitvoerbare Python-regelcode** te laten schrijven en die direct te testen in een fysicasimulator?*

In plaats van zelf op 50 Hz motoren aan te sturen, gedraagt het taalmodel zich als een **robotica-ingenieur**: het krijgt een fysieke taakbeschrijving en schrijft een compacte, gesloten-lus Python-klasse (`Controller` met `reset(task_info)` en `act(obs)`). Daarna draait die code razendsnel (duizenden stappen per seconde) zonder LLM in **MuJoCo**.

```mermaid
flowchart LR
    T["1. Fysieke Taak\n(TaskSpec + Datasheet)"] --> LLM["2. Taalmodel (LoRA)\nschrijft Python Controller"]
    LLM --> SB["3. Sandbox\n(AST + Seatbelt / seccomp-bpf)"]
    SB --> SIM["4. MuJoCo Simulator\n(2D / 3D fysica op 50 Hz)"]
    SIM --> EVAL["5. Onafhankelijke Evaluator\n(succes, kracht, jerk, reward)"]
    EVAL -->|"Probe-feedback\n(alleen probe_seeds)"| LLM
    EVAL -->|"Verifieerbare reward\n(alleen eval_seeds)"| RL["6. MT-GRPO Update\n(LoRA gewichten bijwerken)"]
    RL --> LLM
```

### Wetenschappelijke discipline: de 5 Decision Gates
We behandelen deze hypothese expliciet als een **te testen onderzoeksvraag**, niet als een aangenomen feit. Daarom werken we stapsgewijs via vijf beslispoorten (*Decision Gates*):

| Gate | Kernvraag | Status |
|---|---|---|
| **Gate 1** | Draaien simulator, sandbox en kleine modellen snel en deterministisch lokaal op een MacBook Air M5? | **Behaald** (~100–500 ep/s in MuJoCo, 29+ geautomatiseerde tests) |
| **Gate 2** | Produceert een klein model (`<4B`) zero-shot genoeg variatie in controllerkwaliteit voor een RL-signaal? | **Behaald** op `planar_reach`, `planar_push` en 3D `arm3d_reach` (`Qwen3-4B`) |
| **Gate 3** | Kan onze RL-pipeline gewichten stabiel updaten op basis van simulatorfeedback en verbeteren op held-out validatie? | **Behaald** op zowel 2D (`1.7B`) als 3D (`4B`) |
| **Gate 4** | Verslaat RL de baseline én simpelere alternatieven (*Best-of-N*, *Rejection-Sampling SFT*) bij gelijk inferentiebudget? | **Behaald** op 2D (`+0.652/+0.725 OOD`, 2× hoger OOD-succes dan RFT) |
| **Gate 5** | Generaliseert de winst naar ongeziene fysica (OOD), nieuwe taken en zonder verlies van algemene programmeerkennis? | **Deels behaald** (sterke OOD-fysica & 0% forgetting; nu actief aan het schalen naar 3D tactiele manipulatie op Colab Pro L4) |

---

## 2. De Fysica-Wereld & Het Curriculum (Van 2D naar 3D)

We gebruiken **MuJoCo** (*Multi-Joint dynamics with Contact*): de standaard open-source fysica-engine in robotica-onderzoek. Waarom MuJoCo?
- **Razendsnel op CPU:** duizenden fysicastappen per seconde op één core, native Apple Silicon (ARM64) én Linux x86_64.
- **100% deterministisch:** dezelfde seed + dezelfde acties geven bit-voor-bit identieke eindtoestanden (wij verifiëren dit met `state_hash()`).
- **Realistische contactfysica:** ondersteunt elliptische wrijvingskegels (`cone="elliptic"`), stabiele impliciete integratoren (`implicitfast`) en echte 3D contactreactiekrachten (`mj_contactForce`).

Alle simulaties draaien op **50 Hz regel-frequentie** (`dt = 0.02 s`), opgebouwd uit 5 fysica-substeps van `0.004 s`. Een taak is pas geslaagd als de robot het doel bereikt **én stabiel vasthoudt** (lage snelheid gedurende `hold_steps` aaneengesloten stappen) — zo voorkomen we dat een controller er alleen even op volle snelheid doorheen vliegt.

### Overzicht van onze 5 taakfamilies

| Tier | Taakfamilie | Dimensie & Actie | Wat moet de agent fysiek leren? |
|---|---|---|---|
| **Tier 0a** | `planar_reach` | 2D kracht `[fx, fy]` | Demping, PD-regeling, omgaan met onbekende massa en wrijving |
| **Tier 0b** | `planar_push` | 2D kracht `[fx, fy]` op pusher | Contactmanipulatie: om een puck heen sturen, achter de puck uitlijnen en zacht op het doel duwen |
| **Tier 1** | `two_link_arm` | 2D schouder-/elleboogkoppel `[τ1, τ2]` | Niet-lineaire robotarm-kinematica (inverse kinematica / Jacobiaan) + gewrichtslimieten (`q2 ∈ [-2.8, 2.8]`) |
| **Tier 2a** | `arm3d_reach` | 3D `[dx, dy, dz]` impedance-stap | 4-DoF 3D robotarm aansturen in 3D ruimte met gerandomiseerde armlengtes, massa en demping |
| **Tier 2b** | `arm3d_peg_in_hole` | 3D `[dx, dy, dz]` + 3D krachtsensor `ee_force` | **AlphaNIST-geïnspireerde precisie-insertie:** een vlakke cilinder-peg in een nauwe 4-wandige socket steken ondanks `1–2 cm` perceptieruis op de gatpositie |

### Hoe de 3D-arm werkt (Operational-Space Impedance & DLS-IK)
Uit onze Tier 1-experimenten op `two_link_arm` leerden we een cruciale les: kleine taalmodellen (`1.7B–4B`) faalden 100% op het rechtstreeks aansturen van rauwe gewrichtskoppels (ze schreven geen analytische inverse kinematica met `acos` en vergaten negatieve snelheidsdemping).

Echte collaboratieve robots (zoals een Franka Panda of UR5) werken in de praktijk meestal niet met rauwe motorkoppels vanuit een hogere laag, maar met **Operational-Space Impedance Control**:
1. De gegenereerde controller kiest een gewenste 3D eind-effector stap `[dx, dy, dz] ∈ [-1, 1]` (geschaald met `0.025 m/stap`).
2. De simulator rekent dit via **Damped Least-Squares Inverse Kinematics (DLS-IK)** met de positie-Jacobiaan $J$ om naar gewrichtsdoelen:
   $$\Delta q = J_{\text{aug}}^T \left( J_{\text{aug}} J_{\text{aug}}^T + \lambda^2 I \right)^{-1} \begin{bmatrix} \Delta x \\ \Delta y \\ \Delta z \\ 0.8 \cdot e_{\text{pitch}} \end{bmatrix}$$
   waarbij de 4e rij ervoor zorgt dat de peg verticaal blijft (`q2 + q3 + q4 = 0`).
3. De gewrichtsmotoren zijn **compliant `<position>`-servo’s** met interne zwaartekrachtcompensatie (`gravcomp="1"`). Daardoor veert de arm realistisch mee bij botsingen en meet `obs["ee_force"]` via `mj_contactForce` exact de **wereld-frame contactkracht `[fx, fy, fz]`** op de peg (`0 N` in vrije lucht, `>2 N` omhoog op de rand van de socket).

### Het Peg-in-Hole Curriculum (`easy` → `standard` → `hard`)
In onze eerste 3D-run op `Qwen3-4B` ontdekten we het klassieke **rand-lokaal-optimum**: bij een zeer nauwe speling (`4–6 mm`) en `12–17 mm` perceptieruis faalde een naïeve recht-naar-beneden controller 100%, maar het model ontdekte in 4 samples ook nog geen enkele volledige spiraal-insertie. Zonder ooit een `+1.8` succes-signaal te zien, bleef het op de rand staan (`r ≈ +0.42`).

Daarom bouwden we een **automatisch curriculum** (`--curriculum` in [train_rl.py](../scripts/train_rl.py)):
- **`easy`:** `11–15 mm` speling, `8–13 mm` ruis → grovere tactiele bewegingen pakken al eerste `+1.8` solves.
- **`standard`:** `4–6 mm` speling, `12–17 mm` ruis → automatische promotie zodra het voortschrijdend succespercentage op `easy` ≥ 25% bereikt (of na 45% van de stappen).
- **`hard` (`test_ood`):** `3–5 mm` speling, `14–21 mm` ruis → echte AlphaNIST-moeilijkheidsgraad om generalisatie te bewijzen.

### Splits voor eerlijke wetenschap (`train` / `val` / `test_id` / `test_ood`)
- **`train`:** Elke trainingsstap krijgt een nieuwe taak-seed.
- **`val`:** Vaste ongeziene validatietaken tijdens training (nooit op getraind) om voortgang en checkpoints eerlijk te volgen.
- **`test_id` (*In-Distribution*):** Held-out taken met dezelfde fysica-bandbreedte als `train`, maar nieuwe posities en seeds.
- **`test_ood` (*Out-of-Distribution*):** Extreme, ongeziene fysica (veel lichtere/zwaardere massa’s, extremere wrijving, kortere/langere armlengtes, strakkere speling). Alleen als een model ook op `test_ood` beter presteert, bewijzen we dat het echte regelprincipes heeft geleerd in plaats van simpele trucjes te memoriseren.

---

## 3. Veiligheid & Isolatie: De Sandbox

Door een LLM gegenereerde Python-code moet altijd als **onbetrouwbaar** worden behandeld. Zonder echte isolatie zou een model (per ongeluk of via reward hacking) de simulatorstatus kunnen manipuleren, bestanden van je Mac kunnen lezen, het netwerk op kunnen gaan of met een oneindige lus je hele machine vastzetten.

Tegelijk willen we het model **niet in een te strakke kooi stoppen**: het mag vrij nadenken vóór en ná zijn code (inclusief `<think>`-blokken), mag standaard wiskunde-/datastructuren gebruiken (`math`, `numpy`, `collections`, `dataclasses`, `random`, enz.) en mag zelfs `print()` gebruiken om te debuggen.

Daarom draait elke controller in een **tweelaagse split-process architectuur**:

```mermaid
flowchart LR
    HOST["Vertrouwd Host-proces\n(MuJoCo + Evaluator + Reward)"] <-->|"Strikt JSON over\nstdin / stdout pipes"| WORKER["Geïsoleerd Worker-proces\n(sandbox-exec op Mac / seccomp-bpf op Linux)"]
    WORKER --> CODE["Untrusted Controller.act(obs)"]
```

1. **Laag 1 — Statische AST-controle ([ast_check.py](../src/embodied_rl/sandbox/ast_check.py)):**
   - **AST** (*Abstract Syntax Tree*) betekent dat Python de broncode eerst ontleedt in een syntaxisboom *voordat* er ook maar één regel wordt uitgevoerd.
   - Controleert of er een geldige `class Controller` met `act()` in zit, blokkeert verboden imports (`os`, `sys`, `subprocess`, `socket`, enz.) en gevaarlijke calls (`eval`, `exec`, `open`, `__subclasses__`).
   - `extract_code()` / `parse_code_intent()` haalt flexibel het laatste `Controller`-codeblok buiten `<think>`-tags eruit, zodat het model vrij mag redeneren.
2. **Laag 2A — macOS Kernel-isolatie via Apple Seatbelt ([seatbelt.py](../src/embodied_rl/sandbox/seatbelt.py)):**
   - De worker start onder `/usr/bin/sandbox-exec` met een *deny-default* beleid: **geen netwerk, geen enkel bestand schrijven, geen child-processen (`process-fork`), geen toegang tot je thuismap of repo** — uitsluitend read-only toegang tot de Python-runtime, `.venv` en [worker.py](../src/embodied_rl/sandbox/worker.py).
   - Daarnaast gelden harde POSIX-limieten (`RLIMIT_CPU=4s`, `RLIMIT_FSIZE=0`, `RLIMIT_DATA=512MB`) en per-stap/per-episode wall-clock timeouts.
3. **Laag 2B — Linux Kernel-isolatie voor Google Colab Pro ([linux_seccomp.py](../src/embodied_rl/sandbox/linux_seccomp.py)):**
   - Op Google Colab ontbreekt `CAP_SYS_ADMIN`, waardoor tools als `bubblewrap`, `unshare` en nested Docker daar falen.
   - Onze oplossing werkt **zonder enige externe dependency**:
     1. De host verlaagt rechten thread-safe naar `nobody` (`user=65534, group=65534` in `subprocess.Popen`).
     2. [worker.py](../src/embodied_rl/sandbox/worker.py) pre-importeert de 18 toegestane stdlib/NumPy-modules in `sys.modules`.
     3. Daarna installeert `linux_seccomp.py` via `ctypes` een **Linux `seccomp-bpf` syscall-filter** direct in de kernel (voor zowel `x86_64` als `aarch64`): elke poging van controller-code om `socket`, `connect`, `openat`, `fork`, `clone` of `execve` aan te roepen wordt door de Linux-kernel direct geblokkeerd met `EPERM`!

> [!NOTE]
> De worker krijgt **nooit** toegang tot het MuJoCo-model of de evaluator. Hij ziet alleen een JSON-kopie van `obs` en stuurt een lijst met floats (`action`) terug. De fysica en beloning worden volledig buiten de sandbox berekend.

---

## 4. Het Beloningssysteem (Rewards & Anti-Hacking)

Een slechte reward-functie is de #1 reden waarom Embodied RL mislukt: agents vinden razendsnel manieren om de score te misbruiken (*reward hacking*), zoals wild heen en weer trillen of een bug uitbuiten.

Daarom berekenen we rewards strikt onafhankelijk in [evaluator.py](../src/embodied_rl/eval/evaluator.py) en ondersteunen we twee modi:

### 1. Shaped Reward (`--reward-mode shaped`, bereik `[-1.0, +2.0]`)
- **Ongeldige code / crash / timeout / sandbox-overtreding:** `-1.0`
- **Geldige code, taak nog niet gehaald:** begrensde voortgangsscore in `[0.0, 0.5]`:
  $$r = 0.5 \cdot \text{clip}\!\left(1 - \frac{d_{\text{final}}}{d_{\text{init}}},\, 0,\, 1\right)$$
  *(Let op het gat van `1.0` tussen de beste mislukking `+0.5` en de slechtste succesvolle oplossing `+1.5`! Zo kan "bijna halen" nooit winnen van écht slagen.)*
- **Geverifieerd succes (binnen drempel én stabiel voor `hold_steps`):** `[1.5, 2.0]`:
  $$r = 1.5 + 0.5 \cdot \left(0.4 \cdot E_{\text{tijd}} + 0.3 \cdot E_{\text{energie}} + 0.3 \cdot E_{\text{smoothness}}\right)$$
  waarbij $E_{\text{smoothness}}$ hoge actie-sprongen ($\|a_t - a_{t-1}\|^2$, *jerk*) afstraft zodat controllers vloeiend bewegen in plaats van te trillen.

### 2. AlphaNIST Binary Reward (`--reward-mode binary`, waarden `{-1.0, 0.0, +1.0}`)
Geïnspireerd op *AlphaNIST* (`arXiv:2610.13354`): `-1.0` bij crash/ongeldig, `0.0` bij niet gehaald, `+1.0` bij geverifieerd fysiek succes. Nul kans op dense-reward hacking, en we kunnen hiermee straks direct A/B-testen of shaped of binary beter generaliseert op 3D peg-in-hole.

### 3. DAPO Soft Overlong Punishment
Je wilde expliciet **geen te strakke token-limiet**, zodat het model vrijheid houdt om hulpfuncties en state machines te schrijven. Tegelijk willen we niet dat het model eindeloos gaat babbelen of in herhalingslussen blijft hangen.

De oplossing komt uit het **DAPO**-paper (*Soft Overlong Punishment*):
- Tot `free_tokens` (bijv. 800–1000 tokens per turn): **0.0 straf** (volledig gratis denk- en codeerruimte).
- Tussen `free_tokens` en `max_tokens` (bijv. 2048–4096): een zachte, lineair oplopende aftrek tot maximaal `-0.25`.
- **Belangrijke regel:** wordt **alleen** toegepast op geldige oplossingen! Een lange, werkende controller blijft dus *altijd* veel hoger scoren dan een korte crash (`-1.0`).

---

## 5. De Agent Harness: Observability Zonder Kooi

Een van de belangrijkste inzichten uit recent onderzoek (*Microsoft FreeHand*, *RHO `arXiv:2606.16458`*, *CaP-X `arXiv:2603.22435`*, *RAX `arXiv:2610.22496`*, *SWE-agent ACI*) is de **“Crutch vs. Cage”-spanning**:
- Als je in de prompt voorschrijft *hoe* het model de robot moet aansturen (bijv. *"gebruik PD met Kp=4"*), zet je het model in een **kooi** en onderdruk je zijn eigen leerpotentieel.
- Maar als je een klein `1.7B–4B` model blind laat vliegen (zonder regelnummers bij fouten, zonder fysica-telemetrie of zonder specificaties van de robot), gaat het gokken en leert het niets.

Ons ontwerpprincipe in EmbodiedRL is daarom:
> **“Minimal Prescription, Maximum Observability, Graduated Freedom.”**

### Stage 1 Harness (H1–H3)
- **H1 — Statisch Robot & Physics Datasheet + Regelnummer-tracebacks:**
  - Elke taakprompt bevat een compact datasheet met *uitsluitend statische* eigenschappen (assenstelsel, zwaartekracht, gewrichts-/werkruimtegrenzen, krachtsensor-frame, `stable_speed_limit`) — **nooit** de gerandomiseerde geheime massa’s of wrijving.
  - Bij een runtime-fout rapporteert [worker.py](../src/embodied_rl/sandbox/worker.py) exact het regelnummer, de functienaam, de stap én de foute coderegel (bijv. `KeyError at line 33 in reset(): 'seat_z' | code: seat_z = obs['seat_z']`), met alle lokale host-paden gestript.
- **H2 — Fysica-agnostische Fout-telemetrie:**
  - In plaats van één vaag gemiddelde over seeds krijgt het model bij mislukking een compact, feitelijk rapport (~130 tokens): uitkomst per seed (`SOLVED` vs `FAIL d=... min=... @v=...`), **actie-verzadiging vóór clipping** (`sat=84%, max_raw_u=14.2`), gewrichts-/muurlimieten (`limit_hits`), oscillaties, contactstappen + piekkracht (`peak_F=49.1N`) en 4 taakspecifieke trajectory-checkpoints.
- **H3 — Strikt gescheiden `probe_seeds` vs. `eval_seeds` (RHO-REaaS isolatie) + Veilige `print()`-capture:**
  - **Cruciale anti-overfitting regel:** Alle feedback, foutmeldingen, `print()`-logs en de beslissing om een extra turn te doen komen **uitsluitend** van disjuncte `probe_seeds`. De uiteindelijke RL-reward en validatiescore worden in een **verse sandbox** gemeten op ongeziene `eval_seeds`. Zo kan het model in Turn 2/3 nooit overfitten op de specifieke test-seeds!
  - `print()` binnen `reset()`/`act()` wordt tijdens probes veilig opgevangen (max 6 regels / 320 tekens: eerste, midden en laatste regels; gestript van control-bytes en `<|im_end|>`/`<think>` tegen prompt-injectie). Tijdens `eval_seeds` blijft `print()` een zero-overhead no-op.

### Stage 2 Harness (H4–H5, actief bij `--turns 3` of `4`)
- **H4 — Interactieve `# probe` vs. `# submit` loop + FreeHand Budget Meter:**
  - Het model mag zelf een concept testen met ```` ```python # probe ```` en krijgt daarna feitelijke fysica-telemetrie terug inclusief een compacte budgetmeter:
    `[Probe 1/2 used | Remaining probes: 1 | Test again with ```python # probe or finalize with ```python # submit]`
  - Zo leert het model via RL *zelf* wanneer het direct in 1 beurt kan inleveren en wanneer het eerst moet testen en bijsturen.
- **H5 — Inline `self.debug`-telemetrie:**
  - Als een controller optioneel `self.debug = {"phase": "search", "r_mm": 4.2}` zet, drukt de evaluator die eigen interne variabelen gesanitized af **direct naast** de bijbehorende MuJoCo-fysicacheckpoints.

### Positionering t.o.v. RAX (`arXiv:2610.22496`)
Het recente paper **RAX** (*Scaling Online Exploration for Robot Agents*, oktober 2026 — Huang, Abbeel, Ermon, Torralba, Song, Du e.a.) laat een **bevroren frontier coding-agent** (Claude Code / Codex in Docker via MCP) zonder menselijke demo’s, handgecodeerde primitives of value functions online robots exploreren via een persistente externe werkruimte (**Programs + Notes + Verified Skills**). RAX toont dat een vrije code-harness emergent gedrag oplevert zoals *active perception* (fysiek aftasten bij onzekere positie) en zelfgeschreven veiligheidsgrenzen.

- **Het cruciale verschil:** RAX houdt de modelgewichten **bevroren** en lost het probleem op met extern geheugen + hoog test-time rekenbudget op een groot frontier-model. **EmbodiedRL** onderzoekt de complementaire vraag: kunnen we via **RLVR / MT-GRPO** dat fysisch redeneren rechtstreeks in de gewichten van een klein open-weight model (`1.7B–4B`) trainen, zodat het in `1–3` turns snel lokaal werkt?
- **Concrete ideeën uit RAX voor onze volgende iteratie:**
  1. Compacte **Notes / hypothese-overdracht** tussen `# probe`-turns (`--turns 3`) zodat het model zijn eigen fysieke waarnemingen gestructureerd meeneemt.
  2. Onze **embodiment-agnostische API-grens** streng bewaken zodra we opschalen naar nieuwe robots/taken.
  3. Een **bevroren RAX-achtige exploratie-baseline** (en eventueel demo-vrije cold-start exploratie) toevoegen in Fase 6.

---

## 6. Hoe Het Taalmodel Echt Leert: RL, GRPO, LoRA & Optimalisaties

Dit is het kloppende ML-hart van EmbodiedRL. Hieronder leggen we elke techniek rustig uit — eerst de intuïtie, dan hoe het precies in onze code werkt.

### 6.1 SFT / RFT vs. Best-of-N vs. RLVR
- **Baseline (Zero-shot):** Het oorspronkelijke model genereert 1 keer een controller zonder training.
- **Best-of-N:** Genereer $N$ controllers (bijv. 8) en kies de beste in de simulator. Kost $8\times$ zoveel rekentijd tijdens *gebruik* (inferentie) en maakt het model zelf niet slimmer.
- **RFT (*Rejection-Sampling Fine-Tuning* / SFT):** Genereer veel controllers, gooi alle mislukkingen weg en train met gewone *Supervised Fine-Tuning* (SFT) alleen op de winnaars. Simpel, maar leert niet expliciet *wat fout was* (geen negatieve gradiënt op fouten) en generaliseert vaak minder goed OOD.
- **RLVR (*Reinforcement Learning with Verifiable Rewards*):** Laat het model zelf controllers genereren, meet de **objectief verifieerbare** beloning in de simulator, en stuur de gewichten direct omhoog voor betere pogingen én omlaag voor slechtere pogingen — **on-policy** (dus altijd lerend uit zijn eigen nieuwste fouten).

### 6.2 GRPO, Dr. GRPO en RLOO
Bij klassiek **PPO** (*Proximal Policy Optimization*) heb je naast je taalmodel een tweede, even groot neuraal netwerk nodig (de *Critic* of *Value Model*) om in te schatten hoe goed een antwoord gemiddeld is. Dat verdubbelt je geheugengebruik en maakt training instabiel.

**GRPO** (*Group Relative Policy Optimization*, bekend van DeepSeek-R1) gooit de critic weg en gebruikt een briljante, simpele truc:
1. Voor één fysieke taak laat je het model een **groep van $G$ verschillende pogingen** genereren (bijv. $G=4$ op M5 of $G=8$ op Colab L4).
2. Je draait alle $G$ controllers in MuJoCo en krijgt rewards $r_1, r_2, \dots, r_G$.
3. Het **voordeel** (*Advantage* $A_i$) van poging $i$ is simpelweg hoeveel beter of slechter die was dan het groepsgemiddelde:
   $$A_i = r_i - \frac{1}{G}\sum_{j=1}^G r_j$$
   *(In standaard GRPO deelt men nog door de standaardafwijking $\sigma$ en middelt per lengte, wat een lengte- en moeilijkheidsbias veroorzaakt. Wij gebruiken **Dr. GRPO** — zonder deling door $\sigma$ en genormaliseerd op een vaste maximale lengte — of optioneel **RLOO**, waarbij het gemiddelde over de andere $G-1$ pogingen wordt genomen.)*
4. Pogingen met $A_i > 0$ worden waarschijnlijker gemaakt; pogingen met $A_i < 0$ worden minder waarschijnlijk gemaakt. Als alle $G$ pogingen exact dezelfde reward halen ($\text{std} = 0$), slaat de trainer de stap netjes over (`skipped=True`).

### 6.3 Multi-Turn Credit Assignment (MT-GRPO / GiGPO)
Bij meerdere beurten (Turn 1 schrijven → feedback krijgen → Turn 2/3 repareren) ontstaat een subtiel probleem als je één vlakke reward aan alle tokens geeft: als Turn 1 een waardeloze crash was (`-1.0`) en Turn 2 dat repareerde (`+1.6`), zou een vlakke reward de kapotte Turn 1-code óók belonen!

Daarom gebruiken we in [base.py](../src/embodied_rl/train/base.py) **ontkoppelde beurt-advantages** met een tokenmasker `turn_mask ∈ {0, 1, 2}`:
- **`turn_mask == 0` (simulator-feedback):** krijgt **nul gradiënt en nul KL** — het model leert alleen van zijn *eigen* tokens, nooit om feedbacktekst na te praten.
- **`turn_mask == 1` (Turn-1 tokens):** krijgt voordeel op basis van $R_{1,i} = r_{1,i} + 0.2 \cdot r_{\text{final},i}$ (beloont vooral een sterke eerste poging).
- **`turn_mask == 2` (Turn-2/3 reparatietokens):** krijgt voordeel op basis van $R_{2,i} = 0.5 \cdot r_{\text{final},i} + 0.5 \cdot (r_{\text{final},i} - r_{1,i})$ (beloont zowel een goed eindresultaat als échte verbetering ten opzichte van Turn 1).

### 6.4 KL-divergentie (`kl_beta`) & Gradient Clipping
Zonder rem kan RL een taalmodel binnen 20 stappen "stuktrainen" (*reward collapse* of *catastrophic forgetting*: het model vergeet algemeen Python of raakt vast in één zinnetje).

De rem is het **KL-anker** (*Kullback-Leibler divergentie*): bij elke stap meten we hoeveel de kansverdeling van ons getrainde model $\pi_\theta$ afwijkt van het oorspronkelijke basismodel $\pi_{\text{ref}}$:
$$\mathcal{L} = -\frac{1}{L_{\max}}\sum_{t} \text{ratio}_t \cdot A_t + \beta_{\text{KL}} \cdot \text{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

- **Onze geheugentruc (0 GB extra RAM!):** Normaal moet je een tweede kopie van het hele 4B-model in RAM laden voor $\pi_{\text{ref}}$. Omdat we LoRA gebruiken, zetten we voor de referentiepass simpelweg tijdelijk alle LoRA-adapters op nul (`_disable_lora` op MLX / `model.disable_adapter()` op PyTorch)! Zo fungeert exact hetzelfde basismodel als $\pi_{\text{ref}}$ zonder één byte extra geheugen.
- **Gradient Clipping (`--grad-clip 0.3`):** Begrenst de maximale grootte van één gewichtsupdate zodat één lawaaierige batch (zoals onze Stap-10 KL-piek op M5) de opgebouwde kennis nooit kan wegvagen.

### 6.5 LoRA, QLoRA en BF16 LoRA
Een 4-miljard-parameter model (`Qwen3-4B`) volledig trainen (*full fine-tuning*) vereist voor gewichten + gradiënten + AdamW-optimizertoestanden al snel `>60 GB` VRAM — onmogelijk op een 24 GB Mac of 24 GB L4.

**LoRA (*Low-Rank Adaptation*)** bevriest alle oorspronkelijke gewichten $W$ van het model en plakt naast de belangrijkste lineaire lagen twee piepkleine, trainbare matrices $A$ en $B$ met rang $r = 16$:
$$W_{\text{effectief}} = W_{\text{bevroren}} + \frac{\alpha}{r} \cdot B A$$
- In plaats van `4.022.000.000` parameters trainen we op de bovenste 16 lagen maar **`14.680.064` parameters (~0.36%)**!
- Een compleet opgeslagen checkpoint is daardoor slechts ~30–60 MB groot in plaats van 8 GB.
- **4-bit QLoRA (lokaal op M5):** De bevroren basisgewichten staan in 4-bit opgeslagen (~2.3 GB voor `Qwen3-4B`). Supersnel op Apple Silicon! *(Eerlijke les: `Qwen3.5-2B` werkte wel voor inferentie in MLX, maar crashte in backward omdat de hybride Gated DeltaNet Metal-kernel nog geen VJP-afgeleide heeft in `mlx-lm`.)*
- **BF16 LoRA (op Colab Pro L4/A100):** De bevroren basisgewichten staan in schone 16-bit *Brain Float 16* (~7.5 GB). Geen quantisatie-ruis tijdens training, en op de L4 werkt het perfect samen met onze FP8 vLLM-engine!

### 6.6 Systeem-optimalisaties die het echt werkbaar maakten

| Optimalisatie | Het probleem zonder fix | Hoe wij het oplosten | Gemeten winst |
|---|---|---|---|
| **Checkpointed Chunked `lm_head`** | Een vocabulaire van `151.936` tokens × `4096` lengte in FP32 vreet `5–7 GB` VRAM in één klap (OOM op M5 & L4!) | We vragen de verborgen laag op (`[L, 2560]`, slechts 24 MB) en berekenen de `lm_head` + cross-entropy in blokken van **256 tokens** met gradient checkpointing — alléén op `turn_mask > 0` | **`-5.0 GiB` VRAM** (M5: 2.5 GB; L4: 10.17 GB) |
| **Frozen Bottom-Layer Reuse (`h_frozen`)** | De onderste 20 bevroren lagen (zonder LoRA) werden onnodig 3× per sample opnieuw doorgerekend (`ref_lp`, forward, backward) | We rekenen `layers[:20]` **één keer** uit onder `no_grad` en hergebruiken de output voor zowel `ref_lp` als `cur_lp` | **1.7–2.0× snellere backward** |
| **Gated Gradient Checkpointing + KV-cache** | Geactiveerde checkpointing tijdens `generate()` zette op zowel MLX als HF PyTorch stilletjes de **KV-cache** uit (`O(L²)` decode, 30× trager!) | Checkpointing wordt strikt uitgeschakeld tijdens `eval`/`generate` en alleen ingeschakeld tijdens training backward | **30–50× snellere HF-decode**, **2.13×** totale M5-speedup |
| **Colocated vLLM V1 + FP8 + Sleep Mode (L4)** | Standaard HF `generate()` heeft geen continuous batching; 2× BF16 weights paste niet in 22 GiB L4 | Op L4 (SM 8.9): online **Cutlass FP8** vLLM (`4.41 GiB`, 24k KV-cache tokens, FlashAttention-2, CUDA graphs) met **`sleep(1)` in `0.48s`** (maakt 8.7 GiB vrij voor backward) en **`wake_up()` in `0.57s`** met `/dev/shm` LoRA hot-reload | **`167.7 tok/s`** op L4 (`G=8`, 3.1× sneller dan M5 voor `2.73 CUs/u`!) |
| **Mid-batch Repetition-Loop Guard** | Kleine modellen kunnen vastlopen in herhalende comments/regels tot `max_tokens` | Detecteert 3× herhaalde blokken tijdens het genereren (`BatchGenerator.remove()` op MLX, token-ID `StoppingCriteria` op HF) | Bespaart duizenden verspilde tokens per stap |
| **Parallelle MuJoCo-eval (`ThreadPoolExecutor`)** | 8 controllers × 5 seeds serieel op 1 CPU-core duurde 7–25s/stap op Colab | Elke sandbox-worker is al een eigen OS-subproces; parallel draaien over 8 vCPUs + thread-safe `Popen(user=65534)` | **3–6× snellere simulatie-evaluatie** |

---

## 7. Architectuur van de Codebase

De hele repo is bewust **plat, modulair en CleanRL-achtig leesbaar** gehouden. **95%+ van de code is 100% identiek** tussen je MacBook Air M5 en Google Colab Pro dankzij het `PolicyBackend`-protocol.

| Map / Bestand | Verantwoordelijkheid |
|---|---|
| [spec.py](../src/embodied_rl/tasks/spec.py) & [generator.py](../src/embodied_rl/tasks/generator.py) | `TaskSpec`, `EpisodeResult`, parametrische taakgeneratie (`train`/`val`/`test_id`/`test_ood`), `easy/standard/hard` curriculum, static Robot Datasheets en disjuncte `probe_seeds` vs. `eval_seeds` |
| [envs.py](../src/embodied_rl/sim/envs.py) | Alle 5 deterministische headless MuJoCo-omgevingen (2D reach/push/2-link arm + 3D 4-DoF arm met DLS-IK & `mj_contactForce`) |
| [ast_check.py](../src/embodied_rl/sandbox/ast_check.py), [seatbelt.py](../src/embodied_rl/sandbox/seatbelt.py), [linux_seccomp.py](../src/embodied_rl/sandbox/linux_seccomp.py), [worker.py](../src/embodied_rl/sandbox/worker.py) | 2-laags sandbox (AST, macOS Seatbelt, Linux `seccomp-bpf`, `rlimits`, regelnummer-tracebacks, gesanitized `print()` + `self.debug`-capture) |
| [evaluator.py](../src/embodied_rl/eval/evaluator.py) & [reference_controllers.py](../src/embodied_rl/eval/reference_controllers.py) | Onafhankelijke reward-berekening (`shaped` & `binary`), DAPO overlong penalty, H2/H4/H5 feedback-formatter en referentie-/naïeve/random testcontrollers |
| [base.py](../src/embodied_rl/train/base.py), [mlx_grpo.py](../src/embodied_rl/train/mlx_grpo.py), [torch_grpo.py](../src/embodied_rl/train/torch_grpo.py), [mlx_sft.py](../src/embodied_rl/train/mlx_sft.py) | Gedeelde `PolicyBackend` + MT-GRPO advantage-wiskunde, Apple Silicon MLX QLoRA trainer, CUDA PyTorch/PEFT/vLLM trainer en SFT/RFT baseline |
| [render.py](../src/embodied_rl/tracking/render.py) & [dashboard.py](../src/embodied_rl/tracking/dashboard.py) | 2D top-down PIL GIF-renderer, 3-laags 3D MuJoCo GIF-renderer (`mujoco.Renderer` / macOS `SafeCGLContext` / Linux EGL) en het zero-dependency lokale live dashboard (`http://127.0.0.1:8768`) |
| [train_rl.py](../scripts/train_rl.py), [run_colab_cli.sh](../scripts/run_colab_cli.sh), [colab_remote_job.py](../scripts/colab_remote_job.py), [EmbodiedRL_ColabPro.ipynb](../colab/EmbodiedRL_ColabPro.ipynb) | Uniforme CLI (`--backend auto\|mlx\|torch`), 1-commando Colab Pro launcher met **15s live dashboard-sync** + **rescue-download & gegarandeerde `colab stop` CU-guard**, plus kant-en-klaar Colab-notebook |
| `tests/` (`35/35` groen) | Determinisme, reward-ordening, 11 red-team security-tests, 3D contact/GIF-tests, Stage 1 & 2 Harness-tests en Linux `seccomp-bpf`/CUDA contract-tests |

---

## 8. Eerlijk Overzicht van Alle Experimenten Tot Nu Toe

Alle ruwe cijfers staan gedocumenteerd in [EXPERIMENTS.md](../EXPERIMENTS.md). Dit is het eerlijke verhaal — inclusief wat mislukte en wat we daarvan leerden:

### Succes 1 — Gate 3 & 4 op 2D `planar_reach` (`Qwen3-1.7B-4bit`, lokaal op M5)
Na slechts 30 stappen on-policy Dr. GRPO op de MacBook Air M5:

| Methode | `test_id` Reward (Succes) | `test_ood` Reward (Succes) | Conclusie |
|---|---|---|---|
| Baseline (greedy, ongetraind) | -1.000 (0%) | -1.000 (0%) | Zonder training faalde 1.7B volledig op de exacte interface |
| Best-of-8 (8× inferentiekosten) | +0.197 (0%) | -0.037 (0%) | Alleen vaker samplen haalde 0% succes |
| RFT (Rejection-Sampling SFT) | +0.625 (16.7%) | +0.343 (11.1%) | Leerde ID aardig, maar zakte in op OOD-fysica |
| **Online Dr. GRPO (onze RLVR)** | **+0.652 (16.7%)** | **+0.725 (22.2%)** | **2× zo hoog OOD-succes als RFT!** |

- **Gate 5 — Catastrophic Forgetting Check:** Op 12 ongerelateerde algemene Python unit-tests ging het model **vooruit** van `7/12` (baseline) naar `9/12` (na RL) — nul verlies aan algemene programmeerkennis!
- **Eerlijke beperking:** Een model dat *uitsluitend* op `planar_reach` getraind was, overfitte op de observatiekey `obs["pos"]` en transfereerde 0% zero-shot naar `planar_push` → bewijs dat **multi-task training** essentieel is.

### Les 2 — Waarom `two_link_arm` (rauwe koppels) & `enable_thinking` faalden op 1.7B
- Op rauwe gewrichtskoppels haalde `Qwen3-1.7B` **0/140 solves** (0/30 gebruikten `acos` IK of negatieve demping `-Kd*qd`).
- Met `enable_thinking=True` op 1.7B/4B liepen de `<think>`-blokken op complexe fysica voorbij 3072–4096 tokens zonder `</think>` ooit te sluiten.
- **Actie die we namen:** Overstap naar een realistische 3D **Operational-Space Impedance**-interface (`[dx, dy, dz]` → DLS-IK → servo’s) én ontkoppelde MT-GRPO beurt-advantages + Stage 1/2 Agent Harness.

### Succes 3 — Eerste 20-staps 3D MT-GRPO run op M5 (`Qwen3-4B-4bit`)
- **Held-out 3D validatie (`arm3d_reach` + `arm3d_peg_in_hole`):** sprong van `val_r = -0.493` (`0% succ`, `50% valid`) op Stap 0 naar **`val_r = +0.920` (`50% succ` = 100% van alle 3D-reach val-taken opgelost!, `100% valid`, `50%` Turn-2 repair)** op Stap 10 — met strikt gescheiden `probe_seeds` vs. `eval_seeds`!
- **Eerlijke bevinding op `arm3d_peg_in_hole`:** Het model las onze H2-telemetrie correct (`peak_F=49.1N`, vast op de rand `z=0.065`) en legde in tekst precies uit dat het tactiel moest zoeken, maar bleef in code steken op het `+0.42` rand-plateau omdat het bij `G=4` nooit een eerste `+1.8` insertie ontdekte → leidde direct tot ons **`easy → standard` curriculum** en **Stage 2 `# probe`/`# submit` (`--turns 3`)**.

### Succes 4 — Schaling naar Google Colab Pro L4 (`FP8 vLLM`, `G=8`, `--turns 3 --curriculum`)
- **13/13 Linux tests** (incl. `seccomp-bpf` kernel-sandbox en headless EGL 3D-GIFs) slaagden in één keer op Colab Python 3.13.
- **L4 `--dry-run` met FP8 vLLM:** **`167.7 tok/s`** (`G=8 × 3 turns`), **`10.17 GB`** piek-VRAM, **`46s`** backward, `0.48s` sleep / `0.57s` wake, voor slechts **`2.73 CUs/uur`**.
- **Nu actief:** Onze eerste echte **40-staps Colab Pro L4 run** (`colab_l4_3d_t3_40s`, ~8 CUs van je 358 CUs) met 15s live dashboard-sync naar `http://127.0.0.1:8768`!

---

## 9. Complete Begrippenlijst (A–Z Naslagwerk)

- **Advantage ($A_i$):** Hoeveel beter of slechter één poging scoorde ten opzichte van het gemiddelde van de groep pogingen op dezelfde taak. Positief = versterken, negatief = afzwakken.
- **AlphaNIST:** Recent onderzoek naar precisie-assemblage (peg-in-hole) met binaire succes-rewards (`0/1`) en tactiele krachtfeedback om dense-reward hacking te voorkomen.
- **AST (*Abstract Syntax Tree*):** Boomstructuur van Python-code waarmee we vóór uitvoering veilig imports, verboden functies en de vereiste `Controller`-klasse controleren.
- **Best-of-N:** Inferentie-strategie waarbij je $N$ oplossingen genereert en de beste kiest zonder de modelgewichten te trainen.
- **BF16 (*Brain Float 16*):** 16-bits zwevendekommagetal met hetzelfde bereik als 32-bit float maar halve geheugengrootte; de standaard voor stabiele GPU-training op L4/A100.
- **Catastrophic Forgetting:** Het verschijnsel dat een model tijdens specialisatie op één taak zijn eerdere algemene vaardigheden (zoals algemeen Python-programmeren) verliest.
- **Chunked `lm_head`:** Geheugenbesparende techniek waarbij de laatste projectie naar het grote woordenschat-vocabulaire (151.936 tokens) in kleine blokken (bijv. 256 tokens) wordt berekend in plaats van alles tegelijk in VRAM te laden.
- **Continuous Batching:** Slimme GPU-scheduling (in MLX `BatchGenerator` en vLLM) waarbij korte antwoorden direct plaatsmaken zodra ze klaar zijn, in plaats van dat de hele batch moet wachten op de langste sequentie.
- **CU (*Compute Unit*):** De rekeneenheid van Google Colab Pro (bijv. L4 ≈ `2.73 CUs/uur`, A100 ≈ `12 CUs/uur`).
- **CUDA Graph:** Vooraf opgenomen reeks GPU-instructies (gebruikt door vLLM) waardoor Python-overhead tijdens token-generatie vrijwel volledig verdwijnt.
- **Curriculum Learning:** Beginnen met makkelijkere varianten van een taak (bijv. ruimere socket-speling `11–15 mm`) en pas opschalen naar moeilijk (`4–6 mm`) zodra het model het basisprincipe beheerst.
- **DAPO (*Soft Overlong Punishment*):** Zachte, lineaire lengte-aftrek pas voorbij een gratis tokenbudget (`free_tokens`), en alleen op valide antwoorden — voorkomt eindeloos gezwam zonder creatieve code af te kappen.
- **DLS-IK (*Damped Least-Squares Inverse Kinematics*):** Numeriek stabiele methode om een gewenste 3D beweging van de robot-hand om te rekenen naar veilige gewrichtshoeken zonder te exploderen bij singulariteiten.
- **Dr. GRPO:** Verbeterde variant van GRPO zonder standaardafwijking-deling en zonder lengtebias.
- **EGL:** Headless OpenGL-interface op Linux-GPU’s waarmee MuJoCo razendsnel 3D-frames en GIFs kan renderen zonder fysiek beeldscherm.
- **FP8:** 8-bits zwevendekomma-formaat dat op moderne NVIDIA-GPU’s (zoals de L4, SM 8.9) hardwarematig versneld wordt — halveert het geheugen en verdubbelt de bandbreedte tijdens inferentie.
- **GDN (*Gated DeltaNet*):** Hybride lineaire-aandachtsarchitectuur gebruikt in `Qwen3.5`-modellen; razendsnel bij inferentie, maar vereist specifieke CUDA-kernels (en mist nog backward-ondersteuning in MLX).
- **Gradient Checkpointing (*Activation Checkpointing*):** Bespaart enorm veel geheugen tijdens training door tussentijdse activaties niet allemaal te bewaren, maar tijdens de backward-pass opnieuw uit te rekenen. *(Moet uit staan tijdens `generate()` om de KV-cache niet te slopen!)*
- **GRPO (*Group Relative Policy Optimization*):** RL-algoritme zonder apart critic-netwerk dat per prompt een groep van $G$ pogingen met elkaar vergelijkt via het groepsgemiddelde.
- **Harness (*Agent Harness*):** Alles om het taalmodel heen: de taakprompt/datasheet, tool-interface (`# probe`/`# submit`), foutmeldingen, fysica-telemetrie en isolatie tussen testen en beoordelen.
- **ID vs. OOD (*In-Distribution* vs. *Out-of-Distribution*):** Testen binnen dezelfde fysica-bandbreedte als de training (ID) versus daarbuiten op ongeziene uitersten (OOD).
- **Impedance Control:** Regelstrategie waarbij een robotarm zich gedraagt als een gecontroleerde veer-demper, zodat contact met harde objecten (zoals een socket-rand) vloeiend en veilig verloopt in plaats van vast te slaan.
- **Jerk:** De mate van schokkerigheid in acties ($\|a_t - a_{t-1}\|^2$). Laag = vloeiende beweging, hoog = spastisch trillen.
- **KL-divergentie:** Maat voor hoever het getrainde model afdrijft van het oorspronkelijke referentiemodel; fungeert als veiligheidsanker (`kl_beta`).
- **KV-cache:** Geheugenbuffer die eerder berekende aandachtssleutels (*Keys*) en waarden (*Values*) onthoudt zodat het model bij elke nieuwe token niet de hele tekst opnieuw hoeft te lezen (`O(L)` i.p.v. `O(L²)`).
- **LoRA / QLoRA:** Laag-rang adapters (kleine trainbare matrices naast bevroren basisgewichten) waarmee je met slechts ~0.4% van de parameters een 4B-model kunt trainen op consumentenhardware. QLoRA combineert dit met 4-bit gekwantiseerde basisgewichten.
- **MLX:** Apple’s eigen machine-learning framework geoptimaliseerd voor Apple Silicon Unified Memory (M1–M5).
- **MT-GRPO:** Multi-Turn GRPO met gescheiden voordelen voor eerste pogingen (`turn_mask=1`) en reparatie-/vervolgpogingen (`turn_mask=2`), en nul gradiënt op feedback (`turn_mask=0`).
- **MuJoCo:** High-performance fysica-engine voor robotica-simulatie met nauwkeurige contactdynamica.
- **On-Policy RL:** Trainen op data die *zojuist* door de huidige versie van het model zelf is gegenereerd (stabieler en minder gevoelig voor afbraak van basisvaardigheden dan off-policy methoden).
- **PagedAttention:** Geheugenbeheer in vLLM dat de KV-cache opsplitst in flexibele geheugenpagina’s (zoals virtueel geheugen in een OS), waardoor veel grotere batches tegelijk passen.
- **PEFT:** Hugging Face-bibliotheek (*Parameter-Efficient Fine-Tuning*) die LoRA-adapters beheert op PyTorch-modellen.
- **RAX (`arXiv:2610.22496`):** *Scaling Online Exploration for Robot Agents* (2026) — kader waarin een bevroren frontier coding-agent online robots exploreert via een externe *Programs + Notes + Verified Skills*-werkruimte zonder demo’s of primitives; sterkste referentie voor test-time exploratie naast onze RLVR-gewichtstraining.
- **REaaS (*Robot-Environments-as-a-Service*):** Isolatieprincipe (uit het RHO-paper) waarbij de test-/debug-omgeving (`probe_seeds`) strikt gescheiden blijft van de uiteindelijke beoordelingsomgeving (`eval_seeds`).
- **Reward Hacking:** Wanneer een RL-agent een onbedoelde maas in de beloningsfunctie uitbuit om punten te scoren zonder de echte fysieke taak op te lossen.
- **RFT (*Rejection-Sampling Fine-Tuning*):** Eerst veel voorbeelden genereren, alleen de succesvolle bewaren, en daarop klassieke SFT draaien.
- **RLOO (*REINFORCE Leave-One-Out*):** Policy-gradient variant waarbij het voordeel van poging $i$ wordt vergeleken met het gemiddelde van de overige $G-1$ pogingen.
- **RLVR (*Reinforcement Learning with Verifiable Rewards*):** RL waarbij de beloning niet van een subjectief menselijk/AI-oordeel komt, maar van een harde, deterministische verifier (zoals een unit-test, wiskundige check of fysicasimulator).
- **Seatbelt (`sandbox-exec`) & `seccomp-bpf`:** Kernel-niveau beveiligingsmechanismen (respectievelijk op macOS en Linux) waarmee we het besturingssysteem zelf laten afdwingen dat untrusted controller-code geen bestanden, netwerk of nieuwe processen kan aanraken.
- **SFT (*Supervised Fine-Tuning*):** Klassiek nabootstraining op vaste voorbeeldantwoorden (imitation learning).
- **Sleep Mode (vLLM):** Functie in vLLM V1 die binnen ~0.5 seconde alle inferentie-KV-cache en FP8-gewichten tijdelijk naar CPU-RAM verplaatst, zodat dezelfde GPU direct erna PyTorch backward kan draaien zonder OOM.
- **VLA (*Vision-Language-Action*):** End-to-end robotmodel dat direct camerabeelden en tekst omzet in rauwe motorcommando’s (het klassieke alternatief waartegen EmbodiedRL zich afzet).
- **vLLM:** Geoptimaliseerde CUDA-inferentie-engine met PagedAttention, continuous batching, FlashAttention-2 en FP8-ondersteuning.
