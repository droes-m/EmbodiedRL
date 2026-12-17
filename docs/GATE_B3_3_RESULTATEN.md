# Gate B3.3 — wat begrijpt Qwen3.5-4B al van onze video's?

**17 december 2026 · Qwen3.5-4B ongewijzigd, revisie `851bf6e` · nog te reviewen door Astra**

Opzet en grenzen: [onderzoeksagenda, B3.3](ONDERZOEKSAGENDA_NA_B3.md). Aanleiding: in [de taalpilot van B3](GATE_B3_PILOT_RESULTATEN.md) koppelde onze combinatie van V-JEPA en Qwen3-4B kleurwoorden niet aan het beeld.

## Besluit

**Volgens de vooraf vastgelegde regel is B3.3 niet geslaagd.** Die regel beslist met de zin die de policy hoort, en daarmee faalt het model. Wie dezelfde vraag neutraal stelt, ziet dat de kennis er wel is.

| Vraag | Antwoord |
|---|---|
| Bevatten Qwen's beeldtokens kleur, plaats en beweging? | **Ja.** Alle visuele grenzen gehaald, bijna even precies als V-JEPA |
| Koppelt het model kleur- en relatiewoorden aan het beeld? | **Ja, bij een neutrale vraag:** 59% van de clips volledig juist, 0% zonder video |
| Ook vanuit de robotzin? | **Nee:** 0% van de clips volledig juist, door een sterke voorkeur voor hogere zones |
| Benoemt het de bewegingsrichting? | **Nee:** 1 à 7%, terwijl de beeldtokens de richting in 99,6% bevatten |

De voorwaarde in de agenda voor een motorpilot met Qwen3.5 ("de gepaarde doelkeuze verbetert aantoonbaar tegenover geen beeld") is dus formeel niet gehaald. Of B3.4 toch Qwen3.5 gebruikt, is een keuze die nog gemaakt moet worden; zie onderaan.

## Opzet in het kort

- **Meting 1:** 300 validatieclips (de eerste 100 relatiescènes, telkens drie opstellingen). Per clip 3 kleurvragen en 4 relatievragen, in twee formuleringen:
  - **direct:** "Three coloured zones lie above each other. Which zone is directly above the green one: bottom, middle or top?"
  - **robotzin** (de beslissing): "Push the orange block into the zone directly above the green one. Which zone is the target: …"
  
  Elke vraag ook zonder video, en daarnaast de bewegingsvraag op 200 clips, op 2 en op 100 beelden per seconde. Geen denkstap: het antwoord is het waarschijnlijkste van drie woorden.
- **Grenzen:** elk soort paar minstens 50% volledig juist en (behalve de richtingsparen) aantoonbaar vaker dan zonder video, plus alle vier relatievragen over één clip juist in minstens 25%.
- **Meting 2:** hetzelfde meetmodel als de visuele gate van B3, op Qwen's beeldtokens.

## Eerste run: een fout in de prompt

De eerste run (transformers 5.24.1) zette de video met **een extra `<|vision_start|>` en `<|vision_end|>`** in de prompt. Transformers 5.27.0 haalt dat paar bewust weg, omdat het officiële formaat het niet heeft.

| Bewijs | Resultaat |
|---|---|
| Invoer van de L4 tegenover de Mac | Op alle 28 vergeleken prompts precies die 2 tokens verschillend, verder identiek (Astra: byte-identiek) |
| Diagnose op de L4, 4 varianten (bf16, per vraag, eager-aandacht, float32) | Allemaal gelijk aan de eerste run (27–28 van 28), niet aan de Mac (21–22 van 28) |
| Causale proef van Astra op de CPU | Alleen die 2 tokens weghalen: antwoorddekking van 1,4% naar 75,2%, antwoord van "bottom" naar "middle" |
| Antwoorddekking in de eerste run | 0,2–18%: het model koos " bottom" met spatie, dat de uitlezing niet meetelde |

De fout maakte het model op deze taak **beter**. De eerste run blijft bewaard als meting van promptgevoeligheid; de beslissing steunt op v2. Meting 2 gebruikt geen prompt en hoefde niet opnieuw.

## Meting 1 (v2, transformers 5.27.0)

Officiële uitlezing (`bottom`, `Bottom`). Tussen haken het 95%-interval.

| Score | Direct | Robotzin | Zonder video* |
|---|---|---|---|
| Kleurvragen | 99,9% | 76,0% | 33% |
| Kleurparen | **99,8%** | **55,6%** [51,7; 59,3] | 0–6% |
| Bekende relatieparen | **71,0%** [65,5; 76,5] | 9,0% | 0% |
| Nieuwe relatieparen | **81,2%** | 21,2% | 0% |
| Richtingsparen | **85,7%** | 19,3% | 0% (direct) · 100% (robotzin) |
| Alle vier relatievragen juist | **59,0%** [53,3; 64,3] | **0,0%** | 0% |
| Bekende kwartetten | 66,0% | 4,0% | 0% |
| Nieuwe kwartetten | 56,5% | 2,5% | 0% |
| **Alle grenzen gehaald** | **ja** | **nee** (alleen kleurparen) | |

\*Zonder video: per formulering licht verschillend. Richtingsparen zijn bij de robotzin uit de tekst alleen op te lossen en tellen daarom niet tegen "zonder video".

**Tweede uitlezing (ook " bottom" met spatie), op verzoek van Astra.** De dekking van de drie woorden stijgt naar 99,8%. Ongeveer 50 van de 2.100 antwoorden per formulering veranderen, **geen enkel criterium**. Direct: alle vier relatievragen juist in 74,0%. Robotzin: nog steeds 0%.

### De robotzin duwt alles naar boven

| Juiste zone | Model zegt bottom / middle / top |
|---|---|
| bottom | 216 / 286 / 98 |
| middle | 11 / 561 / 328 |
| top | 0 / 2 / 598 |

Bij de directe vraag is die tabel bijna diagonaal (556/44/0, 1/810/89, 0/0/600). Ook bij een gewone kleuropdracht kiest de robotzin te hoog: grijs 35%, zwart 44%, groen 67%, tegenover 99–100% bij de directe vraag. Eén vermoeden, niet getest: "push the block into …" roept een beweging naar boven op.

### Beweging

| | 2 beelden per seconde | Echte snelheid (100) |
|---|---|---|
| Eén clip juist | 50% | 52% |
| Beide clips van een paar juist | 1% | 7% |

Het model geeft per paar bijna altijd twee keer hetzelfde antwoord. Vrij gegenereerd op de Mac zei het "down", ook bij een stijgend blok.

## Meting 2: wat zit er in de beeldtokens?

Dezelfde 2.000 trainings- en 1.200 validatieclips, meetmodel en drie seeds als de visuele gate.

| Tokens | Aantal | Kleurvolgorde | Plaatsfout gemiddeld (p95) | Beweging | Grenzen |
|---|---|---|---|---|---|
| V-JEPA 2.1 (pilot) | 180 | 100% | 2,03 mm (5,22) | 100% | ✅ |
| Qwen3.5, alle | 576 | 100% | 2,58 mm (6,47) | 99,6% | ✅ |
| Qwen3.5, zuinig | 168 | 100% | 3,09 mm (7,66) | 99,6% | ✅ |
| *Grens* | | *95%* | *8 mm (16)* | *95%* | |

Elke seed haalt afzonderlijk alle grenzen (Astra nagerekend). De beeldtokens op de L4 en de Mac zijn praktisch gelijk (cosinus ≥ 0,99996).

## Kosten en snelheid

| Run | Duur | CU |
|---|---|---|
| Eerste run (meting 1 en 2) | 45 min | ±2,1 |
| Diagnose | 6 min | ±0,3 |
| v2 (meting 1) | 31 min | ±1,4 |

Eén vraag met video: beeldencoder 54 ms, beeldencoder en taalmodel samen 279 ms, met de trage PyTorch-versie van de lineaire aandacht. GPU-geheugen: piek 11,3 GB.

### Snelle rekenkernen (voorbereiding B3.4)

Aparte run op de L4 (`notebooks/gate_b3_qwen35_kernels.ipynb`, ±0,5 CU), telkens met transformers 5.27.0 en de 28 vragen uit de vergelijking met de Mac:

| Variant | Zelfde antwoord als de Mac | Per vraag (groepjes van 8) | LoRA-stap, 2 vragen | Piekgeheugen | Loss eerste stap |
|---|---|---|---|---|---|
| PyTorch (zoals B3.3) | – | ±357 ms* | **geheugen vol** (22 GB) | – | – |
| `flash-linear-attention` 0.6.1 | 28/28 | 279 ms | 0,98 s | 18,2 GB | 3,775 |
| Kernen van de Hub (`kernels` 0.19.3) | 28/28 | 373 ms | 0,87 s | 16,5 GB | 3,851 |

\*Uit de log (2,8 vragen per seconde); de variant schreef geen rapport, omdat ze bij de trainingsstap vastliep.

- **Zonder snelle kernen kan Qwen3.5 op een L4 niet trainen:** de PyTorch-versie van de lineaire aandacht vraagt al het geheugen, voor twee vragen.
- **`fla` werkt** voor antwoorden én trainen, met exact dezelfde antwoorden. Bij het antwoorden is de winst bescheiden (±1,3 keer).
- **De kernen van de Hub** sprongen alleen bij het trainen aan. Bij het antwoorden meldde transformers nog de trage versie, wat de tragere 373 ms verklaart.
- **Open:** de loss van de eerste stap verschilt 2% tussen `fla` en de Hub (3,775 tegenover 3,851), bij dezelfde start en dezelfde invoer. Welke klopt, kan niet vergeleken worden, omdat de referentie niet traint.
- De eerste trainingsstap duurt 2 à 2,5 minuten (de kernen worden dan gecompileerd), daarna minder dan een seconde.
- De convolutie (`causal_conv1d`) liep in elke variant nog via PyTorch.
- **Geheugen:** 18 GB voor een trainingsstap met maar twee vragen. B3.4 heeft gradient checkpointing of kleinere stappen nodig.

## Wat dit betekent voor B3.4 (te bespreken)

- De koppeling tussen kleurwoord en beeld, die onze pilot in 1.500 updates niet leerde, **zit al in Qwen3.5**. Ze is alleen niet bereikbaar vanuit de robotzin, die een sterke voorkeur voor hogere zones geeft.
- Variant B in de agenda (Qwen3.5 met zijn eigen beeldencoder) zou dan moeten leren die bestaande kennis te gebruiken, en de voorkeur voor boven weg te trainen. Dat is een andere, mogelijk kleinere opgave dan de koppeling vanaf nul leren. Dit is een hypothese.
- De beweging zit in de beeldtokens maar komt niet als woord naar buiten. Een policy die de beweging uit de tokens haalt, hoeft ze niet te kunnen benoemen. Of dat lukt, zegt deze meting niet.
- Volgens de vooraf gekozen regel blijft V-JEPA de referentie. Een afwijking daarvan moet expliciet beslist worden, liefst na Astra's review.

## Beperkingen

- Eén model, één revisie, twee formuleringen. Een andere robotzin kan anders scoren.
- Uitlezing zonder denkstap, via het waarschijnlijkste van drie woorden.
- De clip wordt 50 keer vertraagd getoond (2 beelden per seconde); de bewegingsvraag is ook op echte snelheid gesteld.
- Alleen de eerste 100 relatiescènes van de validatieset; de blinde testsets bleven dicht.

## Narekenen

| Wat | Waar (Drive `EmbodiedRL_B1/` en lokaal `runs/b3/qwen35/`) |
|---|---|
| v2 (beslissing) | `runs_b3/qwen35/b3_qwen35_4b_v2_1797508614_31ed8035/` |
| Eerste run, meting 2 | `runs_b3/qwen35/b3_qwen35_4b_1797496950_2c3fb3fb/vision.json` |
| Eerste run, meting 1 (foute prompt) | dezelfde map, `questions.json` en `answers_*.jsonl` |
| Diagnose | `runs_b3/qwen35/b3_qwen35_diagnose_1797504104_2d491f42/` en `configs/b3_qwen35_reference.json` |

Code: `src/embodied_rl/b3/qwen35.py`, `scripts/gate_b3_qwen35.py`, `scripts/diagnose_b3_qwen35.py`; configs `configs/gate_b3_qwen35.yaml` (eerste run) en `configs/gate_b3_qwen35_v2.yaml`.
