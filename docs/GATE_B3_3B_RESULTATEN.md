# B3.3b — vier formuleringen van dezelfde vraag

**17 december 2026 · gedraaid en geldig · de vooraf vastgelegde kandidaat P2 faalt · P3 slaagt voor alle grenzen**

Ontwerp en criteria: [GATE_B3_4_ONTWERP.md, sectie 5](GATE_B3_4_ONTWERP.md). Voorgeschiedenis: [B3.3](GATE_B3_3_RESULTATEN.md).

## Vraag

In B3.3 benoemde het onaangepaste Qwen3.5-4B de doelzone goed als je het rechtstreeks vroeg ("Which zone is directly below the red one?"). Met de robotzin ("Push the orange block into the zone directly below the red one.") lukte dat niet. B3.3b vraagt: vindt het model de zone wel met een korte beschrijving van de scène vóór de robotzin?

## Opzet

- **Model:** Qwen3.5-4B, revisie `851bf6e8`, transformers 5.27.0, flash-linear-attention, `use_kernels=False`. De 28 referentieprompts zijn exact.
- **Vragen:** validatiescènes `val_relation_00200` tot `00299`, nieuw ten opzichte van B3.3, met 2100 vragen per formulering:
  - 900 kleurvragen;
  - 800 bekende relaties;
  - 400 achtergehouden relaties.
- **Uitlezing en grenzen:** dezelfde als B3.3 v2. Officieel geldt `first_token`; alle paren ≥ 50%, zelfde clip ≥ 25%, en beter dan zonder video.

| | Formulering (relatievraag) |
|---|---|
| **P2** (vooraf vastgelegd) | *Three coloured zones lie above each other.* Push the orange block into the zone directly below the red one. Which zone is the target: … |
| P0 (robotzin, B3.3) | Push the orange block into the zone directly below the red one. Which zone is the target: … |
| P3 (zonder duw) | The target is the zone directly below the red one. Which zone is the target: … |
| P1 (directe vraag, B3.3) | Three coloured zones lie above each other. Which zone is directly below the red one: … |

Elke prompt eindigt op "bottom, middle or top? Answer with one word."

## Resultaat

| | Alles | Kleur | Relatie bekend | Relatie nieuw | Kleurparen | Relatieparen bekend | Relatieparen nieuw | Richtingsparen | Zelfde clip | Alle grenzen |
|---|---|---|---|---|---|---|---|---|---|---|
| **P2** scène + robotzin | 72,7% | **99,6%** | 53,9% | 50,0% | 99,1% | 7,0% | 4,2% | **0,0%** | 0,0% | ✗ |
| P0 robotzin | 66,8% | 78,1% | 57,0% | 60,8% | 59,7% | 14,0% | 20,2% | 17,7% | 1,0% | ✗ |
| **P3** zonder duw | **90,2%** | 95,4% | 86,8% | 85,2% | 90,9% | 68,5% | 74,8% | **94,0%** | **47,0%** | **✓** |
| P1 directe vraag | 93,6% | 99,9% | 88,0% | 90,8% | 99,8% | 71,5% | 81,0% | 86,3% | 58,3% | ✓ |

**P2 noemt bij relaties bijna altijd "middle":** 1169 van de 1200 relatievragen. De scènezin lost de kleurvragen op, maar de relaties vallen terug op het midden.

| P2, relatievragen | antwoord bottom | middle | top |
|---|---|---|---|
| juist: bottom | 0 | 300 | 0 |
| juist: middle | 0 | 600 | 0 |
| juist: top | 0 | 269 | 31 |

**Gepaarde verschillen per scène** (95%-interval, 10.000 bootstraps over 100 scènes):

| | P2 − P0 | P3 − P0 | P1 − P3 |
|---|---|---|---|
| Alles | +6,0 [+4,4; +7,6] | **+23,4** [+21,8; +25,0] | +3,4 [+2,0; +4,8] |
| Kleur | +21,4 [+19,0; +24,0] | +17,3 [+15,1; +19,7] | +4,4 [+3,2; +5,8] |
| Relatie bekend | −3,1 [−5,8; −0,5] | +29,8 [+27,3; +32,4] | +1,2 [−1,5; +4,0] |
| Relatie nieuw | −10,8 [−13,5; −8,0] | +24,5 [+21,0; +28,0] | +5,5 [+2,5; +8,5] |
| Richtingsparen | −17,7 [−22,7; −13,0] | **+76,3** [+71,3; +81,3] | −7,7 [−11,3; −4,3] |
| Zelfde clip | −1,0 [−2,7; 0,0] | **+46,0** [+39,0; +52,7] | +11,3 [+2,7; +20,3] |

Alle verschillen zijn in procentpunt.

**Herhaalbaarheid:** P0 en P1 geven op deze nieuwe scènes bijna dezelfde cijfers als B3.3 v2 op scènes 0–99. Bijvoorbeeld P0: alles 66,8% tegenover 65,5%, zelfde clip 1,0% tegenover 0,0%. P1: alles 93,6% tegenover 93,6%, zelfde clip 58,3% tegenover 59%.

**Andere uitlezing:** met `all_forms` veranderen 8 tot 46 antwoorden per formulering, maar geen enkel criterium.

## Wat dit zegt

- **De vooraf vastgelegde vraag krijgt "nee".** Een beschrijving van de scène vóór de robotzin maakt het onaangepaste model niet bruikbaar. Voor relaties is ze zelfs slechter dan de robotzin alleen.
- **De relatie zelf kent het model wél.** Laat je de duw weg, dan haalt dezelfde relatie in dezelfde woorden ("the zone directly below the red one") alle grenzen. Dat geldt ook voor de richtingsparen (94%) en voor alle vier de relatievragen van één clip (47%). Het verschil met de robotzin is groot: +76 procentpunt op de richtingsparen en +46 op zelfde clip.
- **Het struikelt dus over de vorm van de robotzin.** Die zin noemt twee dingen die te verplaatsen of te vinden zijn: het oranje blok en de gekleurde zone. Dat dit de oorzaak is, is een sterke aanwijzing en geen bewijs. Andere verschillen tussen P0 en P3 zijn het werkwoord, het onderwerp van de zin en de lengte.
- **De scènezin werkt anders dan verwacht.** Ze helpt bij kleur (+21 procentpunt), maar duwt elke relatie naar "middle". Toch reageren de kansen van P2 sterker op het beeld dan die van P0 (zie de aanvullende analyses). De lezing "de zone tussen de andere twee" is daarom geparkeerd. Een sterke voorkeur voor "middle" in de uitlezing is minstens even aannemelijk.

## Aanvullende analyses (exploratief)

Voorgesteld en uitgevoerd door Astra op 17 december, en onafhankelijk gereproduceerd met [analyze_b3_3b.py](../scripts/analyze_b3_3b.py). Uitvoer: `exploratory_analyses.json` in de run. De cijfers zijn identiek aan die van Astra. Deze analyses vervangen de officiële criteria niet.

### 1. Verschuiven de kansen met het beeld?

Neem dezelfde relatievraag over twee clips van één scène, met een verschillend juist antwoord. Een voorbeeld is "directly below the red one", waar het juiste antwoord de ene keer *middle* is en de andere keer *bottom*. Ook als het model twee keer hetzelfde antwoordt, kan je meten of het juiste antwoord kans wint waar het juist wordt. Er zijn 600 zulke paren per formulering.

| | Alle vier relaties juist (officieel) | Kans verschuift juist | 95%-interval | above / below | Zelfde clip, andere kleur |
|---|---|---|---|---|---|
| P0 robotzin | 1,0% | 74,8% | 71,7 – 77,8% | 78,3 / 71,3% | 78,8% |
| P2 scène + robotzin | 0,0% | **90,0%** | 88,2 – 91,8% | 97,3 / 82,7% | 95,3% |
| P3 zonder duw | 47,0% | 97,8% | 96,7 – 99,0% | 96,0 / 99,7% | 99,0% |
| P1 directe vraag | 58,3% | **100%** | 100 – 100% | 100 / 100% | 100% |

Met `all_forms` verandert dit weinig: P2 komt op 90,3%. **P2 reageert dus wél op het beeld**, sterker dan P0. Alleen haalt de uiteindelijke keuze het bijna nooit.

### 2. Twee constante correcties

Per formulering zijn twee constanten geschat op de log-kansen van "bottom" en "top", met "middle" als referentie. Dat gebeurde met maximale likelihood op de antwoorden van B3.3 v2 (scènes 0–99). De constanten zijn daarna ongewijzigd toegepast op B3.3b (scènes 200–299). Er is geen LoRA en geen training van het model.

| | P0 origineel | P0 gecorrigeerd | P1 origineel | P1 gecorrigeerd |
|---|---|---|---|---|
| Correctie bottom / top | | +0,20 / −0,91 | | +0,15 / −1,01 |
| Alle vragen | 66,8% | 74,9% | 93,6% | **99,3%** |
| Kleur | 78,1% | 88,4% | 99,9% | 100% |
| Relatie bekend | 57,0% | 63,4% | 88,0% | **98,4%** |
| Relatie nieuw | 60,8% | 67,5% | 90,8% | **99,5%** |
| Richtingsparen | 17,7% | 39,0% | 86,3% | **95,3%** |
| Alle vier relaties juist | 1,0% (3/300) | 9,7% (29/300) | 58,3% (175/300) | **95,0% (285/300)** |

De winst op "alle vier juist" bij P1, gepaard per scène, is +36,7 procentpunt [+31,3; +42,3]. Bij P0 is dat +8,7 [+5,3; +12,3].

Beide formuleringen krijgen een duidelijke correctie tegen "top". Dat past bij de opwaartse voorkeur die al in B3.3 zichtbaar was.

**Voorbehoud:** de correctie gebruikt gelabelde vragen uit een andere validatieset, met ook de achtergehouden relaties. Dit is een diagnose van de uitlezing, geen zero-shotmeting en geen bewijs van generalisatie.

### Wat dit toevoegt

- Qwen3.5-4B bevat de informatie om deze visuele relaties bijna perfect te onderscheiden. Bij de directe vraag zit de fout grotendeels in een constante voorkeur in de uitlezing.
- Daarmee wordt de kernvraag van het project scherper: **kan een motorische uitgang toegang krijgen tot kennis die al in het model zit, ook als de opdracht als echte robotinstructie geformuleerd is?**

## Gevolgen voor B3.4

- De policy van B3.4 krijgt de robotzin (P0), precies de vorm waarop het onaangepaste model faalt. De motor-LoRA moet dus leren wat P3 zonder training al kan. De benoemloss op de robotzin wordt daarmee belangrijker. Ze blijft wel een hulpsignaal: een foute benoeming bewijst geen verkeerd begrip.
- Een P3-achtige herschrijving van de opdracht zou de structuur van de zin voorkauwen. Als controle kan dat; als oplossing hoort het model de robotzin zelf te begrijpen.
- **Astra's beslissing** (17 december):
  - de training van B3.4-1 blijft ongewijzigd: P0, μ = 0,2, dezelfde 152 vragen, 300 updates en dezelfde criteria;
  - wel evalueren we bij update 0 en op het eindcheckpoint dezelfde policy ook onder P1 en P3, op de 104 kleur- en relatievragen, met en zonder LoRA. Dat is diagnostisch; de beslissing blijft op P0;
  - P3 is geen voorkauwen, zolang de herschrijving de zone niet zelf invult;
  - geen aparte promptproef nu. Die komt er pas als B3.4-1 op benoeming vastloopt.

## Kosten en bestanden

- 43 minuten op een L4, ±2 CU, en de job was geldig. De browser verloor tijdens de run de verbinding; de run liep door en werd volledig naar Drive gekopieerd.
- **Run** `b3_3b_1797522738_c8e85cfd` (lokaal in `runs/b3/qwen35/`, niet in git):
  - `questions.json`: scores, verwarringsmatrices, gebruikte implementatie;
  - `answers_{scene_instruction,instruction,target,direct}.jsonl`: elke vraag met de kansen, met en zonder video.
- De gepaarde verschillen zijn achteraf uit die bestanden berekend, met `paired_difference` uit `embodied_rl.b3.scores`.
  - `exploratory_analyses.json`: de twee aanvullende analyses ([analyze_b3_3b.py](../scripts/analyze_b3_3b.py)).

## Gecontroleerd

- Alle cijfers in dit document zijn automatisch nagekeken tegen `questions.json`, de antwoordbestanden en de berekende gepaarde verschillen.
- **Niet gecontroleerd:** waarom de robotzin faalt. Dat vraagt een gerichte proef. Een mogelijkheid is P0 zonder "the orange block", of P3 met het werkwoord "push".
