# Gate B2-Performance: resultaten

Benchmark `b2_performance_l4_1797436588_875bf8ca`, 16 december 2026, Colab L4, 484 s in de runner (ongeveer 0,4 CU).
Rapport: `runs/b2/benchmark/` (lokaal, niet in git). Broncode: archief `f4f3069f…`. Regels: `GATE_B2_IMPLEMENTATIEPLAN.md`, sectie 9.2.
Een eerdere poging stopte na 38 s door een fout in de test, zonder metingen.

## Uitkomst

**Gekozen volgens de vooraf vastgelegde regels: P4 met microbatch 8 × 2** (`shared_visual_prefix: true`). De benchmark is geldig: de twee P0-metingen
verschillen 0,1 %.

| Variant | s per update | Voorzichtige tijdwinst | GPU-geheugen vrij | Oordeel |
|---|---|---|---|---|
| P0 code van Scale, 4 × 4 | 1,443 en 1,442 | – | 48 % | referentie |
| P1 gebundelde uitlezing, 4 × 4 | 1,433 | +0,6 % | 48 % | bruikbaar |
| P2 8 × 2 | 1,491 | −3,4 % | 30 % | trager |
| P3 16 × 1 | – | – | – | geheugentekort |
| P4 4 × 4 | 0,965 | +33,1 % | 56 % | afgekeurd: gradiëntverschil |
| **P4 8 × 2** | **0,859** | **+40,4 %** | **45 %** | **gekozen** |
| P4 16 × 1 | 0,843 | +41,6 % | 24 % | afgekeurd: regressieverschil |

Voor een run zoals B2.2-Scale scheelt dat naar schatting 876 s, ongeveer 0,67 CU of 22 % van de hele run. De rest van de tijd gaat naar installatie,
evaluatie en controles. Voor B3 moeten we opnieuw meten, want daar is het aantal opdrachten per video anders.

## Numerieke controle op de Scale-gewichten

Elke variant tegenover één beslissing per keer, over 64 beslissingen. Toegestaan is 1,5 keer de afwijking van P0 zelf.

| Variant | Regressie p95 | Regressie max | Gradiënt, slechtste update | Cosinusafstand |
|---|---|---|---|---|
| P0 | 1,33 mm | 2,13 mm | 14,3 % | 0,0061 |
| P2 | 1,13 mm | 1,65 mm | 13,9 % | 0,0033 |
| P4 4 × 4 | 1,42 mm | 1,92 mm | **29,5 %** | 0,0074 |
| P4 8 × 2 | 1,43 mm | 2,91 mm | 12,7 % | 0,0042 |
| P4 16 × 1 | 1,40 mm | **4,22 mm** | 15,5 % | 0,0032 |
| *Toegestaan* | *1,99 mm* | *3,20 mm* | *21,4 %* | *0,0091* |

- **Isolatie:** een ander doel of een andere video verandert de uitkomst met exact 0.
- **De vaste grenzen (0,6 mm en 2 %) waren te streng.** Ook de gewone training van P0 haalt ze niet. Alleen de verruiming tot 1,5 keer P0 maakt de keuze mogelijk.
- **De marge van P4 8 × 2 is klein:** het maximum is 2,91 mm, bij een grens van 3,20 mm. De twee andere P4-varianten vallen elk op één uiterste waarde
  af. Met 64 beslissingen speelt toeval daarin mee. De typische afwijking (p95) van P4 ligt dicht bij die van P0.
- De officiële evaluatie blijft op batchgrootte 1 en zonder gedeelde video.

## Belangrijke bevinding: dezelfde seed geeft niet dezelfde run

Twee identieke P0-runs lopen snel uit elkaar:

| Update | Verschil in loss | Verschil in gradiëntnorm |
|---|---|---|
| 1 | 0,0000 | 0,02 % |
| 2 | 0,0002 | 0,8 % |
| 3 | 0,0089 | 98 % |
| 24 | 0,128 | 15 % |

Na 25 updates is het verschil tussen de gewichten 1,2 tot 1,3 keer zo groot als de afstand die het model in die updates leerde. P1, P2 en P4
wijken ongeveer evenveel af (1,1 tot 1,5 keer).

**Waarschijnlijke oorzaak.** Alle varianten gebruikten de kernel `efficient_attention`. Volgens de
[PyTorch-documentatie](https://docs.pytorch.org/docs/2.15/notes/randomness.html) is de backward pass daarvan niet deterministisch. Het patroon past
daarbij: de eerste loss is gelijk, de eerste gradiënt niet. Getest is dit niet.

**Gevolgen:**
- Dit zijn de eerste updates, tijdens de warmup. Over verschillen in de eindscore zegt dit nog niets.
- Een herhaling met dezelfde seed is een nieuwe trekking. Verschillen tussen runs bevatten dus ook dit toeval.
- De vergelijking taal tegen verwisselde taal moet de spreiding tussen runs tonen. Drie seeds per variant kan te weinig zijn voor een klein verschil.
- `torch.use_deterministic_algorithms(True)` kan runs herhaalbaar maken. Het verkleint de gevoeligheid zelf niet, en de kosten in tijd zijn niet gemeten.

## Besluit

1. B3 gebruikt microbatch 8 × 2 met gedeelde video. Alle zes runs krijgen dezelfde instelling.
2. Een volledige hash duurt 25,4 s, de controlesom 0,3 s. Tussentijdse checkpoints houden de controlesom; bij de start, het einde en het hervatten blijft de
   volledige hash. Een volledige hash bij elk van tien checkpoints zou ongeveer 0,19 CU per run kosten.
3. Test in de B3-pilot wat deterministische training kost.
4. Versies tijdens de meting: torch 2.14.1+cu130, transformers 5.24.1, Python 3.13.18. De Scale-run logde geen versies. B3 moet ze wel loggen.

## Vragen aan de reviewer

1. Is P4 8 × 2 aanvaardbaar, gezien de kleine marge op het maximum?
2. Moeten de zes runs deterministisch draaien, of is meer seeds de betere besteding?
3. Hoe schatten we de spreiding tussen runs vóór we het aantal seeds vastleggen?
