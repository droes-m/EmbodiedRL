# B3.4-1 — exploratieve overfit van de Qwen3.5-policy

**17 december 2026 · gedraaid en geldig · officieel FAIL (regressie) · technisch geslaagd voor de klassen-uitgang (Astra) · GO voor de volledige pilot ([ontwerp B3.4-2B](GATE_B3_4_2_ONTWERP.md))**

Ontwerp, criteria en besluit: [GATE_B3_4_ONTWERP.md](GATE_B3_4_ONTWERP.md), secties 3 en 9. Run `b3_4_overfit_1797528404_3195178d` (lokaal in `runs/b3/qwen35/`, niet in git).

## Vraag

Kan Qwen3.5-4B, met een motortoken, de motoruitgang van de pilot en een LoRA, 152 vragen over 16 trainingsclips uit het hoofd leren, met bottom, middle en top uit elkaar? De pilot gaf bottom en middle bijna altijd dezelfde duw.

## Opzet

- **Training:** de robotzin (P0), benoemloss μ = 0,2, seed 101 en 300 updates van 16 vragen, één vraag per microbatch (Astra's besluit). De leersnelheden zijn die van de pilot en de clipping is globaal op 1,0.
- **Officiële duw:** de regressie-uitgang. De 49 klassen worden ernaast gerapporteerd.
- **Evaluatie:** bij update 0, 100, 150, 200, 250 en 300, één vraag tegelijk.
- **Diagnostische formuleringen:** bij update 0 en 300 ook P1 en P3 op de 104 kleur- en relatievragen, met en zonder LoRA.

## Resultaat

| Update | Duwsucces regressie (officieel) | Duwsucces klassen | Benoeming (P0) | bottom–middle: mediaan verschil / zelfde duw | Zelfde klasse bottom–middle |
|---|---|---|---|---|---|
| 0 | 10,5% | 5,3% | 65,4% | 2,0 mm / 56% | 100% |
| 100 | 3,3% | 21,7% | 100% | 35,4 mm / 6% | 56% |
| 150 | 20,4% | 44,1% | 100% | 15,8 mm / 12% | 44% |
| 200 | 23,0% | 69,7% | 100% | 18,6 mm / 0% | 25% |
| 250 | 18,4% | 96,1% | 100% | 28,8 mm / 6% | 0% |
| **300** | **21,7%** | **100%** | **100%** | 23,2 mm / 19% | **0%** |

**Officieel:** niet geslaagd. Na 300 updates haalt de regressie geen enkele grens:
- duwsucces 21,7% (grens 90%);
- per zone 11 / 32 / 20% (grens 80%);
- 0 van de 16 clips volledig juist (grens 75%).

Haar duwen zijn wel identiek na herladen, ook één voor één (0,0 mm verschil).

**De andere checks zijn in orde:**
- de LoRA is getraind;
- de gewichten van het taalmodel zijn ongewijzigd;
- met de LoRA uit antwoordt het model exact als het origineel (grootste logitverschil 0,0).

**De klassen-uitgang slaagt wel voor alles waarvoor de regressie faalt:**
- 100% duwsucces, 100% per zone;
- 16 van de 16 clips volledig juist;
- bottom, middle en top krijgen nooit meer dezelfde klasse.

Die grenzen gelden officieel niet voor de klassen. De benoeming onder de robotzin staat vanaf update 100 op 100%.

## Waarom de regressie faalt

- **De duw moet precies zijn.** Het actieraster heeft stappen van 6 mm. Per vraag winnen 1 tot 5 rasterpunten, met een mediaan van 3, dus een venster van ongeveer ±9 mm. Het regressiedoel zelf ligt altijd in dat venster.
- **De regressie zit er gemiddeld 21,5 mm naast** (mediaan; gemiddeld 24,2 mm). Ze wijst wel de goede kant op: het verschil tussen bottom en middle is 23 mm, tegenover 2 mm bij de start. Maar ze is ruwweg drie keer te onnauwkeurig.
- **De afstandsloss stopte rond update 120 met dalen** (0,11 tot 0,22 per 30 updates). De klassenloss daalt nog steeds: van 3,81 naar 1,22, gemiddeld over 30 updates.

| Gemiddelde per 30 updates | 1–30 | 61–90 | 121–150 | 181–210 | 241–270 | 271–300 |
|---|---|---|---|---|---|---|
| Klassenloss | 3,81 | 3,58 | 2,97 | 2,11 | 1,48 | 1,22 |
| Afstandsloss | 0,37 | 0,31 | 0,12 | 0,11 | 0,15 | 0,11 |
| Benoemloss | 0,78 | 0,03 | 0,00 | 0,00 | 0,00 | 0,00 |

Dit is het patroon "klassen sterk, regressie zwak" uit de vooraf vastgelegde interpretatie. Het volgende onderzoek betreft dus de regressieloss en de motordecoder, niet de koppeling tussen taal en actie.

## De twee controles

**Gemeten in de run, alleen voor de regressie:** zonder opdracht −8,6 en met de omgekeerde beweging −21,7 procentpunt (grens 25). Bij een regressie op 21,7% zeggen die cijfers weinig.

**Voor de klassen-uitgang gereconstrueerd, zonder GPU** (Astra; hier exact gereproduceerd):

- **Omgekeerde beweging.** Elke trainingsclip heeft een tegenhanger met de omgekeerde beweging, dezelfde kleurindeling en dezelfde vragen. Die tegenhanger zit ook in de set. Haar voorspellingen staan dus al in de run. Gescoord tegen de juiste antwoorden van de oorspronkelijke clip:

  | Update | 0 | 100 | 150 | 200 | 250 | 300 |
  |---|---|---|---|---|---|---|
  | Klassen, normaal | 5,3% | 21,7% | 44,1% | 69,7% | 96,1% | **100%** |
  | Klassen, omgekeerde beweging | 5,3% | 18,4% | 7,2% | 4,6% | 0,0% | **0,0%** |

  Volgens Astra is het laatste beeld van zo'n clippaar byte-identiek; de zeven eerdere beelden verschillen. De policy gebruikt dus de beweging, niet alleen het eindbeeld. Ze kan de 16 bewegende clips wel uit het hoofd kennen; voor fysisch begrip zijn nieuwe scènes nodig.
- **Zonder opdracht.** Een policy zonder opdracht kiest per clip één duw. Ook als je per clip de duw kiest die de meeste vragen oplost, haal je hooguit 60 van de 152 (39,5%). Het verlies is dus minstens 60,5 procentpunt.

Beide controles slagen ruim. Vanaf nu meet elke run ze voor beide uitgangen en bewaart hij de ruwe voorspellingen.

## Andere formuleringen (Astra's diagnostiek)

Benoeming en duwsucces op de 104 kleur- en relatievragen, nooit onder deze formulering getraind:

| | Benoeming | Duw regressie | Duw klassen |
|---|---|---|---|
| P0 (getraind), update 300 | 100% | 22,1% | 100% |
| **P3** "The target is the zone directly below the red one.", met LoRA | 99,0% | 17,3% | **92,3%** |
| P3 zonder LoRA | 88,5% | 3,8% | 12,5% |
| **P1** directe vraag, met LoRA | 100% | 20,2% | **60,6%** |
| P1 zonder LoRA | 91,3% | 8,7% | 15,4% |
| P1 en P3 bij update 0 | 91,3% / 88,5% | 8,7% | 5,8% |

- **De motoruitgang werkt ook onder een formulering waarop ze niet getraind is.** Onder P3 haalt de klassen-uitgang 92%, onder P1 61%, tegenover 6% bij de start.
- **Zonder LoRA valt de duw terug** naar 12 à 15%. De motoruitgang steunt dus op wat de LoRA in de representatie veranderde, niet op het onaangepaste model.
- **Voorbehoud:** dit zijn 8 scènes die het model uit het hoofd leerde. P3 deelt de relatiewoorden met P0. Het is een eerste technische aanwijzing voor transfer, geen bewijs van generalisatie.
- **P1 per bewegingsrichting.** Bij *down* haalt de klassen-uitgang 44 van 52, bij *up* maar 19 van 52, terwijl P1 elke zone juist benoemt. P3 doet het in beide richtingen goed: 51 en 45 van 52. Een juiste benoeming garandeert dus geen juiste duw. Hoe opdracht en beweging samenkomen in het motortoken, hangt nog af van de formulering. Dat is een punt voor de onderzoeksagenda.
- **Volledige clips onder P3:** 10 van de 16 clips met alle kleur- en relatievragen juist; onder P1 zijn dat er 5.

## De motoruitgang zonder Qwen onderzocht (Astra)

Astra reconstrueerde de motoruitgang in fp32 uit `trainable.pt` en de bewaarde verborgen toestanden. Dat gaf alle 152 klassekeuzes identiek, en de regressie tot op 0,0003 mm. Zo kon ze andere uitlezingen proberen zonder het taalmodel opnieuw te laden. Hier gereproduceerd: de klassenduw ligt gemiddeld 3,69 mm van het regressiedoel, tegenover 24,2 mm voor de regressie. De overige cijfers zijn van Astra en niet herhaald.

| Motoruitgang | P0 (getraind) | P3 | P1 |
|---|---|---|---|
| Regressie (officieel) | 21,7% | 17,3% | 20,2% |
| Gewogen gemiddelde over de 49 klassen | 93,4% | 52,9% | 34,6% |
| Gewogen mediaan over de 49 klassen | 100% | 85,6% | 55,8% |
| **Beste klasse (argmax)** | **100%** | **92,3%** | **60,6%** |
| Nieuwe ridge-regressie op de motorlatent | 148/152 | 38/104 | 16/104 |
| Alleen de regressiekop 300 updates verder (lr 1e-3) | 66,4% | 39,4% | 21,2% |

- **De informatie voor een precieze duw zit in de representatie.** Een nieuwe lineaire regressie haalt 148 van de 152 op de trainingsset. Met telkens één scène buiten de fit is dat 49 van de 152, met weinig voorbeelden en veel dimensies.
- **Het afstandssignaal is niet te zwak.** Bij update 300 is de gradiënt van de gewogen afstandsloss op de motorlatent 2,8. Die van de klassenloss is 1,1. Het regressiegewicht verhogen heeft dus geen zin.
- **Astra's diagnose:** de gedeelde representatie verandert voortdurend tijdens de training, en de rechtstreekse regressiekop volgt dat moeilijk. Een classificatie past beter bij een taak met meerdere winnende, discrete duwen.

## Besluit (Astra, 17 december)

| Onderdeel | Beslissing |
|---|---|
| B3.4-1 volgens de oorspronkelijke criteria | **FAIL** (regressie) |
| Motorische koppeling via de 49 klassen | technisch geslaagd op de overfitset |
| Nieuwe regressietraining | voorlopig niet |
| Aparte GPU-run voor de controles | overbodig |
| **Volledige pilot B3.4-2B** (correcte benoeming) | **GO**, met de **beste klasse** als vooraf vastgelegde officiële duw. De regressie blijft als hulploss en als diagnostiek |

**Wat we nu mogen claimen:**

| Claim | Oordeel |
|---|---|
| Qwen3.5 kan deze 8 scènes motorisch uit het hoofd leren | aangetoond |
| De policy gebruikt de opdracht | aangetoond |
| De policy gebruikt de beweging in de video | aangetoond |
| Transfer naar nieuwe formuleringen op bekende scènes | aangetoond voor P3 en deels P1 |
| Generalisatie naar nieuwe scènes | onbekend |
| De voorkennis van het taalmodel veroorzaakt de transfer | onbekend |
| De benoemloss veroorzaakt de verbetering | onbekend |

De LoRA uitschakelen is geen causale controle voor de laatste twee claims. De motorkop is samen met een actieve LoRA getraind en krijgt zonder LoRA een andere representatie. Daarvoor blijven de varianten met correcte, ontbrekende en verwisselde benoeming nodig.

**Het motortoken bij langere runs**, vooraf vastgelegd:
- een RMS-verhouding boven 1,3 geeft een waarschuwing;
- boven 1,5 volgt een extra controle van de spreiding van de duwen, de gradiënten en de prestaties;
- de run stopt niet automatisch op de RMS alleen.

## Motortoken en clipping

| Gemiddelde per 30 updates | 1–30 | 121–150 | 271–300 |
|---|---|---|---|
| Gradiëntnorm motortoken | 13,9 | 36,2 | 11,4 |
| LoRA-gradiënt na clipping | 0,07 | 0,22 | 0,38 |
| Relatieve stap motortoken | 0,005 | 0,003 | 0,003 |
| RMS motortoken / tekst | 0,99 | 1,01 | 1,04 |

- **Het motortoken ontspoort niet.** Zijn stap blijft klein en zijn schaal stijgt traag maar gestaag, van 0,99 naar 1,04. Dat blijven we volgen.
- **De LoRA kreeg in het begin weinig ruimte**, maar meer naarmate de gradiënt van het motortoken daalde. De benoeming leerde ze toch binnen 100 updates.

## Kosten

- **Duur:** 56 minuten op een L4, ongeveer 2,6 CU.
- **Snelheid:** 8,8 s per update met microbatch 1. Een volledige run van 1500 updates zou op dit tempo ongeveer 3,7 uur duren.
- **Bewaard in de run:** elke voorspelling per evaluatie met logits en benoemingskansen, de verborgen toestanden, elke update en de getrainde parameters.

## Gecontroleerd

- Alle cijfers zijn automatisch nagekeken tegen `overfit.json`, `updates.jsonl`, de voorspellingen en de decisions van de overfitset.
- **Niet gecontroleerd:**
  - de controles voor de klassen-uitgang;
  - of de regressie met meer updates nog bijleert. De afstandsloss is vlak sinds update ±120.
