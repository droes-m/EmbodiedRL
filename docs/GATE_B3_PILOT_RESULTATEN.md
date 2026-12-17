# Gate B3 — resultaten van de taalpilot

**16 december 2026 · één seed, gewone taal, 1.500 updates · nagerekend door Astra (zie onderaan)**

## Besluit

**De pilot is geldig, maar niet geslaagd.** Het model leert de beweging en een deel van de plaats- en richtingswoorden. Kleurwoorden hebben geen meetbaar effect op de duw.
Toch haalt het geen enkel kwartet, ook niet via de sluiproute van de derde kleur (ontwerp, sectie 3). Volgende stap: B3.3 ([resultaten](GATE_B3_3_RESULTATEN.md): het ongewijzigde Qwen3.5-4B legt die koppeling wél bij een neutrale vraag). Geen langere run en geen nieuwe
architectuur vóór dat resultaat.

| Criterium (200 validatiescènes) | Resultaat | Grens | Geslaagd |
|---|---|---|---|
| Bekende kwartetten | 0 van 400 | ≥ 5 punten boven "kent alleen de volgorde" (17,5 %) | Nee |
| Twee kleuren × twee bewegingen | 0 van 400 | Idem (16,0 %) | Nee |
| Opdracht | −5,4 punten zonder opdracht [3,7; 7,1] | Interval boven nul | Ja |
| Beweging | −23,0 punten met de omgekeerde beweging [21,3; 24,8] | Interval boven nul | Ja |
| Nieuwe kwartetten | 0 van 800 | Alleen rapporteren | – |

Officieel succes per vraag: 25,7 % via de regressie en 23,9 % via de klassen. "Kent alleen de volgorde" haalt 46,4 %. De klassen doen het dus niet beter: dit is geen kwestie van een
onnauwkeurige uitgang.

## Verloop

Validatie op 100 scènes. De twee controles gebruiken 25 scènes, dus de opdrachtgevoeligheid is het verschil binnen die 25.

| Update | Succes training | Succes validatie | Controlescènes | Zonder opdracht | **Effect opdracht** | Andere beweging |
|---|---|---|---|---|---|---|
| 150 | 6,2 % | 8,0 % | 4,6 % | 4,6 % | 0,0 | 4,6 % |
| 300 | 6,9 % | 6,3 % | 5,9 % | 8,6 % | −2,7 | 4,9 % |
| 600 | 20,9 % | 20,6 % | 19,1 % | 19,9 % | −0,7 | 0,6 % |
| 900 | 20,9 % | 19,2 % | 18,5 % | 17,3 % | +1,1 | 0,0 % |
| 1.200 | 25,0 % | 20,3 % | 21,3 % | 21,5 % | −0,1 | 0,0 % |
| 1.500 | 25,5 % | 22,8 % | 24,4 % | 18,4 % | **+6,0** | 0,0 % |

Bekende en nieuwe kwartetten, vier vragen over één clip en de gezamenlijke kleur-bewegingsscore zijn op elk punt 0 %.

## Wanneer verandert de opdracht de duw?

We vergelijken vragen over exact dezelfde clip waarin één woord verschilt. Hoeveel millimeter verschuift de duw?

| Update | Kleurwoord | Plaatswoord | "boven" of "onder" | Kleur in een relatie | Spreiding per clip (mediaan) |
|---|---|---|---|---|---|
| 600 | 0,8 | 1,5 | 0,8 | 0,6 | 4,1 |
| 900 | 0,5 | 1,7 | 0,7 | 0,3 | 3,4 |
| 1.200 | 0,7 | 13,4 | 16,8 | 0,6 | 24,2 |
| 1.500 | **0,9** | **20,9** | **29,1** | **0,7** | 35,5 |

- **De omslag ligt tussen update 900 en 1.200.** Bij 1.500 schuift de duw bij "boven" tegenover "onder" in 100 % van de gevallen de juiste kant op, en bij plaatswoorden in 80 %.
- **Vooral "top" en "above" werken.** "Bottom", "middle" en elke kleurvraag geven bijna dezelfde duw.
- **Een ander kleurwoord verschuift de duw minder dan 1 mm,** even vaak de juiste als de verkeerde kant op (50 %). De trainingsscènes geven hetzelfde beeld.

## Juiste zone: de eerlijke ondergrens is 40 %

Altijd naar de middelste zone duwen geeft 40 % "juiste zone", want de antwoorden zijn verdeeld als 30/40/30. Per vraagtype verschilt die ondergrens:

| Vraagtype | Altijd het midden | Model bij 1.500 |
|---|---|---|
| Kleur | 33,3 % | 33,4 % |
| Plaats | 33,3 % | **48,6 %** |
| Relatie | **50,0 %** | 47,5 % |
| Alles | 40,0 % | 43,6 % |

**Rechtzetting.** Tijdens de run noemde ik de stijging bij relaties van 37 naar 45 % vooruitgang tegenover 33 %. Dat was de verkeerde ondergrens: 50 % haal je al met altijd het midden, of met
alleen op "boven" en "onder" letten. Alleen plaatsvragen zitten duidelijk boven hun ondergrens.

## Waarom geen langere run?

- De vooraf gekozen regel vraagt een stijging van minstens 5 punten in de bekende kwartetten tussen update 900 en 1.500. Die stijging is 0.
- Het succes per vraag steeg wel, met 3,5 punten [0,7; 6,4]. Volgens Astra komt die winst vooral van plaatsvragen: +7,3 punten [3,9; 10,7], tegenover
  kleur +0,8 [−1,6; 3,1] en relatie +2,8 [−1,1; 6,7]. Plaats- en richtingswoorden kwamen pas op gang toen de leersnelheid al laag was.
- Voor kleur is er geen begin van leren zichtbaar. Dat is een reden om er nu geen CU aan te besteden, geen bewijs van een grens: met één seed en 1.500
  updates is niet uitgesloten dat een langere training kleur toch leert.
- Een visueel meetmodel haalde uit dezelfde kenmerken wel 100 % van de kleurvolgordes. De informatie is dus aanwezig, maar het geheel koppelt ze niet aan
  het kleurwoord. Waar dat misloopt, is niet bekend: in de projector, de aandacht van Qwen, het leersignaal, de optimalisatie of de uitgang.

Een kleine proef vooraf met een willekeurig transformermodel gaf hetzelfde patroon: plaats wel, kleur niet (`GATE_B3_ONTWERP.md`, sectie 13.4).

## Overige metingen

| Meting | Resultaat |
|---|---|
| Controle 1 | Geslaagd volgens de vooraf gekozen regel: 32 van 32 via de klassen na 175 updates. De regressie haalde toen 7 en na 200 updates 12 van 32. Een kleine set uit het hoofd leren bewijst dus niet dat kleur begrepen wordt |
| LoRA uit | 1,1 punt verlies [−0,1; 2,3]. In B2.2-Scale was dat 22,4 punten |
| Achtergehouden combinaties | Even slecht als getrainde (20,8–22,5 % tegenover 18,0–28,0 %). Het model gebruikt de kleur niet, dus dit zegt niets over generaliseren |
| Gedeelde video tegenover één vraag | Hooguit 2,5 mm verschil, andere duw in 7,1 % |
| Twee keer 20 updates | Exact gelijk, ook zonder deterministische instelling. Die instelling kost geen tijd |
| Duur | 4.510 s, ongeveer 3,4 CU. De evaluatie duurde langer (2.002 s) dan de training (1.563 s) |

## Beperkingen

- Eén seed. De resultaten zeggen niets over de spreiding tussen trainingen.
- De omslag is alleen op 300 updates nauwkeurig bekend.
- In de validatie hangt de derde kleur samen met de draairichting van het blok (sectie 10 van het ontwerp).
- Dat kleur niet werkt, is gemeten. Waaróm de koppeling niet ontstaat, is nog een hypothese.

## Onafhankelijke controle door Astra

Astra herhaalde de analyse en de officiële verificatie: dezelfde cijfers, `valid: true`. Een extra tegenproef verwisselt op dezelfde clip alleen het
woord en vergelijkt het taaksucces met de juiste en de verwisselde opdracht (10.000 bootstrapsteekproeven over scènes):

| Verwisseld woord | Winst van de juiste opdracht | 95 %-interval |
|---|---|---|
| Kleur | +0,4 punten | [−0,1; +0,9] |
| Kleur in een relatie | 0,0 punten | [−0,5; +0,4] |
| Plaats | **+11,7 punten** | [+8,8; +14,6] |

Een ander kleurwoord verandert bij 15,1 % van de kleurparen wel de gekozen duwklasse, maar zonder dat de duw er beter van wordt.

## Narekenen

De voorspellingen staan in `runs/b3/pilot_attempt2/` (niet in Git) en op Drive onder `runs_b3/pilot/b3_pilot_natural_s101_1797449630_c2aef4b4/`.

```bash
python scripts/gate_b3_train.py verify --config configs/gate_b3_pilot.yaml --run-dir <run>   # officiële scores
python scripts/analyze_b3_pilot.py <run>                                                     # verloop en effect per woord
```
