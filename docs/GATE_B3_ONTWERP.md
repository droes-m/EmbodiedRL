# Gate B3: variabele doelen en samengestelde instructies

**Status:** vijfde versie, 16 december 2026. Astra beoordeelde de trainer en de evaluatie (CONDITIONAL GO) en het bouwen van de Colab-job (GO). De vier
P0-punten zijn verwerkt en de Colab-job is gebouwd (sectie 13). De eerste poging op de L4 stopte bij Controle 1 door een fout in de controle zelf
(sectie 13.5). De tweede poging liep volledig: geldig, maar niet geslaagd. Zie `GATE_B3_PILOT_RESULTATEN.md`.

## 1. Vraag

> Kan een voorgetraind taalmodel de bestaande betekenis van woorden gebruiken om nieuwe combinaties van instructies om te zetten in juiste
> acties, met minder training dan hetzelfde model waarin de woorden een andere betekenis krijgen?

B2.2-Scale kon dat niet beantwoorden: een vaste verschuiving per doelwoord haalde daar 72,0 %, tegenover 73,4 % voor het model.

## 2. Taak

Een oranje blok beweegt over een tafel. De robot kiest één zijdelingse offset (−144 tot 144 mm) en duwt recht vooruit. Het blok moet de
lijn kruisen in de gevraagde zone.

| Onderdeel | Keuze | Reden |
|---|---|---|
| Zones | 3 per scène, elk 40 mm breed | Meer dan twee doelen |
| Kleuren | 3 uit 6: groen, paars, zwart, rood, bruin, grijs | Drie kleuren in totaal zijn te weinig, zie 4.3 |
| Plaats en kleur | Willekeurig per scène, minstens 8 mm tussen de zones | Geen vast verband tussen woord en actie |
| Clips | Paren met tegengestelde beweging en exact hetzelfde laatste beeld | Beweging blijft noodzakelijk |
| Duwer en blok | Straal 45 mm, blok 95 × 60 mm, snelheid 0,10–0,24 m/s | Gemiddeld 3 juiste acties per doel |

Er zijn twee soorten scènes:

- **Afleiderscènes**, met twee of drie bereikbare zones. Voor kleur- en plaatsvragen.
- **Relatiescènes**, met drie bereikbare zones. Voor relatievragen, en ook voor kleur en plaats. 91 % van de gesimuleerde scènes is hiervoor bruikbaar.

## 3. Instructies

| Type | Voorbeeld | Wat het model moet doen |
|---|---|---|
| Kleur | "the purple zone" | Kleur in het beeld zoeken |
| Plaats | "the middle zone" | Zones ordenen |
| Relatie | "the zone directly above the green one" | Kleur zoeken en één plaats opschuiven |

**Het relatiekwartet.** Dezelfde fysieke scène wordt in drie kleurverdelingen getoond. De genoemde kleur ligt dan eens in het midden, eens onderaan
en eens bovenaan:

| Genoemde zone ligt | Opdracht | Juiste zone |
|---|---|---|
| in het midden | erboven | bovenste |
| in het midden | eronder | onderste |
| onderaan | erboven | middelste |
| bovenaan | eronder | middelste |

Een kwartet telt alleen als alle vier de duwen slagen. Wie de richting negeert, of telkens van dezelfde zoneplaats vertrekt, haalt 0 %.

**Rechtzetting (Astra, nagerekend):** een kwartet bewijst op zich niet dat het kleurwoord gebruikt wordt. Elke validatiescène toont groen, paars en
één derde kleur, en de bekende kwartetten gaan altijd over die derde kleur. Wie steeds van die kleur vertrekt en alleen "boven" of "onder" leest, haalt
100 % op de bekende kwartetten. Daarom tellen nu ook andere groepen mee (sectie 13.1).

## 4. Wat de metingen laten zien

`scripts/prototype_b3_task.py`: 1.200 trainings- en 400 validatiescènes. Elke sluiproute mist alleen de genoemde informatie. De motorbaseline
kent de toestand van het blok en de zone exact, maar niet de demping. Het is een referentie, geen bovengrens.

### 4.1 Kleur- en plaatsvragen

| Wie beslist | Succes | Juiste zone |
|---|---|---|
| Juiste zone, met geleerde duw | **90,9 %** | 97,6 % |
| Negeert de beweging | 50,0 % | 50,0 % |
| Negeert de instructie | 45,4 % | 45,4 % |
| Kent alleen het plaatswoord | 45,0 % | 88,2 % |
| Kent alleen het kleurwoord | 22,1 % | 45,2 % |

### 4.2 Relatievragen

In de eerste versie van dit ontwerp was het richtingswoord bijna overbodig. Astra vond die sluiproute en dit prototype bevestigt ze: in
afleiderscènes kies je zonder "above" of "below" in **89,6 %** van de gevallen toch de juiste zone (82,9 % succes). In relatiescènes verdwijnt dat:

| Wie beslist | Succes per vraag | Beide richtingen | **Volledig kwartet** |
|---|---|---|---|
| Juiste zone, met geleerde duw | 90,8 % | 73,2 % | **71,6 %** |
| Negeert de richting | 69,9 % | 0 % | **0 %** |
| Negeert de genoemde kleur | 43,4 % | **73,2 %** | **0 %** |
| Negeert de instructie | 47,9 % | 0 % | **0 %** |
| Kent de volgorde, niet de exacte plaatsen | 48,2 % | 32,3 % | 23,7 % |
| Negeert de beweging | 50,0 % | 50,0 % | 50,0 % |

**Afwijking van Astra's voorstel.** Alleen beide richtingen op dezelfde video volstaat niet als hoofdmaat. Wie de kleur negeert en bij "above" altijd
de bovenste zone kiest, scoort daar even hoog als wie alles begrijpt. Daarom is het volledige kwartet de hoofdmaat.

### 4.3 Hoeveel kleuren en welke combinaties achterhouden?

Als "above purple" ontbreekt in de training, komt paars daar alleen met "below" voor. Een model kan die koppeling leren en om die reden falen.
`scripts/prototype_b3_split.py` test dat met een klein, niet-voorgetraind model met perfecte waarneming (10 seeds). De getrainde combinaties haalt
het overal op 100 %.

| Kleuren in totaal | Nieuwe combinatie, genoemde zone in het midden | Genoemde zone aan de rand |
|---|---|---|
| 3 | 2 % | 24 % |
| 4 | 28 % | 62 % |
| 5 | 40 % | 88 % |
| **6** | **66 %** | **87 %** |

Dit geldt als twee kleuren elk één richting missen, zoals Astra voorstelt. Eén kleur volledig achterhouden is slechter: hoogstens 1 % in het midden.

- Met drie kleuren leert de trainingsset zelf een verkeerde koppeling aan. Een slechte score zegt dan weinig over taalbegrip.
- Met zes kleuren is de nieuwe combinatie leerbaar, maar niet vanzelf. Er blijft dus ruimte om een voordeel van taal te zien.
- Het kleine model is niet Qwen. Dit zegt iets over de trainingsset, niet over de verwachte score.

## 5. Train- en testopzet

- **Achtergehouden:** "above purple" en "below green". De andere tien relaties worden getraind. Deze keuze geldt voor alle zes runs.
- **Nieuwe combinaties meten:** kwartetten waarin paars of groen de genoemde kleur is. Elk kwartet bevat twee nieuwe en twee getrainde vragen.
  Drie kleurverdelingen per scène volstaan voor beide kleuren.
- **Bekende combinaties meten:** dezelfde kwartetten met de vier andere kleuren.
- **Formuleringen:** 6–8 per type voor kleur en plaats, 8–12 voor relaties. Voor evaluatie 3–4 en 4–6 nieuwe.
- **Taalcontrasten:** telkens één verandering: alleen het synoniem, alleen het werkwoord, alleen de naam van het blok, alleen de zinsbouw, en alles samen.

| Maat | Rol |
|---|---|
| Kwartet volledig geslaagd, nieuwe combinaties | **Primair** |
| Juiste zone in alle vier de vragen, nieuwe combinaties | Secundair: begrijpen los van nauwkeurig duwen |
| Kwartet volledig geslaagd, bekende combinaties | Secundair |
| Succes per vraag, per instructietype | Secundair |
| Twee kleuren × twee bewegingen met hetzelfde richtingswoord, alleen getrainde relaties | **Verplicht om na de pilot door te gaan** |
| Alle vier de relatievragen over dezelfde clip | Secundair |
| Richtingsgewoonte bij groen en paars, afstand tot de juiste zone in mm | Diagnose |

Bootstrap over fysieke scènes, want kleurverdelingen en opdrachten van dezelfde scène hangen samen. Rapporteer de drie seeds ook apart.

| Fase | Trainingsscènes | Validatiescènes |
|---|---|---|
| Visuele gate | 500–1.000 | 200–400 |
| Pilot | 1.000–1.500 | 400 relatiescènes, plus afleiderscènes |
| Zes runs | 2.000–4.000 | 800–1.200, definitief na de pilot |

## 6. Taal tegen verwisselde taal

| Variant | Opdracht voor "boven groen" | Wanneer |
|---|---|---|
| A: gewone taal | "the zone directly above the green one" | 3 seeds |
| B: verwisselde taal | "the zone directly below the purple one" | 3 seeds |
| C: neutrale woorden | Dezelfde zin met woorden zonder kleur- of plaatsbetekenis | 3 seeds, alleen als A beter is dan B |

- **B** gebruikt een vaste verwisseling van de zes kleuren, de drie plaatswoorden en de richtingen. Ook synoniemen zoals "over" en "under" wisselen
  mee. Al deze woorden zijn voor Qwen één token, dus de zinnen blijven even lang.
- Groen wisselt met paars, en boven met onder. Daardoor ontbreken in A en B exact dezelfde twee zinnen in de training: "above the purple" en
  "below the green". Een verschil tussen A en B kan dus niet komen doordat een andere zin ontbreekt.
- Scènes, acties, volgorde, updates en de achtergehouden betekenissen zijn gelijk voor A en B.
- **Beperking:** A kan ook winnen doordat de oude woordbetekenis in B stoort. Alleen C kan aantonen dat de betekenis zelf helpt. C vervangt de codes
  "R1 K2", omdat die ook de zinsbouw en lengte veranderen.
- **Leercurves:** evalueer op vooraf vastgelegde tussenpunten. Beide varianten kunnen gelijk eindigen, terwijl gewone taal sneller leert.

Vaste controles in elk rapport: instructie weggelaten of verwisseld, video van een andere scène, video met de omgekeerde beweging, en LoRA uit. De
omgekeerde beweging vervangt het herhaalde laatste beeld uit de vorige versie: beide clips van een scène eindigen in hetzelfde beeld, dus alleen de
beweging verschilt. Een stilstaande video komt in de training nooit voor en zou ook daarom slechter kunnen scoren.

| Claim | Vergelijking |
|---|---|
| Het model combineert kleur en richting | Kwartetten |
| Woordbetekenis helpt | A tegen B, en daarna A tegen C |
| Een groot taalmodel is nodig | Klein model op dezelfde V-JEPA-kenmerken, met kleur en richting als invoer |
| De policy is praktisch bruikbaar | Sterke RGB-baselines |

## 7. Visuele gate, vóór elke policytraining

In de validatieset liggen in **54 % van de relatiescènes** (afleiderscènes: 33 %) twee zones in dezelfde cel van het huidige 6 × 6-raster. Op een
12 × 12-raster gebeurt dat nooit. De hoofdmaat gebruikt relatiescènes, dus deze gate weegt zwaarder dan eerst gedacht. Of V-JEPA ze dan nog onderscheidt, moeten we meten.
We testen van goedkoop naar duur en nemen de eerste die slaagt:

1. huidig raster, 4 × 6 × 6: 144 tokens;
2. plus een vaste verticale strook van het laatste tijdstip, 12 × 3: 180 tokens;
3. dezelfde strook op 24 × 3: 216 tokens;
4. plus het volledige laatste tijdstip op 12 × 12: 288 tokens.

De strook volgt uit de vaste camera en gebruikt geen informatie over de doelen.

| Controle | Grens |
|---|---|
| Kleurvolgorde van alle drie de zones juist | ≥ 95 % van de scènes |
| Idem, met twee zones in dezelfde 6 × 6-cel | ≥ 90 % |
| Fout op het midden van een zone | gemiddeld ≤ 8 mm, 95e percentiel ≤ 16 mm |
| Bewegingsrichting uit de volledige clip | ≥ 95 % |
| Bewegingsrichting uit alleen het laatste beeld | rond 50 % |

Voor 180 tokens of meer zijn aanpassingen nodig aan de projector en de positie-embeddings (sectie 12).

## 8. Volgorde

1. ✔ Pipelinebenchmark op de L4: gedeelde video met microbatch 8 × 2, 40 % minder tijd per update (`GATE_B2_PERFORMANCE_RESULTATEN.md`).
2. ✔ Datagenerator met tests. Eén kleurentabel voor labels én beelden, en een bytecontrole van het laatste beeld bij alle clipparen (sectie 10).
3. ✔ Visuele gate. Alle rasters halen de grenzen; gekozen is de strook van 12 × 3 (sectie 11).
4. ✔ Trainer, evaluatie en Colab-job (secties 12 en 13).
5. Controle 1 en daarna de pilot met gewone taal, één seed, met de huidige B2.2-instellingen. De criteria staan in sectie 13.3.
6. Drempels, aantallen en analyse registreren. Daarna de zes runs.

Een relatiescène krijgt tot tien opdrachten per video. De gedeelde videoverwerking (P4) wordt daardoor belangrijker. Nieuwe blinde testsets krijgen
eigen seeds en blijven gesloten.

## 9. Beperkingen

- Alles is simulatie met één duw per beslissing. Multistep-besturing volgt later.
- Zelfs met de juiste zone slaagt maar 71,6 % van de kwartetten, omdat alle vier de duwen raak moeten zijn. Daarom rapporteren we ook de juiste zone.
- De middelste zone wordt in afleiderscènes het vaakst gevraagd (45 %). De generator moet dat gelijk verdelen of apart rapporteren.
- Elke meting gebruikt één trekking met vaste seeds. Alleen 4.3 heeft tien seeds.
- Twee trainingen met dezelfde seed zijn op de L4 niet gelijk. Drie seeds per variant kan te weinig zijn voor een klein verschil. Leg het aantal
  pas vast als de spreiding tussen runs bekend is.

## 10. Datagenerator en pilotset

Configuratie: `configs/gate_b3.yaml`. Code: `src/embodied_rl/b3/`. Dataset `d69d94dc2556`, lokaal in `data/b3/` (212 MB, niet in git).

```bash
python scripts/gate_b3.py collect --split train val   # ongeveer 75 s
python scripts/gate_b3.py audit --split train val
python scripts/gate_b3.py examples                    # runs/b3/examples.png
```

| | Training | Validatie |
|---|---|---|
| Relatiescènes | 1.000 | 400 |
| Afleiderscènes | 500 | 200 |
| Kleurverdelingen per relatiescène | 1 | 3 |
| Clips | 3.000 | 2.800 |
| Vragen over kleur, plaats, relatie (per clippaar) | 4.103, 4.103, 3.662 | 4.047, 4.047, 4.988 |
| Kwartetten, nieuwe en bekende combinaties (× 2 bewegingen) | – | 800 en 400 |

**Keuzes**

- De dataset bewaart de betekenis van een vraag, niet de zin. A en B gebruiken dus dezelfde clips en dezelfde V-JEPA-kenmerken.
- Een scène hangt alleen af van de seed, het type en het nummer. Een grotere trainingsset begint daarom met precies dezelfde scènes.
- Elke relatiescène in de validatie toont groen, paars en één andere kleur. Ze levert twee nieuwe kwartetten en één bekend kwartet per beweging.
- De vragen die in de training ontbreken, staan ook niet in de trainingsbestanden. Een fout in de trainer kan ze dus niet alsnog gebruiken.
- De V-JEPA-stap van B1 leest deze bestanden. Geef ze `encoder_config(cfg)` mee, want B1 kent de B3-instellingen niet. De B3-trainer gebruikt
  ze niet: hij heeft een eigen stap die ook de strook bewaart (sectie 12).
- De blinde testset heeft een eigen seed. De generator weigert ze te maken zonder `--open-blind-split`. Ze is nog niet gemaakt.
- Groen, paars en grijs zijn iets donkerder dan in het prototype, omdat paars in beeld eerder magenta was.

**Controle op de bestanden.** Geen fouten: alle clipparen eindigen in hetzelfde beeld, de kleur in beeld klopt met het label, elke vraag is oplosbaar,
alle kwartetten zijn volledig, en training en validatie delen geen scènes. De tests beschadigen een dataset bewust en controleren dat de audit dat ziet.

**De metingen uit sectie 4, opnieuw met nieuwe seeds**

| Wie beslist | Prototype | Pilotset |
|---|---|---|
| Kwartet, juiste zone met geleerde duw | 71,6 % | **72,5 %** |
| Kwartet, negeert richting, kleur of instructie | 0 % | **0 %** |
| Kwartet, kent de volgorde maar niet de exacte plaatsen | 23,7 % | 18,2 % |
| Kwartet, negeert de beweging | 50,0 % | 50,0 % |
| Kleur en plaats in afleiderscènes, juiste zone met geleerde duw | 90,9 % | 92,2 % |

De pilot gebruikt geen vaste 23,7 % meer. De evaluatie berekent dezelfde maatstaf opnieuw op de 200 officiële scènes (17,5 %) en vergelijkt per scène.

**Aandachtspunten**

- De middelste zone is het antwoord op de helft van de relatievragen. Dat volgt uit het kwartet. In afleiderscènes is ze het antwoord op 45 % van de
  validatievragen. Rapporteer het succes per zone apart.
- Afleiderscènes hebben minstens twee bereikbare zones. Bij 103 van de 500 in de training en 47 van de 200 in de validatie zijn ze alle drie bereikbaar,
  dus die krijgen ook relatievragen.
- In de validatie hangt de derde kleur samen met de draairichting van het blok: zwart draait altijd negatief, rood altijd positief, bruin en grijs nooit.
  Vergelijk die kleuren dus niet onderling. Maak beide onafhankelijk in de dataset voor de zes runs.
- In de training komt elke kleur even vaak voor, maar paars en groen krijgen maar één richting. De trainer bepaalt later hoe vaak elk vraagtype voorkomt.
- De woorden voor variant C zijn nog niet gekozen. Leg ze vast vóór de zes runs, dus vóór het verschil tussen A en B bekend is.

## 11. Resultaat van de visuele gate

Uitgevoerd op 16 december 2026, lokaal op een Mac, met het echte V-JEPA 2.1-model (hash gecontroleerd). Code: `scripts/gate_b3_visual.py`.
Steekproef: 1.000 trainingsscènes en 600 validatiescènes, telkens één kleurverdeling en beide bewegingen. Een klein attention-model leest de
tokens en noemt de drie kleuren van onder naar boven, hun plaats en de beweging. Gemiddelde van drie seeds:

| Tokens | Aantal | Kleurvolgorde (≥ 95 %) | Idem, gedeelde cel (≥ 90 %) | Plaatsfout gemiddeld (≤ 8 mm) | Plaatsfout p95 (≤ 16 mm) | Beweging (≥ 95 %) |
|---|---|---|---|---|---|---|
| 6 × 6, huidig | 144 | 96,4 % | 92,5 % | 3,0 mm | 8,1 mm | 100 % |
| **plus strook 12 × 3** | **180** | **100 %** | **100 %** | **2,0 mm** | **5,2 mm** | **100 %** |
| plus strook 24 × 3 | 216 | 100 % | 100 % | 1,8 mm | 4,4 mm | 100 % |
| plus laatste tijdstip 12 × 12 | 288 | 100 % | 100 % | 2,1 mm | 5,4 mm | 100 % |
| *Controle: pixels van alleen het laatste beeld* | *72* | *99,9 %* | *100 %* | *2,9 mm* | *7,2 mm* | *50,0 %* |

De pixelcontrole toont dat het meetmodel de taak aankan, en dat één beeld niets over de beweging zegt.

**Uitkomst volgens de regel:** het huidige 6 × 6-raster is het goedkoopste dat alle grenzen haalt.

**Advies: neem toch de strook van 12 × 3.** Redenen:

- De marge is niet zeker. Het 95 %-interval voor gedeelde cellen is 89,8–94,9 % (bootstrap over 287 scènes), dus het kan onder de grens liggen.
- Alle fouten zitten in scènes met een gedeelde cel (37, 41 en 52 fouten per seed). Zonder gedeelde cel is de score 100 %.
- De fouten raken de hoofdmaat het hardst. Relatiescènes halen 95,5 %, afleiderscènes 98,2 %. Een kwartet heeft drie juist gelezen kleurverdelingen nodig.
- Groen en paars worden het vaakst verwisseld, de kleuren van de nieuwe combinaties. Let op: in de validatie zit in elke relatiescène groen én
  paars, dus ze hebben ook de meeste kans op een fout.
- Een foute kwartetscore kan anders aan het zien liggen in plaats van aan de taal. Met de strook valt die verklaring grotendeels weg.

De prijs is 36 extra tokens per video (25 %). De tijd per update is hiermee nog niet gemeten.

**Beperkingen**

- Het meetmodel leert rechtstreeks van kleurlabels. De policy krijgt alleen het signaal van de juiste duw, via een bevroren taalmodel. De gate toont dat
  de informatie aanwezig is, niet dat de policy ze leert gebruiken.
- De rasters zijn op de validatieset vergeleken. De blinde testset is niet gebruikt.
- De eerste versie van het meetmodel faalde op de pixelcontrole (60 %), omdat het zwart, grijs en wit gelijk maakte. Dat is hersteld vóór de meting op V-JEPA,
  met alleen trainingsscènes.
- De foutanalyse en het interval komen uit een aparte herhaling met dezelfde drie seeds.

**Beslissing (16 december 2026):** de strook van 12 × 3. Sectie 12 beschrijft de bouw.

## 12. Trainer en evaluatie

Configuratie: `configs/gate_b3_pilot.yaml`. Code: `src/embodied_rl/b3/` (`features.py`, `projector.py`, `train.py`, `evaluate.py`).

```bash
python scripts/gate_b3_train.py encode                       # V-JEPA-kenmerken, 180 tokens per clip
python scripts/gate_b3_train.py train --run-dir runs/b3/pilot_natural_s101
python scripts/gate_b3_train.py train --run-dir ... --language swapped --seed 202   # later, voor de zes runs
```

**Wat gelijk blijft met B2.2-Scale:** het bevroren Qwen3-4B, de LoRA, de actie-uitgang, de verliezen, de leersnelheden, 1.500 updates en 16 beslissingen per
update. De updatestap zelf is dezelfde code. Een test vergelijkt beide configuraties.

**Wat nieuw is**

| Onderdeel | Keuze |
|---|---|
| Visuele invoer | 144 tokens van de hele clip, daarna 36 tokens van de strook. Zelfde projector, eigen rij- en kolomposities voor de strook |
| Lengte | 202–210 tokens per vraag met de echte tokenizer, dus `max_seq_len` 256 blijft voldoende. De grens geldt per vraag, niet per gedeelde rij |
| Per clip | Twee vragen met een verschillend antwoord. Alleen naar de video kijken kan dus nooit voor beide volstaan |
| Vraagtypes | Kans 25 % kleur, 15 % plaats, 60 % relatie in relatiescènes. Over alle 24.000 beslissingen wordt dat 35 %, 21 % en 44 % |
| Antwoorden | Midden 42 %, onder 30 %, boven 29 % |
| Trekking | Volgt alleen uit de seed en het updatenummer. Een hervatte run stelt dezelfde vragen, en A en B krijgen dezelfde clips, vragen en volgorde |
| Data | De labels hebben een vaste hash in de configuratie. Opnieuw simuleren op een andere machine kan kleine verschillen geven, dus gebruik deze bestanden |

Een clip komt vier keer langs in 1.500 updates. Bij B2.2-Scale was dat zes keer, met dezelfde twee opdrachten. B3 is dus een duidelijk
zwaardere taak met hetzelfde budget. Te weinig training is een mogelijke verklaring als de pilot tegenvalt; de leercurve moet dat tonen.

**Evaluatie na de laatste update.** Altijd de laatste gewichten, nooit het beste tussenpunt.

| Onderdeel | Scènes | Berekening |
|---|---|---|
| **Officieel:** alle groepen uit sectie 13.1, met 95 %-interval over scènes | 200 relatiescènes, 4.800 beslissingen | Eén beslissing per keer |
| Alle vraagtypes, per zone, afstand in mm | 100 relatie- en 100 afleiderscènes | Gedeelde video |
| Controles: geen instructie, opdracht van een andere vraag, omgekeerde beweging, video van andere scène, LoRA uit | Dezelfde | Gedeelde video |
| Taalcontrasten, telkens naast de basiszin | 50 relatiescènes | Gedeelde video |
| Leercurve na 150, 300, 600, 900, 1.200 en 1.500 updates | 100 validatie- en 50 trainingsscènes; controles op 25 scènes | Gedeelde video |

"Juiste zone" betekent dat het midden van de gevraagde zone het dichtst bij de doorgang van het blok ligt. Elk verschil met een controle is gepaard per vraag.
Het rapport toont ook hoe vaak gedeelde video een andere duw of een ander resultaat geeft dan één beslissing per keer.

**Lokale controles**

| Controle | Uitkomst |
|---|---|
| Perfecte policy door de evaluatie | 100 % op alle groepen. Zonder opdracht of zonder LoRA: 0 % van de kwartetten |
| Policy die de opdracht negeert | 0 % van de kwartetten |
| Gestopte en hervatte run (CPU) | Exact dezelfde gewichten en hetzelfde rapport |
| Mini-model leert 4 scènes uit het hoofd, 6.000 updates | 100 % op alle vraagtypes. Zonder opdracht 19 %, met de omgekeerde beweging 0 % |
| Kenmerken van de 3.000 trainingsclips | Steekproef van 100 clips: het raster is gelijk aan dat van de visuele gate, de strook op afronding na |
| Qwen3-1.7B (lokale 4-bit versie, terug naar BF16), 4 scènes, 149 van 150 updates op de Mac | Verlies van 4,1 naar 3,0. **Volgt de opdracht nog niet:** 24 % goed, zonder opdracht 23 % |

Het mini-model toont dat video, opdracht en duw juist aan elkaar hangen. De proef met Qwen3-1.7B toont alleen dat de trainer met een echt taalmodel draait en
dat het model de beweging eerst leert. Ook bij B2.2-Scale bleef het succes tijdens de training laag tot ongeveer update 350. Dat het echte model opdrachten leert
volgen, is dus nog niet aangetoond.

**Nog niet gemeten**

- Qwen3-4B met de B3-trainer. Lokaal past dat niet in het geheugen. Laat het op de L4 eerst enkele scènes uit het hoofd leren, zoals Control 1 in B2, vóór
  de pilot start.
- Tijd per update en geheugen met 180 tokens op de L4, en de kost van deterministisch trainen.
- Het verschil tussen gedeelde video en één beslissing per keer op de L4. In de proef met Qwen3-1.7B was dat tot 5,0 mm. De officiële score gebruikt daarom één
  beslissing per keer.
- De kenmerken van de validatieclips met de nieuwe stap. Bereken alle kenmerken op de L4, dan hoeft er geen 2,1 GB geüpload te worden.

## 13. Verwerking van Astra's review van de trainer

Alle claims die ik narekende, klopten: de sluiproute, de 95 en 21 foute regressiedoelen, de samenhang tussen kleur en draaiing, en de 103 en 47
afleiderscènes met relatievragen.

### 13.1 Scores die samen geen sluiproute toelaten

| Groep (alles moet slagen) | Aantal bij 200 scènes | Derde kleur + richting | Altijd groen + richting | Negeert richting | Negeert beweging | Kent alleen de volgorde |
|---|---|---|---|---|---|---|
| Kwartet, bekende combinaties | 400 | **100 %** | 0 % | 0 % | 50 % | 17,5 % |
| Kwartet, nieuwe combinaties | 800 | 0 % | 50 % | 0 % | 50 % | 17,5 % |
| Twee kleuren × twee bewegingen, zelfde richtingswoord | 400 | 0 % | 0 % | – | 0 % | 16,0 % |
| Alle vier de vragen over één clip | 1.200 | 0 % | 0 % | 0 % | 50 % | 17,5 % |
| Eén vraag, beide bewegingen | 2.400 | – | – | – | 0 % | 34,0 % |

Deze sluiproutes hebben een perfecte duw. Geen enkele haalt alle groepen. Een test legt dat vast.

**Richtingsgewoonte.** Groen krijgt in de training alleen "boven" en paars alleen "onder". Een lage score op nieuwe combinaties kan dus een gewoonte zijn in plaats van
onbegrip. Het rapport toont daarom per kleur en richting, met de genoemde zone in het midden, hoe vaak het blok in de tegenovergestelde zone belandt en hoe vaak
in geen van beide. Een model met die gewoonte kiest alleen bij "above purple" en "below green" de tegenovergestelde zone. Eén verdeling van achtergehouden
combinaties kan dit nooit helemaal uitsluiten. Overweeg een tweede verdeling voor de definitieve claim.

### 13.2 Beveiliging

| Fout | Oplossing |
|---|---|
| Een onderbreking tijdens het opslaan gaf nieuwe gewichten met een oude optimizer | Elk checkpoint is een nieuwe map. Pas als alles geschreven is, wijst `latest.json` ernaar, met een hash per bestand |
| Dubbele regels in de logs na hervatten | Alles na het checkpoint wordt eerst verwijderd |
| Verwisselde of dubbele clip-ID's bij de kenmerken | De ID's moeten exact het geregistreerde manifest zijn. Ook encoder, vorm, type en waarden worden gecontroleerd, en elk beeld vóór het berekenen |
| Een gewijzigd taalmodel gaf toch een normaal rapport | De run krijgt `valid: false`, de redenen staan in het rapport en het script stopt met een fout |
| De run beoordeelt zichzelf | `verify` rekent alle officiële scores opnieuw uit de opgeslagen duwen en de geregistreerde labels |
| Het gemiddelde van de winnende duwen kan zelf missen | Het regressiedoel is dan de dichtstbijzijnde winnende duw. Dit raakt 95 van de 24.000 trainingsbeslissingen |

### 13.3 Controle 1 en de pilot

**Controle 1.** Qwen3-4B leert eerst 32 vragen over vier trainingsscènes uit het hoofd, met maximaal 500 updates. De vier scènes tonen zwart, rood, bruin en grijs elk
één keer op elke plaats. Alle relaties daarin worden getraind. De pilot start alleen, en met verse gewichten, als dit twee keer na elkaar lukt:

- minstens 30 van de 32 vragen juist, en 6 van de 8 clips volledig juist, gelezen uit de 49 klassen zoals in Gate B2;
- minstens 25 procentpunt verlies zonder opdracht, en ook met de omgekeerde beweging;
- de LoRA verandert, het taalmodel zelf niet, en volgorde of herladen verandert geen enkele duw.

**Doorgaan na de pilot** als alle vier kloppen. "Kent alleen de volgorde" is de policy die alles weet behalve de exacte plaats van de zones:

| Criterium | Grens |
|---|---|
| Bekende kwartetten | ≥ 5 procentpunt boven "kent alleen de volgorde", en het gepaarde 95 %-interval ligt boven nul |
| Twee kleuren × twee bewegingen | Idem |
| Opdracht en beweging | Het succes daalt zonder opdracht en met de omgekeerde beweging; beide gepaarde intervallen liggen boven nul |
| Nieuwe kwartetten | Volledig rapporteren, nog geen grens |

**Aantal updates.** De pilot houdt 1.500. Stijgen de bekende kwartetten tussen update 900 en 1.500 nog minstens 5 procentpunt, en stijgt de training mee, dan is een nieuwe
run met 2.250 updates de volgende stap. Kijk daarbij naar het gepaarde interval dat het rapport geeft: met 100 scènes kan een verschil van 5 punten ook toeval zijn.
Verlengen achteraf is geen zuivere vergelijking, omdat de leersnelheid aan het einde op nul staat.

### 13.4 De Colab-job

`scripts/colab_b3_pilot_job.py`, gestart door `notebooks/gate_b3_pilot.ipynb`. Volgorde: tests, dataset, kenmerken, Controle 1, pilot, nacontrole, en als er tijd over is de
meting van deterministisch trainen. Harde grens: 7.200 seconden, hooguit 5,5 CU. Elke poging heeft een eigen map op Drive. De kenmerken blijven daar bewaard, zodat de zes
latere runs ze niet opnieuw moeten berekenen. Een afgebroken poging kan verder vanaf het laatste checkpoint.

Een volledige repetitie op de Mac slaagde, met het echte notebook, de echte opdrachten en de volledige dataset. Alleen het taalmodel was een mini-model en V-JEPA was nagemaakt.
Dat test de volgorde en de aantallen, niet de snelheid of het leren op de L4.

**Waarschuwing: kleur leren is nog niet aangetoond.** Een klein, willekeurig en bevroren transformermodel (3 lagen) kreeg de echte V-JEPA-kenmerken en 6.000 updates. Op 100
trainingsscènes die het niet zag:

| Vraagtype | Succes |
|---|---|
| Plaats | 58 % |
| Kleur | 21 % |
| Relatie | 23 % |
| Alle vragen, zonder opdracht | 21 % |

Het model leerde plaatswoorden dus wel gebruiken, maar kleurwoorden niet. Elk kenmerk apart schalen, zoals in de visuele gate, hielp niet (gestopt na 3.600 updates: kleur 21 %).
Dit zegt weinig over Qwen3-4B, want dit model kent geen taal. Het is wel het grootste risico van de pilot. Controle 1 kan het niet uitsluiten, want 32 vragen kan een model ook
uit het hoofd leren zonder kleur echt te lezen. Kijk daarom in de leercurve naar het succes op kleurvragen apart.

**Eén seed zegt niets over het aantal seeds dat nodig is.** De pilot meet de spreiding tussen scènes, niet tussen trainingen. Drie seeds per taal blijft een verkennend minimum.

### 13.5 Eerste poging op de L4

Controle 1 stopte na 500 updates met 66 % succes, dus de pilot startte niet. Kosten: ongeveer 29 minuten, rond 1,4 CU. De videokenmerken zijn bewaard op Drive.

**Oorzaak: de controle keek naar de verkeerde uitgang.** Het model heeft twee uitgangen: 49 klassen en één regressiewaarde. In Gate B2 gold de grens voor de klassen. Mijn
B3-controle mat alleen de regressie, en die wordt veel trager nauwkeurig:

| Meting | Klassen | Regressie |
|---|---|---|
| B2.2-Scale, einde van Controle 1 | 96,9 % | 68,8 % |
| B3, einde van Controle 1 op de L4 | minstens 28 van de 32 (afgeleid uit de loss) | 65,6 % |
| B3, dezelfde gewichten op de Mac met een 4-bitversie van Qwen | 81,3 % | 50,0 % |

De loss bevestigt dit. Door vragen met meerdere juiste duwen kan ze niet lager dan 1,045. Vanaf update 200 stond ze rond 1,1 en aan het einde op 1,069. Eén fout in de klassen kost
minstens 0,18 op één vraag, dus passen er gemiddeld hooguit 4 fouten in. De regressie heeft een fout van naar schatting 10 mm, en die weegt amper mee in de loss (ongeveer 0,01).

**Aangepast**

- Controle 1 beoordeelt de klassen, zoals in B2. De regressie staat ernaast. Alle andere grenzen blijven gelijk.
- De leercurve en het eindrapport tonen ook de score via de klassen. Zo zien we of een misser een verkeerde keuze is of alleen een onnauwkeurige regressie.
- De officiële uitgang en de criteria van de pilot blijven de regressie. In B2.2-Scale waren beide na 1.500 updates gelijk: 73,4 % en 73,6 %.

Dit verandert een grens nadat het resultaat bekend was. De reden is de afwijking van Gate B2, niet de score. De nieuwe poging moet de grens opnieuw halen, met verse gewichten.
