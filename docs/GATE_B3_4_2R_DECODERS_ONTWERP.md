# B3.4-2B-R stap 3 — offline motordecoders op de uitgelezen pilot

**20 december 2026 · voorstel van Claude, bijgewerkt na een onafhankelijke review · nog niets gefit**

Aanleiding: [B3.4-2B](GATE_B3_4_2_RESULTATEN.md), Astra's review en de uitleesrun `b3_4_extract_1797586947_3cffb65e` (stap 2). Dit document legt vast welke decoders we vergelijken en hoe we beslissen, vóór we er één fitten op alle trainingsdata of meten op de validatiescènes.

## Vraag

De pilotpolicy haalt 13,3% met haar eigen motorkop. Haalt een nieuwe motordecoder op dezelfde bevroren uitlezing van Qwen3.5 (checkpoint `gen_01500`) meer op de 200 officiële validatiescènes, als hij alleen op de trainingsvragen leert? En welke representatie draagt het meest: het motortoken, de benoemingspositie, de tussenlagen of de beeldtokens?

Zo onderscheiden we:
- de motorkop van de pilot leerde slecht;
- de informatie is niet lineair of ondiep uit te lezen uit wat het model berekent.

Een negatief resultaat bewijst dus niet dat de informatie er niet is. Het zegt alleen dat deze decoders ze er niet uit halen.

## Waarom dit anders is dan Astra's proef

Astra's 33,1% kwam uit een kruisvalidatie binnen de 200 validatiescènes, met keuzes die ze maakte na de resultaten. Hier leren de decoders alleen op de trainingsvragen. Elke keuze (hyperparameters en de primaire decoder) valt binnen de trainingsset. De 200 validatiescènes worden één keer gebruikt, aan het einde, voor alle decoders tegelijk.

## Wat al bekend is vóór deze meting

Eerlijkheidshalve: de reviewer deed vooraf kleine controles op de trainingsdata, nooit op de validatiescènes. Daaruit is al bekend:

| Op de trainings-CV | |
|---|---|
| de pilotkop | 14,5% |
| bewegingsrichting uit het motortoken | 80% |
| D1 | 22% |
| D3 | 37% |
| D3 met de echte richting | 45% |
| D3 op de bevroren benoemingspositie, ingang laag 16 | 29% |
| vaste duw per zone en echte richting | 22% |

De drempels van de beslisregel zijn niet aangepast aan deze cijfers. Alleen de gaten in de regel zijn gedicht (zie "Beslissing").

## Data

| | Vragen | Clips | Scènes | Gebruik |
|---|---|---|---|---|
| `train` | 22.210 | 3.000 | 1.500 | fitten en kiezen |
| `official` | 4.800 relatievragen uit relatiescènes (⅓ achtergehouden relaties) | 1.200 | 200 | eenmalige eindmeting |

**Trainingsvragen in detail:**
- relatiescènes: 8.996 relatievragen, 3.757 kleurvragen, 2.371 plaatsvragen;
- afleiderscènes: 911 relatievragen, 3.799 kleurvragen, 2.376 plaatsvragen.

**Fitten en scoren:**
- De decoders fitten op alle 22.210 trainingsvragen.
- De trainings-CV scoort alleen op de 8.996 relatievragen uit relatiescènes, omdat `official` alleen uit dat soort vragen bestaat.

**Per vraag:**
- de verborgen toestand op de benoemingspositie en op het motortoken, uit de laatste laag en aan de ingang van laag 16 en 24;
- de 49 logits van de pilotkop.

**Per clip:** de 576 beeldtokens van de laatste laag. Dat zijn 4 tijdstappen × 12 rijen × 12 kolommen: 8 beelden, 2 per tijdstap.

**Trainingslabels uit de simulator:** de 49 winnende duwen, de regressiedoelduw en de bewegingsrichting. De richting is een hulplabel: geen enkele decoder krijgt ze bij de evaluatie.

Elke vraag van `official` bestaat voor beide bewegingen van dezelfde opstelling. Zo is de controle met de video van de andere beweging offline te meten: we nemen de kenmerken van de andere beweging en scoren tegen de doelen van deze beweging.

De blinde testsets blijven dicht.

## De decoders

**Gemeenschappelijk:**
- Standaardisering, PCA en gemiddelden worden binnen elke fold op het trainingsdeel gefit.
- Ridge-λ komt uit {10⁻³; 10⁻²,⁵; …; 10¹} × spoor/n, 9 waarden. Valt het optimum op een rand, dan breiden we het rooster één keer uit met één decade aan die kant. Bij gelijke score wint de grotere λ (en bij D6 de grotere weight decay).
- Bij de conditionele decoders (D3–D5, R1) krijgen de richtingsclassifier en de regressies elk hun eigen λ:
  - de classifier op de CV-nauwkeurigheid van de richting;
  - de regressies op het CV-duwsucces.
- De regressie voorspelt de doelduw in mm, afgerond op het raster van 6 mm.

| | Kenmerken | Decoder | Vraag |
|---|---|---|---|
| **D0** | — | de pilotkop zelf | referentie: 13,4% op `official` |
| **D1** | motortoken, laatste laag | ridge op de 49 winnende duwen (gelijk gewogen), dan argmax | Volstaat een lineaire klassenkop? |
| **D2** | motortoken, laatste laag | nieuwe `MotorLatentEncoder` + `Intercept1DActionDecoder`, dezelfde loss als de pilot. AdamW, lr 3e-4 (constant), weight decay 0,01 zoals de pilot, batch 128, clipping 1,0, 20 epochs, seed 101 | Leert dezelfde kop beter, los van de LoRA en het motortoken? |
| **D3** | motortoken, laatste laag | ridge-classifier voor de richting, en per richting een ridge-regressie naar de doelduw | Astra's conditionele decoder, nu eerlijk getraind |
| **D4** | motortoken + benoemingspositie, laatste laag en ingang laag 16 en 24 (6 × 2.560 = 15.360) | als D3 | Draagt meer van het model meer informatie? |
| **D5** | D4, plus uit de beeldtokens per clip: de rijgemiddelden (over de 12 kolommen) van tijdstap 4 en van tijdstap 4 − 1. Elk van die twee blokken is 12 × 2.560 en wordt met PCA teruggebracht tot 256 componenten | als D3 | Helpen de beeldtokens zelf? |
| **D6** | PCA van de D4-kenmerken, 512 componenten | klein MLP: één verborgen laag van 512, GELU, dropout 0,1. Uitvoer: 2 richtingslogits en per richting een doelduw. Loss: cross-entropy op de richting + smooth L1 (β 0,1, zoals de pilot) op de doelduw van de echte richting. AdamW, lr 1e-3, batch 256, 30 epochs, seed 101; weight decay uit {10⁻⁴; 10⁻²} via CV | Is de informatie niet-lineair wel uit te lezen? |

**Waarom rijgemiddelden in D5.** Het blok beweegt op en neer, dus langs de rijen van het beeld. Een gemiddelde over het hele beeld wist net uit waar het blok en de zones in die richting liggen. Op 400 trainingsclips voorspelde zo'n gemiddelde de richting in 69% van de gevallen, tegenover 88,5% voor de rijgemiddelden (controle van de reviewer).

**Alleen ter vergelijking, niet om te beslissen:**
- **O0, de ondergrens zonder geometrie:** één vaste duw per (genoemde zone, richting), gefit op train. Eén variant gebruikt de richting van de D3-classifier, een andere de echte richting.
- **R1, het bevroren model:** D3 op de benoemingspositie aan de ingang van laag 16. Die positie staat vóór het motortoken en vóór de eerste LoRA-laag, dus ze zag het trainen niet. Het verschil tussen haar CV-score en haar score op `official` toont hoe groot het effect "trainingsvragen 8 keer gezien" is bij de andere decoders.
- **D3 met de echte richting:** de bovengrens als de richting perfect gekend is.
- **Astra's hybride met pixelmeting:** 81,1%.

**Niet in deze ronde:** een geleerde aandacht over alle 576 beeldtokens. Volgens de beslisregel komt die pas aan bod als de primaire decoder onder 25% blijft.

## Kiezen binnen de trainingsset

- **Vijfvoudige kruisvalidatie per scène** op de trainingsvragen, seed 101. Beide bewegingen en alle vragen van een scène blijven in dezelfde fold. Alle decoders, ook D2 en D6, gebruiken dezelfde folds.
- **Per decoder** kiezen we de hyperparameters zoals hierboven, met als maat het gemiddelde over de vijf folds.
- **Primaire decoder:** de decoder met het hoogste CV-succes onder D1–D6. Bij minder dan 1 procentpunt verschil wint de eenvoudigste, in de volgorde D1, D3, D2, D4, D5, D6. De spreiding over de folds is ongeveer ±0,8 pt, dus 1 pt is een redelijke marge.
- **Daarna** wordt elke decoder één keer gefit op alle trainingsvragen met zijn gekozen hyperparameters en gemeten op `official`.

## Meten op de 200 validatiescènes

Per decoder rapporteren we:
- het CV-succes op train, gemiddelde ± standaardfout over de folds;
- het duwsucces op `official`, met een 95%-bootstrapinterval over scènes;
- het gepaarde verschil met D0 en met de ondergrens O0 (voorspelde richting);
- `right_zone`: zo zien we of de fouten uit de zonekeuze of uit de precisie komen;
- bekende en achtergehouden relaties, apart;
- bekende kwartetten en kleur × beweging, met de winst op "kent alleen de volgorde", met een gepaard 95%-interval over scènes;
- nieuwe kwartetten;
- het verlies met de video van de andere beweging, met een gepaard 95%-interval over scènes.

De niet-primaire decoders en de referenties worden met interval gerapporteerd en uitdrukkelijk exploratief genoemd.

**Niet meetbaar:** de controle zonder opdracht. De uitleesrun vroeg geen vragen zonder opdracht. Een decoder die doorgaat, krijgt die controle in de volledige run.

## Beslissing (op de primaire decoder)

Dit is Astra's regel, met de gaten gedicht. De drempels zelf blijven ongewijzigd.

| Duwsucces op `official` (puntschatting) | Extra voorwaarden | Beslissing |
|---|---|---|
| < 25% | — | rechtstreeks gebruik van de beeldtokens onderzoeken (geleerde aandacht) |
| [25%; 40%) | — | conditionele decoder en fysieke supervisie verder onderzoeken |
| [40%; 60%) | verlies met de andere beweging: ondergrens van het interval > 0 | GO voor eind-tot-eindintegratie (±13 CU) |
| ≥ 60% | beide kwartetcriteria gehaald, en verlies met de andere beweging > 0 zoals hierboven | GO voor de vergelijking A/B/C |

**Regels voor de randgevallen:**
- **Grensgeval:** ligt een drempel binnen het 95%-interval over scènes, dan geldt de lagere band. We noemen het in het rapport ook zo. In de praktijk beslist zo de ondergrens van het interval.
- **≥ 60% zonder de kwartetcriteria** valt in de band [40%; 60%).
- **Een GO-band zonder de bewegingsvoorwaarde** valt terug naar [25%; 40%). De pilot faalde net op die controle, dus een decoder die ze niet haalt, gebruikt de beweging niet. Die voorwaarde is een toevoeging aan Astra's regel.

Ligt een niet-primaire decoder op `official` duidelijk hoger, dan is dat een aanwijzing voor de volgende ronde, geen nieuwe keuze achteraf.

## Voorbehouden

- **Het ontwerp is niet blind gekozen.** D3, de kenmerkenlijst en de drempels kwamen ná analyses op dezelfde 200 scènes: de probes, de vaste duwen en Astra's kruisvalidatie. De meting is eenmalig voor de parameters en de keuze van de decoder, niet voor het ontwerp. Daarnaast zijn de CV-cijfers op train al gedeeltelijk bekend (zie hierboven).
- **De kenmerken komen uit een model dat deze trainingsvragen 8 keer zag.** De representatie van trainingsclips kan dus anders zijn dan die van nieuwe clips. Dat meten we met R1 en door de CV naast `official` te zetten. De eerste tekenen wijzen op een bescheiden effect: de richting uit het motortoken haalt 80% op de trainings-CV, tegenover 77,4% op val.
- **Taal:** `official` gebruikt één zinsjabloon, train gebruikt er 16. Dat sjabloon komt ook in train voor.
- **Achtergehouden relaties:** ⅓ van `official` gebruikt een relatie die in train niet voorkomt ("above purple", "below green"). We rapporteren die apart.
- **Offline is niet eind-tot-eind.** Een goede decoder op bevroren kenmerken zegt nog niet dat eind-tot-eindtraining met zo'n kop hetzelfde haalt. Dat test pas de integratierun.
- **Eén checkpoint, één seed.** Ook D2 en D6 zijn één seed.

## Kosten

Geen GPU en geen CU. Wel zwaar op de laptop: ±10 GB geheugen op het piekmoment, en de CPU bezet. Ik vraag dus eerst of het mag.

Ridge lost elke λ op met een Cholesky-ontbinding in float64. Dat geeft dezelfde oplossing als één eigendecompositie per fold, maar is hier veel sneller: één eigendecompositie van 15.360 × 15.360 duurt ±5 minuten, één Cholesky ±8 seconden (gemeten op 4 threads).

| Stap | Geschatte duur op 4 threads |
|---|---|
| 12 GB shards lezen en hun hash controleren | ±2–3 minuten |
| D1, D3, R1, O0 | enkele minuten |
| D4 en D5 | ±3 minuten per fold elk, dus ±30 minuten samen |
| D2 en D6 | kleine netwerken op de CPU: ±5–10 minuten |
| `select` in totaal | ±40–45 minuten |
| `evaluate`, één keer | ±10 minuten |

## Uitvoering

- **Script:** `scripts/b3_4_decoders.py`, met de rekencode in `src/embodied_rl/b3/decoders.py` en alle keuzes van dit document in `configs/gate_b3_4_decoders.yaml`. Tests in `tests/test_b3_4_decoders.py`.
- **`select`** leest alleen de trainingsvragen en schrijft `selection.json`: de CV-scores, de gekozen hyperparameters, de primaire decoder, en de hash van de config, dit document, het script en de rekencode.
- **`evaluate`** fit elke decoder één keer op alle trainingsvragen en meet op `official`. Het weigert als `selection.json` ontbreekt of uit een proef komt, als één van die vier bestanden sindsdien veranderde, of als het rapport al bestaat.
- **Proef:** op de eerste 4 trainingsshards (1.500 vragen) liep alles door in 17 seconden, met plausibele scores. Die proef leidde tot één correctie: een PCA houdt nooit meer dan n − 1 assen. Een proef kan nooit geëvalueerd worden.
