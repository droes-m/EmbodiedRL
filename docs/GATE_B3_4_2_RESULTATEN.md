# B3.4-2B — volledige pilot met Qwen3.5, correcte benoeming

**18 december 2026 · gedraaid en geldig · NO-GO op de vooraf vastgelegde criteria · Astra (18 december): NO-GO bevestigd, eerst de motortoestanden van de trainingsclips uitlezen ([review](#astras-review-18-december))**

Ontwerp, criteria en vervolgregels: [GATE_B3_4_2_ONTWERP.md](GATE_B3_4_2_ONTWERP.md). Vergelijkingspunt: [de V-JEPA-pilot](GATE_B3_PILOT_RESULTATEN.md). Run `b3_4_pilot_1797536842_050c6a2a` (lokaal in `runs/b3/qwen35/`, niet in git; de checkpoints staan alleen op Drive).

## Besluit

**De run is geldig, maar haalt de criteria niet.** De policy leerde vooral één duw per doelzone. Ze gebruikt de opdracht. De beweging verandert de duw wel, maar zelden in de goede richting. Op nieuwe scènes haalt ze 13,3%: minder dan de V-JEPA-pilot (23,9%) en ver onder "kent alleen de volgorde" (46,4%).

| Criterium (200 validatiescènes, beste klasse) | Resultaat | Grens | Geslaagd |
|---|---|---|---|
| Bekende kwartetten | 0 van 400; −17,5 punten [−21,8; −13,5] | ≥ 5 punten boven "kent alleen de volgorde" (17,5%) | Nee |
| Twee kleuren × twee bewegingen | 0 van 400; −16,0 punten [−20,3; −12,0] | idem (16,0%) | Nee |
| Opdracht | −4,6 punten zonder opdracht [3,0; 6,4] | interval boven nul | Ja |
| Beweging | +0,8 punten met de andere beweging [−0,7; 2,3] | interval boven nul | **Nee** |
| Nieuwe kwartetten | 1 van 800 | alleen rapporteren | – |

De technische checks zijn allemaal in orde:
- alle 4.800 officiële vragen zijn gescoord en elke update staat één keer in het log;
- het laatste checkpoint is dat van update 1.500;
- de LoRA is getraind;
- de gewichten van het taalmodel zijn ongewijzigd en met de LoRA uit antwoordt het exact als het origineel (grootste logitverschil 0,0).

De verifier rekende het rapport opnieuw uit uit de bewaarde uitvoer en de labels: geldig, zonder fouten.

## Vergelijking met de V-JEPA-pilot

Dezelfde dataset, dezelfde 24.000 trainingsvragen in dezelfde volgorde, hetzelfde leersnelheidsschema en dezelfde 200 validatiescènes.

| Op de 200 validatiescènes | V-JEPA + Qwen3 | **Qwen3.5 (B3.4-2B)** |
|---|---|---|
| Succes, beste klasse | 23,9% | **13,3%** |
| Succes, regressie | 25,7% | 5,2% |
| Bekende kwartetten | 0 van 400 | 0 van 400 |
| Verlies zonder opdracht | 5,4 punten [3,7; 7,1] | 4,6 punten [3,0; 6,4] |
| Verlies met de andere beweging | **23,0 punten** [21,3; 24,8] | **−0,8 punten** [−2,3; 0,7] |
| Klassenloss aan het einde | 2,97 | 3,50 |

De twee policies falen elk op een andere helft van de taak:
- de V-JEPA-policy volgde de beweging en negeerde de kleurwoorden;
- de Qwen3.5-policy volgt het zonewoord. De beweging verandert haar duw bij de helft van de paren, maar meestal niet in de goede richting (zie [Astra's review](#astras-review-18-december)).

Geen van beide combineert die twee.

## Wat de policy leerde: één duw per doelzone

Gemiddelde duw op de officiële vragen, per gevraagde zone en beweging:

| Doelzone | down | up |
|---|---|---|
| bottom | +92,7 mm | +91,0 mm |
| middle | +25,2 mm | +8,4 mm |
| top | −79,6 mm | −74,7 mm |

De duw hangt sterk af van de zone en nauwelijks van de beweging. De policy gebruikt maar 18 van de 49 duwen. Vier daarvan, ±84, −66 en +102 mm, zijn samen goed voor 65% van de vragen.

Hoeveel haal je met een vaste duw? Hieronder de beste vaste duw per groep, achteraf gekozen op deze validatievragen. Dat is dus een bovengrens voor die strategie.

| Strategie | Succes |
|---|---|
| Eén vaste duw voor alle vragen | 10,6% |
| Eén vaste duw per doelzone | 13,8% |
| **De policy** | **13,3%** |
| Eén vaste duw per doelzone en beweging | 25,3% |
| Kent alleen de volgorde, met perfecte motoriek | 46,4% |

De policy zit dus praktisch op het plafond van "één duw per zone". Met de bewegingsrichting erbij zou al 25% mogelijk zijn, ongeveer wat V-JEPA haalde. Bij 59% van de vragen haalt het blok de lijn niet.

## Zit de informatie in het model?

Dit is een lineaire probe op de bewaarde verborgen toestanden van de 4.800 officiële vragen, zonder het model opnieuw te laden:
- ridge op de eerste 256 hoofdcomponenten;
- de split is per scène: telkens een kwart van de scènes apart, drie keer;
- de regularisatie is gekozen op een deel van de trainingsscènes. De eerste versie koos ze op de testscènes; Astra wees daarop. Het verschil is klein: 78,8% werd 77,4%;
- script: `probe_hidden.py` in de runmap.

| Uit te lezen | Motortoken | Benoemingspositie | Gokken |
|---|---|---|---|
| Doelzone | 100% | 100% | 50% |
| Bewegingsrichting | 77,4% (75–82) | 66,8% (63–69) | 50% |
| Hoogte van het blok in het laatste beeld | R² 0,80 (0,78–0,81) | R² 0,46 | 0 |

- **Het motortoken draagt de bewegingsrichting en de plaats van het blok**, al is het niet perfect. De motorkop gebruikt ze niet.
- **De richting is maar voor 77% leesbaar.** De video bevat ze wel volledig. Een eenvoudige meting op de pixels van het eerste en laatste beeld leest ze in 100% van de clips, bij een verplaatsing van 5 tot 13 pixels (Astra, hier nagerekend). Uit Qwens beeldtokens las B3.3 ze voor 99,6%. Een deel gaat dus verloren op weg naar het motortoken.
- **Voorbehoud:** de probe zegt dat de informatie lineair aanwezig is, niet dat een motorkop ze met deze training zou kunnen leren. Bij de V-JEPA-pilot was het omgekeerd voor de kleur: aanwezig in de kenmerken, niet gebruikt.

## Verloop

Curve met de beste klasse:
- **Val-relatie:** 600 relatievragen van 25 validatiescènes.
- **Train:** 188 vragen van 10 trainingsscènes.
- **Val-kleur:** 450 kleurvragen van dezelfde 25 validatiescènes.

| Update | Val-relatie | Train | Val-kleur | Verschillende duwen (val) |
|---|---|---|---|---|
| 150 | 4,5% | 8,0% | | 2 |
| 300 | 8,5% | 20,7% | 10,2% | 4 |
| 600 | 8,2% | 16,0% | | 8 |
| 900 | 9,7% | 17,0% | 12,2% | 12 |
| 1.200 | 14,5% | 15,4% | | 13 |
| 1.500 | 11,5% | 17,6% | 14,7% | 17 |

- **Train en validatie liggen dicht bij elkaar en blijven laag.** Het model kent de trainingsscènes niet beter dan de nieuwe. Volgens Astra's vervolgtabel is dit het geval "training en validatie laag": optimalisatie onderzoeken.
- **De benoeming staat vanaf update 150 op 100%.** Over alle officiële vragen is dat 99,98%. Het model zegt dus juist welke zone bedoeld is, maar duwt er niet juist naartoe.

| Gemiddelde per 150 updates | 1–150 | 301–450 | 751–900 | 1.351–1.500 |
|---|---|---|---|---|
| Klassenloss | 3,84 | 3,73 | 3,62 | 3,50 |
| Afstandsloss | 0,40 | 0,37 | 0,35 | 0,34 |
| Benoemloss | 0,37 | 0,006 | 0,007 | 0,006 |
| Gradiëntnorm (vóór clipping) | 14,7 | 4,1 | 6,1 | 9,6 |
| LoRA-gradiënt na clipping | 0,12 | 0,23 | 0,41 | 0,68 |
| RMS motortoken / tekst | 1,00 | 1,02 | 1,05 | 1,06 |

Ter vergelijking, nagerekend op alle trainingsscènes, met elke zone en richting even zwaar:
- **Uniform gokken:** klassenloss 3,89.
- **Altijd dezelfde verdeling:** 3,77.
- **Alleen bewegingsrichting en doelzone kennen:** 3,03.
- **Perfect:** 0,94.

De klassenloss daalde de hele run traag en lineair en kwam niet onder het niveau van "alleen richting en zone".

**Clipping.** Elke update werd geclipt op 1,0, met een mediane gradiëntnorm van 5,9. Dat gebeurde ook in de V-JEPA-pilot, waar de clipfactor tussen 0,04 en 0,33 lag. Beide runs hadden opwarming tot update 75 en dan een cosinus naar 0. Clipping en schema verklaren het verschil met V-JEPA dus niet. Ze kunnen wel verklaren dat beide runs traag leren.

**Motortoken.** De RMS-verhouding steeg van 0,99 naar 1,06. Er was geen waarschuwing (grens 1,3).

## Andere formuleringen (diagnostisch)

Kleur- en relatievragen van 25 validatiescènes, met LoRA:

| Formulering | Benoeming kleur / relatie | Beste klasse kleur / relatie | Regressie kleur / relatie |
|---|---|---|---|
| P0 (getraind) | 100% / 100% | 14,7% / 11,5% | 5,8% / 4,7% |
| P1 (directe vraag) | 94,2% / 100% | 9,3% / 10,2% | 4,7% / 4,5% |
| P3 ("The target is…") | 95,3% / 100% | 11,6% / 10,7% | 5,1% / 4,0% |

Onder elke formulering is het duwsucces even laag. Er is dus geen motorvaardigheid om over te dragen. De goede transfer naar P3 uit B3.4-1 gold voor 8 scènes die het model uit het hoofd kende.

## Wat we nu mogen claimen

| Claim | Oordeel |
|---|---|
| De Qwen3.5-policy leert de B3-taak op nieuwe scènes | **weerlegd** voor deze opzet en deze seed |
| De Qwen3.5-policy doet het beter dan de V-JEPA-policy | **weerlegd**: 13,3% tegenover 23,9% |
| De policy gebruikt de opdracht | aangetoond (vooral het zonewoord) |
| De policy gebruikt de beweging in de video | **nauwelijks**: geen effect op het succes (−0,8 punten). De duw verandert bij 50% van de paren, maar maar 18,7% verschuift in de goede richting |
| Het motortoken draagt richting en plaats van het blok | aangetoond, lineair en onvolledig (77–81%, R² 0,80–0,84) |
| Juist benoemen leidt tot juist duwen | weerlegd: 99,98% benoemd, 13,3% geduwd |
| Een langere of agressievere training zou slagen | onbekend |

Dit is één seed van variant B. Over A tegenover B tegenover C zegt deze run niets.

## Mogelijke vervolgstappen (vóór Astra's review)

Volgens de vooraf vastgelegde vervolgtabel valt deze run onder "training en validatie laag: optimalisatie onderzoeken". Mogelijke stappen, van goedkoop naar duur:

1. **Zonder GPU, uit de bewaarde uitvoer.** Een nieuwe motorkop trainen op de bewaarde verborgen toestanden van het motortoken. Daarmee scheid je "de kop leert slecht" van "de representatie volstaat niet". Er zijn alleen verborgen toestanden van validatievragen bewaard, plus 6 × 188 van trainvragen. Een eerlijke fit vraagt dus een split per scène binnen de validatieset.
2. **Een korte GPU-run met het checkpoint van update 1.500.** De verborgen toestanden van alle 3.000 trainingsclips uitlezen (±24.000 vragen, ±1 uur, ±3 CU) en daarop offline een motorkop trainen.
3. **Optimalisatie.** Een hogere leersnelheid voor motorkop en motortoken, minder strak clippen, of een constante leersnelheid. Elke variant is een volledige run van ±13 CU.
4. **De beweging zichtbaarder maken.** Meer frames of een langere tijdspanne dan 70 ms, of een groter verschil tussen de frames. Dat verandert de dataset en de vergelijking met V-JEPA, en hoort dus bij een nieuw ontwerp.

## Astra's review (18 december)

**Oordeel:** de officiële NO-GO is terecht. Astra rekende alle kerncijfers opnieuw uit tegen de MuJoCo-labels en kwam op dezelfde waarden. Daarna voerde ze stap 1 hierboven zelf uit, en een extra proef. Haar scripts staan in `astra_diagnose_2026-12-18/` in de runmap. De twee hoofdresultaten zijn hier opnieuw gedraaid, met identieke uitkomsten.

### De beweging: wel reactie, verkeerde richting

Van down naar up moet de juiste duw in elk paar dezelfde kant op verschuiven, gemiddeld +116,3 mm. De policy verschuift gemiddeld −7,6 mm:

| Doelzone | Nodige verschuiving down → up | Verschuiving van de policy |
|---|---|---|
| bottom | +114,3 mm | −1,7 mm |
| middle | +117,8 mm | −16,8 mm |
| top | +115,4 mm | +4,9 mm |

De gekozen klasse verandert bij 50,4% van de 2.400 paren. Maar slechts 18,7% verschuift in de goede richting. De policy reageert dus op het beeld, maar leerde de koppeling tussen beweging en nodige correctie nauwelijks.

### Nieuwe motorkoppen op de bewaarde motortoestanden (0 CU)

Kruisvalidatie binnen de 200 validatiescènes: vijf groepen per scène, telkens vier om te fitten en één om te testen. Dit is exploratief en vervangt de officiële score niet.

| Motorische uitlezing | Succes | Verlies bij andere beweging | Bekende kwartetten |
|---|---|---|---|
| Originele policy | 13,3% | −0,8 pt | 0/400 |
| Nieuwe kop, zelfde architectuur, 20 epochs | 17,5% | +8,0 pt | 4/400 |
| Ridge op de 49 succeslabels | 20,7% | +14,6 pt | 0/400 |
| Nieuwe kop op gestandaardiseerde kenmerken | 22,9% | +17,0 pt | 2/400 |
| **Twee regressiekoppen (down/up), richting voorspeld uit het motortoken** | **33,1%** | **+27,8 pt** | 23/400 |
| Idem, richting gemeten uit de pixels | 40,4% | +40,4 pt | 33/400 |

- De winst van de twee koppen tegenover de policy is +19,7 punten [16,9; 22,5]. Met alleen bekende relaties in de fitgroepen blijft het 32,6%.
- **Waarom twee koppen helpen:** voor dezelfde eindpositie kan een stijgend blok een duw van bijvoorbeeld +60 mm vragen en een dalend blok −60 mm. Een uitgang die twijfelt over de richting, belandt ertussen, waar geen enkele duw wint.
- **Ook zo blijven de kwartetten laag:** 23 van 400 bekende kwartetten, onder de baseline van 70. De uitlezing laat dus informatie liggen, maar de representatie is ook niet precies genoeg.

### Hybride controle: Qwen kiest de zone, een pixelmeting de toestand (0 CU)

De duw komt hier uit een regressie per gemeten bewegingsrichting. Die is getraind op de 1.000 relatiescènes van de trainingsset, met beide bewegingen en de drie doelzones. Ze krijgt:
- de zone die Qwen benoemt;
- uit de pixels van het eerste en laatste beeld: de plaats en verplaatsing van het blok, de oriëntatie en de draaiing, en de plaats van de gekozen zone.

Er komt geen verborgen simulatortoestand en geen label bij de evaluatie.

| Decoder | Succes | Bekende kwartetten | Kleur × beweging | Nieuwe kwartetten |
|---|---|---|---|---|
| Lineair | 73,2% | 110/400 | 109/400 | 219/800 |
| Kwadratisch | 75,7% | 139/400 | 129/400 | 278/800 |
| **Derdegraads** | **81,1%** | **182/400** | **162/400** | **364/800** |

Met de B3-evaluator haalt elke graad de vier criteria. Bij derdegraads:
- bekende kwartetten: +28,0 pt [21,5; 34,3];
- kleur × beweging: +24,5 pt [17,5; 31,3];
- zonder opdracht: verlies 41,7 pt;
- andere beweging: verlies 81,1 pt.

**Hoe dit te lezen (Astra en Claude):**
- Dit is een positieve controle voor het motorische deel: met een paar goede fysieke kenmerken is de taak goed op te lossen.
- **Qwen levert hier alleen de keuze uit drie zones**, en die was al bijna perfect (4.799 van 4.800, en al aangetoond in B3.3). Al het fysieke werk zit in de handgemaakte pixelmeting en de regressie. Dit resultaat zegt dus niets over de fysieke representatie van Qwen.
- De pixelmeting is gemaakt voor deze camera, dit oranje blok en deze zones. De graad is gekozen nadat de resultaten bekend waren.
- Het is een nuttige modulaire baseline: een eind-tot-eindpolicy moet uiteindelijk in de buurt komen om de moeite waard te zijn.

### Astra's besluit en vervolg

| Vraag | Antwoord |
|---|---|
| Optimalisatieprobleem? | Gedeeltelijk. Vooral de motorische uitlezing en het combineren van beweging, geometrie en doel schieten tekort. Clipping of leersnelheid als hoofdoorzaak is niet aangetoond. Geen 13 CU aan een willekeurige leersnelheidsvariant |
| Volgende stap | **Optie 2:** met `gen_01500` de motortoestanden van de trainingsclips uitlezen. Bewaar ook de beeldtokens en de verborgen toestand vóór het motortoken. Daarna de decoders offline vergelijken (0 CU), en pas dan de beste end-to-end integreren (±13 CU) |
| A en C | wachten tot de motorische vergelijking zin heeft |
| De beweging zichtbaarder maken? | **Nee.** De video bevat de informatie aantoonbaar. Behoud de vergelijking met V-JEPA |

**Kosten van optie 2 volgens Astra:** 24.000 vragen aan 0,175–0,28 s is 70–112 minuten zonder voorbereiding, dus ±3–6 CU.

**Voorgestelde beslisregel voor de offline decoderproef, vooraf vast te leggen.** Gemeten op de 200 validatiescènes van de pilot. De oorspronkelijke criteria blijven gelden voor de volledige policy.

| Resultaat met de nieuwe decoder | Beslissing |
|---|---|
| < 25% | Rechtstreeks gebruik van de beeldtokens onderzoeken |
| 25–40% | Conditionele decoder en fysieke supervisie verder onderzoeken |
| 40–60% | GO voor end-to-end integratie |
| ≥ 60% en beide kwartetcriteria gehaald | GO voor de vergelijking A/B/C |

**Voorgestelde architectuur (B3.4-2B-R):** een motorische decoder met expliciete fysieke tussenstappen. Uit het motortoken en de beeldtokens komt eerst een fysieke representatie. Hulplabels uit de simulator sturen die, zoals bewegingsrichting en snelheid, blokpositie en oriëntatie, en de plaats van de doelzone. Daarop volgen een bewegingsregime en actie-experts. Tijdens de inferentie krijgt het model alleen video en opdracht.

### Stap 2: het uitlezen (18 december: tweede poging geldig)

`scripts/b3_4_extract.py` met `configs/gate_b3_4_extract.yaml` en `notebooks/gate_b3_4_extract.ipynb`. Er wordt niet getraind. Het checkpoint van update 1.500 wordt geladen; de trainbare toestand moet de geregistreerde zijn (`7630ac34…`). Daarna komt elke vraag één keer aan bod, één voor één, zoals in de pilot.

| Set | Vragen | Clips |
|---|---|---|
| `train`: elke verschillende (clip, opdracht) uit de 1.500 updates, in volgorde van eerste update | 22.210 | 3.000 |
| `official`: de officiële validatievragen, opnieuw | 4.800 | 1.200 |

**Per vraag:**
- de uitvoer: 49 logits, de regressieduw en de drie benoemingskansen;
- de verborgen toestand op twee plaatsen: het laatste vraagtoken (waar de benoeming gelezen wordt) en het motortoken. Telkens uit de laatste laag (na de laatste norm, wat de motorkop leest) en aan de ingang van laag 16 en 24;
- de labels voor een offline decoder: de 49 winnende duwen, de regressiedoelduw, de beweging, de doelzone en het vraagtype.

Laag 16 is de eerste laag met een LoRA, dus haar ingang is nog de representatie van het onaangepaste model. Het "verborgen toestand vóór het motortoken" uit Astra's vraag is hetzelfde als de benoemingspositie: het laatste token vóór het motortoken.

**Per clip:** de 576 beeldtokens van de laatste laag. De video staat vóór de opdracht en het model leest van links naar rechts, dus die tokens hangen niet van de vraag af. De run controleert dat: elke volgende vraag over dezelfde clip moet dezelfde tokens geven.

**Controles:**
- **Eerst de officiële vragen.** Hun uitvoer moet die van de pilotrun zijn, op de ruis van de GPU na. Zo valt een verkeerd checkpoint of een verkeerde uitlezing meteen op. In de repetitie met een klein model waren uitvoer en verborgen toestanden bit voor bit gelijk aan die van de repetitierun.
- **De eerste poging (18 december, `b3_4_extract_1797584017_da0ab8bb`, 27 min, ±1,2 CU) stopte op die controle.** Ze eiste 98% dezelfde klasse en vond 94,5%. Het checkpoint was wel het juiste:
  - de logits verschillen gemiddeld 0,018, tegenover 0,87 tussen vragen over andere clips;
  - het duwsucces is 13,44%, tegenover 13,33% in de pilot;
  - de benoeming is 100% gelijk.

  De verschillen zitten alleen bij bijna-gelijke klassen: de twee beste logits van de pilot liggen mediaan maar 0,046 uit elkaar. Waar de beste klasse meer dan 0,05 voorligt (47% van de vragen), is 99,9% gelijk. De grens van 98% was te streng gekozen zonder die marges te kennen.
- **De controle is nu:**
  - benoeming ≥ 99% gelijk;
  - bij een duidelijke keuze van de pilot (voorsprong > 0,05) ≥ 99% dezelfde klasse;
  - duwsucces binnen 1 procentpunt;
  - gemiddeld logitverschil ≤ 0,1.

  De eerste poging haalt ze alle vier. De 24 officiële shards van die poging worden niet hergebruikt: de nieuwe run maakt alles met één videocache.
- **`verify`** controleert zonder model elke shard tegen zijn hash, zijn vragen, de lagen en de toestand. De vragen moeten elk precies één keer voorkomen, en de klassenduw moet de argmax van de logits zijn.
- **19 tests,** waaronder 11 soorten beschadiging die `verify` moet weigeren.

**Tweede poging (`b3_4_extract_1797586947_3cffb65e`): geldig.**
- **Duur:** 1 u 35 op een L4, ±4,4 CU. Dat is 0,176 s per vraag.
- **Alle 27.010 vragen en 4.200 clips** zitten in 84 shards (12,3 GB).
- **`verify` slaagt**, op Colab en opnieuw lokaal na de download.
- **De beeldtokens zijn byte voor byte die van de pilot:** dezelfde sha256 van de videocache. Ook binnen een clip gaven alle vragen dezelfde tokens. De kleine verschillen met de pilot komen dus uit de doorgang door het taalmodel, niet uit het beeld.
- **Tegen de pilot:**
  - 94,5% dezelfde klasse, en 99,9% bij een duidelijke keuze;
  - benoeming 100% gelijk;
  - duwsucces 13,44% tegenover 13,33%;
  - gemiddeld logitverschil 0,018.
- **De getrainde motorkop haalt op de trainingsvragen 13,9%** (kleur 13,9%, plaats 12,9%, relatie 14,5%) en op de officiële vragen 13,4%. Ook op wat ze 8 keer zag, doet ze het dus niet beter.
- **Lokaal:** `runs/b3/qwen35/b3_4_extract_1797586947_3cffb65e{,_shards}/`; op Drive in dezelfde map met `shards/`.

**Opslag:** 84 shards van ±150 MB (12,6 GB). Elke shard gaat naar Drive zodra ze af is, met een hashcontrole.

**Kosten:** ±2–2,5 uur op een L4, ±6–7 CU. Het harde maximum is 9 CU. Een gestopte run begint opnieuw.

**Voorstel voor stap 3**, de offline decoders met keuze binnen de trainingsset: [GATE_B3_4_2R_DECODERS_ONTWERP.md](GATE_B3_4_2R_DECODERS_ONTWERP.md). Een onafhankelijke review (20 december) gaf "GO met wijzigingen": de gaten in de beslisregel zijn gedicht, D5 gebruikt rijgemiddelden van de beeldtokens, het λ-rooster ligt lager, en er zijn een ondergrens zonder geometrie, een referentie op het bevroren model en een niet-lineaire decoder bijgekomen.

**Nog vast te leggen vóór de decoders worden vergeleken:**
- de lijst van decoders;
- dat ze trainen op `train` en beslissen op de 200 officiële scènes, volgens Astra's beslisregel.

De validatiescènes zijn al veel gebruikt voor analyses achteraf. Kies daarom niet nog eens achteraf.

## Kosten

- **Duur:** 4 u 34 op een L4, ongeveer 12,5 CU. De schatting was 13–14,5 CU.
- **Snelheid:** 8,7 s per update (mediaan). De videocache van 4.200 clips duurde 561 s.
- **GPU-geheugen:** piek 14,3 GB.
- **Eén poging, zonder hervatting.** Het CU-saldo is na de run 291,6.

## Gecontroleerd

- **Verificatie:** de job-verificatie en `verify` zijn geldig, zonder ontbrekende bestanden, en de Drive-kopie is geverifieerd.
- **De cijfers hierboven** komen uit `report.json`, `curve.json`, `updates.jsonl` en de records. De tabel met vaste duwen en de probe zijn hier opnieuw berekend met de labels van de dataset. De duwen van de policy zelf geven daarmee exact 13,33%, net als het rapport.
- **V-JEPA-vergelijking:** uit [GATE_B3_PILOT_RESULTATEN.md](GATE_B3_PILOT_RESULTATEN.md) en `metrics.jsonl` van die run.
- **Niet gecontroleerd:**
  - of een nieuwe motorkop op dezelfde representatie beter doet;
  - of de controles met de video van een andere scène en met de LoRA uit iets toevoegen (niet in deze run);
  - variatie tussen seeds.
