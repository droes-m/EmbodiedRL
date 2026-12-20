# B3.4 — ontwerp en vooraf vastgelegde criteria

**17 december 2026 · B3.4-0 en diagnose: BLOCKED (geregistreerd) · B3.4-1 gedraaid: officieel niet geslaagd, de klassen-uitgang wel perfect ([resultaten](GATE_B3_4_1_RESULTATEN.md)) · B3.3b gedraaid**

Aanleiding: [de resultaten van B3.3](GATE_B3_3_RESULTATEN.md) en Astra's review daarvan. Plaats in het geheel: [onderzoeksagenda, B3.4](ONDERZOEKSAGENDA_NA_B3.md).

## Waarom deze volgorde

Twee bevindingen sturen B3.4.

1. **Qwen3.5-4B legt de koppeling tussen woord en beeld al**, maar niet vanuit de robotzin. Bij de directe vraag is 59% van de clips volledig juist, bij de robotzin 0%.
2. **De motoruitgang van de pilot onderscheidt "bottom" en "middle" niet.** Op 512 van de 600 validatieclips geeft ze voor "the bottom zone" en "the middle zone" dezelfde duw. Het typische verschil is 0,6 mm, tegenover 31,7 mm tussen middle en top. Dat heeft Claude nagerekend en Astra bevestigd. Zelfs perfecte kennis van de doelzone helpt de oude policy daardoor niet (Astra's replay: 27%).

De oorzaak van punt 2 is **niet** bekend. Ze kan in de motoruitgang zitten, maar ook in de projector, de taalrepresentatie of de supervisie. B3.4 meet dat daarom apart (sectie 4).

| Stap | Vraag | Kosten (raming) |
|---|---|---|
| **B3.4-0** | Rekent flash-linear-attention hetzelfde als PyTorch, ook voor gradiënten? Wat kost een echte update? | ±1 CU |
| **B3.4-1** | Kan de Qwen3.5-policy 152 vragen over 16 clips uit het hoofd leren, met de drie zones uit elkaar? | ±2 CU |
| **B3.3b** | Vindt het ongewijzigde model de zone met een beschrijving van de scène vóór de robotzin? | ±2 CU |
| Daarna | Volledige runs: Qwen3.5 met en zonder benoemen, daarna verwisseld benoemen | ±10–18 CU per run (te meten in B3.4-0) |

B3.4-0 en B3.4-1 vormen één Colab-job ([notebook](../notebooks/gate_b3_4_start.ipynb), [config](../configs/gate_b3_4_start.yaml)), met een harde grens van 4,2 CU. B3.3b is een aparte job ([notebook](../notebooks/gate_b3_3b.ipynb), [config](../configs/gate_b3_3b.yaml)) met een grens van 2,9 CU. Ze kunnen tegelijk lopen.

## 1. De Qwen3.5-policy

Code: [qwen35_policy.py](../src/embodied_rl/b3/qwen35_policy.py), [qwen35_train.py](../src/embodied_rl/b3/qwen35_train.py).

```text
clip (8 beelden) ──► bevroren encoder + merger van Qwen3.5 ──► 576 tokens (één keer berekend)
                                                                    │
prompt:  <video> {robotzin} Which zone is the target: bottom, middle or top? Answer with one word. <assistant> <MOTOR>
                                                                    │
                        Qwen3.5-4B (bevroren) + LoRA op lagen 16–31 │
                                                                    ├─► taaluitgang op het laatste vraagtoken: bottom / middle / top
                                                                    └─► motortoken ──► 49 klassen + duwafstand (motoruitgang van de pilot)
```

- **Eén doorgang**, zowel bij training als bij uitvoering. De taaluitgang voorspelt alleen het volgende woord. Dat woord wordt nooit aan de invoer toegevoegd, dus het motortoken ziet geen antwoord. Getest: benoemen geeft geen gradiënt op de motoruitgang.
- **Eigen posities van Qwen3.5.** De beeldtokens krijgen de M-RoPE-posities die het model zelf berekent. Getest met een klein model: met de LoRA uit is het benoemen exact het B3.3-antwoord.
- **Getraind:** het motortoken, de motoruitgang (zoals in de pilot) en een LoRA met r=8 en α=16 op elke projectie van de aandacht in de laatste 16 van de 32 lagen: q, k, v, o in de volle aandachtslagen; qkv, z en out in de lineaire. Met de LoRA uit moet het model exact zijn oude antwoorden geven.
- **Loss:** de motorloss van de pilot (49 klassen + 0,5 × duwafstand) + μ × benoemloss, met μ = 0,2.
  - De benoemloss is −log van de kans op het juiste woord, alle vormen samen ("bottom", "Bottom", " bottom", " Bottom"). Dat is de uitlezing `all_forms` van B3.3, niet de officiële `first_token`: voor een loss moeten de vormen met spatie meetellen. De prompt en de toestand zijn die van B3.3.
  - Alleen bij kleur- en relatievragen: een plaatsvraag zegt de zone zelf.
  - Achtergehouden relaties zitten nooit in de training.
  - Beide losses worden over de update gesomd en gedeeld door het aantal vragen. Omdat 104 van de 152 vragen benoemd worden, weegt benoemen effectief 0,2 × 104/152 ≈ 0,14. Elke update logt `loss_total`, `named` en de gewogen benoembijdrage apart.
- **Verwisseld benoemen** (de semantische controle) zit erin, maar is nog niet gebruikt: bottom → "top", middle → "bottom", top → "middle".
- **Opvulling** gebeurt rechts, na het motortoken. Getest met het kleine model; B3.4-0 controleert het opnieuw op de L4.

## 2. B3.4-0 — kernels en kosten

Script: [b3_4_kernels.py](../scripts/b3_4_kernels.py). Twee processen met dezelfde policy, seed en beslissing:

- `torch`: de PyTorch-referentie;
- `fla`: flash-linear-attention 0.6.1.

Er wordt geen `kernels`-pakket geïnstalleerd, en het laden gebeurt met `use_kernels=False`.

| Meting | Wat |
|---|---|
| Correctheid | Eén relatievraag, vooruit en terug, met gradient checkpointing. Vergeleken: de 49 logits, duw, benoeming, elk lossdeel (klassen, afstand, benoemen) en elke trainbare gradiënt |
| Opvulling | Vier **verschillende** clips, afwisselend de kortste en de langste prompt: samen en één voor één, zowel de uitgangen als de opgetelde gradiënten (met checkpointing). Eén keer vanaf de beginwaarden, één keer na de korte training, met een werkende LoRA |
| Lossbalans | Op drie representatieve updates (acht clips elk): de grootte van de LoRA-gradiënt van de motorloss en van 0,2 × benoemloss, en hun cosinus. Vóór en na de korte training |
| Snelheid en geheugen | Updates met 1, 2 en 4 vragen per microbatch, telkens vanaf **dezelfde beginwaarden**. Geheugen vol wordt genoteerd, niet fataal |
| Korte training | 20 AdamW-updates van 16 vragen vanaf de beginwaarden: lossdelen, gradiëntnorm per groep, en of alles eindig blijft. Daaruit de duur van B3.4-1 en van een volledige run |

**Toleranties**, herzien door Astra na de eerste L4-run (sectie 8). Ze gelden vanaf nu voor `fla` tegenover `torch` en voor een groep tegenover één voor één. Ze liggen vooraf vast, niet relatief tot de gemeten ruis: met maar vier voorbeelden kan zo'n grens toevallig te soepel of te streng uitvallen.

| Grootheid | Grens |
|---|---|
| Verschil in duw | ≤ 3 mm (een halve stap van het actieraster) |
| Verschil in log-kans van een benoeming | ≤ 0,25 |
| Cosinus van de 49 logits (gecentreerd) | ≥ 0,99 |
| Totale gewogen loss | ≤ 1% relatief |
| Elk lossdeel | absoluut ≤ max(0,03; 1% van de referentie) |
| Gradiëntcosinus per groep (motortoken, rest van het motorhoofd, LoRA) | ≥ 0,995 |
| Normverhouding per groep | 0,9 – 1,1 |
| Gradiëntcosinus per tensor (vanaf 0,001 van de grootste norm) | alleen een waarschuwing onder 0,98 |
| Ontbrekende of niet-eindige gradiënten | 0 |

**Groep tegenover één voor één.** Hier telt ook hoeveel de losse gradiënten elkaar opheffen:
- R = ‖Σ gᵢ‖ / Σ ‖gᵢ‖ geeft aan hoeveel ze opheffen;
- E = ‖g_groep − Σ gᵢ‖ / Σ ‖gᵢ‖ is de fout, relatief tot hun totale grootte.

Bij R ≥ 0,2 gelden de gewone grenzen. Bij R < 0,2 mag de normverhouding afwijken, zolang E ≤ 0,10.

**Mag B3.4-1 starten?** Alleen als het script zonder fout eindigt. De job start de overfitproef niet als B3.4-0 of het kopiëren van zijn resultaten mislukt (getest). Geen start bij:

| Resultaat van B3.4-0 | Gevolg |
|---|---|
| `fla` faalt, een niet-eindige waarde, een ontbrekende gradiënt | stop |
| flash-linear-attention niet gebruikt (de fallback `chunk_gated_delta_rule` verschijnt) | stop |
| Een afwijking buiten de toleranties, groot of klein | stop, eerst beoordelen |
| Opvulling buiten de toleranties, vóór of na de korte training | stop |
| De PyTorch-referentie past niet in het geheugen | stop: eerst een kleinere referentieproef |
| Microbatch 4 past niet, 2 of 1 wel | doorgaan met de grootste die past. De loss van een update blijft gelijk |
| Geen enkele microbatch past | stop |

Een andere gekozen klasse vlak bij een afrondingsgrens wordt gemeld, maar is geen reden om te stoppen.

## 3. B3.4-1 — uit het hoofd leren

Script: [b3_4_overfit.py](../scripts/b3_4_overfit.py).

**De set:** acht trainingsscènes, door Astra gekozen.

| Scène | Onder | Midden | Boven |
|---|---|---|---|
| 00000 | rood | zwart | bruin |
| 00013 | bruin | grijs | zwart |
| 00094 | grijs | bruin | rood |
| 00595 | zwart | rood | grijs |
| 00064 | groen | bruin | paars |
| 00007 | paars | groen | rood |
| 00262 | grijs | paars | groen |
| 00302 | groen | zwart | paars |

- Elke kleur komt vier keer voor, en op elk van de drie posities. Nagekeken op de labels.
- Met beide bewegingen zijn dat 16 clips en **152 vragen**: 48 kleur-, 48 plaats- en 56 relatievragen. Twee scènes missen de achtergehouden relaties.

**De training:**
- naming correct, μ = 0,2;
- de leersnelheden van de pilot, constant na 20 updates opwarming;
- microbatch 4, of wat B3.4-0 koos; 16 vragen per update;
- hooguit 300 updates. Elke vraag komt dan 31 of 32 keer langs, tegenover ongeveer 100 keer bij Controle 1.

**Wanneer geëvalueerd:** vóór de training, en daarna vanaf update 100 elke 50 updates. De run stopt:
- bij de eerste evaluatie waarop alles slaagt;
- na 300 updates;
- of 10 minuten vóór de tijdslimiet van de stap, met dan nog een laatste evaluatie.

**Grenzen** (Astra, vooraf vastgelegd). Alle grenzen gelden voor de regressie-uitgang, de officiële duw.

| Controle | Grens | Op deze set |
|---|---|---|
| Benoeming juist (kleur- en relatievragen) | ≥ 95% | 99 van 104 |
| Duwsucces | ≥ 90% | 137 van 152 |
| Duwsucces per antwoordzone | ≥ 80% voor elke zone | 37/46, 48/60, 37/46 |
| Clips met alle vragen juist (8 à 10 per clip) | ≥ 75% | 12 van 16 |
| Verlies zonder opdracht ("Push the orange block.") | ≥ 25 procentpunt | |
| Verlies met de clip van de omgekeerde beweging | ≥ 25 procentpunt | |
| Bevroren gewichten en tekstantwoorden met de LoRA uit | ongewijzigd | |

**De twee verliescontroles:**
- draaien zodra de policy de eerste vier grenzen haalt;
- draaien bij een mislukking toch één keer, op de laatste evaluatie. Zo weten we of het model al iets van opdracht of beweging gebruikt.

Volgens Astra kan een policy zonder opdracht hooguit 60 van de 152 vragen oplossen, en een policy die de beweging negeert hooguit 76.

**Bevestiging van een geslaagde run:** de getrainde parameters worden bewaard, gewist en weer ingeladen. Daarna worden alle 152 vragen één voor één opnieuw gesteld, en die moeten de grenzen ook halen.

**Extra gerapporteerd**, op Astra's vraag:
- succes per vraagtype, en per vraagtype en zone;
- voor elk paar zones (bottom–middle, middle–top, bottom–top) bij de plaatsvragen van dezelfde clip:
  - het mediane verschil in duwafstand;
  - hoe vaak de duw gelijk is;
  - hoe vaak de klasse gelijk is;
- succes van de 49 klassen naast dat van de regressie.

**Andere formuleringen** (Astra, na B3.3b; [GATE_B3_3B_RESULTATEN.md](GATE_B3_3B_RESULTATEN.md)). Bij update 0 en op het eindcheckpoint krijgt dezelfde policy de 104 kleur- en relatievragen ook in P1 (directe vraag) en P3 ("The target is the zone directly below the red one."), telkens met en zonder LoRA. Per variant wordt bewaard:
- benoeming, duw en klasse;
- de verborgen toestanden (`phrasing_*.jsonl`, `hidden_{direct,target}_*.npz`).

Nooit getraind en niet beslissend. Zo meten we of de motoruitgang kennis gebruikt waarop ze niet getraind is. Een voorbeeld: duwsucces onder P0, maar niet onder P1 ondanks een juiste benoeming onder P1, wijst op een koppeling aan de getrainde formulering. De reserve aan het eind gaat daarvoor van 600 naar 900 s.

**Bewaard voor latere analyse**, al tijdens de run weggeschreven en na elke evaluatie naar Drive gekopieerd:
- per evaluatie elke voorspelling: duwafstand, gekozen duw en klasse, de 49 logits, de drie benoemingskansen, de geraakte zone (`predictions_update_*.jsonl`);
- de verborgen toestanden vóór en op het motortoken, in fp16 (`hidden_update_*.npz`, ongeveer 1,6 MB per evaluatie);
- per update de lossdelen (klassen, afstand, benoemen, gewogen benoemen, totaal), het aantal benoemde vragen, de gradiëntnorm per groep en of er geknipt werd (`updates.jsonl`);
- de getrainde parameters (`trainable.pt`).

**Vooraf vastgelegde interpretatie als B3.4-1 faalt:**

| Patroon na 300 updates | Volgende stap |
|---|---|
| Benoemen en duwsucces stijgen nog duidelijk | langere overfit |
| Benoemen bijna perfect, duwsucces stagneert | motorische representatie onderzoeken (probe op de bewaarde toestanden) |
| Beide blijven laag | eerst optimalisatie, LoRA en lossbalans |
| Klassen sterk, regressie zwak | regressieloss en motordecoder onderzoeken |

Een mislukking na 300 updates bewijst geen fundamentele grens van de architectuur.

## 4. Waar zit een fout? (Astra's eerste aanvulling)

Elke benoemde vraag valt in één van vier vakken:

| | Duw juist | Duw fout |
|---|---|---|
| **Benoeming juist** | beide uitgangen werken | wijst op de motorische koppeling, de precisie of de beweging |
| **Benoeming fout** | een andere representatie, een foute taaluitlezing of toeval | mogelijk een probleem met begrip of met de gedeelde representatie |

Samen met de zonescheiding is dat een **foutanalyse, geen causale diagnose**. Een foute benoeming bewijst niet dat het model de opdracht intern verkeerd begreep: in B3.3 bevatte de robotzin meer kennis dan de uitlezing toonde.

**Wat dit niet meet:**
- **De projector van de pilot.** De Qwen3.5-policy heeft die niet, want ze gebruikt Qwen's eigen merger.
- **De motorische verborgen toestand.** Nog geen probe. Wel worden de toestanden vóór en op het motortoken bewaard, zodat een probe achteraf kan.

## 5. B3.3b — vier formuleringen

> **Gedraaid op 17 december:** P2 faalt. P3 ("The target is the zone directly below the red one.") slaagt voor alle grenzen. Zie [GATE_B3_3B_RESULTATEN.md](GATE_B3_3B_RESULTATEN.md).

Een gecontroleerde vergelijking, vooraf vastgelegd in de config.

**Vaste instellingen:**
- dezelfde vragen, uitlezing en grenzen als B3.3 v2;
- op 100 relatiescènes van val die nog geen vraag gebruikte: `val_relation_00200` tot `00299` (de visuele probes van B3.3 gebruikten ze wel);
- met flash-linear-attention: in de kerneltest gaf het 28 van de 28 dezelfde antwoorden.

| | Formulering (relatievraag) | Rol |
|---|---|---|
| **P2** | Three coloured zones lie above each other. Push the orange block into the zone directly above the green one. Which zone is the target: … | **beslist** |
| P0 | Push the orange block into the zone directly above the green one. Which zone is the target: … | robotzin van B3.3 |
| P3 | The target is the zone directly above the green one. Which zone is the target: … | zonder de duw |
| P1 | Three coloured zones lie above each other. Which zone is directly above the green one: … | directe vraag van B3.3 |

Na de run komt er ook het gepaarde verschil P2 − P0, met een bootstrap per scène. De grens zegt of P2 goed genoeg is; het verschil zegt of de beschrijving van de scène aantoonbaar helpt. Dat kan uit de bewaarde antwoorden. Het laden gebeurt met `use_kernels=False`, en welke implementatie liep, staat in het verslag.

**Beslisregel:**
- Haalt P2 alle B3.3-grenzen, dan krijgt een motorpilot met Qwen3.5 en P2 de status van een **vooraf vastgelegde** proef.
- Faalt P2, dan kan B3.4 met Qwen3.5 nog steeds, maar als **exploratieve** proef.
- Na de resultaten komen er geen formuleringen bij.

## 6. Na B3.4-0, B3.4-1 en B3.3b

- **Zelfde zin voor beide architecturen.** De volledige runs gebruiken de gekozen formulering (P2 als die slaagt, anders P0). Een latere vergelijking met V-JEPA en Qwen3-4B gebruikt diezelfde zin.
- **B3.4-1 zelf gebruikt P0**, omdat het alleen een technische proef is.
- **Volgorde van de volledige runs** (Astra):
  1. Qwen3.5 met juist benoemen;
  2. Qwen3.5 zonder benoemen;
  3. Qwen3.5 met verwisseld benoemen.

  Alleen 1 tegenover 3 zegt iets over de bestaande betekenis van de woorden.
- **De besliscriteria van de pilot blijven**, met de nieuwe kwartetten als hoofdvergelijking tussen de benoemvarianten.
- **μ ligt vast na B3.4-0**, op basis van de gemeten lossbalans.

## 7. Verwerkt na Astra's pre-flight review

| Punt van Astra | Verwerkt |
|---|---|
| Een crash van B3.4-0 hield de overfit niet tegen | de job start een stap met `requires` alleen als die stap en het kopiëren slaagden (getest) |
| De vergelijking aanvaardde 100× grotere gradiënten en omgekeerde logits | normverhouding per groep, ontbrekende en niet-eindige gradiënten, logitcosinus en elk lossdeel; negatieve tests voor elk |
| De opvultest gebruikte één clip en alleen de voorwaartse pas | vier clips, twee lengtes, ook de gradiënten, vóór en na de korte training |
| De 20 updates begonnen na 9 eerdere | elke snelheidsmeting en de korte training starten vanaf de bewaarde beginwaarden |
| De lossbalans kwam uit één scène | drie updates van acht clips, plus de cosinus tussen beide gradiënten |
| Te weinig bewaard | ruwe voorspellingen, logits, verborgen toestanden, lossdelen en checkpoint, al tijdens de run |
| Controles ook bij mislukking, bevestiging bij succes | beide toegevoegd |
| Niet-eindige waarden alleen gerapporteerd | `clip_grad_norm_(error_if_nonfinite=True)` en een controle van de gewichten na elke update |
| Of flash-linear-attention echt gebruikt wordt | B3.4-0 en B3.4-1 stoppen als de fallback van de lineaire aandacht verschijnt |
| B3.3b: kernels expliciet | `use_kernels=False` en de gebruikte implementatie in het verslag |

**Gevonden tijdens het herstel:** de nieuwe opvultest faalde eerst ook lokaal, en dat bleek een fout in de controle zelf. Na een trainingsupdate bleven de gradiënten van die update aan de parameters hangen. Daardoor telde de groep-backward ze mee, de losse vragen niet. Elke controle maakt de gradiënten nu eerst leeg, en een test zet er bewust oude gradiënten op. Model en loss waren in orde: met `autograd.grad` waren de gradiënten exact gelijk.

**Wat ongewijzigd blijft:** de acht scènes, de 152 vragen, de LoRA, de leersnelheden, μ = 0,2, 300 updates, en "alle vragen van een clip juist".

## 8. Eerste L4-run van B3.4-0 en de diagnose

**Run** `b3_4_start_1797519060_70854c0c` (17 december, 12 minuten, ±0,6 CU). Gestopt op de toleranties van toen, dus B3.4-1 startte niet. Die run blijft als gefaald geregistreerd; de nieuwe grenzen gelden alleen voor wat volgt.

| Bevinding | Waarde |
|---|---|
| flash-linear-attention gebruikt | ja (de fallback verscheen alleen bij torch) |
| Update van 16 vragen, microbatch 4 | 9,4 s; overfit van 300 updates ±47 min; volledige run ±3,9 u |
| Per vraag, microbatch 1 / 2 / 4 | 0,57 / 0,55 / 0,63 s |
| Piekgeheugen | 10,5 GB |
| fla tegenover torch, één vraag | duw 1,43 mm, log-kans 0,105, totale loss 0,25%, gradiëntcosinus per groep ≥ 0,998, normverhouding 0,97 |
| Ruis van torch zelf, groep tegenover los | duw 1,28 mm, log-kans 0,108 |
| fla, groep tegenover los, vóór training | duw 2,69 mm, log-kans 0,117, normverhouding 1,006 |
| fla, groep tegenover los, **na 20 updates** | duw 4,1 mm, een andere klasse, normverhouding van het hoofd **0,243**, een tensor met cosinus **−0,97** |
| Lossbalans (benoemen tegenover motor, LoRA) | 0,91 vóór, 0,68 na; cosinus ≈ 0 |
| Clipping | alle 20 updates; globale factor 0,03 – 0,23 |

**Astra's oordeel:**

| Onderdeel | Beslissing |
|---|---|
| fla als trainingskern | conditional GO |
| Diagnoserun (±0,5 CU) | GO |
| B3.4-1 | NO-GO tot de diagnose |
| B3.3b | GO |
| μ = 0,2 en globale clipping | behouden |

Met de nieuwe grenzen slaagt de vergelijking van fla en torch op één vraag; de totale loss verschilt 0,247%. Onverklaard blijft de afwijking na 20 updates. Twee aanwijzingen van Astra:
- het **motortoken** draagt 87% van de gekwadrateerde gradiënt van het motorhoofd, en loopt door alle lagen;
- de vier testvragen zijn scheef verdeeld: de korte prompts zijn allemaal *down* en *bottom*, de lange allemaal *up* en *top*.

**De diagnose** ([b3_4_diagnose.py](../scripts/b3_4_diagnose.py), config `gate_b3_4_diagnose.yaml`):
1. `fla` traint 20 updates en bewaart de gewichten met de toestand van AdamW. `torch` laadt precies die toestand; beide controleren de hash van de gewichten en van de videotokens.
2. **Gemengd:** de vier vragen van B3.4-0, samen tegenover één voor één. Per groep R, E, cosinus en normverhouding. De losse vragen vergelijken ook fla met torch per vraag.
3. **Zelfde lengte:** vier andere clips met dezelfde promptlengte, dus batchen zonder opvulling.
4. **Kunstmatige opvulling:** elke vraag alleen, zonder en met vier extra gemaskeerde tokens. Zelfde video, opdracht, doel en batchgrootte.
5. **Update 21** vanaf de bewaarde optimizertoestand, in microbatches van 4 en van 1: verandert het verschil de stap per groep?

Alle gradiënten per tensor, de losse gradiënten en de stappen worden bewaard.

**Vooraf vastgelegde beslisregel:**

| Uitkomst | Gevolg |
|---|---|
| Een hash verschilt, fla valt terug op PyTorch, of fla wijkt af van torch op één vraag | **geblokkeerd** |
| Opvulling op één vraag faalt alleen bij fla | **geblokkeerd** |
| Alles slaagt. Bij R < 0,2: E ≤ 0,10 én E van fla hooguit 2× die van torch (of 0,02) | **microbatch 4**: B3.4-1 met de nieuwe grenzen |
| fla klopt per vraag, maar batchen niet | **microbatch 1**: B3.4-1 traint en evalueert één vraag tegelijk (Astra's terugvaloptie; even snel) |

"Vergelijkbaar met torch" (2× of 0,02) is mijn invulling van Astra's voorwaarde. Update 21 wordt beschreven, niet getoetst.

**Resultaat van de diagnose** (run `b3_4_diagnose_1797526721_c5a1399c`, 11 minuten, ±0,5 CU): volgens de regel **geblokkeerd**. Twee redenen: "fla wijkt af van torch op één vraag" en "opvulling op één vraag faalt alleen bij fla". Beide komen uit de gradiënt van het motortoken:

| Meting | fla | torch (referentie) |
|---|---|---|
| fla tegenover torch per vraag: motortoken, cosinus / normverhouding | 0,995 – 0,9998 / 0,88 – 1,05 | – |
| Vraag 3: verschil in benoemloss | 0,045 (grens 0,03) | – |
| Opvulling op één vraag: motortoken, laagste cosinus / normverhouding | **0,972** / 0,91 – 1,04 | 0,998 / **0,90** – 1,03 |
| Opvulling op één vraag: verschil in log-kans van de benoeming | ≤ 0,001 | tot 0,114 |
| Zelfde lengte, groep tegenover los: motortoken, cosinus / normverhouding | 0,995 / 0,86 | **0,986 / 0,78** |
| Gemengde batch: R / E van het motortoken | 0,92 / 0,055 | 0,92 / 0,046 |
| Update 21, microbatch 4 tegenover 1: cosinus per groep | ≥ 0,997 | ≥ 0,9986 |
| Update 21, fla tegenover torch: cosinus / normverhouding per groep | ≥ 0,997 / 0,988 – 0,997 | |

- De afwijking uit B3.4-0 (normverhouding 0,243, cosinus −0,97) kwam **niet terug**. Die run had bij update 20 een piek in de gradiënt van het hoofd (32,9); deze run, vanaf dezelfde beginwaarden, had daar 15,2. De training met fla is dus niet bit-exact herhaalbaar.
- Het motortoken draagt de gradiënt van het hoofd (13,9 van 15,2 bij update 20) en is in beide implementaties de onrustigste groep. torch zelf zakt even ver onder de grenzen.
- Lezing van Claude, nog te beoordelen door Astra: ruis in de gradiënt van het motortoken bij bf16, geen fout in fla. De praktische vraag van update 21 is gelijk.

**Extra logging voor B3.4-1**, op Astra's vraag:
- de gradiëntnorm van het motortoken en van de rest van het motorhoofd apart;
- de LoRA-gradiënt vóór en na clipping;
- hoe ver elke groep werkelijk verschoof.

Stagneert de overfit terwijl het motortoken de clipping domineert, dan is clipping per groep de eerste kandidaat voor een vervolgexperiment.

## 9. Besluit: B3.4-1 als exploratieve overfit

**Astra, 17 december 2026**, na de diagnose:

| Onderdeel | Beslissing |
|---|---|
| Kernelcontrole en diagnose | blijven geregistreerd als **BLOCKED** |
| fla voor exploratieve training | GO |
| B3.4-1 met microbatch 1 | **GO** |
| Microbatch 4 | voorlopig niet |
| Derde kernelrun | nee |
| Clipping 1,0, leersnelheden, μ, seed 101, 300 updates, P0, criteria | ongewijzigd |
| Tweede seed voor de overfit | niet nodig |

**Haar argumenten:**
- **Vraag 3 van `same_length` wijkt ook af.** Die vraag gaat één voor één en zonder opvulling, en toch geeft fla tegenover torch een cosinus van 0,972 voor het motortoken. Dat is bijna gelijk aan die van de verdachte opvultest (0,971). De afwijking hangt dus niet aan opvulling. De diagnose vergeleek die vragen niet per vraag; bij een volgende vergelijking gaan alle losse vragen mee.
- **De stap na AdamW komt overeen.** Ze speelde de gradiënten opnieuw af door de bewaarde AdamW-toestand. Voor de twee meest afwijkende vragen geeft dat stappen met een cosinus van 0,9969 en 0,9961. Zonder de beweging die AdamW zonder gradiënt toch zou maken, daalt de cosinus van update 21 voor het motortoken (fla tegenover torch) van 0,9970 naar 0,9891. De ruwe gradiënten blijven we dus volgen.
- **Haar conclusie:** waarschijnlijk numerieke gevoeligheid van het motortoken in bf16. Een fout in fla is niet aangetoond, maar ook niet volledig uitgesloten. Het resterende risico is aanvaardbaar voor een exploratieve proef.
- **Herhaalbaarheid:** de twee trajecten van 20 updates wijken al vanaf update 1 af. Het bronarchief en de voorbereiding verschilden ook, dus dat ligt niet zeker aan fla alleen.

**Uitvoering** ([gate_b3_4_overfit.yaml](../configs/gate_b3_4_overfit.yaml), een aparte job zonder kernelstap):
- **één vraag per microbatch en per evaluatie.** Er is geen opvulling tussen vragen, en een update telt nog altijd 16 vragen;
- **de microbatch van een oud kernelrapport wordt nooit overgenomen** (getest);
- **meer tijd:** de stap mag 90 minuten duren en de training stopt 15 minuten vóór die grens. Geschat: 46 minuten training en ±12 minuten evaluaties één voor één. Budget hooguit 4,7 CU;
- **extra logging per update:**
  - de stap van het motortoken relatief tot zijn grootte;
  - de RMS van het motortoken tegenover die van de tekstembeddings;
  - de hash van de beginwaarden en het reviewbesluit in het verslag;
- **de P1- en P3-evaluatie** bij update 0 en op het eindcheckpoint (sectie 3).

Stagneert de overfit terwijl de LoRA te weinig beweegt, dan is clipping per groep de eerste interventie. Een lagere leersnelheid voor het motortoken is de tweede.

**Grenzen voor toekomstige kernelvergelijkingen**, Astra's voorstel voor technische bruikbaarheid (niet voor strikte numerieke gelijkheid):

| Grootheid | Grens |
|---|---|
| Duw / log-kans / logitcosinus / totale loss | ≤ 3 mm / ≤ 0,25 / ≥ 0,99 / ≤ 1% |
| Losse lossdelen | alleen een waarschuwing |
| LoRA en rest van het hoofd: cosinus / normverhouding | ≥ 0,995 / 0,9 – 1,1 |
| Motortoken: cosinus / normverhouding | ≥ 0,95 / 0,8 – 1,2 |
| Werkelijke AdamW-stap per groep: cosinus / normverhouding | ≥ 0,995 / 0,9 – 1,1 |
| Ontbrekende of niet-eindige waarden | 0 |

Ze zijn nog niet in code gezet, want er volgt nu geen kernelrun.

## Gecontroleerd

- **Alle tests slagen**, ook de negatieve tests van de kernelvergelijking en de job-afhankelijkheid. Met een klein willekeurig Qwen3.5-model en de echte processor:
  - het benoemen is het B3.3-antwoord;
  - opvullen verandert niets, ook niet aan de gradiënten;
  - met de LoRA uit antwoordt het model als het origineel;
  - een update traint alleen de motordelen.
- **Generale repetities op de Mac** met dat kleine model en echte clips:
  - B3.4-0 geeft alleen de verwachte stopreden: flash-linear-attention ontbreekt lokaal;
  - B3.4-1 neemt de microbatch over uit B3.4-0, schrijft alles weg, spiegelt naar een tweede map, en bevestigt na herladen (hooguit 0,002 mm verschil);
  - B3.3b loopt van begin tot eind, en de 28 referentieprompts zijn exact;
  - de diagnose loopt van begin tot eind. Met het kleine model op de CPU geeft ze alleen de verwachte stopreden: geen flash-linear-attention.
- **De nieuwe grenzen op de gegevens van de eerste L4-run:** fla tegenover torch slaagt. Tests met de bf16-ruis van die run, met omgekeerde logits, 100× grotere gradiënten, opheffende gradiënten en elke uitkomst van de beslisregel.

**Niet gecontroleerd:**
- het echte 4B-model, en de snelheid en het geheugen op de L4;
- of de grenzen haalbaar zijn.
