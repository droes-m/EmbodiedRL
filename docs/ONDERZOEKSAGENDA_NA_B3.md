# Onderzoeksagenda na Gate B3 — hoe leert een taalmodel een robot besturen?

**Onderzoeksvoorstellen · 16 december 2026 · concept**

> Hoe kunnen we een voorgetraind taalmodel met weinig robotdata leren handelen, terwijl het zijn bestaande kennis blijft gebruiken om nieuwe opdrachten te begrijpen?

**Eerst B3 afronden.** De [B3-pilot en taalvergelijking](GATE_B3_ONTWERP.md) blijven ongewijzigd. De nummers hieronder zijn werktitels. Voor elk vervolgexperiment leggen we vooraf de vergelijking, de minimale relevante winst en het rekenbudget vast.

| Stap | Wat veranderen we? | Doorslaggevende vraag |
|---|---|---|
| B3 | Gewone versus verwisselde woordbetekenissen | Leert de robot nieuwe combinaties sneller of beter met de oorspronkelijke woordbetekenis? |
| B3.3 | V-JEPA 2.1 vergelijken met de visuele encoder en de volledige beeld-taalkoppeling van Qwen3.5-4B | Kan Qwen de juiste zone al aanwijzen vóór het de robot leert besturen? |
| B3.4 | Een extra trainingsdoel: de bedoelde zone in woorden benoemen | Kiest de robot vaker het juiste doel als Qwen dat doel ook leert benoemen? |
| B3.5 | Fysieke gevolgen voorspellen tijdens training (a) en duwen vergelijken tijdens uitvoering (b) | Hoeveel extra missers voorkomen we door Qwens eerste voorstel te controleren, en hoeveel tijd kost dat? |
| B3.6 | Een motorische module overzetten naar een ander taalmodel | Heeft het ontvangende model minder robotvoorbeelden nodig dankzij de geleerde module? |
| B4 | Opnieuw observeren en bijsturen, daarna zelf kiezen tussen handelen, stoppen, redeneren en opnieuw kijken | Herstelt het model zelfstandig, en weet het welke stap het daarvoor nodig heeft? |
| B5 | Reinforcement learning (RL) op eigen trajecten | Leert het model een taak correct af te ronden zonder de beloning te misbruiken? |

**Na B3 bepaalt de foutanalyse welke proef voorrang krijgt.** Bij zwakke doelkeuze doen we eerst de twee metingen van B3.3 zonder motortraining. B3.4 blijft de standaard volgende trainingsproef.

| Uitkomst van B3 | Volgende stap |
|---|---|
| Vaak de verkeerde zone, zeker bij nieuwe combinaties of zinnen | B3.3, daarna B3.4 tenzij de native koppeling een eigen pilot rechtvaardigt |
| Bijna altijd de juiste zone, maar onnauwkeurige duwen | B3.5 |
| Beide al betrouwbaar | B4 |

Kiest het model bijna altijd de juiste zone, dan kan B3.4 geen verschil meer tonen. Maak in dat geval de taak moeilijker of geef minder voorbeelden, of ga door naar B4.

Daalt het verlies aan het einde van B3 nog duidelijk, sluit dan eerst te weinig training uit.

**B3.6 is optioneel.** Plan deze proef zodra we een betrouwbare policy hebben en een tweede taalmodel willen inzetten. Ze is geen voorwaarde voor B4.

## Vertrekpunt en bronnen

[B2.2-Scale](GATE_B2_2_SCALE_RESULTATEN.md) haalde 73,4% taaksucces. Een vaste verschuiving rond het door het model voorspelde midden haalde 72,0%. Bij nieuwe formuleringen verdween bijna alle gevoeligheid voor het doel. Daarom meten we in B3 of **dezelfde video bij vier verschillende opdrachten tot vier correcte uitvoeringen leidt**. De kwartetten alleen bewijzen dat niet: wie het kleurwoord negeert en altijd van de derde kleur vertrekt, haalt 100% op de bekende kwartetten. Daarom telt ook een gezamenlijke score mee, met twee kleuren en twee bewegingen bij hetzelfde richtingswoord ([sectie 13.1](GATE_B3_ONTWERP.md)).

- [Physical Intelligence, π₁](https://www.pi.website/blog/pi1) combineert redeneren over taken en bewegingen met actie- en videogeneratie. Op korte taken rapporteert het team 83,4% taakvoortgang voor het volledige model en 76,2% zonder gezamenlijke training op videovoorspelling. Dat motiveert B3.5. De winst van 7,2 procentpunt betreft hun taakvoortgang. Of voorspelling in de latente ruimte van V-JEPA ons taaksucces verhoogt, is een open vraag.
- [Ora, architectuur](https://ora-omni.github.io/#approach) laat één model afwisselend tekst, actietokens en een stopsignaal genereren. Een aparte bevroren decoder zet vijf actietokens om in een korte reeks bewegingen. Dat motiveert B4. Onze huidige `ACTION_QUERY` is een invoertoken waarvan de motorische uitgang de verborgen toestand uitleest. Een native actietoken is een voorspelling van het taalmodel zelf. Ora vergelijkt op zijn pagina geen actietokens met een aparte uitgang, dus of die tokens helpen bij nieuwe opdrachten, blijft open. Het team trainde bovendien alle gewichten op ongeveer 13.000 uur robotdata, terwijl Qwen bij ons bevroren blijft.

## B3.3 — V-JEPA 2.1 of de beeld-taalkoppeling van Qwen3.5?

**Hypothese.** Een model dat beeld en taal samen leerde verwerken, heeft mogelijk minder robotvoorbeelden nodig om een opdracht in de juiste duw om te zetten. [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) biedt zo'n voorgetrainde koppeling. Wie alleen de visuele encoder overzet naar Qwen3-4B en zelf een projector traint, laat die koppeling grotendeels buiten de proef.

De lat voor waarneming ligt hoog. In [de visuele gate van B3, sectie 11](GATE_B3_ONTWERP.md) las een getraind meetmodel uit 180 [V-JEPA 2.1](https://arxiv.org/abs/2603.14482)-tokens de kleurvolgorde en bewegingsrichting in 100% van de gevallen correct af. De gemiddelde positiefout was 2,0 mm. De open vraag is of de policy die informatie ook zonder expliciete kleurlabels leert gebruiken.

### Twee metingen zonder motortraining

1. **Begrijpt Qwen3.5 de opdracht al?** Laat het volledige, ongewijzigde model op B3-validatieclips bij kleur- en relatievragen kiezen tussen `bottom`, `middle` en `top`. Laat plaatsvragen weg om overschrijven te vermijden. Wissel op dezelfde clip alleen de gevraagde kleur of richting zodat het juiste antwoord verandert. Meet hoe vaak beide antwoorden kloppen, apart voor bekende en achtergehouden combinaties. Vergelijk met dezelfde vragen zonder beeld. Vraag de bewegingsrichting afzonderlijk op beide clips met identiek eindbeeld.
2. **Welke informatie bewaart elke encoder?** Herhaal de visuele gate met de bevroren visuele kenmerken van Qwen3.5. Gebruik dezelfde scènes, seeds, labels en capaciteit van het meetmodel. Controleer dat alle acht beelden van 384 × 384 over 70 ms in de juiste volgorde behouden blijven. Rapporteer kleurvolgorde, gemiddelde en p95-positiefout, bewegingsrichting, tokenaantal en latentie. Vergelijk de resultaten van de getrainde meetmodellen onderling. De eerste meting beantwoordt een andere vraag.

**Wanneer is een motorpilot zinvol?** Alleen als Qwen3.5 de bestaande visuele grenzen haalt, de gepaarde doelkeuze aantoonbaar verbetert tegenover de controle zonder beeld en de gemeten kosten op de L4 binnen het vooraf gekozen budget passen. Anders blijft V-JEPA de referentie voor B3.4. Bij onvoldoende beweging maar sterke doelkeuze bewaren we een dubbele encoder als latere hypothese.

**Uitwerking in de Colab-job** (`notebooks/gate_b3_qwen35.ipynb`, instellingen in `configs/gate_b3_qwen35.yaml`):

- De beslissing gebruikt de zin die de policy hoort (`instruction`). De directe vraag dient alleen om het resultaat te verklaren.
- Grenzen, vastgelegd vóór de eerste run op Qwen3.5-4B. Elk paar bestaat uit twee vragen over één clip die in één woord verschillen; beide moeten juist zijn.
  - **Kleurparen** (kleurvragen, bekende en nieuwe relaties met hetzelfde richtingswoord): minstens 50%, en aantoonbaar vaker dan zonder video.
  - **Richtingsparen** ("boven" tegenover "onder" rond de middelste kleur): minstens 50%. Hier geen vergelijking met "zonder video": de antwoorden zijn altijd "top" en "bottom", dus de tekst alleen volstaat.
  - **Alle vier relatievragen over één clip juist**: minstens 25%, en aantoonbaar vaker dan zonder video. 25% is wat twee onafhankelijke paren op de grens van 50% geven.
- Waarom beide soorten paren? Wie alleen "boven = bovenste" leest, haalt geen enkel kleurpaar. Wie de kleur vindt maar "boven" en "onder" negeert, haalt alle kleurvragen en de helft van de relatieparen, maar geen enkel richtingspaar (sluiproute gevonden door Astra; staat als test in `tests/test_b3_qwen35.py`).
- Het model antwoordt meteen, zonder denkstap. De policy krijgt ook maar één doorgang. Per vraagtype rapporteert de job hoeveel kans de drie toegestane woorden samen krijgen, en hoe vaak het waarschijnlijkste woord van de hele woordenschat er een van is. Een negatief resultaat betekent alleen dat deze manier van uitlezen de kennis niet vindt.
- De clip duurt 70 ms, maar wordt getoond alsof hij 2 beelden per seconde heeft, dus 50 keer vertraagd. De volgorde van de beelden blijft gelijk. De bewegingsvraag wordt ook gesteld op de echte snelheid van 100 beelden per seconde.
- Meting 2 test alle 576 tokens en een zuinige versie van 168, naast de 180 tokens van V-JEPA. De tokens gaan naar bestanden op de lokale schijf, zodat het werkgeheugen niet volloopt.
- De vragen lopen vóór het ophalen van de V-JEPA-kenmerken en worden eerst naar Drive gekopieerd.

**Resultaat (17 december 2026, details in [GATE_B3_3_RESULTATEN.md](GATE_B3_3_RESULTATEN.md)).** Volgens de vooraf gekozen regel niet geslaagd: met de robotzin is geen enkele clip volledig juist, door een sterke voorkeur voor hogere zones. Met de directe vraag zijn alle grenzen ruim gehaald (59% van de clips volledig juist, 0% zonder video). De koppeling tussen woord en beeld zit dus in het model, maar de robotzin bereikt ze niet. De bewegingsrichting benoemt het model niet, al zit ze in de beeldtokens (99,6%). Meting 2 haalt alle visuele grenzen. De eerste run gebruikte een prompt met twee extra videotokens (transformers 5.24.1); de beslissing steunt op de herhaling met 5.27.0.

### Alleen bij een positief resultaat

| Variant | Visuele invoer | Taalmodel |
|---|---|---|
| A · B3-referentie | V-JEPA 2.1 en onze projector | Qwen3-4B |
| B · Voorgetrainde koppeling | Eigen visuele encoder en projector van Qwen3.5 | Qwen3.5-4B |
| C · Controle | V-JEPA 2.1 en onze projector | Qwen3.5-4B |

Vergelijk eerst A en B bij weinig robotdata. Meet de leercurve van het **werkelijke duwsucces**, de kwartetten en de gezamenlijke kleur-bewegingsscore. Bij winst van B helpt C bepalen hoeveel voordeel de volledige visuele koppeling oplevert bij hetzelfde taalmodel. B en C verschillen nog in encoder én projector. Een voordeel van B bewijst dus op zichzelf geen superioriteit van de encoder.

Controleer vóór een betaalde training de tokenkosten en de scheiding tussen vragen bij gedeelde video. Bij ongewijzigde beeldgrootte verwachten we volgens de [Qwen3.5-configuratie](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) na samenvoeging van patches 4 × 12 × 12 = 576 visuele tokens. Verifieer dit met de processor. De hybride aandacht van Qwen3.5 vraagt een nieuwe controle op informatielekken tussen vragen.

## B3.4 — Eerst benoemen, dan duwen

**Uitwerking met Qwen3.5 na B3.3:** [GATE_B3_4_ONTWERP.md](GATE_B3_4_ONTWERP.md) (B3.4-0, B3.4-1 en B3.3b, met vooraf vastgelegde criteria).

**B3.3b (17 december):** de scènezin vóór de robotzin helpt niet. Zonder de duw ("The target is the zone directly below the red one.") slaagt het onaangepaste model wel voor alle grenzen. Het struikelt dus over de vorm van de robotzin, niet over de relatie. Zie [GATE_B3_3B_RESULTATEN.md](GATE_B3_3B_RESULTATEN.md).

**B3.4-1 (17 december):** de Qwen3.5-policy leert de 152 vragen uit het hoofd met de klassen-uitgang (100%, de zones uit elkaar). De regressie-uitgang, de officiële duw, blijft te onnauwkeurig (22%). De klassen-uitgang werkt ook onder P3 (92%), een formulering waarop ze niet getraind is. Zie [GATE_B3_4_1_RESULTATEN.md](GATE_B3_4_1_RESULTATEN.md). Astra registreerde het als officieel FAIL voor de regressie en technisch geslaagd voor de klassen. De controles van de klassen-uitgang, gereconstrueerd zonder GPU, slagen ruim.

**Open vraag uit B3.4-1:** onder P1 benoemt de policy elke zone juist. Toch duwt ze bij *up* maar 19 van de 52 keer goed, en bij *down* 44 van de 52. Een juiste benoeming garandeert dus geen juiste duw. Hoe opdracht en beweging samenkomen in het motortoken, hangt van de formulering af.

**B3.4-2B (18 december):** de volledige pilot is geldig, maar haalt de criteria niet. Op nieuwe scènes haalt de policy 13,3%, tegenover 23,9% voor de V-JEPA-pilot en 46,4% voor "kent alleen de volgorde". Ze leerde vooral één duw per doelzone. Ze gebruikt de opdracht (4,6 punten), maar niet de beweging (−0,8 punten). De V-JEPA-policy deed het omgekeerde. Het motortoken draagt de bewegingsrichting (79%) en de plaats van het blok (R² 0,80) wel, maar de motorkop gebruikt ze niet. Train en validatie zijn even laag, dus volgens de vervolgtabel: eerst de optimalisatie onderzoeken. A en C wachten. Zie [GATE_B3_4_2_RESULTATEN.md](GATE_B3_4_2_RESULTATEN.md) en het [ontwerp](GATE_B3_4_2_ONTWERP.md).

**Astra's review van B3.4-2B (18 december):**
- **De NO-GO is bevestigd.** Optie 1 is uitgevoerd, zonder GPU: nieuwe motorkoppen op de bewaarde motortoestanden. Twee regressiekoppen, één per bewegingsrichting, halen 33,1% in kruisvalidatie. De uitlezing laat dus informatie liggen, maar de kwartetten blijven laag.
- **Een hybride controle haalt 81,1% en alle criteria.** Qwen kiest daar de zone; een handgemaakte pixelmeting en een regressie doen de fysica. Dat is een positieve controle voor het motorische deel, geen bewijs over Qwens representatie.
- **Volgende stap:** met het checkpoint van update 1.500 de motortoestanden van de trainingsclips uitlezen (±3–6 CU). Daarna offline decoders vergelijken volgens een vooraf vastgelegde beslisregel. De dataset blijft ongewijzigd.

Details in [GATE_B3_4_2_RESULTATEN.md](GATE_B3_4_2_RESULTATEN.md#astras-review-18-december).

**Voor zwakke doelkeuze.** In B2.2-Scale koos het model bij nieuwe zinnen bijna dezelfde duw voor beide doelen. B3.4 laat Qwen tijdens de training ook in woorden zeggen welke zone bedoeld is, bijvoorbeeld "top". De dataset bewaart bij elke vraag al de juiste zone. Nieuwe simulaties of beelden zijn niet nodig.

1. Voeg bij elke trainingsvraag een aparte tekstvertakking toe met dezelfde video en opdracht. De taaluitgang van Qwen voorspelt daarin het plaatswoord. De vertakking voor de duw ziet dat antwoord niet.
2. Gebruik `L = L_actie + 0,5 × L_offset + μ × L_benoemen`. Kies μ op een apart deel van de trainingsscènes en zet die waarde vast. De officiële actie-evaluatie blijft ongewijzigd.
3. Benoem tijdens de training nooit een achtergehouden relatie. Anders lekt het antwoord op de nieuwe combinaties naar de training.
4. Vergelijk vier varianten:

   | Variant | Extra trainingsdoel | Wat toont de vergelijking met B? |
   |---|---|---|
   | A | Geen | Helpt benoemen? |
   | **B** | **De taaluitgang voorspelt het juiste plaatswoord** | – |
   | C | De taaluitgang voorspelt een verwisseld plaatswoord | **Helpt de bestaande betekenis van het woord?** |
   | D | Aparte uitgang met drie klassen | Voegt de taaluitgang iets toe aan het label zelf? |

   **B tegenover C is de hoofdvergelijking.** Beide krijgen evenveel informatie via dezelfde uitgang. Gebruik een verwisseling waarbij geen enkel woord zijn betekenis houdt: "top" wordt "middle", "middle" wordt "bottom" en "bottom" wordt "top".
5. Laat het model alleen benoemen bij kleur- en relatievragen. Bij "the middle zone" kan variant B het antwoord uit de opdracht overschrijven zonder naar het beeld te kijken. Variant C kan dat niet, en dan zou een verschil niets over betekenis zeggen.
6. Begin met één seed van B en C. Vier varianten met elk drie seeds zijn twaalf runs. Vergelijk altijd ook met A. Wint B van C, dan kan de bestaande betekenis B helpen of C hinderen, en alleen A toont welke van de twee het is. De B3-runs met gewone taal kunnen als A dienen als data, updates en seeds gelijk zijn. Draai D pas als B beter is dan A.

**Doorgaan als** het model meer kwartetten op nieuwe combinaties oplost. Beter benoemen alleen volstaat niet. Meet wel hoe vaak het benoemen juist is en de duw fout: dan zit het probleem tussen taal en beweging. Is het benoemen zelf al fout, dan zit het bij het begrijpen van beeld en opdracht.

Werkt dit, dan is de vervolgvraag of het helpt om de zone ook tijdens de uitvoering eerst te benoemen en dat antwoord mee te geven aan de duw. Dat verandert de evaluatie en de reactietijd, en is dus een aparte proef.

## B3.5 — Voorspel wat een actie teweegbrengt

**Voor onnauwkeurige duwen.** Qwen kiest het doel en stelt één duw voor. Een kleine module voorspelt uit de Qwen-representatie en een kandidaat-duwoffset wat er met het blok gebeurt. We meten apart wat die module bijdraagt tijdens het leren en tijdens de uitvoering.

### B3.5a — Alleen voorspellen tijdens de training

1. Simuleer vanuit exact dezelfde begintoestand meerdere duwen met uiteenlopende gevolgen, waaronder missers. Gebruik vaste tijdstippen na de start van de duw, ook wanneer het blok de doellijn niet kruist.
2. **Begin goedkoop:** voorspel de positie en draaiing van het blok op die tijdstippen. De simulator geeft die rechtstreeks, zonder beelden of encoder. Alleen het kruispunt met de doellijn volstaat niet, want in de B3-trainingsset bereikt het blok die lijn bij 60% van de mogelijke duwen niet.
3. **Pas daarna met videokenmerken:** encodeer de toekomstige clips vooraf met dezelfde bevroren V-JEPA 2.1. Verwerk verleden en toekomst in aparte encoderoproepen. Alleen de trainingsloss krijgt toegang tot de toekomstige kenmerken. Houd alle varianten van één fysieke scène in dezelfde split.
4. Vergelijk drie policies: B3, B3 met voorspelde blokpositie, en B3 met voorspelde verandering in visuele kenmerken. Gebruik `L = L_actie + 0,5 × L_offset + λ × L_toekomst`. Kies λ per variant op een apart deel van de trainingsscènes en zet die waarde vast. Laat de extra module bij de officiële actie-evaluatie weg.
5. Controleer of de voorspelling beter past bij de echte uitkomst dan bij die van een verwisselde actie uit dezelfde scène. Vergelijk ook met het kopiëren van de huidige kenmerken en met een voorspeller zonder actie. Meet apart in het bewegingsgebied om dominantie van de statische achtergrond te ontdekken.

**Doorgaan als** de voorspeller acties aantoonbaar onderscheidt én de policy meer kwartetten oplost of dezelfde score met minder voorbeelden bereikt. Een lagere voorspellingsfout alleen volstaat niet. De variant met videokenmerken is haar kosten alleen waard als ze beter werkt dan de voorspelde blokpositie. De positie komt uit de simulator. Op een echte robot zijn videokenmerken makkelijker te verkrijgen, dus vermeld dat verschil bij de conclusie. Rapporteer ook de extra simulatie-, encoder- en trainingskosten.

### B3.5b — Qwens voorstel controleren vóór de duw

[Fast-JEPA](https://arxiv.org/abs/2611.25927) maakt eerst een doelgericht actieplan en vergelijkt daarna alternatieven via direct voorspelde eindtoestanden. Voor onze enkele duw kunnen we de naburige offsets gewoon opsommen. De [oorspronkelijke implementatie](https://github.com/DeepCybo-PhysAI/Fast-JEPA) gebruikt een visueel doel. Bij ons moet Qwen de doelzone zelf uit de video en de opdracht afleiden.

**Hoeveel ruimte is er voor correctie?** Voor elk van de 800 validatiebeslissingen van [B2.2-Scale](GATE_B2_2_SCALE_RESULTATEN.md) telden we of minstens één kandidaat slaagt. Het orakel kent de simulatoruitkomsten en kiest altijd een winnende duw als die beschikbaar is. De tabel geeft dus bovengrenzen voor lokale correctie op B2.2. Er is nog geen fysieke voorspeller getest.

| Kandidaten rond de afgeronde regressieduw | Oplosbaar binnen de selectie | Aandeel |
|---|---:|---:|
| Alleen Qwens voorstel | 587/800 | 73,38% |
| Voorstel en buren tot ±6 mm | 715/800 | 89,38% |
| Voorstel en buren tot ±12 mm | 746/800 | 93,25% |
| Voorstel en buren tot ±18 mm | 753/800 | 94,13% |
| Alle 49 offsets | 757/800 | 94,63% |

De eerste twee buren maken 128 van de 170 oplosbare missers bereikbaar. Kiezen we uit die drie kandidaten de hoogste bestaande classificatiescore, dan herstellen we 38 missers en verliezen we 33 eerdere successen. Netto blijven **5 extra successen** over (592/800). Voor deze narekening koppelen we `predictions_val_final.jsonl` aan `authoritative_val_labels.jsonl` via `history_id` en `goal_idx` in `runs/b2/train/b2.2_scale_p1000_u1500_s101/b2_train_reports/`.

**Een ruime zoekstraal verbergt fouten in de doelkeuze.** Het orakel kent ook het juiste doel. Nemen we op B2.2 de duw die het model bij het *andere* doel koos, dan vindt het orakel binnen ±12 mm toch in 55,8% van de gevallen een winnende duw. Binnen ±6 mm is dat 31,0%, zonder correctie 12,8%. De bovengrens van 93,25% meet dus niet alleen nauwkeurigheid. Kies daarom standaard ±6 mm en rapporteer deze controle altijd mee.

1. **Meet eerst de ruimte op B3.** Herhaal de orakelberekening op de validatievoorspellingen. Leg vóór het trainen de primaire zoekstraal en de minimale relevante winst vast. Stop als zelfs een perfecte keuze die winst niet kan halen.
2. **Hergebruik de 49 simulatie-uitkomsten per trainingsclip.** Voorspel per offset de kans dat het blok de lijn bereikt en, alleen bij een doorgang, de verdeling van de kruishoogte. Combineer die met de uit beeld en opdracht geschatte doelzone om de trefkans te berekenen. De echte doelpositie en uitkomst mogen alleen als trainingslabel en voor evaluatie dienen.
3. **Vergelijk met dezelfde gewichten.** Laat Qwen één keer per beslissing rekenen. Behoud zijn voorstel en beoordeel de drie of vijf geldige kandidaten samen, met minder kandidaten aan de rasterrand. Vergelijk de oorspronkelijke duw, de keuze via de bestaande classificatiescores en de keuze via de voorspelde trefkans. Gebruik voor alle drie hetzelfde checkpoint en dezelfde scènes. Zo meten we de extra winst van selectie boven op de training.
4. **Doorgaan als** de fysieke voorspeller beide controles verslaat op werkelijk duwsucces binnen het vooraf gekozen tijdsbudget. Rapporteer herstelde missers, verloren successen, gepaarde verschillen per fysieke scène, de gezamenlijke kleur-bewegingsscore en p95-tijd van observatie tot actie. Test duurdere voorspellingen in de latente videoruimte pas als de eenvoudige vergelijking daar aanleiding toe geeft.

## B3.6 — Kan een motorische module mee naar een ander taalmodel?

**Hypothese.** Een kleine module kan leren hoe beweging en doelpositie samen de juiste duw bepalen. Als die kennis bruikbaar blijft bij een ander voorgetraind taalmodel, zouden we met weinig robotdata alleen de aansluiting op dat model moeten leren.

**Wat CORTEX heeft aangetoond.** James Jackson rapporteert in [Paper III, sectie 6](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/modular-geometric-brain.html#v47) dat een bevroren rekenkern uit Qwen2.5-7B op twee andere taalmodellen telkens 96 van 96 langere logische ketens correct oploste. De kern telde 43.031 parameters. Per ontvangend model trainde hij nog 274.528 aansluitparameters gedurende 700 stappen op kortere ketens. De [proefopzet](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition/blob/main/data/v47_preregistered_predictions.json) en [resultaten](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition/blob/main/data/v47_cross_arch_organ_transfer.json) beschrijven dus generalisatie naar langere ketens na aanpassing aan het ontvangende model. Overdracht van motorische vaardigheden blijft een open vraag.

**Waarom dit nog weinig zegt over overdracht van geleerde kennis.** Ik las de gegevens en [het script](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition/blob/main/scripts/run_v47_cross_arch_organ_transfer.py) na:

- De redeneerstappen zijn grotendeels ingebouwd: de kern houdt een toestand bij met acht vaste wiskundige bewerkingen. Onze kern krijgt geen ingebouwde oplossing.
- Er was geen controle met een willekeurige kern. We weten dus niet of de geleerde gewichten nodig waren.
- De vergelijking met een gewone adapter was ongelijk. De aansluitingen kregen 700 stappen en extra labels voor tussenstappen, de adapter 450 stappen zonder die labels. De adapter leerde ook de korte trainingsketens niet (50 en 56% op de ontwikkelset).

Controle 2 in proef 2 hieronder is daarom onmisbaar. Geef alle varianten evenveel trainingsstappen, dezelfde labels en toegang tot dezelfde interne representaties. In CORTEX zag de adapter alleen de laatste verborgen toestand, terwijl de module ook afzonderlijke tokens uit eerdere lagen kreeg.

### Proef 1 — Helpt terugkoppeling naar Qwen?

Gebruik Qwen3-4B met bevroren basisgewichten, dezelfde V-JEPA-kenmerken, trainingsvragen, actieloss en robotdecoder. Houd het totale aantal trainbare parameters zo gelijk mogelijk en rapporteer het per onderdeel.

| Variant | Hoe komt de duw tot stand? |
|---|---|
| A · B3-referentie | Motor-LoRA en de bestaande motorische uitgang |
| B · Externe module | Een kleine module leest de toestand van `ACTION_QUERY` op een vaste tussenlaag. Haar bijdrage gaat rechtstreeks naar de motorische uitgang, naast de laatste toestand van Qwen. |
| C · Terugkoppeling | Dezelfde module voegt haar bijdrage op die tussenlaag toe aan `ACTION_QUERY`. De resterende Qwen-lagen verwerken ze vóór de motorische uitgang. |

Gebruik in B en C dezelfde in- en uitvoerprojecties rond een kern met vaste afmetingen. Laat Motor-LoRA in beide weg. B tegenover C toetst waar de bijdrage het nuttigst is. Zet bij evaluatie de bijdrage ook uit en verwissel haar tussen clips met hetzelfde eindbeeld en tegengestelde beweging. Meet of de juiste bijdrage de duwen verbetert.

### Proef 2 — Wat verhuist er mee?

Kies vooraf op basis van validatie welke module doorgaat. Vervang alleen het taalmodel, bijvoorbeeld door de taalcomponent van Qwen3.5-4B. Houd de visuele encoder, simulator en actieruimte gelijk. Alleen de kern verhuist mee. Initialiseer de aansluitingen, visuele projector en robotdecoder voor elke variant identiek, zodat de decoder geen kennis van de eerste training meebrengt.

1. **Overgedragen kern.** Bevries de geleerde kern en train de nieuwe aansluitingen, projector en decoder.
2. **Willekeurige kern.** Herhaal met een willekeurig geïnitialiseerde, bevroren kern van dezelfde vorm. Dit meet wat de aansluitingen zelf kunnen leren.
3. **Opnieuw geleerde kern.** Start met dezelfde willekeurige kern en train die nu mee. Houd het budget voor de aansluitingen gelijk en rapporteer de extra trainbare parameters en rekentijd.

**Doorgaan als** de overgedragen kern bij een vooraf vastgelegd klein aantal robotvoorbeelden beide controles verslaat op de gezamenlijke kleur-bewegingsscore van B3. Leg de minimale winst vooraf vast en bereken gepaarde verschillen over fysieke scènes per seed. Rapporteer ook de kwartetten op nieuwe combinaties, de volledige leercurves en de kosten van de eerste training. Winst op dezelfde taak toont hergebruik tussen taalmodellen. Voor overdracht naar een andere robot is de afzonderlijke robotwissel uit B4 nodig.

## B4 — Meerdere stappen en foutherstel

Maak eerst een korte MuJoCo-taak met minstens twee beslismomenten en een herstelbare verstoring na de eerste actie. Voeg daarna één mogelijkheid per keer toe, telkens op dezelfde beginsituaties:

| Stap | Vergelijking | Wat leren we? |
|---|---|---|
| B4.1 | Vaste actiereeks tegenover een policy die na elke actie opnieuw kijkt | Helpt nieuwe waarneming bij herstel? |
| B4.2 | B4.1 tegenover dezelfde policy die ook zelf mag stoppen | Weet het model wanneer de taak klaar is? |
| B4.3 | B4.2 tegenover dezelfde policy die ook een redeneerstap mag kiezen | Helpt redeneren, en is het de extra tijd waard? |
| B4.4 | B4.3 tegenover dezelfde policy die zelf kiest wanneer ze opnieuw kijkt | Weet het model wanneer zijn informatie onvoldoende is? |

Het einddoel is dat Qwen na elke stap zelf de volgende kiest:

```text
Observatie + opdracht → Qwen ─┬─ THINK   → tekst in de context
            ↑                 ├─ ACT     → decoder → beweging
            │                 ├─ OBSERVE → V-JEPA → nieuwe waarneming
            │                 └─ DONE    → klaar
            └──── nieuwe context ────┘
```

**B4.4 heeft een taak nodig waarin kijken iets kost en soms iets oplevert.** Is kijken gratis, dan is altijd kijken de beste keuze en valt er niets te leren. Reken dus tijd aan per waarneming. De kans op een afwijking moet ook **voorspelbaar** zijn uit eerdere beelden en eigen acties, bijvoorbeeld groter na een harde duw of op een gladde ondergrond. Is een verstoring volledig willekeurig en onzichtbaar, dan kan geen enkel model weten wanneer het moet kijken. Vergelijk met altijd kijken, nooit kijken en kijken op vaste momenten, bij evenveel waarnemingen. Controleer of het model vaker kijkt wanneer de kans op een afwijking groter is.

**Native actietokens horen bij B4.2 tot en met B4.4.** Daar moet één uitgang kiezen tussen actie, taal, kijken en stoppen. Voor een enkele duw krijgen ze geen eigen experiment:

- Een softmax over uitsluitend 49 nieuwe vocabulariumrijen kan wiskundig gelijk zijn aan een lineaire classificatie-uitgang.
- In B2.2-Scale haalden regressie en 49 klassen vrijwel hetzelfde: 73,4% en 73,6%. Beide uitgangen werden samen getraind, dus dit is een aanwijzing en geen zuivere vergelijking.

Reserveer `<act_000>` tot en met `<act_048>` voor −144 tot +144 mm in stappen van 6 mm, plus `<done>` en voor B4.4 `<observe>`. Behoud de oorspronkelijke vocabulariumgewichten en train alleen de nieuwe rijen naast de bestaande adapters en projector. Bij Qwen3-4B delen invoer en taaluitgang dezelfde gewichten, dus een nieuwe rij verandert beide. Controleer vóór B4.2 of de policy met actietokens de enkele duw even goed uitvoert als de bestaande uitgang.

**Controleer of Qwen zijn taalkennis behoudt.** Nu staat de LoRA uit bij gewone tekst, dus het taalmodel blijft daar exact gelijk. Zodra redeneren en handelen in één reeks staan, werkt de LoRA ook op tekst en vervalt die garantie. Meet daarom vóór en na de training dezelfde taal- en beeldvragen, met de LoRA aan. Leg de toegelaten daling vooraf vast. [Ora](https://ora-omni.github.io/) verloor gemiddeld 4,8 procentpunt op negen algemene testen en 19,4 procentpunt op RoboSpatial, hoewel het team ook algemene beeld-taaldata meetrainde.

**Latere varianten**

- **Fast-JEPA en DynaGoal.** Breid B3.5b uit naar korte actiereeksen. Vergelijk Qwens eerste plan met een verfijnd plan, voer het eerste deel uit en plan opnieuw na een observatie. Test naar het voorbeeld van [DynaGoal](https://deepcybo-physai.github.io/Fast-JEPA/) afzonderlijk een doelwissel, een uitvoeringsdeadline en vertraging tussen waarneming en actie. Laat de simulatie tijdens die vertraging doorlopen. Meet of extra planning bij hetzelfde tijdsbudget nog herstelwinst oplevert.
- **Ora-variant.** Houd in B4.3 ook eerdere acties en relevante observaties bij. Houd een onafhankelijke limiet op het aantal stappen.
- **π₁-variant.** Test vervolgens of een minder frequent bijgewerkt taakplan en frequentere bewegingscorrecties helpen. Meet de tijd tussen observatie en actie, inclusief de visuele encoder.
- **Robotwissel.** Houd de omzetting van motorische tokens naar robotcommando's apart. Test later op een tweede robot met andere vrijheidsgraden hoeveel hertraining van de decoder en de backbone nodig is. Eén reeks duwoffsets toont nog geen overdracht tussen robots aan.

Meet taaksucces met en zonder verstoring, herstelwinst tegenover de vaste reeks, tijd tot herstel, voortijdige stops en p95-latentie. Controleer met verwisselde vervolgbeelden of de correcties werkelijk van de nieuwe waarneming afhangen.

## B5 — Leren van eigen fouten

Start pas zodra B4 zelfstandig herstel en correcte stops kan meten. Gebruik dezelfde startsituaties om de policy vóór en na RL te vergelijken. Een onafhankelijke MuJoCo-controle bepaalt of het doel bereikt is en lang genoeg behouden blijft.

[Ora rapporteert](https://ora-omni.github.io/#rl) dat het model bij uitsluitend een eindbeloning veel minder vaak zelf stopte: in 3,8% van de episodes, tegenover 62,4% ervoor. Het taaksucces op de 29 ABC-taken steeg in dezelfde training van 45,3% naar 72,6%. Het model leerde dus niet slechter handelen, maar stilstaan tot de tijdslimiet was veiliger dan te vroeg stoppen. Registreer daarom afzonderlijk correct stoppen, foutief stoppen, succes gevolgd door terugval en time-outs. Test een kleine tijdsbonus uitsluitend na geverifieerd succes.

## Hoe we de hoofdvraag blijven toetsen

- Behoud de [B3-taalcontroles](GATE_B3_ONTWERP.md) en vergelijk leercurves bij evenveel voorbeelden. Een voordeel tegenover verwisselde taal kan ook ontstaan doordat bestaande kennis die variant hindert. Gebruik de neutrale woordvariant om dat onderscheid te onderzoeken.
- Start elke architectuurproef vanaf dezelfde B3-referentie. Verander één factor per keer en houd het aantal updates, de volgorde van de scènes, de seeds en het evaluatieprotocol gelijk. Meet naast taaksucces ook rekentijd, piekgeheugen en CU.
- Gebruik voor pilots de validatieset. Rapporteer verschillen per trainingsseed en gepaarde intervallen over fysieke scènes. Houd de blinde testsets gesloten tot de definitieve vergelijking vastligt.
- Bij beperkte middelen volgen we de beslisregels bovenaan. B3.3 begint met twee metingen zonder motortraining. B3.5 komt ertussen als de duwen onnauwkeurig blijven. Is de enkele duw al betrouwbaar, dan gaan we rechtstreeks naar B4.
