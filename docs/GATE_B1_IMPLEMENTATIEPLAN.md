# Gate B1 — Kan pretrained Qwen3-4B leren handelen op basis van video?

**Draft v0.1 · 14 december 2026 · Architectuur B**  
Uitgangspunt is revisie `4f0aac8bbecad4e31c807404ea143526b3190fb6` van EmbodiedRL. De keuzes voor Qwen3-4B en frozen V-JEPA 2.1 staan vast. De hieronder voorgestelde hyperparameters, budgetten en beslisgrenzen leggen we na de ontwikkelproef vast, vóór de blinde evaluatie. De B1-modules en commando's zijn nog te bouwen.

**Eerste oplevering.** Toon twee video's die eindigen met exact hetzelfde beeld van een bewegend blok. Geef Qwen dezelfde opdracht en dezelfde 49 mogelijke duwbewegingen. Laat Qwen voor elke video zelfstandig een beweging kiezen. Voer beide keuzes uit in MuJoCo en toon of het blok in beide gevallen het gevraagde doel bereikt.

**Onderzoeksvraag.** Hoeveel fysieke voorbeelden heeft een bestaand taalmodel nodig om visuele beweging, een opdracht en de gevolgen van een handeling met elkaar te verbinden? Meet of die koppeling standhoudt bij nieuwe objectverhoudingen en ongeziene formuleringen. De centrale maat is wat de robot met Qwens keuze bereikt.

## 1. Wat B1 moet onderscheiden

| Vraag | Gecontroleerde vergelijking | Interpretatie |
| --- | --- | --- |
| Kan de bestaande Qwen de beelden benutten? | B1.1 met een getrainde projector tegenover hetzelfde model met herhaald eindbeeld | Winst door de voorgeschiedenis met alle Qwen-gewichten bevroren |
| Helpt gerichte aanpassing? | B1.2 tegenover B1.1 met dezelfde data en hetzelfde aantal updates | Meerwaarde van LoRA |
| Helpt expliciet de toekomst voorspellen? | B1.3 tegenover B1.2 op exact dezelfde actietakken | Meerwaarde van extra visuele supervisie |
| Levert Qwen praktisch voordeel? | Vergelijk met een RGB-tracker en een kleine probe op dezelfde V-JEPA-features | Verschil in succes, benodigde data, rekentijd en transfer |
| Gebruikt Qwen de betekenis van de opdracht? | Wissel het doel bij dezelfde video en test ongeziene parafrases | Onderscheid tussen instructies volgen en één aangeleerde duw herhalen |

We starten elke Qwen-variant met dezelfde originele `Qwen/Qwen3-4B`-gewichten. Gebruik geen bestaande RLVR-adapter. Alleen nieuwe aansluitlagen, de optionele voorspeller en LoRA krijgen nieuwe parameters. We trainen geen nieuwe transformer vanaf nul. Een betere score dan een kleine probe is bewijs van praktisch nut binnen deze opzet. Capaciteit, extra rekenwerk en taalpretraining zijn daarmee nog niet causaal van elkaar gescheiden.

B1 beperkt zich tot één beslissing per situatie. Daarna volgen pas continue motorische uitvoer, herplanning, feedback uit voorspellingsfouten en eventueel RL. De bestaande [code-as-policyroute](../ARCHITECTURE.md) blijft beschikbaar. Het [oude imagination-plan](VJEPA2_IMAGINATION_PLAN.md), de code-naar-videoarchitectuur en `rim_snag` vervallen voor deze gate.

## 2. De eerste taak in MuJoCo

### 2.1 Reproduceer eerst de mechanische pilot op de Mac

Maak een aparte omgeving voor een Cartesiaanse duwer op een horizontale tafel. Hergebruik [OffscreenMuJoCoRenderer](../src/embodied_rl/tracking/render.py). De bestaande [PlanarPushEnv](../src/embodied_rl/sim/envs.py) geeft objectpositie en snelheid door aan de controller. Hou die gegevens hier uitsluitend bij de simulator en de evaluator.

De eerdere losse pilot gebruikte MuJoCo 4.1.0, trainingsseed 42 en evaluatieseed 43. De scripts `pilot.py` en `vision_control.py` staan buiten Git in het eerder geleverde `Richting-B-MuJoCo-pilot.zip`. Onderstaande specificatie maakt de eerste stap onafhankelijk van dat archief.

| Onderdeel | Instelling voor de reproductie |
| --- | --- |
| Dynamica | `implicitfast`, 2 ms per stap, zwaartekracht nul, lineaire weerstand op XY, fysisch contact tussen duwer en object. De vloer is decoratief. |
| Duwer | Cilinder met straal 23 mm, massa 0,4 kg, start op (−140, 0) mm. XY-positieservo met kp 3500 en kv 65. |
| Object | Schijf met straal 30 mm als controle, blok 76 × 42 mm als hoofdtaak. Massa 0,12 kg. Vrije XY-translatie en rotatie rond Z. Contactwrijving 0,12 en `solref="0.008 1"` voor beide lichamen. |
| Toestand op t = 0 | Blok op x = 0, y uniform in ±35 mm, hoek uniform in ±1,45 rad. Schijf gecentreerd. Snelheid langs Y is ±0,12–0,32 m/s, per paar dezelfde grootte. Demping per translatieas is massa × een waarde uit 0,34–1,30 per seconde. |
| Traject | 25 offsets van −144 tot +144 mm in stappen van 12 mm. Tijdens 120 ms beweegt de duwer lateraal via `3u² − 2u³` met `u = clip(t / 0.12, 0, 1)`. Daarna 0,85 m/s voorwaarts tot 255 mm verplaatsing. |
| Succes | Het massamiddelpunt passeert uiterlijk na 600 ms voor het eerst x = 170 mm en ligt op dat moment binnen 35 mm van het doelcentrum. Geen passage telt als mislukking. |
| Beeld | Vaste camera boven de tafel op (0,03, 0, 0,65) m, verticaal gezichtsveld 46°, oranje object, blauwe duwer, schaduwen uit. Pilot op 192² met beelden op −160 en 0 ms. |

**Historische referentie, uitsluitend voor ontwikkeling.** Met 128 trainingsparen en 256 evaluatieparen per vorm haalde lineaire regressie op RGB-kenmerken 461/512 op de schijf en 408/512 op het blok. Het simulatororakel haalde 485/512 op het blok. Alle 256 blokparen hadden identieke laatste beelden en geen enkele gedeelde succesvolle beweging. De vaste actiekeuze zonder bewegingsinformatie had daardoor een bovengrens van 50%. Controleer deze eigenschappen opnieuw bij iedere wijziging van de taak. Deze cijfers zijn geen resultaten van Qwen of V-JEPA.

### 2.2 Bouw de B1-variant

1. **Geef de opdracht betekenis.** Toon twee vaste, even brede doelzones op de meetlijn met centra op y = +40 en −40 mm, elk met een halve breedte van 39 mm. Beide zijn altijd zichtbaar. Stel voor dezelfde clip zowel de opdracht voor de bovenste als voor de onderste zone. Bereken beide uitkomsten uit één traject. Controleer de afbeeldingsrichting tegen de camera. Geef alle methoden hetzelfde doel, voor numerieke baselines als zone-ID.
2. **Maak twee verbonden geschiedenissen.** Neem acht RGB-frames op 25 Hz van −280 tot 0 ms. Genereer de vrije beweging vanuit een terugberekende begintoestand, simuleer vooruit en controleer de eindpose en snelheid. Binnen een paar blijven pose, demping, camera, uiterlijk, duwer en doelen identiek. Keer alleen het teken van de laterale snelheid om. Vergelijk RGB op t = 0 byte voor byte. Vang afrondingsverschillen op door de gedeelde eindpose na de fysicacontrole expliciet in te stellen.
3. **Maak rotatie observeerbaar.** Gebruik voor een gebalanceerde deelverzameling een beginsnelheid rond Z van ±0,5–2 rad/s. Hou die gelijk binnen het laterale paar. Maak aparte rotatieparen met tegengestelde hoeksnelheid voor de diagnostiek. Vraag geen draairichting voor stilstaande of rotatiesymmetrische objecten. Voorkom eerdere contacten met de duwer.
4. **Simuleer per geschiedenis alle 49 acties.** Verfijn voor B1 het raster tot stappen van 6 mm tussen −144 en +144 mm. Herstel steeds de volledige beslistoestand, inclusief snelheden en servostatus. Controleer met een herhaling in omgekeerde volgorde dat de uitkomsten gelijk blijven. Registreer de eerste passage en simuleer altijd door tot 600 ms voor gelijklange toekomstige clips. De voorspeller krijgt enkel het vooraf vastgelegde commando.
5. **Controleer de informatiewaarde.** Meet per doel hoeveel paren aan beide kanten oplosbaar zijn en geen gemeenschappelijke succesvolle actie hebben. Controleer ook of wisselen van doel werkelijk een andere actie vereist. Rapporteer voor alle situaties de haalbare bovengrens. Behoud ook moeilijke en onoplosbare gevallen in de rapportering.

Voor de analytische bovengrens zonder voorgeschiedenis gebruik je per paar en doel `max_a (succes_plus[a] + succes_min[a]) / 2`. Middel over de paren. Deze grens geldt voor de eenmalige keuze uit deze 49 trajecten. Bij een vrije verkenningsactie verandert het informatieprobleem.

### 2.3 Mechanische haalbaarheid van twee doelen

Op 14 december 2026 heb ik de actierasters vergeleken met de dynamica van de losse pilot. Per blokvorm gebruikte ik dezelfde 64 ontwikkelparen per configuratie. De kolommen geven de fractie van de 256 combinaties van richting en doel waarvoor minstens één traject slaagt.

| Acties | Doelcentra en halve breedte | 76 × 42 mm | 66 × 48 mm | 86 × 36 mm |
| --- | --- | ---: | ---: | ---: |
| 25 | ±45 mm, 35 mm | 86,3% | 85,9% | 81,3% |
| 49 | ±45 mm, 35 mm | 91,4% | 90,6% | 89,8% |
| **49** | **±40 mm, 39 mm** | **93,0%** | **93,8%** | **94,5%** |

Kies voorlopig de laatste rij. Bij het standaardblok vroegen 54/64 paren voor de ene zone en 56/64 voor de andere zone om verschillende acties en waren ze in beide richtingen oplosbaar. In 110/128 geschiedenissen waren beide doelen haalbaar. De proef omvatte alleen de dynamica vanaf het beslismoment tot de eerste passage. RGB-gelijkheid, de nieuwe trackerbaseline, de audit van de splits en de L4-doorvoer moeten nog getest worden.

Reproductie voor deze controle met MuJoCo 4.1.0 en NumPy 2.5.5. Herstart per vorm en raster `np.random.default_rng(1401)`. Trek per paar in één uniforme trekking achtereenvolgens snelheid, dempingsfactor, y, hoek en absolute hoeksnelheid binnen de bovenstaande intervallen. Vermenigvuldig de hoeksnelheid met `[-1, 1, 0, 0][i % 4]` voor de nulgebaseerde paarindex i. Gebruik rotatiedemping 0,00005. Reserveer seed 1401 voor ontwikkeling. De OOD-vormen zijn hier bekeken voor mechanische haalbaarheid. Alleen de fysieke instanties en modelprestaties op de latere testseeds zijn blind.

### 2.4 Dataset en scheiding

| Split | Scenarioparen | Doel |
| --- | ---: | --- |
| `dev` | 64 | Lokale controles, drempels en rooktest op L4 |
| `train` | 1.000 | Geneste subsets van 50, 250 en 1.000 paren, dus 100, 500 en 2.000 geschiedenissen |
| `val` | 200 | Selectie van checkpoint, architectuur en sterkste baseline |
| `test_id` | 400 | Nieuwe begincondities binnen de trainingsverdeling |
| `test_ood` | 400 | Primaire transfertest met andere blokverhoudingen |

Reserveer 10.000 trainingsgeschiedenissen als latere uitbreiding na de eerste budgetmeting. Eén voorbeeld in de leercurve is één unieke geschiedenis. Rapporteer daarnaast het aantal fysieke trajecten, gelabelde vragen, unieke paren en updates. Bij 1.000 trainingsparen zijn er 98.000 fysieke trajecten, ook als daaruit veel meer taalvragen ontstaan.

- Gebruik voor ID blokken van 76 × 42 mm. Kies voor OOD vooraf twee ongeziene rechthoeken van 66 × 48 en 86 × 36 mm, elk 200 paren. Hou massa en overige verdelingen gelijk. Valideer de haalbaarheid met aparte ontwikkelseeds. Reserveer de schijf voor regressietests. Nieuwe vormfamilies zoals een L-vorm volgen na B1.
- Gebruik aparte, vastgelegde random streams voor fysica, uiterlijk, kandidaten en taal. Ken de split toe vóór plaatsing van paren, doelen, vragen, mutaties en toekomstige takken. Hou alle afgeleiden onder dezelfde `root_id`. Reserveer pilotseeds 41–43 voor ontwikkeling. Controleer dubbele toestanden en clips via hashes, ook tussen splits.
- Hou testparafrases buiten training en validatie. Meet ID, gewijzigde geometrie en gewijzigde formulering afzonderlijk. De primaire OOD-test gebruikt bekende formuleringen. Nieuwe combinaties vormen een extra test. Leg de exacte templates en de splits in versiebeheer vast.
- Schrijf per root een manifest met `root_id, split, variant, history_id, clip_hash, physics_hash, renderer_version`. Bewaar acties, doel, succes, passage, verborgen fysica en toekomstige frames apart van de historische RGB. De modelbatch krijgt uitsluitend de historische features, vraag en eventueel een vooraf bekende kandidaat. Labels gaan apart naar de loss.
- Bevries generatorversie, splits, meetregels en budget vóór de definitieve test. Alleen de evaluator leest testlabels. Na bijsturing op testresultaten is een nieuwe blinde test nodig.

## 3. Van RGB naar een beslissing van Qwen

### 3.1 Encoder en cache

Gebruik [Meta's V-JEPA 2.1 ViT-L/16](https://github.com/facebookresearch/vjepa2/blob/main/src/hub/backbones.py) via `vjepa2_1_vit_large_384`. Pin de Hub-revisie en het gewichtenbestand met SHA-256. De loader retourneert een encoder en predictor. Hou alleen de encoder in `eval()` met `requires_grad_(False)`. Extraheer de features in een apart proces onder `inference_mode()` en sluit dat proces vóór Qwen geladen wordt.

| Stap | Verwacht contract voor de eerste L4-proef |
| --- | --- |
| Video | RGB uint8 → float in [0,1] → ImageNet-normalisatie. Render 384² zonder crop. Vorm `[B,3,8,384,384]`. |
| Encoder | Controleer voor de gekozen revisie de tokenvolgorde en `D_v`. Verwacht bij patches van 16 en tijdvensters van twee frames `[B,4×24×24,D_v]`. Stop bij afwijking en inspecteer de adapter. |
| Pooling | Per tijdvenster afzonderlijk ruimtelijk middelen naar 6×6. Bewaar `[B,4,6,6,D_v]` in FP16. Dit levert 144 visuele tokens op. Test 4×4 alleen op dev bij geheugendruk. |
| Projector | `LayerNorm(D_v) → Linear(D_v,512) → GELU → Linear(512,2560)`. Voeg trainbare tijd-, rij- en kolomembeddings toe. Orden op tijd, rij en kolom. Initialiseer de schaal in de buurt van de RMS van Qwens tekstembeddings. |

Gebruik uit de [oude extractor](../scripts/train_vjepa_gate1.py) de inspectie van de backbone en normalisatie als referentie. De functie `_pool_quadrants_gpu` verwacht één temporeel venster en kan deze clips niet direct verwerken.

Cache uitsluitend de uitvoer van vaste bewerkingen. De sleutel omvat clipinhoud, tijdstippen, kleurvolgorde, preprocessing, pooling, modelrevisie, checkpoint-hash en dtype. Valideer shape en eindige waarden bij het lezen. Bij `D_v = 1024` vraagt de historie circa 288 KiB per clip. Schrijf features in shards met een controlegetal en hervat alleen complete shards.

**Causale grens.** De video-encoder mag binnen de geschiedenis alle acht frames combineren. Encodeer toekomstige targets volledig apart. Het achteraf afknippen van tokens uit één langere bidirectioneel geëncodeerde video lekt informatie. Verander in een test alle toekomstige frames en controleer dat de historische cache en Qwen-scores gelijk blijven.

### 3.2 Eén score per vraag via de bestaande taaluitgang

Laad [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) in BF16 met vastgelegde model- en tokenizerrevisie. Controleer `hidden_size == 2560`. Gebruik de chattemplate zonder thinking en een vaste marker voor de video. Vervang die marker bij het bouwen van [inputs_embeds](https://huggingface.co/docs/transformers/model_doc/qwen3) door de 144 geprojecteerde tokens. Hou de hele sequentie onder 256 tokens. Laat te lange templates expliciet falen.

Voor B1 krijgt Qwen één korte, binaire vraag per forward pass. De taal is Engels voor aansluiting op de bestaande prompts. De visuele geschiedenis komt rechtstreeks binnen als vectoren. De simulator levert geen beschrijving van wat er te zien is.

| Vraagtype | Voorbeeld na de videomarker | Label |
| --- | --- | --- |
| Richting | `Is the block moving upward in the image?` | Teken van de verticale beeldsnelheid |
| Snelheid | `Is the block moving faster than 0.22 m/s?` | Grootte van de laterale snelheid op t = 0 |
| Rotatie | `Is the block rotating clockwise?` | Teken na omzetting naar beeldcoördinaten |
| Gevolg van een actie | `Move the pusher 48 mm upward, then push forward. Will the block cross the upper green zone?` | Eerste passage in de gekozen zone voor dit traject |

De vaste beweging na de laterale verplaatsing is voor iedereen gelijk. Daarom representeert één getekende offset in millimeter het volledige kandidaatcommando. Gebruik een aparte neutrale formulering voor nul. Geef geen gerealiseerde beweging, kandidaatindex, toekomstige acties van een feedbackcontroller of beloning mee. De tekst beschrijft opdracht en interventie. Voor B1 is de keuze uit die interventies de uitvoer van Qwen.

- Kies twee antwoordtokens, bijvoorbeeld `Yes` en `No`. Controleer met de echte tokenizer dat beide in de volledige promptcontext exact één verschillend vervolgtoken vormen en dat de prefix identiek blijft. Leg token-ID's en chattemplate vast. Gebruik bij falen twee geteste alternatieven.
- Lees op de laatste geldige promptpositie de twee logits uit de bestaande LM-head. Bereken `score = logit_yes − logit_no`. Train met binaire cross-entropy op dit verschil. Gebruik correcte attention masks en position IDs bij padding. Het antwoord zelf komt nooit in de invoer.
- Beoordeel bij evaluatie alle 49 trajecten per opdracht, met dezelfde visuele geschiedenis. Kies de hoogste score en gebruik bij gelijke scores een vooraf vastgelegde tie-break die onafhankelijk is van het resultaat. Verifieer die actie in MuJoCo. Verwerk kandidaten in kleine groepen. Hergebruik tijdens evaluatie de KV-cache van de gemeenschappelijke prefix tot en met de video. Controleer eerst dat de scores overeenkomen met een volledige forward pass zonder cache. Genereer geen redeneertekst.
- Meet in dev de antwoorden van het onaangepaste model met alleen tekst, het percentage correcte antwoorden per klasse en de logitverdeling. Zo worden een voorkeur voor één antwoord en fouten in de tokenisatie zichtbaar.

### 3.3 Drie varianten, één centrale transformer

| Variant | Trainbare parameters | Hoe starten |
| --- | --- | --- |
| **B1.1** | Visuele projector en positie-embeddings | Pretrained Qwen volledig bevroren, bestaande LM-head bevroren |
| **B1.2** | B1.1 plus LoRA op `q_proj` en `v_proj` van de laatste acht Qwen-lagen | Zelfde beginwaarden als B1.1 per seed, `r=8`, `alpha=16`, dropout 0 |
| **B1.3** | B1.2 plus een compacte actiegeconditioneerde voorspeller | Zelfde start en minibatches als B1.2. Alleen draaien als B1.2 de ontwikkelcontrole haalt |

Voer voor een zuivere vergelijking alle varianten uit vanaf dezelfde originele Qwen-revisie, zonder extra opwarmtraining voor één variant. Bevries de basisgewichten met `requires_grad_(False)`. Laat autograd door de volledige Qwen-forward lopen. De [frozen prefix van de RL-trainer](../src/embodied_rl/train/torch_grpo.py#L542) draait onder `no_grad()` en zou de verbinding met de trainbare projector verbreken. Gebruik een afzonderlijke trainer met `use_cache=False` en niet-re-entrant gradient checkpointing. Controleer geladen adapters en trainbare parameters met naam en aantal vóór de eerste update.

**B1.3 is een afgebakende test van voorspellend leren.** Maak voor de reeds geselecteerde trainingsacties één afzonderlijke toekomstige clip met vier frames op +280, +320, +360 en +400 ms. Controleer op dev of de meeste contacten binnen dit venster zichtbaar zijn. Extraheer frozen V-JEPA-features per tijdvenster en pool naar 3×3. Laat een lineaire laag vanuit de laatste actiegeconditioneerde Qwen-hidden state 18 vectoren van 128 dimensies produceren. Projecteer die met één gedeelde laag terug naar `D_v`. Voorspel de genormaliseerde toekomstige tokens met gemiddelde cosine distance. Gebruik `L = L_qa + 0.1 × L_future` alleen voor actievragen. De andere varianten zien dezelfde vragen, labels en trajecten.

De hulpuitgang krijgt geen rechtstreeks pad van beeld naar voorspelling buiten Qwen. Test op ongeziene validatietakken tegen het herhalen van de laatste ruimtelijke tokens en tegen verwisselde acties. Rapporteer ook de extra trainingskosten. Een succesverbetering bewijst hoogstens dat deze hulp-loss helpt. Expliciete planning met de voorspelde latents wordt pas in een volgende gate onderzocht.

### 3.4 Training op één L4

- Start met AdamW, projector en nieuwe head op `1e-4`, LoRA op `2e-5`, gradient clipping op 1, microbatch 1 en 16 accumulatiestappen. Gebruik maximaal drie epochs, dezelfde volgorde en dezelfde vaste evaluatiemomenten per variant. Kies het checkpoint op validatiesucces en bij gelijkstand het vroegste checkpoint.
- Gebruik als startpunt per epoch evenveel actievragen als observatievragen. Laat de vragen rouleren en log per familie hoeveel unieke voorbeelden de trainer ziet. Balanceer de drie observatiefamilies en hun antwoorden op train. Trek voor actievragen per geschiedenis en doel één succesvolle en één mislukte kandidaat indien mogelijk. Bij slechts één klasse neem je twee voorbeelden uit de beschikbare klasse en log je dit. Fixeer de selectie per seed en hergebruik ze bij alle modellen. Evalueer op de volledige natuurlijke verdeling. Gebalanceerde trainingsscores zijn geen gekalibreerde succeskansen.
- Meet vóór opschaling twintig updates na opwarming en één volledige keuze uit 49 acties. Log piekgeheugen inclusief gereserveerd geheugen, voorbeelden/s, tijd per keuze, GPU-type, diskgebruik en werkelijk CU-verbruik. Extrapoleer naar alle varianten, seeds en evaluaties. Een eerdere GRPO-run is geen geheugenmeting van deze architectuur.
- Stop bij niet-eindige waarden, ontbrekende projectorgradients, minder dan 2 GiB vrije marge of overschrijding van de budgetprognose. Verlaag eerst de kandidaatbatch. Test daarna op dev minder ruimtelijke tokens. Leg de nieuwe configuratie voor alle varianten vast. Schrap bij budgetdruk eerst B1.3 en de grootste extra leercurve, behoud B1.1, B1.2 en controles.

## 4. Evaluatie en beslisregels

### Verplichte controles

1. **Zonder beelden.** Geef een probe alleen de geplande actie, de opdracht en de toestand van de duwer. Vergelijk ook met de beste vaste offset per doel uit train en met de analytische bovengrens. Geen toegang tot objectstaat.
2. **Klassieke tracker.** Segmenteer het object in RGB. Gebruik centroid, verplaatsing, hoofdas, verandering van de hoofdas en gevraagd doel. Reproduceer eerst lineaire regressie op de gemiddelde succesvolle offset. Train ook een kleine MLP die dezelfde kandidaatvragen als Qwen scoort. Geef alle methoden dezelfde geselecteerde actielabels voor de vergelijking van leersnelheid. Rapporteer de historische regressie op álle labels apart.
3. **Zonder Qwen.** Train een kleine MLP-probe op dezelfde frozen V-JEPA-cache, offset en doel-ID. Gebruik dezelfde trainset en validatieregels. Dit meet of een goedkoop model de taak al oplost. Een DINOv2-vergelijking is pas nodig voor een claim over de specifieke meerwaarde van V-JEPA.
4. **Tijd en opdracht.** Herhaal het actuele beeld acht keer en encodeer opnieuw. Test ook het oudste frame herhaald, willekeurige framevolgorde en de geschiedenis van het gekoppelde scenario. Wissel het doel met alle overige invoer identiek. Rapporteer per interventie hoe vaak de voorkeur correct omslaat. Train voor de sterkste enkelbeeldcontrole ook een aparte B1.1 op uitsluitend het herhaalde eindbeeld, zodat een onverwachte testinput de conclusie niet draagt.

### Meetprotocol

- **Primaire uitkomst** is werkelijk taaksucces op `test_ood` bij 2.000 trainingsgeschiedenissen. Bereken per root het gemiddelde van de twee richtingen en de twee doelen. Middel daarna over alle roots. Een onoplosbare situatie blijft in de noemer. Rapporteer orakelsucces en het verschil met het gekozen traject.
- **Gepaarde uitkomsten.** Meet per doel of beide richtingen slagen. Meet per richting of beide opdrachten slagen. Toon de resultaten voor alle paren én apart voor de gezamenlijk oplosbare paren zonder gedeelde juiste actie. Vermeld steeds teller en noemer.
- **Diagnostiek.** Rapporteer balanced accuracy per observatievraag, AUPRC met prevalentie per doel voor actieresultaten, prestaties op ongeziene instructies en succes bij 100, 500 en 2.000 geschiedenissen. Bewaar fouten per vorm en snelheid. Meet op een vaste kleine set tekstvragen ook het verschil met de oorspronkelijke Qwen zonder visuele prefix om taalregressie te signaleren.
- **Onzekerheid.** Gebruik trainingsseeds 101, 202 en 303 voor de definitieve vergelijking. Toon de individuele scores en het gemiddelde. Trek 10.000 gepaarde bootstrapsteekproeven op `root_id` met alle richtingen, doelen en varianten bijeen. Gebruik per root het gemiddelde over trainingsseeds. Het 95%-interval beschrijft de spreiding over scenario's en vervangt geen rapportering per seed.
- **Blinde test.** Kies op validatie één Qwen-kandidaat uit B1.1 en B1.2 en één sterkste goedkope baseline. Leg beide vast vóór de test. Test alle vooraf vastgelegde vergelijkingen in één evaluatieronde. Een exploratieve B1.3-score mag de primaire vergelijking niet achteraf vervangen.

### Voorgestelde grenzen vóór de eerste volledige run

| Beslissing | GO | Bij tegenvallend resultaat |
| --- | --- | --- |
| Taak gereed, alleen dev | Orakel ≥90% succes, ≥80% van de richtingparen per doel gezamenlijk oplosbaar zonder gedeelde winnende actie, ≥80% van de geschiedenissen oplosbaar voor beide doelen, ≥10 procentpunten ruimte boven de beste goedkope baseline | Herzie geometrie, offsets of tijdshorizon op dev. Bij gedeelde oplossingen vervalt de veronderstelde 50%-grens. |
| Technische koppeling | Alle integriteitschecks groen. Projector krijgt eindige, niet-nulgradiënten. Een vaste gebalanceerde batch van 32 verschillende richtingsvragen haalt ≥95% trainingsaccuracy in maximaal 200 updates. | Stop en debug labels, masking, tokenisatie, featurevolgorde en gradients vóór grotere runs. |
| Visuele koppeling, validatie | B1.1 of B1.2 haalt ≥90% balanced accuracy op richting, ≥75% op snelheid en draairichting en ≥10 procentpunten richtingwinst tegenover de sterkste enkelbeeldcontrole | Onderzoek eerst met de V-JEPA-probe of de informatie de projector bereikt. Geen B1.3 zolang deze controle faalt. |
| Praktisch voordeel Qwen, primaire test | Minstens 5 procentpunten extra OOD-taaksucces boven de vooraf gekozen goedkope baseline, ondergrens gepaard 95%-interval >0 en positief verschil bij minstens twee van drie seeds | Bij onduidelijk interval is het resultaat onbeslist. Bij duidelijke achterstand stopt opschaling. Onderzoek afzonderlijk instructietransfer en de leercurve. |
| Toegevoegde waarde B1.3 | Minstens 3 procentpunten extra OOD-succes boven B1.2 met ondergrens >0, plus lagere voorspellingsfout dan persistence én verwisselde acties op validatie | Laat de hulpuitgang vallen. Dit oordeel staat los van de bruikbaarheid van Qwen. |

**Door naar B2** wanneer de taak, technische koppeling, visuele koppeling en primaire Qwen-vergelijking slagen. Noteer afzonderlijk of B1.1 al volstaat en of B1.3 bijdraagt. Een mislukte gate blijft een bruikbaar resultaat. Presenteer classificatiewinst nooit als bewezen continue robotcontrole.

## 5. Bouwvolgorde en budget

Onderstaande paden en CLI vormen het voorgestelde implementatiecontract. De branch bij de latere feature-implementatie kan `codex/gate-b1` heten. Alle B1-code komt naast de bestaande RLVR-route. Gebruik de [projectconfiguratie](../pyproject.toml) voor de omgeving. Pin bij de eerste werkende L4-proef ook de exacte CUDA-, Torch-, Transformers-, PEFT- en Hub-versies.

| Volgorde | Te bouwen in de repo | Oplevering en controle | CU-plafond |
| --- | --- | --- | ---: |
| Week 1 | `src/embodied_rl/sim/intercept.py`, `src/embodied_rl/b1/dataset.py`, `configs/gate_b1.yaml` | Deterministische paren en actiebank, gevalideerde manifesten, orakel en RGB-regressie. Tests in `tests/test_b1_sim.py` en `tests/test_b1_splits.py`. | 0 |
| Week 2 | `b1/vision.py`, `b1/baselines.py`, `b1/model.py` onder `src/embodied_rl/` | Dev-cache, probes en één echte Qwen-update. `tests/test_b1_vision.py` en `tests/test_b1_model.py`. | 15 |
| Week 3 | `b1/train.py`, `b1/evaluate.py`, `scripts/gate_b1.py` | B1.1 en B1.2, leercurves, resume en validatie. Bouw het CLI-skelet al in week 1 en voeg per stap een subcommando toe. | 40 |
| Week 4 | `b1/future.py`, `b1/report.py`, `tests/test_b1_evaluation.py` en een B1-sectie in [COLAB_PRO.md](COLAB_PRO.md) | Optionele B1.3, drie seeds, blinde vergelijking, scorekaart en reproduceerbare beslisvoorbeelden | 35 |
| Reserve | Alleen herstel van mislukte runs of bevestiging van een onduidelijke meting | Leg reden en werkelijk verbruik vast. | 10 |

**Schat ook de evaluatiekost.** Bij 800 testparen zijn er per model en trainingsseed 800 × 2 richtingen × 2 doelen × 49 = 156.800 kandidaatscores, nog vóór de ablaties. Render en encodeer de voorgeschiedenis één keer per situatie. Meet extra interventies op een vooraf vastgelegde subset van 100 roots per split als de volledige set te duur blijkt. Behoud de volledige primaire test.

**Maximum voor B1 is 100 CU als planningsvoorstel.** Start met een rooktest van maximaal 5 CU binnen week 2. Begroot encoderextractie, training én evaluatie. Meet de actieve Colab-verbruikssnelheid en cap de looptijd per fase. De reserve is geen automatische toestemming om langer te trainen.

### Beoogde CLI na implementatie

Voer de CPU-stappen lokaal uit. Laad de CUDA-onderdelen alleen bij extractie, training en evaluatie op de L4. De bestaande [Colab-launcher](../scripts/run_colab_cli.sh) start het RL-traject. Gebruik voor B1 een eigen entrypoint en een aparte runmap.

```bash
# Nog te implementeren. Gebruik eerst alleen de ontwikkelsplit.
.venv/bin/python scripts/gate_b1.py collect --config configs/gate_b1.yaml --split dev
.venv/bin/python scripts/gate_b1.py audit --config configs/gate_b1.yaml --split dev
.venv/bin/python -m pytest -q tests/test_b1_*.py

# Op Colab met dezelfde revisie, configuratie en dataset.
python scripts/gate_b1.py encode --config configs/gate_b1.yaml --split dev
python scripts/gate_b1.py smoke --config configs/gate_b1.yaml --variant b1.1
python scripts/gate_b1.py smoke --config configs/gate_b1.yaml --variant b1.2

# Na de dev-beslissing. De matrix bevat budgetten, subsets, varianten en seeds.
python scripts/gate_b1.py collect --config configs/gate_b1.yaml --split train val
python scripts/gate_b1.py audit --config configs/gate_b1.yaml --split train val
python scripts/gate_b1.py encode --config configs/gate_b1.yaml --split train val
python scripts/gate_b1.py sweep --config configs/gate_b1.yaml --out runs/b1/v1
python scripts/gate_b1.py freeze --run runs/b1/v1
python scripts/gate_b1.py evaluate --lock runs/b1/v1/selection.json --split test_id test_ood
```

`freeze` schrijft de onveranderlijke configuratie, testseeds, hashes, vergelijkingen, checkpoints en selectie op validatie. `evaluate` genereert en controleert de gereserveerde testdata volgens die specificatie, maakt de aparte cache en schrijft alle scores. Geen automatische training of herselectie bij een ontbrekend checkpoint. Hervatten mag alleen met dezelfde lock en zonder dubbele voorspellingen.

### Benodigde tests en artefacten

- [ ] **CPU zonder modellen.** Beide richtingen bereiken exact de bedoelde pose. Doelwissel verandert de evaluatie met identieke RGB. Test grensgevallen voor eerste passage, geen passage, actievolgorde, alle labels gelijk en onoplosbare paren.
- [ ] **Datagrens.** Een gekopieerde root in een andere split, gewijzigd preprocessingschema, overlappende clip of verborgen fysische input laat de controle falen. Een wijziging aan toekomstige frames laat de historische features ongemoeid.
- [ ] **Model.** Test met synthetische tensors dat padding en kandidaatvolgorde de scores niet wijzigen. Op L4 moeten projector en toegestane LoRA-lagen na updates wijzigen. V-JEPA en de oorspronkelijke Qwen-gewichten blijven gelijk. Reload van een adapter plus projector reproduceert de scores binnen vooraf gekozen numerieke tolerantie.
- [ ] **Evaluatie.** Controleer analytisch bekende paren met bovengrens 0, 0,5 en 1. Herbereken de scorekaart uit opgeslagen voorspellingen. Verifieer gekozen acties door simulatorreplay en controleer dat elke root exact eenmaal meetelt.
- [ ] **Reproduceerbaarheid.** Bewaar in `data/b1/<dataset_hash>/` manifesten, aparte labels, historische clips en feature-shards. Bewaar in `runs/b1/<run_id>/` de Git-revisie en lokale diff, configuratie, versies, checkpoint-hashes, seeds, kosten, timing, adapters, projectors, `metrics.jsonl`, `selection.json`, `predictions.jsonl` en `scorecard.md`. Beide mappen vallen onder [de bestaande ignore-regels](../.gitignore).
- [ ] **Eindreview.** Toon per variant één geslaagd paar, één gemiste actie ondanks een beschikbare oplossing en één fout bij een gewijzigde instructie, indien aanwezig. Selecteer reproduceerbaar met vaste seed. Rapporteer ook ontbrekende metingen en resterende beperkingen.

**Eerste concrete implementatietaak.** Lever `collect --split dev` en `audit --split dev` op de Mac met de simulator-, split- en RGB-baselinetests. De eerste L4-sessie verdient pas compute zodra de lokale audit aantoont dat beweging én opdracht de juiste actie veranderen.
