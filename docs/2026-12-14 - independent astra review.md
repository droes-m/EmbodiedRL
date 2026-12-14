# EmbodiedRL — wetenschappelijke red-teamreview

**Mijn verdict: PIVOT. Start de geplande V-JEPA Gate 1 voorlopig niet.**

Je grootste probleem is dat je experimenten overtuigend positieve resultaten kunnen produceren terwijl het model vrijwel niets over fysica heeft geleerd.

Ik heb dat gedeeltelijk empirisch kunnen aantonen. Ik heb je repository op commit `4f0aac8` onderzocht, je Colab-logs geanalyseerd, recente literatuur gecontroleerd en bijkomende MuJoCo-experimenten uitgevoerd.

Vier resultaten veranderen mijn oordeel fundamenteel.

| Controle | Resultaat | Implicatie |
|---|---:|---|
| Model 2A-baseline die uitsluitend de frequentie van Python-syntaxstructuren telt | **95,7% pair ranking** | Je GO-drempel van 75% is triviaal te verslaan zonder fysisch begrip |
| Model 2B-baseline die uitsluitend het neerwaartse commando gebruikt | **0,921 AUROC** | Je GO-drempel van 0,85 is haalbaar zonder één videoframe |
| Referentiecontroller met uitgeschakelde krachtobservaties | **87,5% succes** | Je contacttaak vereist momenteel nauwelijks expliciete krachtwaarneming voor deze strategie |
| Geslaagde referentie-inserties met minstens één `rim_snag` | **162/175** | Je anomalielabel detecteert ook normaal, succesvol zoekgedrag |

De eerste twee controles gebruiken de procedurele datasetgenerator zonder LLM-bank. De laatste twee gebruiken 200 afzonderlijke standaardproeven.

Dit zijn gemeten resultaten, geen voorspellingen over wat V-JEPA eventueel zou doen.

[Download mijn reproduceerbare experimenten, scripts en ruwe resultaten](/Users/serso/.codex/visualizations/2026/12/14/01a27534-5e2f-7850-9ebb-877f688373fe/EmbodiedRL-review.zip)

---

# 1. Je kernthese tegenover moderne VLA's

## Je vertrekt van een verkeerde voorstelling van de concurrentie

De tegenstelling tussen een LLM die Python schrijft en een VLA die rechtstreeks vanuit pixels 50 keer per seconde joint torques voorspelt, is achterhaald.

Moderne systemen gebruiken al verschillende tijdschalen, abstractielagen en gespecialiseerde actiemodellen.

- [π0](https://www.physicalintelligence.company/download/pi0.pdf) genereert via flow matching volledige action chunks. Bij sommige 50 Hz-opstellingen gebeurt modelinference om de halve seconde.
- [GR00T N1](https://arxiv.org/abs/2503.14734) combineert semantisch redeneren en een gespecialiseerd diffusion transformer-actiemodel.
- [Gemini Robotics 1.5](https://arxiv.org/abs/2510.03342) combineert embodied reasoning met controle over verschillende robotplatformen.
- [DreamZero](https://arxiv.org/abs/2602.15922) voorspelt video en acties gezamenlijk vanuit een pretrained videomodel en rapporteert closed-loopcontrole op 7 Hz.

Je concurreert dus met systemen die zelf al proberen planning, perceptie en snelle motorische uitvoering van elkaar te scheiden.

## Waar code-as-policy een structureel voordeel heeft

| Eigenschap | Code-as-policy | VLA / videomodel |
|---|---|---|
| Exacte geometrische berekeningen | Sterk | Afhankelijk van representatie en training |
| Herhaalbare controlestrategieën | Sterk | Variabel |
| Expliciete toestandsmachines | Zeer sterk | Impliciet geleerd |
| Runtimekosten na synthese | Zeer laag | Hoger |
| Inspecteerbaarheid | Hoog | Beperkt |
| Onbekende visuele situaties | Zwak zonder perceptiemodule | Sterk potentieel |
| Complexe contactdynamica | Afhankelijk van beschikbare sensoren en regelwetten | Leerbaar uit voldoende ervaring |
| Generalisatie naar nieuwe objecten | Goed bij een gedeeld geometrisch model | Sterk potentieel bij visuele variatie |

Je echte voordeel is dat je **berekeningen en regelwetten kunt compileren naar een herbruikbare policy**.

Een VLA moet bijvoorbeeld leren hoe een spiraalzoekbeweging eruitziet. Python kan die exact beschrijven in enkele regels. Dezelfde controller kan vervolgens duizenden keren draaien zonder nieuwe LLM-inference.

Dat is bijzonder interessant voor:

- Industriële assemblage met bekende geometrische constraints.
- Parameteriseerbare trajecten.
- Kalibratie en systeemidentificatie.
- Herbruikbare manipulatiestrategieën.
- Taken met expliciete pre- en postcondities.
- Langlopende procedures met uitzonderingsafhandeling.

## Waar je huidige interface fundamenteel tekortschiet

Python zelf vormt geen fundamentele beperking. De beschikbare observaties en acties wel.

| Taak | Waarom je huidige interface tekortschiet |
|---|---|
| Een sleutel draaien in een slot | Geen onafhankelijke oriëntatiecontrole |
| Een fles opendraaien | Geen bestuurbare rotatie, grijpkracht of greep |
| Een kabel door een opening voeren | De toestand van de kabel ontbreekt |
| Een doek opvouwen | Geen representatie van de vervormbare configuratie |
| Een object in de hand heroriënteren | Geen controle over afzonderlijke vingers |
| Een onbekend object op basis van uiterlijk manipuleren | `act(obs)` ontvangt geen visuele observaties |
| Een bewegend object volgen dat buiten proprioceptie valt | Geen online waarneming van het doel |

Dit is een informatieprobleem. Als twee fysische situaties dezelfde observatiegeschiedenis opleveren en tegengestelde acties vereisen, kan geen enkele deterministische controller consequent de juiste actie selecteren.

Ook een perfect getrainde Qwen3-4B kan dat niet oplossen.

**Je Level 2-architectuur introduceert momenteel een visuele onderzoeker naast de controller. De controller zelf blijft blind voor die visuele informatie.**

Een diagnose na een rollout is iets anders dan online visuele feedback tijdens manipulatie.

---

# 2. De belangrijkste ontdekking uit je eigen simulator

## Je hebt waarschijnlijk de verkeerde bottleneck geïdentificeerd

Ik heb de bestaande [referentiecontroller](/Users/serso/Documents/repos/personal/EmbodiedRL/src/embodied_rl/eval/reference_controllers.py#L248) getest op 50 verschillende taakconfiguraties met telkens vier resets.

Daarna heb ik exact dezelfde controller opnieuw getest met deze wijziging in het geheugen.

```python
frc = [0.0, 0.0, 0.0]
```

De fysische contacten blijven bestaan. Alleen de controller verliest toegang tot de krachtmetingen.

### Resultaten

| Controller | Easy | Standard | Hard |
|---|---:|---:|---:|
| Rechtstreeks naar geschatte opening | 8,5% | 0% | 0% |
| Spiraalreferentie | 100% | 87,5% | 82% |
| Spiraalreferentie zonder krachtobservatie | 100% | 87,5% | 82% |

**600 testconfiguraties per controller**, verdeeld over de drie moeilijkheidsgraden.

Bij `standard` veranderde het individuele resultaat in slechts twee van de 200 gepaarde proeven toen ik de krachtobservatie uitschakelde.

Waarom werkt dit?

Je referentiecontroller bevat deze regel.

```python
on_rim = (
    frc[2] > 1.0
    or (
        ee[2] < self.top_z + 0.012
        and vel[2] > -0.025
    )
)
```

De verticale positie en snelheid volstaan doorgaans om de overgang naar de zoekfase te herkennen.

Daarna voert de controller een vooraf bepaalde spiraal uit en detecteert hij wanneer de peg naar beneden valt.

### De wetenschappelijke consequentie

Je huidige benchmark levert nauwelijks bewijs dat een geavanceerd visueel wereldmodel nodig is om deze taak op te lossen.

Er bestaat al een goedkope, eenvoudige en bijzonder competitieve oplossing met de beschikbare proprioceptie.

Dat sluit aan bij het recente onderzoek [Blind Precise Assembly: Proprioceptive Sim-to-Real Peg-in-Hole for Diverse Parts](https://arxiv.org/abs/2610.23849), waarin assemblagepolicies worden getraind met een korte geschiedenis van gewrichtsposities, snelheden en acties, zonder expliciete visuele of tactiele sensoren.

Je moet die onderzoekslijn serieus nemen als concurrent van Level 2.

## Je succesdefinitie is bovendien inconsistent

De prompt vraagt een einddiepte van maximaal 32 mm.

De [simulator](/Users/serso/Documents/repos/personal/EmbodiedRL/src/embodied_rl/sim/envs.py#L802) accepteert:

```python
xy_err <= self.clearance + 0.008
ee[2] <= self.SEAT_Z + 0.006
```

Dat betekent onder andere dat 38 mm als voldoende diep kan gelden.

Bij mijn `easy`-experiment eindigden alle 17 succesvolle naïeve inserties boven de gecommuniceerde grens van 32 mm.

Dit bewijst geen reward hacking, maar toont wel aan dat je taalopdracht en verifier verschillende acceptatiecriteria hanteren.

Voor RLVR is dat een fundamenteel probleem. De verifier bepaalt uiteindelijk welke strategie je beloont.

---

# 3. Model 2A — Code → V-JEPA Imagination

## Verdict: KILL in zijn huidige vorm

Dit is de zwakste pijler van je onderzoeksprogramma.

Het idee is intellectueel aantrekkelijk, maar je vraagt een klein model om verschillende wetenschappelijk moeilijke problemen tegelijk op te lossen.

1. De semantiek van Python begrijpen.
2. De evolutie van interne controllertoestanden voorspellen.
3. Conditionele branches simuleren.
4. De dynamica van het robotplatform voorspellen.
5. Contactinteracties voorspellen.
6. De gevolgen daarvan projecteren naar meerdere visuele embeddings.

En dat vanuit ongeveer 1.200 episodes, waarvan slechts een deel onafhankelijke programma's bevat.

Je traint in feite een benadering van:

\[
p(z_{1:K},r \mid z_0,\text{code})
\]

De werkelijke dynamica hangt echter ook af van onder meer:

\[
p(z_{1:K},r \mid z_0,\text{code},
\text{task\_info},x_0,\theta_{\text{physics}},\epsilon)
\]

Verschillende van die variabelen ontbreken volledig in de invoer.

## Probleem 1 — Ik kan je rankingbenchmark verslaan zonder neural network

Ik heb een baseline gebouwd die uitsluitend de Python Abstract Syntax Tree gebruikt.

Het algoritme telt hoe vaak een syntactische structuur in de trainingsset voorkomt.

```python
def shape(code):
    return tuple(
        type(node).__name__
        for node in ast.walk(ast.parse(code))
    )

score = training_frequency[shape(candidate)]
```

Deze baseline gebruikt geen:

- Camerabeelden.
- Qwen-embeddings.
- Rewardlabels tijdens training.
- Getalwaarden.
- Variabelenamen.
- Fysische simulatie tijdens voorspelling.

### Resultaten op jouw procedurele Gate 1-generator

| Datasetseed | Pair ranking | Success AUROC |
|---|---:|---:|
| 2026 | 95,7% | 0,909 |
| 2027 | 95,8% | 0,929 |
| 2028 | 96,0% | 0,967 |
| **Geplande GO-drempel** | **75%** | **0,800** |

Per seed gebruikte ik de geplande verdeling van 936 trainingsepisodes en 264 validatie-episodes.

De 936 procedurele trainingsjobs bevatten volgens deze eenvoudige AST-representatie **slechts tien verschillende codevormen**.

Op `arm3d_peg_in_hole` behaalde deze baseline zelfs 100% ranking accuracy op de geselecteerde paren bij alle drie de seeds.

Ik heb hiermee de twee belangrijkste beslissingsmetrics van 2A verslagen. De latente voorspelling zelf heb ik niet getest.

### Waarom dit gebeurt

Je [datasetgenerator](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/collect_vjepa_dataset.py#L194) produceert veel unieke strings, maar weinig onafhankelijke algoritmen.

Een andere gain of variabelenaam maakt een programma uniek voor SHA-256. De onderliggende controlestrategie blijft grotendeels dezelfde.

Bovendien bestaan de gereserveerde bugs voornamelijk uit opvallende structurele afwijkingen van een dominant correct template.

Je model kan dus leren:

> Hoe meer dit programma lijkt op de meest voorkomende trainingsstructuur, hoe waarschijnlijker het succesvol is.

Dat is een uitstekende classificatiestrategie voor jouw benchmark.

Het levert nauwelijks bewijs van fysische verbeelding.

## Probleem 2 — Je counterfactual ranking is te gemakkelijk

Je [rankingfunctie](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/train_vjepa_gate1.py#L109) verwijdert paren met een rewardverschil kleiner dan 0,25.

Op seed 2026 bleven 117 van de 132 paren over.

Bij **alle 117** was de oorspronkelijke controller beter dan de gemuteerde controller.

Een orakel dat uitsluitend weet welk programma het ongemuteerde template is, scoort dus 100%.

Je benchmark bevat nauwelijks situaties waarin:

- Een ogenschijnlijke bug toevallig beter werkt.
- De optimale gain afhangt van de robotconfiguratie.
- Dezelfde twee programma's afhankelijk van de omgeving van rangorde wisselen.
- Een agressieve controller beter werkt bij lage wrijving en slechter bij hoge wrijving.

Precies die laatste situaties zouden aantonen dat het model een interactie tussen code en fysica begrijpt.

**Je belangrijkste nieuwe benchmark moet bestaan uit paren waarvan de correcte ranking omkeert wanneer je de fysische toestand verandert.**

Een code-only model kan zo'n benchmark onmogelijk perfect oplossen.

## Probleem 3 — Zelfs een perfect visueel model mist essentiële informatie

Ik heb een tweede counterfactual experiment uitgevoerd.

Ik behield de werkelijke socketpositie, robotconfiguratie, fysica en camerageometrie. Vervolgens spiegelde ik uitsluitend de fout in `hole_pos_est` rond het werkelijke middelpunt.

De controller kreeg dus een andere schatting van dezelfde fysieke wereld.

Het resultaat veranderde bij **57 van de 200 standaardproeven** van succes naar mislukking of omgekeerd.

De invoer van Model 2A blijft bij die interventie identiek. De code en de visuele begintoestand veranderen immers niet.

Voor die gevallen kan 2A onmogelijk beide uitkomsten correct voorspellen.

Een probabilistische voorspelling blijft mogelijk, maar een exacte voorspelling van de individuele rollout is onder deze interface onidentificeerbaar.

## Probleem 4 — `z_hat.detach()` bewijst geen imagination

In je [modelimplementatie](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/train_vjepa_gate1.py#L579) delen de visual decoder en de outcome head dezelfde verborgen representatie.

```python
dz_hat = self.out_vis(h_fut)
outcome = self.out_outcome(h_fut.mean(dim=(1, 2)))
```

De outcome loss kan dus informatie over succes in de gedeelde representatie laten coderen. Een kleine afwijking in een hoogdimensionale latent kan voldoende zijn om een lineaire probe te laten classificeren.

`detach()` verhindert gradients vanuit de probe. Het verwijdert geen informatie die tijdens de eerdere training is aangebracht.

Een succesvolle probe bewijst dat uitkomsten decodeerbaar zijn. Hij bewijst geen correcte visuele simulatie.

Een sterkere test vereist ten minste:

- Een predictor die uitsluitend met de latente voorspellingsloss werd getraind.
- Een afzonderlijke, achteraf getrainde probe.
- Vergelijking met een probe op uitsluitend `z0`.
- Vergelijking met een probe op uitsluitend code.
- Verificatie van de voorspelde fysieke toestand op ongeziene programmafamilies.

## Wat ik in de plaats zou bouwen

### Execute first, predict second

Je hebt al een werkende physics engine.

Gebruik die.

```text
Gegenereerde Python-controller
             ↓
Goedkope MuJoCo-rollouts
             ↓
Trajecten, krachten en faseovergangen
             ↓
Robuustheidsscore over meerdere configuraties
             ↓
Selectie van de beste controller
```

Pas wanneer de simulator ontbreekt, systematisch afwijkt van de werkelijkheid of aantoonbaar de dominante kost vormt, wordt een learned surrogate economisch en wetenschappelijk interessant.

Je eigen experimentlog rapporteert tientallen tot meer dan honderd simulatie-episodes per seconde bij sommige referentietests.

Een LLM plus video-encoder inzetten om de uitkomst van zulke goedkope simulaties te benaderen, heeft momenteel een zwakke kosten-batenverhouding.

---

# 4. Model 2B — Action-conditioned world model

## Verdict: PIVOT, daarna conditioneel GO

2B is wetenschappelijk veel beter onderbouwd dan 2A.

Een model dat acties en recente observaties ontvangt, krijgt een veel directere beschrijving van de oorzaken van verandering.

Dat sluit aan bij [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985), waarvoor een action-conditioned wereldmodel werd getraind met robotvideo's uit DROID.

[V-JEPA 2.1](https://arxiv.org/abs/2603.14482) maakt bovendien dense spatial features interessanter voor dit probleem.

Maar je huidige experiment kan opnieuw slagen via shortcuts.

## Probleem 1 — Je anomalielabel bevat een deel van je voorspeller

In de [collector](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/collect_vjepa_dataset.py#L419) geldt onder andere:

```python
mean_cmd[2] < -0.10
```

Pas dan kan een voorbeeld als `rim_snag` gelabeld worden.

Je [surprise-score](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/train_vjepa_gate1.py#L1209) wordt vervolgens vermenigvuldigd met:

```python
down_cmd = np.maximum(0.0, -act[:, 2])
```

Ik heb daarom de volgende baseline getest.

```python
score = max(0, -action_z)
```

### Resultaten

| Detector | Seed 2026 | Seed 2027 | Seed 2028 |
|---|---:|---:|---:|
| Alleen neerwaarts commando | 0,921 | 0,919 | 0,911 |
| Commando / verticale verplaatsing | 0,977 | 0,976 | 0,981 |
| Verticale kracht boven 0,5 N* | 0,998 | 0,998 | 0,996 |
| **Jouw GO-drempel** | **0,850** | **0,850** | **0,850** |

\* De krachtbaseline gebruikt informatie uit de labeldefinitie en dient hier als diagnostische controle.

Bij seed 2026 omvatte de eerste vergelijking 2.960 transities, waarvan 466 positief.

Zodra ik de vergelijking beperkte tot daadwerkelijk neerwaartse commando's, zakte de AUROC van de action-only baseline van 0,921 naar 0,617. Bij verdere beperking tot de buurt van de rand zakte hij naar 0,466.

Dat is precies het soort gecontroleerde vergelijking dat je nodig hebt.

**Je huidige globale AUROC meet in belangrijke mate in welke fase de controller zich bevindt.**

## Probleem 2 — Een snag is vaak gewenst gedrag

Van de 175 succesvolle standaardinserties met je referentiecontroller bevatten er 162 minstens één `rim_snag`.

Dat is **92,6% van alle succesvolle inserties**.

Een monitor die bij de eerste snag ingrijpt, zou dus bijzonder vaak een succesvolle controller onderbreken.

Je moet drie concepten scheiden.

| Gebeurtenis | Interpretatie |
|---|---|
| Contact | Verwachte fysische interactie |
| Stagnatie | Tijdelijk gebrek aan vooruitgang |
| Mislukking | De huidige strategie heeft onvoldoende kans om de taak te voltooien |

Die derde is wetenschappelijk het interessantst.

Ik zou als primaire onderzoeksvraag nemen:

> Kan een action-conditioned visueel model voorspellen wanneer contact zal leiden tot een blijvende blokkering, vroeg genoeg om de controller succesvol te laten herstellen?

Dat is veel sterker dan het detecteren van contact.

## Probleem 3 — 2B-Free is niet strikt contactvrij

Je bewaart elke tien controlestappen één frame.

- Controllerfrequentie bedraagt 50 Hz.
- Videofrequentie bedraagt 5 Hz.
- De fysicasimulatie draait op 250 Hz.

Ik heb de procedurele trainingsset van seed 2026 opnieuw gesimuleerd en de contactmetingen op 50 Hz vergeleken met je bestaande selectie van contactvrije vensters.

Van de 2.225 geselecteerde peg-vensters bevatten **45 vensters toch minstens één gemiste krachtpiek boven 1 N**.

Ongeveer 2%.

Dat is geen catastrofale contaminatie, maar de claim van strikt contactvrije training klopt niet.

Bovendien kunnen ook tussen twee 50 Hz-metingen nog contacten plaatsvinden.

Bewaar per macrotransitie minstens de maximale contactkracht en de contactduur over alle onderliggende fysicastappen.

## Probleem 4 — Free-space training garandeert geen surprise

Je [onderzoeksplan](/Users/serso/Documents/repos/personal/EmbodiedRL/docs/VJEPA2_IMAGINATION_PLAN.md#L69) stelt dat het free-space model bij een neerwaarts commando altijd neerwaartse beweging zal voorspellen.

Daar bestaat geen garantie voor.

Een model dat uitsluitend vrije bewegingen heeft gezien, kan bij onbekende contacttoestanden:

- Een gemiddelde beweging voorspellen.
- Naar persistence terugvallen.
- De actie grotendeels negeren.
- Een visueel plausibele stilstand voorspellen.
- Onvoorspelbaar extrapoleren.

Het gedrag buiten de trainingsdistributie is juist hetgeen je moet meten.

## Probleem 5 — Je macro-acties verliezen dynamische informatie

Je huidige macroactie is het gemiddelde van tien geclipte controllercommando's, aangevuld met een genormaliseerde tijdsduur.

Beschouw twee actieseries.

```text
A  ↓ ↓ ↓ ↓ ↓ ↑ ↑ ↑ ↑ ↑
B  ↑ ↑ ↑ ↑ ↑ ↓ ↓ ↓ ↓ ↓
```

Beide kunnen dezelfde gemiddelde actie opleveren.

Bij contact kunnen de gevolgen totaal verschillend zijn.

Bovendien kan een controller binnen die 200 ms al gereageerd hebben op het contact dat je probeert te voorspellen. De gemiddelde actie bevat dan informatie over de gebeurtenis zelf.

Dat maakt het essentieel om onderscheid te maken tussen retrospectieve anomaliedetectie en voorspelling vóór de uitvoering.

Ik zou beginnen met een kleine temporale encoder over de oorspronkelijke tien acties, aangevuld met een expliciete scheiding tussen reeds uitgevoerde en vooraf geplande acties.

## Probleem 6 — Je surprise-score is niet gekalibreerd

De huidige formule is een heuristische verhouding tussen voorspellingsfout, gerealiseerde beweging en verwachte beweging.

Een kleine noemer kan stilstand extreem zwaar laten doorwegen.

Dat kan nuttig zijn als detector. Het levert nog geen gekalibreerde onzekerheid op.

Gebruik een afzonderlijke calibratieset om een operationele drempel vast te leggen en rapporteer:

- AUPRC.
- False alarms per episode.
- Detectievertraging in milliseconden.
- Recall bij maximaal 5% foutieve interventies.
- Werkelijke succesverbetering na herstel.

Een AUROC van 0,95 kan operationeel waardeloos zijn wanneer de detector systematisch te laat reageert.

---

# 5. Camera-agnostic en embodiment-agnostic

## Camera-count agnostic — gedeeltelijk correct

Je architectuur ondersteunt een variabel aantal camera's. De gedeelde gewichten en afwezigheid van vaste camera-indices zijn daarvoor logische keuzes.

Maar er bestaan minstens vier verschillende eigenschappen.

| Eigenschap | Huidige status |
|---|---|
| Permutatie-invariantie van de gepoolde uitkomst | Architecturaal ondersteund |
| Variabel aantal inputs verwerken | Architecturaal ondersteund |
| Robuustheid bij het verdwijnen van camera's | Beperkt getest |
| Generalisatie naar volledig nieuwe camerastandpunten | Onbewezen |

Je gebruikt standaard twee camera's en kiest tijdens 25% van de trainingsbatches één camera.

Dat levert geen empirisch bewijs voor willekeurige `C >= 1`.

Ook kan een dubbele kopie van dezelfde camerastream de attentionverdeling wijzigen, ondanks identieke visuele informatie.

## Camera-angle agnostic — momenteel een onhoudbare claim

Een positieve beweging langs de wereld-X-as kan afhankelijk van de camera een beweging naar links, rechts, boven of beneden betekenen.

Een wrist camera voegt nog een complicatie toe. De camera beweegt mee met de robot.

Zonder expliciete geometrische informatie moet het model zelfstandig afleiden:

- Waar de camera zich bevindt.
- Hoe de camera georiënteerd is.
- Hoe beeldbeweging zich vertaalt naar wereldcoördinaten.
- Welk deel van de beweging door de camera zelf veroorzaakt wordt.

Quadrant pooling en gedeelde attention lossen die ambiguïteit niet op.

Je daadwerkelijke jitter is bovendien kleiner dan je beschrijving suggereert. Voor `wrist_cam` en `socket_closeup` gebruikt de [collector](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/collect_vjepa_dataset.py#L355) een schaalfactor van 0,4. Dat komt neer op ongeveer ±1 cm en ±1,4°.

Ik heb ook de camerageometrie bij reset gecontroleerd.

| Camera | Middelpunt opening binnen beeldgrenzen |
|---|---:|
| `side_cam` | 200/200 |
| `socket_closeup` | 200/200 |
| `iso` | 181/200 |
| `wrist_cam` | 168/200 |

Dit is zonder jitter en zonder rekening te houden met occlusie.

Bij 16% van deze configuraties valt het middelpunt van de opening dus al buiten het initiële wrist-camerabeeld.

Daarnaast hangt `socket_closeup` rechtstreeks aan de socket-body. Die camera levert daardoor een impliciete objectgecentreerde referentie die je op een echte robot doorgaans niet gratis hebt.

### Mijn aanbeveling

Behoud de gedeelde per-view encoder. Vergelijk vervolgens:

1. Mean pooling.
2. Set-Attention.
3. Set-Attention met expliciete camera-extrinsics.
4. Set-Attention met geometrische ray embeddings indien de vorige stap onvoldoende blijkt.

Het onderzoek [Do You Know Where Your Camera Is?](https://arxiv.org/abs/2510.02268) rapporteert verbeterde viewpoint-generalistatie door expliciete camerageometrie via Plücker embeddings.

Train op vaste zijcamera's en test op een werkelijk ongeziene overheadcamera. Reserveer de wrist camera als afzonderlijke distributieverschuiving.

Dat zou een geloofwaardige test zijn.

## Embodiment-agnostic — nog veel verder weg

Je huidige interface:

```python
act(obs) -> [dx, dy, dz]
```

werkt doordat je simulator een aanzienlijke hoeveelheid robotica voor de agent uitvoert.

Je [interne controller](/Users/serso/Documents/repos/personal/EmbodiedRL/src/embodied_rl/sim/envs.py#L592) verzorgt onder meer:

- Damped least-squares inverse kinematics.
- Verticale uitlijning van de peg.
- Gewrichtslimieten.
- Actuatorbegrenzing.
- Positieservo's.
- Zwaartekrachtcompensatie via het robotmodel.

De LLM schrijft een controller boven op een reeds ontworpen robotcontroller.

Dat is een legitieme architectuurkeuze. De overdraagbaarheid zit voorlopig hoofdzakelijk in die abstractielaag.

Een andere robot kan bij dezelfde `[dx, dy, dz]` compleet andere acceleraties, vertragingen, krachten en bewegingsfouten produceren.

Voor een serieuze embodiment-test zou ik beginnen met drie simulatieplatformen:

- Je bestaande 4-DoF-arm.
- Een 7-DoF-arm met dezelfde Cartesiaanse interface.
- Een Cartesiaanse gantry met andere dynamica.

Varieer eerst de onderliggende impedantie, vertraging, massa en servo-eigenschappen.

Als je daar zonder nieuwe training naar generaliseert, heb je bewijs voor overdraagbaarheid binnen een gedeelde operational-space-interface.

Voor humanoïden, mobiele robots en dexterous hands heb je een andere actieabstractie nodig.

---

# 6. RLVR en de multi-turn harness

## Je huidige resultaten zijn zwakker dan je samenvatting suggereert

Tijdens deze review was de meest recente lokale Colab-log beschikbaar tot en met stap 36 van de geplande 40.

Ik heb de volledige beschikbare [metrics.jsonl](/Users/serso/Documents/repos/personal/EmbodiedRL/runs/20261214_131259_colab_l4_3d_t3_40s_full/metrics.jsonl) geaggregeerd.

| Metric | Reach | Peg-in-hole |
|---|---:|---:|
| Trainingsgroepen | 18 | 18 |
| Gemiddeld geldige controllers | 84,7% | 79,9% |
| Gemiddeld succes | **43,3%** | **0,69%** |
| Groepen met minstens één succes | 18/18 | 1/18 |
| Gemiddeld afgebroken generaties | 11,8% | 16,0% |
| Gemiddelde tijd per trainingsstap | 165 s | 277 s |

De validatieresultaten zijn problematischer.

| Stap | Validatiesucces |
|---|---:|
| 0 | 16,7% |
| 10 | 50,0% |
| 20 | 0% |
| 30 | 0% |

De validatieset bevat slechts zes taken. Dat is te klein om een robuuste conclusie over regressie te trekken.

Maar het beschikbare bewijs ondersteunt evenmin de claim dat RLVR de policy betrouwbaar verbetert.

Je toont voorlopig aan dat een groep van acht gegenereerde programma's regelmatig een succesvolle reach-controller bevat.

Dat is een ander resultaat dan aantonen dat de getrainde policy beter is geworden.

### Een belangrijke nuance

De run promoveerde op stap 19 van `easy` naar `standard` bij een recent succespercentage van 0%. Je nieuwste commit heeft die curriculumlogica inmiddels aangepast en een tussenliggende moeilijkheidsgraad toegevoegd.

Ook de reward shaping is in de nieuwste code gewijzigd.

De oude run kan dus niet als validatie van die nieuwe implementatie dienen.

## De nummer één wetenschappelijke bottleneck

**Structurele exploratie gecombineerd met gebrekkige credit assignment.**

Een succesvolle pegcontroller vereist meerdere samenhangende beslissingen:

```text
Approach
    ↓
Detecteer contact of stagnatie
    ↓
Behoud beperkte neerwaartse druk
    ↓
Voer laterale zoekstrategie uit
    ↓
Detecteer penetratie
    ↓
Stop laterale zoekbeweging
    ↓
Stabiliseer
```

Een fout in één overgang kan het volledige programma laten mislukken.

De LLM moet honderden tot duizenden tokens correct combineren voordat de evaluator een duidelijk positief signaal teruggeeft.

Bovendien kunnen duizenden programma's die conceptueel sterk verschillen allemaal ongeveer dezelfde gedeeltelijke reward behalen.

Een controller die bijna correct zoekt en een controller die passief boven de opening blijft hangen, kunnen daardoor vergelijkbare gradients veroorzaken.

GRPO kan alleen succesvolle ideeën versterken die voldoende frequent in de gegenereerde populatie voorkomen.

Als vrijwel geen enkele rollout een bruikbare zoekstrategie bevat, optimaliseer je vooral:

- Syntax.
- API-gebruik.
- Programmakaartheid.
- Geldigheid.
- Benadering van de opening.

Dat verklaart waarom je technische validiteit kan stijgen terwijl insertiesucces nauwelijks verandert.

### Een bijkomend probleem in je multi-turn credits

Je [advantageberekening](/Users/serso/Documents/repos/personal/EmbodiedRL/src/embodied_rl/train/base.py#L125) onderscheidt Turn 1 en alle latere turns.

Bij drie turns delen Turn 2 en Turn 3 dus grotendeels hetzelfde uiteindelijke voordeel.

Een nuttige diagnostische probe en een daaropvolgende mislukte reparatie kunnen gezamenlijk worden afgestraft.

Je leert daardoor onvoldoende welke probe daadwerkelijk informatie opleverde.

Daarnaast wordt in de [validatie](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/train_rl.py#L382) de beste uitkomst van Turn 1 en de laatste turn geselecteerd met behulp van hun evaluatiereward.

Dat introduceert een orakelselectie wanneer dezelfde evaluatieseeds worden gebruikt om de winnaar te kiezen en zijn prestatie te rapporteren.

Meet afzonderlijk:

- Turn-1 pass@1.
- Laatste ingediende controller.
- Selectie op basis van uitsluitend probe-resultaten.
- Oracle best-of-turns als bovengrens.

## Wat ik onmiddellijk zou veranderen

Geef het model een bruikbare inductieve bias.

Ik zou vier methoden vergelijken.

| Methode | Onderzoeksvraag |
|---|---|
| Frozen Qwen + Best-of-N | Hoeveel bereik je met sampling? |
| Frozen Qwen + simulatorfeedback | Hoeveel bereik je met iteratief debuggen? |
| SFT op succesvolle controllers | Ontbreken bruikbare strategieën in de initiële distributie? |
| SFT + RLVR | Levert reinforcement learning aanvullende generalisatie? |

Voeg een vijfde, bijzonder gevaarlijke concurrent toe.

**LLM genereert de structuur van de controller. CMA-ES of een andere eenvoudige optimizer optimaliseert de continue parameters.**

Een taalmodel inzetten om gedurende honderden trainingsstappen te ontdekken dat een gain van 18,5 beter werkt dan 13,2 is een bijzonder dure vorm van numerieke optimalisatie.

Opvallend genoeg onderzoekt [Code to Control: Synthesizing Parameterized Reactive Controllers](https://arxiv.org/abs/2609.38733) uit 2026 precies deze scheiding tussen programmasynthese en derivative-free parameteroptimalisatie.

---

# 7. De olifant in de kamer — recente literatuur

Je hebt CaP-X, RHO en RAX al geïdentificeerd. De concurrentie is inmiddels nog dichterbij gekomen.

De belangrijkste bedreigingen voor je novelty claim zijn deze publicaties en preprints.

| Onderzoek | Relevantie voor EmbodiedRL |
|---|---|
| [CaP-X, ICML 2026](https://proceedings.mlr.press/v306/fu26u.html) | RLVR op codegenererende robotagents en sim-to-realtransfer |
| [RHO, 2026](https://arxiv.org/abs/2606.16458) | Iteratieve synthese van uitvoerbare robotpolicies met simulatorfeedback |
| [CaPtain, 2026](https://arxiv.org/abs/2610.40799) | Kleine 4B-agent, supervised warmstart, multi-turn RL en een physics critic |
| [Code to Control, 2026](https://arxiv.org/abs/2609.38733) | Reactieve Python-controllers met afzonderlijke parameteroptimalisatie |
| [Foresight, 2026](https://arxiv.org/abs/2606.23085) | Failure detection met action-conditioned world-model-latents |
| [ContactGuard, 2026](https://arxiv.org/abs/2608.13438) | Voorspelling van manipulatiefouten vóór contact via multiview latent world models |
| [Blind Precise Assembly, 2026](https://arxiv.org/abs/2610.23849) | Precieze assemblage met uitsluitend proprioceptieve informatie |
| [The Planning Limits of Latent World Models, 2026](https://arxiv.org/abs/2609.39235) | Onderzoekt wanneer betere latente voorspellingen werkelijk betere planning opleveren |

De meeste recente werken zijn preprints. Hun gerapporteerde resultaten vormen geen onafhankelijk gereproduceerde feiten.

## CaPtain is waarschijnlijk je belangrijkste concurrent

CaPtain gebruikt een kleine open VLM, supervised fine-tuning en multi-turn reinforcement learning.

Het belangrijkste mechanisme is een critic die tijdens training geprivilegieerde simulatorinformatie gebruikt om afzonderlijke beslissingen te belonen op basis van hun invloed op de voorspelde succeskans.

Die critic verdwijnt tijdens deployment.

Dat is rechtstreeks relevant voor jouw credit-assignmentprobleem.

Je hoeft daarvoor geen V-JEPA te trainen. Je simulator bevat reeds de exacte informatie die je nodig hebt voor een goedkope physics critic.

Denk aan:

- Relatieve XY-fout.
- Contactfase.
- Penetratiediepte.
- Vooruitgang sinds de vorige probe.
- Bereik van de uitgevoerde zoekbeweging.
- Contactduur zonder vooruitgang.

De interessante onderzoeksvraag wordt vervolgens of een getrainde agent die informatie kan internaliseren en op ongeziene configuraties betere programma's schrijft.

## ContactGuard bedreigt je Model 2B-novelty

ContactGuard gebruikt geplande acties, multiview visuele embeddings en een action-conditioned wereldmodel om contactproblemen vóór uitvoering te voorspellen.

Dat ligt zeer dicht bij je langetermijnambitie.

Je onderscheidende bijdrage zou kunnen zijn dat een gegenereerde Python-controller zijn eigen verwachte gedrag expliciet beschrijft en dat die verwachting gebruikt wordt om de controller te herstellen.

Daar zit volgens mij je interessantste onderzoekskans.

---

# 8. Het alternatief dat ik zelf zou onderzoeken

## Laat de agent expliciete fysische verwachtingen genereren

Waarom probeer je de intentie van een Python-programma achteraf terug te winnen uit frozen Qwen-embeddings?

De LLM die het programma schrijft, kan die intentie rechtstreeks meegeven.

Bijvoorbeeld:

```python
class Controller:
    def reset(self, task_info):
        self.phase = "approach"

    def act(self, obs):
        ...

    def expected_behavior(self):
        return {
            "phase": self.phase,
            "expected_motion": "down",
            "contact_allowed": True,
            "max_stall_steps": 15,
            "expected_transition": "insert",
        }
```

Of laat de agent formele verwachtingen genereren.

```python
if phase == "search":
    expect(contact_force_z > 0)
    expect(lateral_motion > 0.001)
    expect_eventually(peg_z < rim_z, within=100)
```

Een onafhankelijke monitor controleert de deterministische, begrensde verwachtingen tegen de werkelijke uitvoering.

Het interessante verschil is dat hetzelfde visuele contact een andere betekenis krijgt afhankelijk van de intentie.

| Controllerfase | Waarneming | Interpretatie |
|---|---|---|
| Approach | Onverwacht contact | Probleem |
| Search | Contact met rand | Verwacht |
| Search | Geen laterale beweging | Probleem |
| Insert | Geen verticale vooruitgang | Probleem |
| Hold | Geen beweging | Verwacht |

Een universele free-space surprise-detector kan dat onderscheid moeilijk maken.

### Architectuur die ik zou testen

```mermaid
flowchart TD
    A[Qwen3-4B] --> B[Python-controller]
    A --> C[Expliciete faseverwachtingen]
    B --> D[MuJoCo of robot]
    D --> E[Proprioceptie]
    D --> F[Visuele observaties]
    F --> G[Optionele V-JEPA-predictor]
    C --> H[Onafhankelijke monitor]
    E --> H
    G --> H
    H --> I[Concrete afwijking van verwachting]
    I --> J[Gerichte reparatie van controller]
    J --> B
```

De monitor mag uiteraard niet de uiteindelijke reward bepalen. Anders kan de agent triviale verwachtingen schrijven en zichzelf succesvol verklaren.

De onafhankelijke simulatorverificatie blijft leidend.

Dit levert een concretere onderzoekshypothese op:

> Verbeteren expliciete, door een codegenererende agent geformuleerde fysische verwachtingen de diagnose en reparatie van gesloten robotcontrollers bij een beperkt interactiebudget?

Daarvoor heb je in eerste instantie geen videomodel nodig.

V-JEPA wordt later een alternatieve observatiebron wanneer geprivilegieerde telemetry ontbreekt.

---

# 9. Overige verborgen gebreken in Gate 1

Deze zou ik oplossen vóór je GPU-compute uitgeeft.

| Prioriteit | Probleem | Aanpassing |
|---|---|---|
| P0 | AST-baseline verslaat de rankingdrempel | Introduceer structureel onafhankelijke programmafamilies |
| P0 | Action-only baseline verslaat snag-drempel | Gebruik conditionele evaluatie met vergelijkbare acties |
| P0 | Snags komen veelvuldig voor bij succes | Definieer blijvende blokkering en herstelbaarheid |
| P0 | `hole_pos_est` ontbreekt in 2A | Geef alle relevante controllerinputs mee of voorspel een verdeling |
| P0 | 2B-Free bevat gemiste contacten | Aggregeer contact over de volledige macrotransitie |
| P0 | Collector en RL-evaluator gebruiken verschillende peg-rewardlogica | Eén canonieke rewardimplementatie |
| P1 | De random-code-controle gebruikt minder epochs | Identieke training en meerdere random seeds |
| P1 | Random-code-resultaat telt niet mee in automatisch GO-criterium | Maak de controle daadwerkelijk beslissend |
| P1 | Pixel-Diff verslaan is geen voorwaarde in het automatische 2B-verdict | Controleer de geclaimde baselinevergelijking expliciet |
| P1 | Uniforme keyframes worden over de volledige episode verdeeld | Gebruik vaste fysieke voorspellingshorizons |
| P1 | Cachecontrole verifieert voornamelijk episode-ID's | Hash manifest, datasetconfiguratie en relevante modelversies |
| P1 | Framegewijze metingen zijn sterk gecorreleerd | Bereken onzekerheidsintervallen per episode en programmafamilie |
| P1 | Quadrant pooling kan millimeterinformatie uitmiddelen | Vergelijk lokale ROI-features met de globale pooling |

De huidige [automatische GO-logica voor 2A](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/train_vjepa_gate1.py#L763) en [die voor 2B](/Users/serso/Documents/repos/personal/EmbodiedRL/scripts/train_vjepa_gate1.py#L1279) wijken op enkele punten af van je geschreven onderzoeksplan.

En nog een conceptuele correctie. Random-code-AUROC hoeft niet exact 0,50 te zijn zolang `z0` en de taakfamilie nog voorspellende informatie bevatten. In mijn eigen procedurele controle behaalde alleen de taakfamilie al 0,557 AUROC op seed 2026.

De juiste nulhypothese hangt af van welke informatie je precies wegneemt.

---

# 10. Scorecard

Mijn beoordeling geldt voor de huidige onderzoeksopzet en het beschikbare bewijs.

| Criterium | Score | Motivering |
|---|---:|---|
| Wetenschappelijke originaliteit | **4/10** | De afzonderlijke hoofdideeën hebben inmiddels zeer nabije precedenten |
| Technische uitvoering en experimentele rigor | **6/10** | Werkende infrastructuur, maar belangrijke problemen met constructvaliditeit |
| Schaalbaarheid naar echte robotica | **3/10** | Sterke afhankelijkheid van ideale telemetry, ingebouwde robotcontrole en simulatiegeometrie |
| Kans op een onderscheidend publiceerbaar resultaat | **4/10** | Te veel hypotheses tegelijk en onvoldoende discriminerende experimenten |

Mijn afzonderlijke inschatting voor de engineering is 8/10. Voor de huidige wetenschappelijke bewijskracht is dat 3/10.

Die scores zijn kwalitatieve beoordelingen, geen statistische publicatiekansen.

Met een veel scherpere onderzoeksvraag zie ik potentieel voor een degelijk workshop- of onderzoeksresultaat. Een competitieve hoofdconferentiepaper vereist aanzienlijk sterkere generalisatie-experimenten en waarschijnlijk externe benchmarks of echte robotvalidatie.

## Go / Pivot / Kill

| Pijler | Verdict | Beslissing |
|---|---|---|
| RLVR Code Synthesis | 🟢 **GO** | Behouden als centrale onderzoeksvraag, met SFT en compute-matched baselines |
| Model 2A | 🔴 **KILL** | Stop de directe code-naar-videoarchitectuur in haar huidige vorm |
| Model 2B | 🟠 **PIVOT** | Onderzoek actie- en faseafhankelijke foutdetectie en daadwerkelijke recovery |
| Camera-Agnostic Set-Attention | 🟠 **PIVOT** | Behoud als technische component, voeg geometrische conditioning toe en test tegen mean pooling |
| Embodiment-agnostic claim | 🔴 **KILL voorlopig** | Herintroduceer zodra meerdere robotplatformen werkelijk getest zijn |

---

# 11. Mijn top vijf voor de komende vier weken

Ik zou voorlopig maximaal **100 van je 350 Compute Units** reserveren voor de volgende cyclus. Dat is een voorgesteld budgetplafond. De werkelijke Colab-kosten heb ik niet gemeten.

## 1. Week 1 — Maak de benchmark wetenschappelijk bruikbaar

**Budget: 0–5 CU**

- Harmoniseer de succescriteria en rewardberekeningen.
- Voeg AST-frequency, action-only en proprioceptieve baselines toe.
- Introduceer blijvende blokkering als apart label.
- Maak onderscheid tussen productief contact en mislukte zoekacties.
- Scheid werkelijk verschillende algoritmen tussen training en test.
- Maak contextafhankelijke rankingparen.

**Stopcriterium:** zolang een triviale baseline je experimentele GO-drempel haalt, verdient die benchmark geen GPU-run.

## 2. Week 1 — Test wat de LLM daadwerkelijk ontbreekt

**Budget: 5–15 CU**

Vergelijk frozen Qwen3-4B onder vier omstandigheden:

1. Huidige prompt.
2. Prompt met expliciete fasen.
3. Prompt met een conceptuele spiraalzoekstrategie.
4. Prompt met één werkend voorbeeld van een andere contacttaak.

Gebruik dezelfde taakconfiguraties en hetzelfde tokenbudget.

Indien een korte aanwijzing de taak plots oplost, heb je voornamelijk een probleem met de beschikbaarheid van strategieën in de initiële samplingdistributie.

Indien zelfs een correcte strategieomschrijving onvoldoende helpt, onderzoek je vervolgens implementatiefouten en parametrisatie.

## 3. Week 2 — Voer het bepalende RLVR-experiment uit

**Budget: 25–40 CU**

Vergelijk:

- Frozen Best-of-N.
- Frozen iterative debugging.
- Rejection-sampling SFT.
- SFT + Dr. GRPO.
- Programmastructuur plus numerieke optimalisatie.

Beperk de eerste vergelijking tot peg-in-hole en eventueel één nieuwe contactfamilie.

Rapporteer zowel gelijke trainingskosten als gelijke inferencekosten.

Mijn voorgestelde primaire metric is **pass@1 op ongeziene fysische configuraties**.

Een secundaire metric is de succeskans na exact drie turns.

Ik zou pas verder opschalen wanneer RLVR bijvoorbeeld minstens tien procentpunten verbetering oplevert tegenover de sterkste goedkopere baseline, met onzekerheidsintervallen die een betekenisvol verschil ondersteunen.

## 4. Week 3 — Bouw de onafhankelijke expectation monitor

**Budget: 5–10 CU**

Vergelijk drie soorten feedback aan de agent:

- Alleen eindreward.
- Gestructureerde trajecttelemetry.
- Trajecttelemetry met expliciete verwachtingen en gedetecteerde afwijkingen.

Meet hoeveel aanvankelijk mislukte controllers na één reparatie werkelijk slagen op nieuwe seeds.

Dit is volgens mij je interessantste potentiële bijdrage.

## 5. Week 4 — Beslis of visuele modellen nodig zijn

**Budget: 15–30 CU**

Begin met één frozen backbone en één camera.

Vergelijk:

- Action-only.
- Proprioceptie.
- Pixel-Diff.
- Een eenvoudige visuele encoder met lineaire probe.
- V-JEPA met lineaire probe.
- Een kleine action-conditioned predictor.

Verwijder vervolgens systematisch geprivilegieerde observaties.

De doorslaggevende vraag is hoeveel extra succesvolle reparaties het visuele model veroorzaakt wanneer de andere observaties beperkt zijn.

Pas daarna zou ik multiview attention, V-JEPA 2.1 en uitgebreidere wereldmodellen toevoegen.

---

# 12. Welke paper zou ik proberen te schrijven?

Ik zou de oorspronkelijke brede ambitie van een camera- en embodiment-agnostisch visueel wereldmodel voorlopig laten vallen.

Mijn voorkeur gaat naar deze onderzoeksvraag:

> **Can Small Language Models Learn to Synthesize and Repair Closed-Loop Robot Controllers from Physical Execution Feedback?**

Met drie centrale hypotheses:

- **H1.** RLVR kan bij een gelijk inferencebudget betere reactieve controllers produceren dan een frozen coding model.
- **H2.** Expliciete fysische verwachtingen verbeteren de reparatie van controllers tegenover generieke simulatorfeedback.
- **H3.** Visuele voorspellingsfouten leveren aanvullende waarde wanneer betrouwbare proprioceptieve of tactiele informatie ontbreekt.

Elke hypothese kan afzonderlijk worden verworpen. Dat levert ook bij negatieve resultaten bruikbare onderzoekskennis op.

Je oorspronkelijke Level 2-plan voegt momenteel zoveel componenten tegelijk toe dat je zelfs bij succes moeilijk zult kunnen uitleggen waardoor de verbetering ontstaat.

---

## Eindconclusie

Je staat op het punt een relatief duur videomodel te trainen voor een benchmark die een frequentietabel met tien Python-syntaxstructuren en één regel NumPy al grotendeels kunnen verslaan.

Dat is waar je momenteel compute zou verspillen.

De wetenschappelijk interessante uitdaging is of een klein taalmodel **fysische feedback kan omzetten in betere, generaliseerbare algoritmen voor robotcontrole**.

Bewijs dat eerst.

Als je daarin slaagt, heb je een reden om te onderzoeken hoeveel van die fysische feedback je uit video kunt reconstrueren. Als je daarin niet slaagt, zal een complexer visueel wereldmodel het onderliggende probleem waarschijnlijk alleen moeilijker te diagnosticeren maken.

---

**Uitgevoerde verificatie.** Lokale code op `4f0aac8`, MuJoCo 4.1.0, drie procedurele datasetseeds, 200 gepaarde configuraties per moeilijkheidsgraad, aanvullende contact- en cameracontroles en twee geslaagde bestaande pytest-tests. De Colab-analyse omvat de beschikbare resultaten tot stap 36. Ik heb geen V-JEPA-model getraind, geen GPU-budget verbruikt en geen repositorybestanden gewijzigd. De resultaten met procedurele programma's moeten nog afzonderlijk worden getoetst op werkelijk door LLM's gegenereerde controllers.

[Experimenten en resultaten downloaden](/Users/serso/.codex/visualizations/2026/12/14/01a27534-5e2f-7850-9ebb-877f688373fe/EmbodiedRL-review.zip) · [Ruwe meetresultaten](/Users/serso/.codex/visualizations/2026/12/14/01a27534-5e2f-7850-9ebb-877f688373fe/review_checks.txt) · [Onderzoeksmethode](/Users/serso/.codex/visualizations/2026/12/14/01a27534-5e2f-7850-9ebb-877f688373fe/README.md)