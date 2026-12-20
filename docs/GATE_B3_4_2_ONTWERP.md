# B3.4-2B — volledige pilot met Qwen3.5, correcte benoeming

**17 december 2026 · preflight: CONDITIONAL GO · codecontrole: NO-GO, opgelost · heraudit: CONDITIONAL GO, de twee laatste fouten opgelost · gedraaid op 17–18 december: geldig, NO-GO ([resultaten](GATE_B3_4_2_RESULTATEN.md))**

Aanleiding: [B3.4-1](GATE_B3_4_1_RESULTATEN.md). Astra gaf GO voor de volledige pilot, met de beste van de 49 klassen als vooraf vastgelegde officiële duw. Vergelijkingspunt: [de V-JEPA-pilot](GATE_B3_PILOT_RESULTATEN.md).

## Vraag

Leert de Qwen3.5-policy de B3-taak op **nieuwe scènes**? Met andere woorden: haalt ze bij validatiescènes die ze nooit zag meer dan een policy die alleen de volgorde van de zones kent?

## Een voorbehoud vooraf

B3.4-1 leerde 8 scènes perfect uit het hoofd via de klassen. Dat lukte ook Controle 1 van de V-JEPA-pilot: 32 van 32 via de klassen na 175 updates, terwijl de regressie toen 7 tot 12 haalde. Die pilot faalde daarna op nieuwe scènes. Daar haalde hij 23,9% via de klassen, tegenover 46,4% voor "kent alleen de volgorde".

Wat B3.4-1 meer liet zien:
- de zones gaan duidelijk uit elkaar;
- de controles slagen ruim;
- de klassen-uitgang werkt ook onder P3.

Alleen nieuwe scènes beslissen.

## Wat gelijk blijft met de V-JEPA-pilot

| | Keuze |
|---|---|
| Data | dezelfde dataset (`d69d94dc2556`), dezelfde 3000 trainingsclips, dezelfde validatiescènes en dezelfde gepinde labels |
| Vragen | dezelfde `QuestionStream`: per update 8 clips met elk 2 vragen met verschillende antwoorden, dezelfde mix (25% kleur, 15% plaats, 60% relatie) en dezelfde zinsjablonen, natuurlijke taal en seed 101. Het zijn letterlijk dezelfde vragen per update als in de V-JEPA-pilot |
| Duur | 1500 updates van 16 vragen (24.000 beslissingen) |
| Losses | 49 klassen + 0,5 × afstand (SmoothL1, β 0,1), leersnelheid motorhoofd 3e-4, LoRA 5e-5, weight decay 1e-2, clipping 1,0 |
| Criteria | die van de pilot, op dezelfde 200 validatiescènes (zie verder) |

## Wat verandert

| | V-JEPA-pilot | B3.4-2B |
|---|---|---|
| Taalmodel | Qwen3-4B | Qwen3.5-4B (revisie `851bf6e8`), bevroren |
| Video | V-JEPA, 180 tokens via een projector | Qwen's eigen vision, 576 tokens, bevroren, zonder projector |
| Motor-LoRA | lagen 20–35 van Qwen3 | lagen 16–31 van Qwen3.5, r 8, α 16 |
| Prompt | het zinsjabloon | het zinsjabloon in de robotvraag van B3.3 (P0) |
| Benoemloss | geen | μ = 0,2 op kleur- en relatievragen, correcte namen (variant B) |
| Microbatch | 8 vragen, 2 per video, gedeelde video | **1 vraag**, geen opvulling (Astra). De vragen per update blijven die van de pilot |
| Leersnelheid | opwarming 75 updates, dan cosine naar 0 | idem (P0.2) |
| **Officiële duw** | regressie | **beste klasse (argmax)**, vooraf vastgelegd. De regressie wordt gerapporteerd |

## Vooraf vastgelegde criteria (Astra)

Op de 200 validatiescènes van de pilot. Alleen relatievragen, één vraag tegelijk, met de klassen-uitgang (`evaluation.primary_action_output: class_argmax`):

| Criterium | Vereiste |
|---|---|
| Bekende kwartetten | minstens 5 procentpunt boven "kent alleen de volgorde", ondergrens van het gepaarde 95%-interval > 0 |
| Twee kleuren × twee bewegingen | idem |
| Zonder opdracht | ondergrens van het gepaarde 95%-interval van het verlies > 0 |
| Omgekeerde beweging | idem |
| Nieuwe kwartetten | rapporteren: de primaire uitkomst voor de latere vergelijking van varianten |
| P1/P3 op nieuwe scènes | diagnostisch |

Elke run rapporteert beide uitgangen en bewaart de ruwe voorspellingen van elke controle voor beide.

Astra rekende de baseline "kent alleen de volgorde" na. Daaruit volgt welke score minstens nodig is:

| Hoofdmaat | Baseline | Minimale score |
|---|---|---|
| Bekende kwartetten | 70/400 = 17,5% | 90/400 = 22,5% |
| Twee kleuren × twee bewegingen | 64/400 = 16,0% | 84/400 = 21,0% |
| Nieuwe kwartetten | 140/800 = 17,5% | rapporteren |

De tweede hoofdmaat mag niet wegvallen. De derde kleur hangt samen met de draaiing van het blok ([B3-ontwerp](GATE_B3_ONTWERP.md)). Een policy die alleen de derde kleur en de richting gebruikt, lost met perfecte motoriek alle bekende kwartetten op.

**Wat we na een geslaagde run mogen schrijven:** de hele Qwen3.5-policy, met eigen vision en begeleide benoeming, doet het beter dan de V-JEPA/Qwen3-policy, met dezelfde trainingsvoorbeelden en dezelfde taak. Het is een vergelijking van twee volledige systemen. Welk onderdeel (model, vision, prompt of benoemloss) het verschil maakt, volgt hier niet uit.

## De evaluatie

De evaluatie van de V-JEPA-pilot letterlijk overnemen kost met Qwen3.5 ±126.000 vragen, bijna 10 uur. Dat is meer dan de training (1500 × 8,8 s = 3 u 40). Astra's preflight hield alle 200 scènes voor de controles, met twee ingrepen:
- **Omgekeerde beweging kost niets extra.** De officiële vragen bevatten beide bewegingen van elke kleurverdeling. Elke vraag krijgt de duw die de policy gaf voor dezelfde vraag bij de andere beweging. De code controleert dat elke vraag precies één partner heeft.
- **Zonder opdracht kost één doorgang per clip.** Zonder opdracht krijgen alle vragen over een clip dezelfde invoer. Eén duw per clip wordt dus gescoord tegen elk van haar vragen.

| Onderdeel | Vragen door het model |
|---|---|
| Officieel: 200 val-relatiescènes, beide uitgangen uit één doorgang | 4.800 |
| Zonder opdracht: alle 1.200 clips van die scènes | 1.200 |
| Omgekeerde beweging: uit de officiële voorspellingen | 0 |
| Leercurve bij 150, 300, 600, 900, 1200 en 1500: relatievragen van de eerste 25 van die scènes (bij 1500 uit de officiële) | 5 × 600 |
| Leercurve, train: alle vragen van 10 train-relatiescènes (per vraagtype, benoeming, beweging) | 6 × 188 |
| Kleurvragen van dezelfde 25 val-scènes, bij 300, 900 en 1500 | 3 × 450 |
| P1 en P3 op de kleur- en relatievragen van dezelfde 25 scènes, met LoRA (P0 komt uit de rijen hierboven) | 2 × 1.050 |
| **Totaal** | **13.578: 40 min bij 0,175 s, 63 min bij 0,28 s** |

- **De kleurvragen op de curve:** de V-JEPA-pilot negeerde de kleurwoorden. Dat bleek pas achteraf. Nu is het tijdens de run al zichtbaar.
- **Een kleine curve beslist niets.** De val-curve heeft maar 50 bekende kwartetten, en de 10 train-scènes hebben er geen. De beslissing komt alleen uit de 200 officiële scènes.
- **Wat wegvalt:** de controles met de video van een andere scène en met de LoRA uit, de vijf zinscontrasten, de vergelijking met een gedeelde video en de afleidingsscènes. Ze kunnen later van het checkpoint komen.

## Uitvoering (Astra's vier P0-punten)

1. **Vragen apart van de uitvoering.** `sampling` bevat de instellingen van de pilot: microbatch 8 × 2, 2 vragen per clip. Die bepalen welke 16 vragen bij elke update horen. `training.micro_batch: 1` stuurt ze één voor één door het model, in dezelfde volgorde, met de loss gedeeld door 16. Over alle 1.500 updates klopt dat: 8.336 kleur-, 5.013 plaats- en 10.651 relatievragen, en elke clip komt 8 keer voor. Een sha256 over de geordende beslissingen staat in de config. De run start niet als de hash afwijkt.
2. **Hetzelfde leersnelheidsschema**: opwarming tot update 75, dan cosine naar 0, met dezelfde functie als de pilot. De overfit-configs houden hun constante leersnelheid.
3. **Videocache op de lokale schijf, niet op de GPU.** De clips worden in groepjes van 8 gecodeerd en meteen naar één bestand weggeschreven (±12,4 GB, buiten de runmap, dus niet naar Drive). Per groepje worden vorm, dtype en eindigheid gecontroleerd. `index.json` wordt als laatste geschreven, met de clip-id's, de modelrevisie en de video-instellingen. Alleen de clip die nodig is, gaat naar de GPU.
4. **De officiële uitgang staat op één plek**: `evaluation.primary_action_output`. Elke tabel bestaat voor beide uitgangen, en het eindoordeel komt alleen uit de gekozen uitgang. Twee tests bewaken dat. Met klassen perfect en regressie altijd fout slaagt een run op de klassen en faalt hij op de regressie. Omgekeerd net andersom. De verifier rekent het rapport opnieuw uit uit de bewaarde uitvoer en de labels, zonder het model.

## Kosten, hervatten en bewaking

| | Tijd |
|---|---|
| Installeren, testen, model laden | ±8 min |
| 4.200 clips door Qwen's vision, eenmalig (nog niet op deze schaal gemeten) | ±5–10 min |
| 1500 updates | ±3 u 40 |
| Evaluatie | 40–63 min |
| **Totaal** | **±4 u 45 tot 5 u 15, ±13–14,5 CU**. Hard maximum 17 CU over alle pogingen samen |

- **GPU-geheugen:** B3.4-1 piekte op 14,3 GB. De videocache staat niet op de GPU, dus dat blijft zo.
- **Checkpoint om de 150 updates**, ongeveer elke 22 minuten. Er komt meteen ook een kopie op Drive. Het checkpoint bevat:
  - de trainbare gewichten, AdamW en de scheduler;
  - de random states;
  - de hash van de config, de broncode, de vraagstroom en de videocache, en de modelrevisie;
  - de looptijd tot dan.

  Bij hervatten moeten al die hashes gelijk zijn. Het checkpoint van update 1500 komt vóór de eindevaluatie.
- **Elke evaluatie bewaart haar uitvoer in een eigen bestand.** Een hervatte run doet alleen wat nog ontbreekt. Op de laptop gerepeteerd met een klein Qwen3.5-model:
  - een run die na update 2 stopte en daarna hervatte, gaf exact dezelfde gewichten, losses en voorspellingen als een ononderbroken run;
  - een run die tijdens de evaluatie stopte, deed alleen dat ene deel opnieuw.

  Op de GPU met fla is hervatten niet bit-exact; de vragen, hun volgorde en het schema wel.
- **Het budget telt over alle pogingen.** Een hervatte poging krijgt alleen wat van de 17 CU overblijft. Dat is de laatst geregistreerde looptijd plus 30 minuten voor de tijd na de laatste kopie.
- **Motortoken:** een waarschuwing bij een RMS-verhouding boven 1,3, en een extra controle boven 1,5 (spreiding van de duwen, gradiënten, prestaties). Geen automatische stop.

## Vervolg (Astra)

| Resultaat | Vervolg |
|---|---|
| Training en validatie laag | optimalisatie onderzoeken |
| Training hoog, validatie laag | generalisatie en visuele shortcuts onderzoeken |
| Bekende kwartetten goed, nieuwe zwak | A en C voorrang geven |
| Alle criteria ruim gehaald | A (zonder benoemloss, zelfde P0-prompt), daarna C (verwisselde benoeming), zelfde seed |
| Vlak rond de drempel | eerst een tweede seed van B |

B tegenover C blijft de belangrijkste vergelijking voor de onderzoeksvraag. Een bootstrap over scènes meet geen variatie tussen trainingsruns. Voor definitieve uitspraken zijn meerdere gepaarde seeds nodig.

## Niet in deze run

- **Twee vragen per clip samen door het model sturen**, met de video als gedeeld begin. Dat zou de training ±40% sneller maken. Bij Qwen3.5 moet je daarvoor de toestand van de lineaire aandachtslagen en van de M-RoPE-posities hergebruiken. Dat vraagt nieuwe code en een eigen controle.
- **Varianten met ontbrekende en verwisselde benoeming.** Die zijn nodig om te weten of de voorkennis van het taalmodel of de benoemloss het verschil maakt. Ze komen na deze pilot.

## Besluiten van de preflight (Astra, 17 december)

| Vraag | Besluit |
|---|---|
| Ingekorte evaluatie | de controles op alle 200 scènes, zie hierboven |
| Vergelijking met V-JEPA | geldig als vergelijking van twee systemen |
| Seeds | één, seed 101 |
| Checkpoint en hervatten | akkoord, met budget over alle pogingen en checkpoint 1500 vóór de eindevaluatie |
| Bouwen | GO. Astra controleert de code vóór de betaalde run |

## Codecontrole (Astra, 17 december): NO-GO, opgelost

**Wat Astra goedkeurde:** het wetenschappelijke ontwerp, de trainingsstroom, de officiële scoring en beide controles. Ze controleerde onder meer:
- de vraagstroom over alle 1.500 updates;
- de 4.800 bewegingskoppelingen;
- de 1.200 clips zonder opdracht;
- de archiefhashes.

**Drie P0-problemen, elk opgelost en met tests:**

| Probleem (Astra) | Oplossing |
|---|---|
| **De verifier controleerde de bewaarde uitvoer niet.** Hij keurde andere logits met oude duwen goed, net als een verkeerde fingerprint, een ontbrekend curvepunt en een ongeldig rapport | De verifier controleert per evaluatiebestand: aantal en vorm, eindigheid, klassenduw = argmax van de logits, update, modeltoestand en fingerprint. Ook de checkpointtoestand, elk curvepunt en de technische checks. Een ongeldige run eindigt met foutcode 1 (ook `train`). Een geldige run die de criteria niet haalt, eindigt met 0. Elk van Astra's negatieve gevallen is een test |
| **Hervatten kon voorspellingen van verschillende toestanden mengen**, en de eindkopie zette `latest.json` vóór `state.pt` | Elke evaluatie is gebonden aan haar update en aan de sha256 van de trainbare toestand (`states.json`). Een hervatte run wist alles na het herstelde checkpoint en rekent een ontbrekend curvepunt opnieuw uit. Elke kopie zet `latest.json` als laatste, en de tussentijdse spiegel controleert de hash van elk bestand vóór hij het checkpoint publiceert |
| **Het plafond van 17 CU gold niet voor het notebook**, en hervatten zonder `runtime.json` werd aanvaard | Het verbruik telt over **alle** pogingen van de run op Drive, ook twee die van hetzelfde checkpoint verdergingen. Per poging telt: de looptijd van een afgewerkte job plus 5 minuten notebook, anders de laatst geregistreerde looptijd plus 30 minuten, anders 30 minuten. Het notebook verkort er zijn eigen plafond mee. De budgetcontrole komt vóór herstel en installatie. Hervatten zonder `runtime.json` of zonder checkpoint wordt geweigerd |

**Ook opgelost (P1):**
- **Schijfruimte:** de run controleert vóór het coderen of er minstens 15 GiB vrij is.
- **Videocache:** een sha256 over de tokenbytes. Een cache met één gewijzigde bit wordt niet meer gebruikt. Vorm en dtype worden vooraf vastgelegd (576 tokens × de hidden size van het model).
- **Dubbele clip-id's** worden geweigerd.
- **Motortoken boven de grenzen:** het rapport bewaart bij de eerste update boven 1,3 en boven 1,5 de gradiënten en de stappen.

**Gerepeteerd met het kleine model:**
- stoppen na update 2, hervatten en verifiëren gaf exact dezelfde uitkomst als een ononderbroken run;
- hetzelfde vanuit de Drive-spiegel naar een lege map, zoals de job het doet.

Lokaal slagen 89 tests. In het lege archief slagen er 74; 15 worden overgeslagen omdat ze de dataset nodig hebben. Op Colab draaien de tests ook vóór de dataset er is, dus daar worden ze eveneens overgeslagen.

## Heraudit (Astra, 17 december): CONDITIONAL GO, opgelost

**Goedgekeurd:**
- alle negen eerdere negatieve gevallen;
- een geldige wetenschappelijke NO-GO die met exit 0 eindigt;
- hervatten bit-exact op de CPU;
- de scheiding tussen cachebeschrijving en tokenhash;
- de budgetmarges van 300 en 1.800 seconden.

**Twee resterende fouten, door Astra gereproduceerd en nu opgelost:**

| Fout | Oplossing |
|---|---|
| **P0-A.** Een stop tussen het checkpoint en `states.json` maakte hervatten onmogelijk | Na het herstel registreert de run de toestand uit het geverifieerde checkpoint. Staat er voor die update al een andere toestand, dan weigert hij. Gerepeteerd: stop na update 2 zonder toestand en zonder curvepunt, herstel uit de spiegel. Het curvepunt wordt opnieuw gemaakt, en het resultaat is bit-exact gelijk aan een ononderbroken run |
| **P0-B.** Hetzelfde checkpoint opnieuw spiegelen overschreef `state.pt` op Drive rechtstreeks. Een onderbreking beschadigde zo een goed checkpoint | Een bestand met de juiste hash wordt niet opnieuw geschreven. Een ontbrekend of afwijkend bestand gaat via een tijdelijk bestand, wordt gecontroleerd en pas daarna atomisch vervangen. Getest: een tweede spiegeling met een verbroken verbinding raakt niets, en een halve kopie laat het vorige checkpoint als laatste |

**Verder verwerkt:**
- **Verifier (P1).** Die eist de zeven verwachte checks, allemaal `True`, met een lege `invalid_reasons` en een tekstdrift van 0. Een rapport zonder checks wordt dus niet meer aanvaard.
- **Tokenhash in elk evaluatiebestand.** Officieel en "zonder opdracht" worden tegen elkaar gescoord en moeten dus van dezelfde videotokens komen. Na een herstart met een nieuwe cache rekent de run ze opnieuw uit, en de verifier controleert het. Het rapport vermeldt de tokenhash per eindmeting.
- **Budget.** De marges blijven zoals ze zijn. Het notebook vraagt om vóór hervatten het CU-saldo te controleren: de tijd na de laatste kopie van een gestopte poging is geschat, niet gemeten. Het plafond van 17 CU is daarom bij hervatten niet strikt gegarandeerd. In Astra's voorbeeld kan het oplopen tot ±18,3 CU.

**Tests:** lokaal 149 groen. In het lege archief slagen er 77; 18 worden overgeslagen omdat ze de dataset nodig hebben.
