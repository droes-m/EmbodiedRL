# Onderzoeksagenda na Gate B3 — wat kunnen we leren van Qwen3.5, π₁ en Ora?

**Onderzoeksvoorstellen · 16 december 2026 · concept**

> Hoe kunnen we een voorgetraind taalmodel met weinig robotdata leren handelen, terwijl het zijn bestaande kennis blijft gebruiken om nieuwe opdrachten te begrijpen?

**Eerst B3 afronden.** De [B3-pilot en taalvergelijking](GATE_B3_ONTWERP.md) blijven ongewijzigd. De nummers hieronder zijn werktitels. Voor elk vervolgexperiment leggen we vooraf de vergelijking, de minimale relevante winst en het rekenbudget vast.

| Stap | Wat veranderen we? | Doorslaggevende vraag |
|---|---|---|
| B3 | Gewone versus verwisselde woordbetekenissen | Leert de robot nieuwe combinaties sneller of beter met de oorspronkelijke woordbetekenis? |
| B3.3 | V-JEPA 2.1 vergelijken met de visuele encoder en de volledige beeld-taalkoppeling van Qwen3.5-4B | Kan Qwen de juiste zone al aanwijzen vóór het de robot leert besturen? |
| B3.4 | Een extra trainingsdoel: de bedoelde zone in woorden benoemen | Kiest de robot vaker het juiste doel als Qwen dat doel ook leert benoemen? |
| B3.5 | Een extra trainingsdoel voor de gevolgen van een duw | Verbetert de besturing als Qwen ook de fysieke gevolgen leert voorspellen? |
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

### Alleen bij een positief resultaat

| Variant | Visuele invoer | Taalmodel |
|---|---|---|
| A · B3-referentie | V-JEPA 2.1 en onze projector | Qwen3-4B |
| B · Voorgetrainde koppeling | Eigen visuele encoder en projector van Qwen3.5 | Qwen3.5-4B |
| C · Controle | V-JEPA 2.1 en onze projector | Qwen3.5-4B |

Vergelijk eerst A en B bij weinig robotdata. Meet de leercurve van het **werkelijke duwsucces**, de kwartetten en de gezamenlijke kleur-bewegingsscore. Bij winst van B helpt C bepalen hoeveel voordeel de volledige visuele koppeling oplevert bij hetzelfde taalmodel. B en C verschillen nog in encoder én projector. Een voordeel van B bewijst dus op zichzelf geen superioriteit van de encoder.

Controleer vóór een betaalde training de tokenkosten en de scheiding tussen vragen bij gedeelde video. Bij ongewijzigde beeldgrootte verwachten we volgens de [Qwen3.5-configuratie](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) na samenvoeging van patches 4 × 12 × 12 = 576 visuele tokens. Verifieer dit met de processor. De hybride aandacht van Qwen3.5 vraagt een nieuwe controle op informatielekken tussen vragen.

## B3.4 — Eerst benoemen, dan duwen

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

**Voor onnauwkeurige duwen.** In B2.2-Scale zat 75% van de missers op oplosbare beslissingen één rasterstap van 6 mm naast een winnende duw. Behoud de bestaande motorische uitgang. Laat een kleine extra module tijdens de training uit de Qwen-representatie en een kandidaat-duwoffset voorspellen hoe het blok zal bewegen.

1. Simuleer vanuit exact dezelfde begintoestand meerdere duwen met uiteenlopende gevolgen, waaronder missers. Gebruik vaste tijdstippen na de start van de duw, ook wanneer het blok de doellijn niet kruist.
2. **Begin goedkoop:** voorspel de positie en draaiing van het blok op die tijdstippen. De simulator geeft die rechtstreeks, zonder beelden of encoder. Alleen het kruispunt met de doellijn volstaat niet, want in de B3-trainingsset bereikt het blok die lijn bij 60% van de mogelijke duwen niet.
3. **Pas daarna met videokenmerken:** encodeer de toekomstige clips vooraf met dezelfde bevroren V-JEPA 2.1. Verwerk verleden en toekomst in aparte encoderoproepen. Alleen de trainingsloss krijgt toegang tot de toekomstige kenmerken. Houd alle varianten van één fysieke scène in dezelfde split.
4. Vergelijk drie policies: B3, B3 met voorspelde blokpositie, en B3 met voorspelde verandering in visuele kenmerken. Gebruik `L = L_actie + 0,5 × L_offset + λ × L_toekomst`. Kies λ per variant op een apart deel van de trainingsscènes en zet die waarde vast. Laat de extra module bij de officiële actie-evaluatie weg.
5. Controleer of de voorspelling beter past bij de echte uitkomst dan bij die van een verwisselde actie uit dezelfde scène. Vergelijk ook met het kopiëren van de huidige kenmerken en met een voorspeller zonder actie. Meet apart in het bewegingsgebied om dominantie van de statische achtergrond te ontdekken.

**Doorgaan als** de voorspeller acties aantoonbaar onderscheidt én de policy meer kwartetten oplost of dezelfde score met minder voorbeelden bereikt. Een lagere voorspellingsfout alleen volstaat niet. De variant met videokenmerken is haar kosten alleen waard als ze beter werkt dan de voorspelde blokpositie. De positie komt uit de simulator. Op een echte robot zijn videokenmerken makkelijker te verkrijgen, dus vermeld dat verschil bij de conclusie. Rapporteer ook de extra simulatie-, encoder- en trainingskosten.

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
