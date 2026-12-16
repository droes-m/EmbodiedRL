# Gate B2.2-Scale: resultaten

**Review:** Astra gaf op 16 december 2026 GO voor deze conclusies, na een eigen herberekening. De nuanceringen zijn hieronder verwerkt.

Run `b2.2_scale_p1000_u1500_s101`, 16 december 2026, één seed (101), Colab L4.
Rapporten: `runs/b2/train/b2.2_scale_p1000_u1500_s101/` (lokaal, niet in git). De 21 opgehaalde rapportbestanden hebben de SHA-256 uit
`job_verification.json`. De checkpoints staan alleen op Drive. `test_id` en `test_ood` zijn niet gebruikt.

## Uitkomst

| Oordeel | Resultaat |
|---|---|
| Motorische besturing | **GO**, alle geregistreerde criteria gehaald |
| Semantische transfer | **NO_GO**, alle drie de criteria gemist |

De gate-naam in het rapport is `GO_B2_SEMANTIC`. Die naam is historisch en zegt niets over semantische transfer.

## Vergelijking met v4

Zelfde 200 validatieroots, officiële regressiedecoder en dezelfde bevroren Qwen-gewichten (`dbfcecbc…`).

| Maat | v4 (250 paren, 750 updates) | Scale (1.000 paren, 1.500 updates) |
|---|---|---|
| Taaksucces | 58,0 % | **73,4 %** |
| Beide doelen juist (disjuncte doelen) | 41,2 % | **60,8 %** |
| Adjacent-pair-accuracy | 79,7 % | **87,6 %** |
| Goal-swap-voordeel | +36,1 pp | **+60,6 pp** |
| Videospecificiteit | +41,0 pp | **+56,4 pp** |

Verschil in taaksucces: **+15,4 pp**, 95 %-interval [11,6; 19,1] (gepaarde root-bootstrap). Volgens de vooraf vastgelegde tabel is 70–80 %
een sterk resultaat voor deze architectuur. Data en updates veranderden samen, dus de winst is niet aan één van beide toe te schrijven.

## Vergelijking met eenvoudige modellen

Alle baselines zijn op dezelfde 1.000 paren getraind.

| Model | Succes | Scale min baseline (95 %-interval) |
|---|---|---|
| RGB ridge | 85,0 % | −11,6 pp [−15,1; −8,1] |
| RGB MLP | 84,9 % | −11,5 pp [−15,0; −8,0] |
| V-JEPA ruimtelijke 3×3 MLP | 76,9 % | −3,5 pp [−7,1; +0,1] |
| V-JEPA ridge | 76,0 % | −2,6 pp [−6,3; +1,0] |
| **B2.2-Scale** | **73,4 %** | |
| V-JEPA MLP-probe | 72,8 % | +0,6 pp [−3,3; +4,5] |
| Zonder beeld | 13,5 % | +59,9 pp [55,9; 63,9] |

- De RGB-baselines zijn duidelijk beter.
- Met dezelfde V-JEPA-kenmerken is er geen aangetoond verschil met eenvoudige modellen. Een meerwaarde van het taalmodel is hier dus niet aangetoond.

## Wat het model met het doel doet

- **Bijna een vaste verschuiving.** Vervangen we de verschuiving tussen de doelen door het gemiddelde van de andere roots, dan blijft het
  succes 72,0 % (model: 73,4 %) en beide doelen 61,3 % (model: 60,8 %). Verschil in succes: +1,4 pp [−0,9; +3,6], dus geen aangetoond
  voordeel. Deze controle gebruikt het midden van de modelvoorspellingen en is dus geen apart getraind model zonder doel.
- De voorspelde en de echte verschuiving per video correleren matig (r = 0,44, n = 357, achteraf berekend). Dat levert hier nauwelijks extra succes op.
- **Nieuwe formuleringen werken niet.** Zonder doelinformatie, met alleen het midden tussen beide doelen, is het succes 46,6 %.

| Opdracht | Succes | Goal-swap-voordeel | Mediane verschuiving |
|---|---|---|---|
| Trainingszin 1 | 73,4 % | +60,6 pp | 21,1 mm |
| Trainingszin 2 | 73,6 % | +61,3 pp | – |
| A1a synoniemen | 47,0 % | +4,1 pp | 0,8 mm |
| A1b ruimtelijke relatie | 44,1 % | +1,8 pp | 1,6 mm |
| A1c verwijzing naar beeldrand | 43,8 % | +1,0 pp | 0,5 mm |
| C1 volgorde upper/lower | 40,5 % | +1,1 pp | 0,6 mm |
| C1 volgorde lower/upper | 40,4 % | −0,6 pp | 0,6 mm |

Bij nieuwe zinnen kiest het model dus vrijwel dezelfde actie voor beide doelen. Alleen bij de synoniemen is er een zwak positief signaal:
+4,1 pp [1,8; 6,6]. Dat is veel te klein voor de gate.

Waardoor dit misgaat, weten we niet. De synoniementest verandert tegelijk het werkwoord, de naam van het blok, de zinsbouw en het doelwoord.
Qwen kan "top" dus begrijpen, terwijl de motorische uitgang aan de volledige trainingszin vastzit.

## Fouten, LoRA en training

- **Precisie:** 75 % van de 170 missers op oplosbare beslissingen zit één rasterstap (6 mm) naast een winnende actie. Bij één winnende actie
  is het succes 27 % (n = 75), bij zes of meer 97 % (n = 93).
- **LoRA uit:** 51,0 % tegenover 73,4 % met LoRA (+22,4 pp [18,3; 26,4]). De rest is samen met LoRA getraind, dus dit toont afhankelijkheid en
  niet dat een training zonder LoRA slechter zou zijn.
- **Decoder:** regressie 73,4 %, argmax 73,6 %. Geen aangetoond verschil.
- **Weinig overfitting:** succes op de trainingssteekproef 76,6 % (128 beslissingen) tegenover 73,4 % op validatie. Het verlies daalde nog aan het einde.
- **Gradiënt-clipping:** in elke gelogde update was clipping actief (`grad_clip = 1.0`), met een mediane coëfficiënt van 0,063. Door AdamW zijn
  de gewichtsupdates daardoor niet evenveel kleiner.
- **Batchgrootte:** bs 4 tegenover bs 1 geeft 94,5 % gelijke acties en 0,25 pp verschil in succes. Herhaling op bs 1 is exact gelijk.
- **Kosten:** 3.978 s in de runner, ongeveer 3,0 CU. Daarvan 2.401 s training.

## Conclusie en voorstel

B2.2-Scale toont sterke motorische conditionering op de getrainde instructies. De overdracht naar nieuwe formuleringen blijft onvoldoende,
ondanks een beperkt positief signaal bij synoniemen. Deze taak kan taalbegrip ook niet goed meten, omdat een vaste verschuiving bijna volstaat.
De intervallen gelden voor deze checkpoints. Verschillen tussen trainingsseeds zijn niet gemeten.

## Vervolg

1. Geen verdere B2-training.
2. De pipeline-optimalisaties meten (Gate B2-Performance) en de pipeline vastzetten.
3. De hoofdvraag onderzoeken op de nieuwe taak, zie `GATE_B3_ONTWERP.md`.
4. `grad_clip`, RMS-cap en learning rates blijven gelijk in de eerste B3-pilot. Log per parametergroep de norm vóór clipping en de relatieve
   gewichtsverandering. Pas pas iets aan als de pilot instabiel is.
