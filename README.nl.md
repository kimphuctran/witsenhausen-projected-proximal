# Geprojecteerde proximale optimalisatie met numerieke validatie voor het tegenvoorbeeld van Witsenhausen

[English](README.md) · [Français](README.fr.md) · **Nederlands** · [Tiếng Việt](README.vi.md)

Kim-Phuc Tran · **Artikel in beoordeling**

[Diagnostisch notebook openen in Google Colab](https://colab.research.google.com/github/kimphuctran/witsenhausen-projected-proximal/blob/master/diagnostics.ipynb)

## Continue Gaussische ruis

**Aangetoond strikt lokaal minimum bij een vaste partitie**

Het oorspronkelijke intervalgebied van de berekening met 61 knooppunten bevat geen stationair punt van de doelfunctie met continue ruis. De tweede component van de gradiënt blijft er onder −0,00036. Door de vergelijking voor een nulgradiënt op te lossen en een nieuw intervalgebied te controleren, vinden we in dat gebied precies één stationair punt. Het is een strikt lokaal minimum met kosten tussen **0,171455977308331 en 0,171455977308335**. In dit experiment blijft de indeling van de 201 toestanden vast en variëren drie positieve reconstructieniveaus.

Bekijk de [afleiding en reikwijdte](CONTINUOUS.md), de [reproduceerbare berekening](code/certify_continuous.py) en de [opgeslagen intervallen](data/continuous_certificate.json). Rode passages in het notebook markeren de herziening. In het laatste deel voer je de intervalberekening lokaal of in Colab uit.

## Hoe handelingen informatie overbrengen

De eerste regelaar ziet toestand x en betaalt voor ingreep u. De tweede ziet alleen y = x + u + ruis en probeert de nieuwe toestand x + u te schatten. De eerste ingreep verandert dus zowel de fysieke toestand als de informatie die de tweede regelaar krijgt. Het team weegt de kosten van de ingreep af tegen die van een schattingsfout.

Neem de toestanden 1,8 en 2,2. Beide naar 2 brengen kost moeite, maar de tweede regelaar hoeft ze dan niet meer van elkaar te onderscheiden. Als andere groepen ver genoeg uit elkaar liggen, kan die regelaar ondanks de ruis vaak het bedoelde niveau herkennen. Een proportionele regel schaalt de afstanden tussen toestanden met dezelfde factor. Onder bepaalde omstandigheden kan een niet-lineaire trapfunctie beter presteren dan elk lineair beleid. Een grotere afstand tussen de niveaus vereist echter ook grotere ingrepen. Het voordeel hangt daarom af van de ruis, de verdeling van de toestanden en de gewichten in de kostenfunctie.

### Waar is deze afweging te onderzoeken?

| Toepassing | Wat de handeling kan overbrengen | Wat je kunt meten |
|---|---|---|
| Regeling via een netwerk en IoT | Een lokale actuator kan een fysieke grootheid naar niveaus sturen die een sensor op afstand kan onderscheiden. Gewone kwantisatie van een bericht gebruikt een apart, expliciet kanaal. | Vergelijk de inspanning en de daaropvolgende schattingsfout bij hetzelfde communicatiebudget. |
| Robots, drones en autonome voertuigen | Met een zichtbare manoeuvre kan een voertuig een voorgenomen bocht duidelijk maken aan een teamgenoot met beperkt radiocontact. | Vergelijk in een simulatie de herkenbaarheid van de bedoeling, de vertraging en het energieverbruik bij gelijke veiligheidsvoorwaarden. |
| Bekrachtigingsleren met meerdere agenten | Het aangeleerde beleid van de eerste agent kan clusters vormen die de tweede agent in een waarneming met ruis herkent. | Vergelijk met twee gezamenlijk geoptimaliseerde lineaire regels. Verstoor de waarneming en ga na of het coördinatievoordeel verdwijnt. |
| Economie en mechanismeontwerp | Een kostbare toezegging over capaciteit kan een leverancier die de productieomvang kiest, inzicht geven in vertrouwelijke informatie. | Beschrijf prikkels en overtuigingen afzonderlijk. Partijen kunnen tegengestelde doelen hebben, waar een team van regelaars een doel deelt. |

### Bijdrage van het onderzoek

De trapvorm van een numerieke oplossing kan afhangen van de benadering van de integraal over de ruis. Varieer in het notebook de orde van de kwadratuur en houd de partitie vast. Vergelijk het residu van de eindige regel met de continue gradiënt voordat je een punt stationair noemt. Het certificaat verifieert een lokale eigenschap binnen de opgegeven eindige familie. Het bewijst geen globale optimaliteit van de signaalstrategie en voorspelt geen besparingen in de genoemde toepassingen.

Zie voor het onderscheid tussen signalering via het fysieke systeem en het versturen van een apart bericht P. Grover en A. Sahai, [Implicit and explicit communication in decentralized control](https://arxiv.org/abs/1010.4854).

## Het certificaat voor continue ruis reproduceren

Voer in de hoofdmap van de repository met Python 3.12 de volgende opdrachten uit.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/certify_continuous.py
python -m unittest discover -s tests -v
```

De eerste opdracht na de installatie berekent nieuwe onder- en bovengrenzen en schrijft ze naar `results/continuous_certificate.json`. De tests differentiëren onafhankelijk een formulering in ruiscoördinaten, controleren de opgeslagen uitkomst en toetsen de afwijzingsvoorwaarden.

## De oorspronkelijke eindige berekening reproduceren

```bash
python code/witsenhausen_complete_certified_solver.py
python verify.py
```

De oplosser leest de bloklabels uit `data/staircase_controller.csv`. De standaardinstellingen zijn 61 knooppunten en een intervalgebied met straal `1e-7`. De controles vergelijken de opnieuw berekende `results/certificate.json` met `data/certificate.json`, toetsen of het Krawczyk-beeld strikt binnen het gebied valt en controleren de ondergrens voor de symmetrische jacobiaan. In `data/gauss_hermite_rule.csv` staan de knooppunten en de gewichten van de kwadratuur ook in hexadecimale vorm.

## De kosten van de opgeslagen regelaar controleren

```bash
python code/witsenhausen_validated_quadrature.py data/staircase_controller.csv --truncation 12 --target-width 2e-6
```

Deze aparte berekening gebruikt intervalkwadratuur en een bovengrens voor de staart van de Gaussische verdeling. Ze kan aanzienlijk langer duren dan de eindige certificering. Vergelijk het getoonde totaalinterval met de grenzen voor de continue kosten in `data/certificate.json`.

Het originele bestand `data/certificate.json` bewaart de eerste berekening. De onafhankelijke berekening met 144 bits controleert de vaste regel opnieuw en behandelt de continue gradiënt apart. Geen van beide resultaten bewijst globale optimaliteit.
