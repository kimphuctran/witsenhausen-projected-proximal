# Optimisation proximale projetée avec validation numérique pour le contre-exemple de Witsenhausen

[English](README.md) · **Français** · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Kim-Phuc Tran · **Article en cours d’évaluation**

[Ouvrir le carnet de diagnostic dans Google Colab](https://colab.research.google.com/github/kimphuctran/witsenhausen-projected-proximal/blob/master/diagnostics.ipynb)

## Bruit gaussien continu

**Minimum local strict certifié sur la partition fixée**

Le pavé de l’ancien calcul à 61 nœuds ne contient aucun point stationnaire de la fonction objectif avec bruit continu. La deuxième composante du gradient y reste inférieure à −0,00036. La résolution de l’équation d’annulation du gradient et la vérification d’un nouveau pavé établissent l’existence d’un unique point stationnaire dans ce pavé. C’est un minimum local strict dont le coût est compris entre **0,171455977308331 et 0,171455977308335**. L’expérience maintient fixe la partition des 201 états et fait varier trois niveaux de reconstruction positifs.

Consultez la [démonstration et la portée du résultat](CONTINUOUS.md), le [calcul reproductible](code/certify_continuous.py) et les [résultats en arithmétique d’intervalles](data/continuous_certificate.json). Le rouge signale les passages révisés dans le carnet. Sa dernière section exécute le calcul par intervalles en local ou dans Colab.

## Comment une action peut transmettre de l’information

Le premier contrôleur observe un état x et paie le coût d’une action u. Le second observe seulement y = x + u + bruit et cherche à estimer le nouvel état x + u. La première action modifie donc à la fois l’état physique et l’information accessible au second contrôleur. Les deux contrôleurs doivent arbitrer entre coût de l’action et coût d’une erreur d’estimation.

Prenons les états 1,8 et 2,2. Les ramener tous deux à 2 demande un effort, mais il devient inutile de les distinguer. Si les autres groupes se placent à des niveaux suffisamment espacés, le second contrôleur peut souvent identifier le niveau visé malgré le bruit. Une règle proportionnelle multiplie les distances entre états par un facteur commun. Dans certains régimes, une loi non linéaire en escalier peut surpasser toute politique linéaire. Espacer les niveaux exige également des déplacements plus importants. L’avantage dépend donc du bruit, de la distribution des états et des poids du critère de coût.

### Où étudier cet arbitrage ?

| Contexte | Information portée par l’action | Évaluation proposée |
|---|---|---|
| Commande en réseau et IoT | Un actionneur local peut amener une grandeur physique vers des niveaux qu’un capteur distant distingue. La quantification classique d’un message passe par un canal explicite distinct. | Comparer l’effort et l’erreur en aval à budget de communication égal. |
| Robots, drones et véhicules autonomes | Une manœuvre visible peut annoncer un virage à un partenaire dont la liaison radio est limitée. | Comparer en simulation la lisibilité de l’intention, le délai et l’énergie sous les mêmes contraintes de sécurité. |
| Apprentissage par renforcement multi-agent | Une première politique apprise peut former des groupes qu’un second agent distingue à partir d’une observation bruitée. | Comparer à deux politiques linéaires optimisées conjointement. Perturber l’observation et vérifier si le gain de coordination disparaît. |
| Économie et conception de mécanismes | Un engagement coûteux sur la capacité peut révéler une information privée à un fournisseur qui décide du volume à produire. | Préciser séparément les incitations et les croyances. Les parties peuvent poursuivre des objectifs divergents, ce qui les distingue d’une équipe de commande. |

### Apport de l’étude

La forme en escalier d’une solution numérique peut dépendre de l’approximation de l’intégrale sur le bruit. Dans le carnet, faites varier l’ordre de quadrature en gardant la partition fixe. Comparez le résidu de la règle finie au gradient du problème continu avant de conclure à la stationnarité. Le certificat vérifie une propriété locale dans la famille finie spécifiée. Il ne prouve aucune optimalité globale de la stratégie de signalisation et ne prédit aucune économie dans les applications envisagées.

Pour distinguer la signalisation par la dynamique physique de l’envoi d’un message séparé, voir P. Grover et A. Sahai, [Implicit and explicit communication in decentralized control](https://arxiv.org/abs/1010.4854).

## Reproduire le certificat pour le bruit continu

À la racine du dépôt, avec Python 3.12, exécutez les commandes suivantes.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/certify_continuous.py
python -m unittest discover -s tests -v
```

La première commande après l’installation recalcule les encadrements dans `results/continuous_certificate.json`. Les tests dérivent de façon indépendante une formulation en coordonnées du bruit, vérifient les résultats enregistrés et testent les conditions de rejet.

## Reproduire le calcul initial par quadrature finie

```bash
python code/witsenhausen_complete_certified_solver.py
python verify.py
```

Le solveur lit les étiquettes des blocs dans `data/staircase_controller.csv`. Il utilise par défaut 61 nœuds et un pavé de rayon `1e-7`. Les vérifications comparent le fichier régénéré `results/certificate.json` à `data/certificate.json`, testent l’inclusion stricte de l’image de Krawczyk et contrôlent la borne inférieure du jacobien symétrique. Le fichier `data/gauss_hermite_rule.csv` conserve les nœuds et les poids de quadrature avec leur écriture hexadécimale.

## Vérifier le coût du contrôleur enregistré

```bash
python code/witsenhausen_validated_quadrature.py data/staircase_controller.csv --truncation 12 --target-width 2e-6
```

Ce calcul distinct combine quadrature par intervalles et majoration de la queue gaussienne. Il peut demander beaucoup plus de temps que le certificat fini. Comparez l’intervalle total affiché à l’encadrement du coût continu dans `data/certificate.json`.

Le fichier d’origine `data/certificate.json` conserve le premier calcul. Le calcul indépendant à 144 bits revérifie la règle fixée et traite séparément le gradient continu. Aucun de ces résultats n’établit l’optimalité globale.
