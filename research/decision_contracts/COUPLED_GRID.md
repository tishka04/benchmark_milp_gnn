# Réseau multi-zones : rampes, effacement et réserve livrable

Module : coupled_grid.py. La décision complète contient l'engagement,
la production, le renouvelable utilisé, les flux interzones, la batterie,
la demande reportable et la réserve à la hausse.

- Rampes de montée et de descente propres à chaque groupe, depuis l'arrêt
  initial et entre toutes les heures, y compris au moment d'un arrêt.
  La production anticipe le premier arrêt à venir. Les nouveaux démarrages
  respectent une durée minimale et la fin d'horizon.
- La demande flexible reportée crée une dette non négative dans chaque
  zone. La récupération est bornée en puissance, et la dette doit revenir
  exactement à zéro en fin d'épisode dans chaque zone. Une réserve de
  capacité de récupération limite les reports vers la fin de l'épisode.
- L'équilibre énergie est par zone. Les flux sont signés et bornés sur un
  réseau en chaîne. Ce n'est pas un modèle AC ni un calcul de sécurité N−1.
- La réserve d'un groupe ne dépasse ni sa marge à pleine puissance ni ce
  que sa rampe permet de délivrer en 30 minutes. Une ligne partage sa
  capacité entre énergie et activation de réserve :
  |flux énergie| + |flux réserve| ≤ capacité. C'est une approximation
  conservatrice. Pas de revente de réserve importée : ce premier modèle
  permet un transfert vers une zone voisine. Le manque de réserve est
  mesuré et pénalisé séparément, sans être compté comme une livraison.
- Le secours énergétique et le déversement sont explicitement comptés et
  pénalisés. Leur présence permet de distinguer bilan arithmétique et
  couverture effective du système; ce pilote ne garantit pas la couverture
  sans secours ou sans déficit de réserve. Le décodeur ne résout pas de
  problème d'optimisation.

## Vérifications

Le vérificateur indépendant rejette une rampe violée, une dette restante
même si elle s'annule entre zones, et une réserve annoncée sur une ligne
occupée par l'énergie. Dans le microcas rampes + démarrage, le coût des
quatre engagements 00, 10, 01, 11 vaut 4 000, 5 200, 5 200 et 3 600 € :
la bascule conjointe franchit une barrière inaccessible aux bascules
isolées de l'engagement.

## Pilote 2 × 2

Au sein d'une taille, mêmes profils et mêmes graines pour les deux
régimes. Le régime fort modifie ensemble la rampe, la durée de marche,
la capacité de ligne et les plafonds du report. Les deux tailles font
varier simultanément nombre de zones et horizon. Pour chaque cellule :
20 cas d'entraînement, 16 autres de test, deux initialisations, un passage,
24 candidats évalués par scénario source. Le score multi-scénarios est
commun aux deux méthodes.

| Zones × heures | Couplage | Coût isolé | Coût mixte | Réduction mixte | Report moyen mixte | Manque de réserve mixte (MW·h cumulés) |
|---|---|---:|---:|---:|---:|---:|
| 2x8 | faible | 72 656 € | 60 721 € | 16,4 % | 5,62 MWh | 3,45 |
| 2x8 | fort | 132 860 € | 102 816 € | 22,6 % | 2,82 MWh | 17,34 |
| 3x24 | faible | 308 763 € | 284 621 € | 7,8 % | 9,99 MWh | 0,76 |
| 3x24 | fort | 449 671 € | 393 429 € | 12,5 % | 9,43 MWh | 55,75 |

Tous les plans testés passent le vérificateur des contraintes avec leurs
variables explicites de secours et manque de réserve. La récupération
est de 100 % dans chaque zone, avec dette terminale exactement nulle.
La saturation physique de la ligne ou du plafond de récupération n'a
pas été observée sur ces sorties apprises ; la rampe est parfois atteinte
en régime fort, et les stress tests activent séparément les contraintes
de réserve et de récupération. Une contrainte implémentée n'est pas
nécessairement limitante sur le portefeuille.

Cette campagne compare deux générateurs de propositions. Le générateur
mixte propose des blocs orientés par les heures tendues et évalue aussi
leurs composantes. Les écarts ne sont donc pas attribuables exclusivement
aux coalitions. Le niveau de secours, de déversement et de manque de
réserve demeure substantiel : ce sont des diagnostics de prototype, pas
des performances d'un système opérationnel. L'étape suivante pour une
conclusion causale est de comparer au même pool avec les coalitions
masquées, puis de prévoir des scénarios où congestion, rampes et
récupération deviennent réellement simultanément limitantes.

```powershell
python -m research.decision_contracts.coupled_pilot --out research/decision_contracts/results/coupled_repeat
python -m pytest -q research/decision_contracts
```

