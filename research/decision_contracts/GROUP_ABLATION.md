# Contribution des corrections groupées sous validation multi-scénarios

Cinq nouveaux portefeuilles, trois initialisations appariées chacun et deux
passages sur les 40 scénarios d'entraînement. Par portefeuille, 32 scénarios
inédits servent uniquement au test final. Le test d'une seule mise à jour
utilise 16 scénarios sources séparés par portefeuille (240 épisodes).
Aucun LP, QP ou MILP n'est appelé. Le coût affiché est par scénario, pas
un écart à l'optimum.

Les trois bras appliquent la même validation : un gain d'au moins 1 € sur
au moins trois des cinq scénarios d'entraînement voisins et un gain moyen
positif sur les cinq. On n'évalue au plus que les six meilleures propositions
locales sur ce voisinage. Chacun a exactement 40 évaluations de candidats
sur le scénario source par étape, soit 48 000 par bras. Le nombre d'évaluations
de soutien effectivement effectuées diffère légèrement entre les bras.
Le témoin masqué partage la règle de génération du pool mixte : depuis des
poids identiques et la même graine, les deux voient exactement les mêmes
plans, mais le témoin ne peut retenir qu'un changement isolé.

| Variante | Coût moyen test | Secours moyen | Évaluations totales moyennes par entraînement | Temps moyen |
|---|---:|---:|---:|---:|
| Isolés seuls | 11 788,45 € | 0,052 MWh | 5 272 | 1,43 s |
| Isolés + groupés | 11 882,79 € | 0,138 MWh | 5 251 | 1,60 s |
| Pool mixte, groupés interdits à la sélection | 11 825,15 € | 0,077 MWh | 4 906 | 1,49 s |

Le modèle figé coûte 12 207,25 € par scénario. Le bras mixte est
0,80 % plus coûteux que les isolés seuls et gagne
2 comparaisons sur 15. Il est également plus coûteux que le bras masqué
en moyenne sur chacun des cinq portefeuilles ; il gagne 4 comparaisons sur
15 contre ce bras.

| Portefeuille | Isolés | Mixte | Masqué |
|---|---:|---:|---:|
| 2111 | 11 388,44 € | 11 425,54 € | 11 410,78 € |
| 2237 | 11 832,18 € | 11 978,93 € | 11 841,93 € |
| 2357 | 11 804,63 € | 11 892,30 € | 11 819,00 € |
| 2473 | 12 158,09 € | 12 323,73 € | 12 279,11 € |
| 2593 | 11 758,88 € | 11 793,45 € | 11 774,95 € |

Le mixte a choisi 128 corrections groupées sur 847 mises à jour acceptées.
Sur les 240 essais à une étape depuis des poids appariés, il en a retenu
26. Dans ces 26 épisodes, leur surcoût moyen par rapport au témoin masqué
est de 0,44 € sur test : aucun avantage net dans ce diagnostic. Cela ne
prouve pas que la coordination physique soit inutile. Une modification
d'une seule coordonnée de sortie peut déjà entraîner plusieurs ajustements
physiques via le bilan ou la trajectoire de batterie. On teste la valeur
d'ajouter des coalitions explicites à cette représentation, pas
l'existence d'interactions dans le système électrique.

**Conclusion.** Garder comme référence la validation multi-scénarios avec
corrections isolées. Les coalitions testées n'apportent pas de gain sous
ce protocole. Pour reposer la question, utiliser des situations où un
changement d'une seule coordonnée ne peut vraiment pas franchir le seuil
de démarrage ou satisfaire une contrainte intertemporelle.

```powershell
python -m research.decision_contracts.joint_ablation --out research/decision_contracts/results/group_ablation_repeat
python -m pytest -q research/decision_contracts
```

Données brutes et poids finaux : results/group_ablation.

