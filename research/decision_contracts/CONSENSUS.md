# Contrats validés sur plusieurs scénarios

Le réseau produit le plan entier, binaires et quantités. Une mise à jour est
proposée sur un scénario source. On applique cette même mise à jour aux poids
et on mesure son effet sur cinq scénarios d'entraînement proches mais issus
de profils de base distincts, sans variante bruitée de la source. Une mise
à jour passe si elle fait gagner au moins 1 € sur trois scénarios de soutien
et réduit le coût moyen des cinq. Aucun scénario de test n'entre dans ce
choix. Aucun LP, QP ou MILP n'est employé ici, y compris pour mesurer les coûts.

Trois règles utilisent les mêmes plafonds : 40 plans proposés sur la source,
puis au plus six mises à jour effectivement vérifiées sur les scénarios
de soutien. Le témoin choisit le gain local maximal. Le garde refuse cette
correction si elle ne se transfère pas aux exemples de soutien. La dernière
règle choisit parmi les corrections qui passent celle qui économise le plus
sur la moyenne du soutien. Le nombre d'évaluations effectivement effectuées
peut différer car les trajectoires d'entraînement divergent.

## Résultats

Cinq portefeuilles et trois initialisations chacun. Par portefeuille,
40 scénarios pour entraîner, 16 pour proposer une mise à jour dans
l'expérience appariée, et 32 à part pour tester. Après deux passages sur
l'entraînement, les 15 comparaisons sont appariées à l'initialisation et au
portefeuille. Les 160 scénarios de test sont distincts et les trois
initialisations d'un portefeuille réutilisent le même test.

| Règle | Une mise à jour : variation de coût sur test | Après deux passages : coût moyen sur test | Secours moyen | Évaluations moyennes par entraînement |
|---|---:|---:|---:|---:|
| Meilleur gain local | 6,02 € | 11 652,34 € | 0,509 MWh | 5 310 |
| Meilleur local, seulement s’il passe la validation | -4,92 € | 11 536,50 € | 0,205 MWh | 5 302 |
| Meilleur score parmi les corrections validées | -6,95 € | 11 400,39 € | 0,168 MWh | 5 228 |

Le réseau figé coûte 11 796,89 € par scénario. Le choix multi-scénarios
améliore de 2,16 % le coût
moyen par rapport au témoin local et de
1,18 % par rapport
au simple garde. Il bat le témoin local sur les 15 entraînements et le
simple garde en moyenne sur chacun des cinq portefeuilles. Dans le test
d'une seule mise à jour, les deux règles diffèrent sur 110 épisodes sur 240 :
la règle multi-scénarios fait mieux sur 91 et moins bien sur 19, avec
130 égalités sur le coût moyen de test.

| Portefeuille | Local | Garde simple | Choix multi-scénarios |
|---|---:|---:|---:|
| 1523 | 11 822,38 € | 11 845,25 € | 11 704,14 € |
| 1637 | 12 072,14 € | 11 883,74 € | 11 756,65 € |
| 1741 | 11 249,00 € | 11 072,76 € | 10 917,08 € |
| 1871 | 11 562,01 € | 11 578,42 € | 11 416,39 € |
| 1993 | 11 556,14 € | 11 302,34 € | 11 207,67 € |

Cela montre l'intérêt de vérifier qu'une mise à jour se transfère à plusieurs
situations avant de l'appliquer. Cela ne montre pas que l'effet vient des
changements groupés : les candidats isolés participent aussi aux trois
variantes. Pour isoler cette contribution, comparer ensuite les candidats
isolés à isolés + groupés sous la même règle de validation, avec le même
plafond et un nouveau jeu de test.

```powershell
python -m research.decision_contracts.joint_consensus --out research/decision_contracts/results/consensus_repeat
python -m pytest -q research/decision_contracts
```

Données brutes dans results/consensus_pilot. Tests dans test_joint_consensus.py.

