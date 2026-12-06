# V2 : filtrer les contrats par leurs contre-exemples isolés

La variante filtrée conserve une coalition seulement si son coût est
inférieur à celui de la meilleure modification isolée examinée, y compris
ses propres composantes, et à celui du plan de départ. Le seuil est le même
que pour l'amélioration minimale du contrat. Si aucun groupe ne passe, les
changements isolés restent disponibles. La variante témoin ne filtre pas
les coalitions, mais utilise le même générateur et la même règle de mise
à jour. Les contrefactuels comptent dans le budget des deux variantes.

Par portefeuille : 64 entraînement, 16 validation, 32 test ; 3 initialisations
et 3 époques. Il y a 40 évaluations de candidats par étape, soit 69 120 pour
chaque variante sur les trois portefeuilles. Les poids de départ, les ordres
et les graines sont appariés. Lorsque les poids divergent, les plans de
départ divergent aussi : on compare la même règle de génération, pas une
liste identique de plans à chaque étape. Le nombre de projections réellement
tentées diffère, mais pas leur plafond.

| Portefeuille | Témoin : coût moyen sur test | Filtré : coût moyen sur test | Filtré moins témoin |
|---|---:|---:|---:|
| 717 | 11 795,09 € | 11 760,78 € | -34,32 € |
| 813 | 11 433,47 € | 11 413,33 € | -20,14 € |
| 923 | 11 633,99 € | 11 662,28 € | 28,29 € |

Le filtrage abaisse le coût moyen d'environ 0,08 % au total (2 portefeuilles
sur 3, 4 initialisations sur 9). Les 96 optima de test sont certifiés. Toutes
les prédictions étaient réalisables dans le modèle à un nœud. Le solveur
n'intervient ni pendant l'entraînement ni pendant la prédiction.

Dans le bras filtré, 181 des 1 646 coalitions qui amélioraient le plan courant
battaient également le meilleur mouvement isolé observé. Seules 14 coalitions
ont finalement été choisies sur 1 515 mises à jour acceptées. Pour deux des
14, chaque composante prise séparément n'améliorait même pas le plan de départ.
On ne sait pas si le signal groupé est inefficace : il est peu utilisé par
une règle de mise à jour qui privilégie la plus petite modification des poids.
Le prochain test devrait comparer, depuis un même état et un même pool,
l'effet de suivre la meilleure coalition qualifiée ou le meilleur
changement isolé, sans laisser la faible distance décider entre les deux.

```powershell
python -m research.decision_contracts.joint_experiment --warm --contrast --preset pilot --seed 717 --out research/decision_contracts/results/contrast_repeat
python -m pytest -q research/decision_contracts
```

Données brutes : results/contrast_717, results/contrast_813, results/contrast_923.


