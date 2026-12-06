# Test apparié : un seul changement groupé ou isolé

## Protocole

Cinq jeux synthétiques distincts (graines 1041, 1183, 1277, 1361, 1493), trois
initialisations par jeu et deux états du réseau : avant apprentissage et
après un passage commun sur 48 scénarios d'entraînement. Pour chaque état,
24 scénarios distincts servent à proposer une correction, et 32 autres à
mesurer son transfert. Cela donne 720 épisodes et 160 scénarios de transfert
distincts. Les 32 scénarios d'un jeu sont réutilisés pour ses épisodes : les
521 paires ne sont pas autant de réplications indépendantes.

Un même ensemble de 60 plans est évalué dans chaque épisode, en comptant les
composantes des coalitions. Deux copies partent exactement du même état ;
l'une apprend le meilleur changement isolé évalué, l'autre la meilleure
coalition évaluée. La sélection dépend du coût électrique local, jamais de
la taille de la mise à jour ni des scénarios de transfert. Les deux sorties
réalisent exactement leur cible sur le scénario source, ce que le programme
vérifie avant d'évaluer le transfert. Aucun LP, QP ou MILP n'est nécessaire,
même pour évaluer, car on compare des coûts avant/après, pas à l'optimum.

## Résultats

521 épisodes ont deux améliorations admissibles ; dans 61, la coalition
améliore davantage le scénario source que le meilleur déplacement isolé
d'au moins le seuil expérimental (maximum de 1 € et 0,2 % du coût initial).
Tous les plans évalués étaient réalisables dans le modèle à un nœud.

| Épisodes comparés | Signal groupé : gain source | Signal isolé : gain source | Groupé : variation du coût hors source | Isolé : variation hors source |
|---|---:|---:|---:|---:|
| Toutes les 521 paires | 170,55 € | 245,70 € | +13,68 € | +9,09 € |
| Les 61 où la coalition est meilleure localement | 327,52 € | 192,41 € | +27,85 € | +13,53 € |

Dans le sous-ensemble des 61, le groupé produit un coût moyen de transfert
plus bas que l'isolé dans 25 épisodes. Il améliore le coût moyen par rapport
au réseau inchangé dans 12 épisodes, contre 27 pour l'isolé. Les variations
sont des moyennes par scénario de transfert, pas des sommes. L'effet négatif
moyen est faible en proportion (coût de départ ≈ 12 151 €), mais le contraste
avec le gain sur le scénario source est net.

Les normes moyennes des modifications de paramètres sont 0,292 pour le
groupé et 0,121 pour l'isolé dans les 61 épisodes. Cette différence est un
indice, pas une identification causale. Seulement huit épisodes proposaient
une amélioration groupée sans amélioration isolée ; on ne peut pas conclure
solidement sur cette population rare.

## Conclusion

Forcer le réseau à réaliser un bon contrat groupé enlève le filtre qui
l'écartait, mais ne suffit pas à lui faire apprendre une règle transférable.
Le prochain test devrait privilégier les corrections dont le gain se
reproduit sur plusieurs scénarios d'entraînement et vérifier les effets
hors source en gardant un jeu final indépendant. Une comparaison avec
déplacement de poids contrôlé permettrait de distinguer plus proprement
la nature du signal de l'amplitude des mises à jour.

```powershell
python -m research.decision_contracts.joint_transfer --out research/decision_contracts/results/transfer_repeat
python -m pytest -q research/decision_contracts
```

Données brutes dans results/transfer_pilot : summary.json, episodes.jsonl
et heldout.jsonl. La comparaison et ses tests sont dans joint_transfer.py
et test_joint_transfer.py.

