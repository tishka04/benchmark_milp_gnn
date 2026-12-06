# Résultats des pilotes de contrats de changement

## V2 : binaires et quantités, sans solveur dans la boucle

Le réseau produit un plan complet en sortie. Il choisit l'engagement des
groupes, les changements d'état de charge et la répartition des puissances.
Le bilan et les limites sont intégrés dans la couche de sortie pour le cas à
un nœud. Aucun LP, QP ou MILP n'est utilisé pour générer les candidats,
calculer les mises à jour ou prédire. Le MILP est exécuté après le gel des
prédictions, uniquement pour établir la référence.

**Test de coalition.** Sur le cas à deux heures avec batterie, le plan initial
coûte 2 100 €. Éteindre le groupe seul coûte 3 600 €. Déplacer de l'énergie
seul coûte 3 076,80 €. Faire les deux ensemble coûte 1 952,96 €. Le test
vérifie ces plans par les équations, sans solveur.

**Protocole des pilotes.** Dans chaque campagne : 64 scénarios d'entraînement,
16 de validation, 32 de test, trois initialisations, trois passages sur
l'entraînement. Les variantes partagent les mêmes profils, mêmes états
initiaux et même plafond de 40 évaluations par étape. Les 32 optima de test
sont certifiés par campagne. Le coût affiché est une moyenne par scénario;
le surcoût agrégé est la somme des surcoûts divisée par la somme des optima.
On privilégie ce surcoût plutôt que la moyenne des pourcentages par scénario :
certaines solutions de référence ont un coût nul ou très faible.

### Départ aléatoire : seed 511, résultats dans results/joint_pilot

| Variante | Coût moyen | Surcoût agrégé | Secours moyen | Prédictions faisables | Contrats conjoints acceptés |
|---|---:|---:|---:|---:|---:|
| Réseau figé | 44 385 € | +323,8 % | 100,51 MWh | 96/96 | 0 |
| Changements isolés | 24 972 € | +138,4 % | 28,41 MWh | 96/96 | 0 |
| Contrats conjoints | 24 059 € | +129,7 % | 26,23 MWh | 96/96 | 72 |

Les contrats conjoints gagnent en coût moyen dans deux initialisations sur
trois et réduisent le coût moyen global de 3,7 % par rapport aux changements
isolés. Mais les plans restent chers, notamment à cause du recours au secours.

### Départ orienté par la physique : seed 717, résultats dans results/joint_warm

| Variante | Coût moyen | Surcoût agrégé | Secours moyen | Prédictions faisables | Contrats conjoints acceptés |
|---|---:|---:|---:|---:|---:|
| Réseau figé | 12 141 € | +15,5 % | 0,05 MWh | 96/96 | 0 |
| Changements isolés | 11 677 € | +11,0 % | 0,11 MWh | 96/96 | 0 |
| Contrats conjoints | 11 862 € | +12,8 % | 0,50 MWh | 96/96 | 156 |

Ici les changements isolés font légèrement mieux. Ce départ utilise des biais
non appris qui activent les groupes et un paramétrage centré sur l'immobilité
de la batterie. Les scénarios changent aussi, donc les deux campagnes ne
permettent pas d'isoler l'effet propre de ce départ.

**Conclusion.** La boucle sans solveur fonctionne sur ce domaine et la
complémentarité est démontrée dans le microcas. On ne montre pas encore un
avantage robuste des coalitions en généralisation. La cible prioritaire
serait une attribution du crédit plus sélective : tester des coalitions
dont les composantes ne font pas déjà aussi bien, puis les comparer à
budget égal sur les mêmes scénarios et les mêmes initialisations.

## V1 : choix des binaires et LP pour le dispatch

Sur results/pilot (64 apprentissage, 16 validation, 32 test, trois
initialisations), l'écart moyen à l'optimum est de 96,0 % pour le réseau
figé, 11,2 % pour la cible unique, 4,9 % pour les contrats multiples à
couche cachée figée et 13,0 % pour la méthode complète. Sur les quinze
comparaisons à une étape depuis les mêmes poids, la méthode complète
choisit à chaque fois un calendrier différent de la meilleure cible
électrique et déplace moins les poids. Cela ne se traduit pas par une
meilleure généralisation dans ce pilote.

