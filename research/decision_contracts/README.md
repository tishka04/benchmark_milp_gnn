# Contrats de changement pour un MILP électrique

Prototype expérimental autonome dans le dépôt. Python 3.10+.

```powershell
python -m pip install -r research/decision_contracts/requirements.txt
python -m research.decision_contracts.experiment --micro
python -m pytest -q research/decision_contracts
python -m research.decision_contracts.experiment --preset pilot --out research/decision_contracts/results/pilot_2
```

L'option `--out` doit désigner un dossier neuf. Les préréglages sont `smoke` (16/8/8,
1 initialisation), `pilot` (64/16/32, 3) et `main` (400/100/200, 5). Deux
époques par défaut; `--config research/decision_contracts/uc6.json` expose
les budgets (32 calendriers, 8 contrats, rayon caché 2, 4 gardes, 16 projections).
Les bits sont groupés par groupe puis par heure. Les trois séries d'entrée sont
normalisées sur l'apprentissage seul.

## Ce qui est testé

- `--micro` : allumer une seule des deux heures coûte 200 EUR contre 160 EUR
  sans engagement. Le contrat conjoint donne 140 EUR, et une seule unité
  cachée change. Les poids de sortie ne bougent pas.
- `uc.py` : engagement d'unités sur un nœud, démarrages, import, renouvelable,
  secours, LP à calendrier imposé et MILP de référence indépendant.
- `bank.py`, `qp.py`, `trainer.py` : alternatives contextualisées, témoin
  électrique, coûts de projection, recherche bornée et vérification conjointe
  des nouveaux poids et des traces protégées. Les décisions restent entières.
- `experiment.py` : comparaison à une étape depuis les mêmes poids, apprentissages
  sur mêmes banques et mêmes ordres, mesures sur scénarios non vus. Le test
  utilise seulement un passage avant et le LP, sans réparation ni recherche
  discrète. Le MILP sert uniquement de référence d'évaluation.

## Sorties

`summary.json` contient les comparaisons à une étape, les métriques par graine
et variante, les courbes de validation et les budgets. `steps.jsonl` contient
les contrats, changements d'état, refus numériques et temps par étape.
`predictions.jsonl` contient les résultats individuels du test; les fichiers
`model_*.npz` enregistrent les poids et la normalisation. `dataset.json`
et `banks.json` permettent de revoir les scénarios et les témoins.
Les sorties de calcul sont ignorées par Git. Les coûts des banques et des
MILP de référence sont rapportés séparément du temps d'entraînement.

## Portée

Le plafond de projections est commun, pas le nombre effectif ni le temps.
Le pilote compare les variantes sous ce protocole; ce n'est pas encore une
comparaison à temps total égal. En particulier, un meilleur résultat que le
réseau aléatoire figé ne démontre ni l'intérêt propre des contrats multiples
ni une avancée par rapport à un solveur ou à l'apprentissage supervisé.
La durée minimale n'est pas implémentée. L'option `--adaptive` compare deux générateurs en ligne sous le même plafond d'appels de dispatch. Le stockage est disponible dans la V2 ci-dessous.


## V2 : sortie jointe, sans solveur dans la boucle

```powershell
python -m research.decision_contracts.joint_experiment --preset pilot --out research/decision_contracts/results/joint_pilot_2
python -m research.decision_contracts.joint_experiment --preset smoke --no-reference --out research/decision_contracts/results/joint_no_reference
```

Entrée : 18 variables du scénario et l'état de charge initial. Le réseau
a une représentation tanh fixe et deux têtes apprises : 12 seuils entiers
et 29 coordonnées réelles. Un décodeur **arithmétique, non économique**
transforme les sorties en chemins faisables sur le domaine de cette
expérience. Il respecte les bornes, le bilan et la charge terminale
pendant la construction. Le mode charge/décharge est déduit du signe du
changement de charge. Le secours couvre le solde du bilan : on le mesure
séparément pour ne pas confondre faisabilité et bon dispatch.

L'entraînement utilise des perturbations à budget borné : bascules,
changements de quantités ou coalitions mixtes. On contrôle les
équations, calcule le coût et vérifie que le passage avant des
nouveaux poids produit l'amélioration attendue. Les deux têtes sont
modifiées ensemble avec une formule directe ; aucun LP, QP ou MILP
n'est appelé à l'entraînement ni au passage avant. Le MILP avec batterie
est indépendant et appelé **après** toutes les prédictions de test.
`--no-reference` n'appelle aucun solveur, même pour l'évaluation.

Le pilote oppose poids figés, changements de coordonnées isolés et
contrats conjoints. Le plafond de candidats est le même pour les deux
méthodes qui apprennent. Cela teste le mécanisme local, pas la
supériorité sur un solveur, sur l'imitation supervisée, ni sur des
réseaux physiques plus contraints. L'option `--warm` active un deuxième
protocole exploratoire, avec une initialisation orientée par les biais
favorisant l'usage des ressources, sans solution optimale fournie au réseau.
