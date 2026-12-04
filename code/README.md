# Code du projet — Théorie des jeux dans une métaheuristique

GA de base et GA hybride (théorie des jeux évolutive), expérimentation
sur des fonctions continues, le sac à dos 0-1 et le TSP euclidien.

## Prérequis

- Python 3.8 ou plus
- `numpy` (obligatoire)
- `matplotlib` (uniquement pour les figures)

Aucune autre bibliothèque n'est utilisée : le test de Wilcoxon est
implémenté dans `stats_utils.py` (bibliothèque standard + NumPy).

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `ga.py` | GA de base et GA hybride pour les problèmes continus |
| `problems.py` | Sphere et Rastrigin (démonstration) |
| `main.py` | Démonstration rapide (une exécution) |
| `benchmarks.py` | Rosenbrock, Ackley, instances de sac à dos + optimum exact |
| `ga_combinatorial.py` | Opérateurs sac à dos / TSP, stratégies fixes, référence 2-opt |
| `stats_utils.py` | Wilcoxon apparié, taille d'effet, indicateurs |
| `run_experiments.py` | Expériences complètes (30 exécutions par configuration) |
| `make_plots.py` | Figures de convergence, stratégies et sensibilité (planches du rapport) |
| `make_readme_figures.py` | Versions « une image par panneau » lisibles sur GitHub |
| `make_tables.py` | Tableaux LaTeX à partir de `results/summary.json` |
| `check_report.py` | Vérification statique de `main.tex` (sans compilateur TeX) |

## Reproduction

```bash
# 1. Démonstration (quelques secondes)
python3 main.py

# 2. Expériences complètes (environ 20 minutes sur un cœur)
python3 run_experiments.py

# 3. Figures et tableaux (à partir des résultats sauvegardés)
python3 make_plots.py
python3 make_tables.py

# 4. Vérification du rapport
python3 check_report.py
```

Les résultats sont écrits dans `code/results/` :

- `all_results.npz` : historiques complets (fitness et proportions) ;
- `summary.json` : moyennes, écarts-types, taux de succès, tests de
  Wilcoxon et étude de sensibilité ;
- `tab_*.tex` : tableaux inclus dans le rapport.

Les figures du rapport (planches multi-panneaux 300 dpi) sont écrites dans
`../figures/` :

| Figure | Contenu |
| --- | --- |
| `../figures/conv_continuous.png` | Convergence, problèmes continus 10D (Sphere, Rastrigin, Rosenbrock, Ackley) |
| `../figures/conv_30d_comb.png` | Convergence, Rastrigin 30D, sac à dos et TSP (référence 2-opt) |
| `../figures/strategy_evolution.png` | Évolution des proportions de stratégies $p_1, p_2, p_3$ |
| `../figures/fixed_vs_hybrid.png` | Stratégies fixes $s_1, s_2, s_3$ contre GA hybride |
| `../figures/sensitivity_alpha_pmin.png` | Sensibilité à $\alpha$ et $p_{\min}$ |

Les mêmes courbes, une image par panneau et lisibles sur GitHub
(`../figures/readme_*.png`) :

```bash
python3 make_readme_figures.py
```

Elles sont intégrées dans le rapport (`main.tex`) et affichées dans le
[README principal](../README.md).

## Protocole

- 30 exécutions indépendantes par instance et par algorithme, graines
  `0..29` (exécutions appariées entre GA de base et GA hybride) ;
- $N = 50$, $T = 200$ (continus et sac à dos), $T = 300$ (TSP) ;
- GA de base : stratégie fixe $s_2$ ; GA hybride : $\alpha = 0{,}3$,
  $p_{\min} = 0{,}05$, $\varepsilon = 10^{-3}$, $\eta = 10^{-12}$ ;
- test de Wilcoxon bilatéral au seuil $0{,}05$, avec taille d'effet
  $r_{rb}$.
