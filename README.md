# Théorie des jeux dans une métaheuristique

Projet de Master 2 — Informatique Visuelle (MIV), Université des Sciences et
de la Technologie Houari-Boumediene (USTHB), année 2026–2027.

Un **algorithme génétique hybride** dans lequel la théorie des jeux évolutive
contrôle, à chaque génération, le choix des opérateurs de variation. Le GA
hybride est comparé au GA de base sur trois familles de problèmes, avec un
protocole apparié de 30 exécutions indépendantes et un test de Wilcoxon.

| | |
| --- | --- |
| 📄 Rapport complet | [`main.pdf`](main.pdf) (source LaTeX : [`main.tex`](main.tex)) |
| 💻 Code source | [`code/`](code/) — documentation : [`code/README.md`](code/README.md) |
| 📊 Données brutes | [`code/results/`](code/results/) — `all_results.npz`, `summary.json`, tableaux `.tex` |
| 📈 Figures | [`figures/`](figures/) — PNG 300 dpi régénérables par `make_plots.py` |

---

## 1. Le modèle en bref

Le jeu est rejoué à chaque génération du GA ; une génération = une manche.

- **Joueurs** : les individus de la population.
- **Stratégies** $S = \{s_1, s_2, s_3\}$ : trois modes de variation
  (exploration / équilibre / exploitation) construits sur le même couple
  $(p_c, p_m, \delta)$, avec des intensités croissantes.
- **Gain** $u_i(t)$ : amélioration réellement obtenue par les joueurs qui ont
  appliqué $s_i$ à la génération $t$, normalisée par l'étendue de la fitness
  de la population, puis décalée pour rester strictement positive :
  $\Delta_k = \max(0, f(x^{par}) - f(x^{enf}))$,
  $\tilde g_i = \min(1, g_i / (f_{max}-f_{min}+\eta))$, $u_i = \varepsilon + \tilde g_i$.
- **Mise à jour** : dynamique du replicateur discrète
  $p_i(t+1) = p_i(t)\, u_i(t) / \bar u(t)$, lissée puis flooring à
  $p_{\min} = 0{,}05$ pour garder une part minimale d'exploration.
- **Réglages retenus** : $\alpha = 0{,}3$ (vitesse d'adaptation),
  $p_{\min} = 0{,}05$, $\varepsilon = 10^{-3}$, $\eta = 10^{-12}$.

Seuls les paramètres de variation changent : la comparaison se fait **à budget
égal** (même $N$, même $T$, même nombre d'évaluations).

## 2. Protocole expérimental

- 30 exécutions appariées par instance (graines `0..29`), GA de base et GA
  hybride sur les **mêmes** tirages.
- 9 instances, 3 familles : fonctions continues (Sphere, Rastrigin, Rosenbrock,
  Ackley en 10D, Rastrigin 30D), sac à dos 0-1 (KP-100-NonCorr,
  KP-200-FaibleCorr), TSP euclidien (TSP-25-Uniforme, TSP-40-Groupé).
- $N = 50$, $T = 200$ (continus et sac à dos), $T = 300$ (TSP).
- Indicateurs : moyenne, écart-type, médiane, IQR, meilleur, taux de succès
  (tolérance $\tau$ fixée *a priori* par instance), générations pour atteindre
  $\tau$ et 95 % du meilleur, temps moyen par exécution.
- Test de **Wilcoxon apparié bilatéral** au seuil $\alpha = 0{,}05$, avec
  taille d'effet $r_{rb}$.
- Études complémentaires : comparaison aux **stratégies fixes** $s_1,s_2,s_3$
  et **sensibilité** à $\alpha$ et $p_{\min}$ (30 exécutions par configuration).

## 3. Résultats principaux

| Instance | GA de base (moy. ± σ) | GA hybride (moy. ± σ) | Succ. base (%) | Succ. hyb. (%) | $p$ (Wilcoxon) | $r_{rb}$ |
| --- | --- | --- | --- | --- | --- | --- |
| Sphere (10D) | $6{,}02\!\times\!10^{-3} \pm 2{,}22\!\times\!10^{-3}$ | $4{,}12\!\times\!10^{-3} \pm 2{,}06\!\times\!10^{-3}$ | 96,7 | 100,0 | 0,0042 | 0,60 |
| Rastrigin (10D) | $6{,}54 \pm 1{,}95$ | $3{,}70 \pm 1{,}72$ | 3,3 | 26,7 | $<10^{-4}$ | 0,94 |
| Rosenbrock (10D) | $8{,}71 \pm 0{,}59$ | $9{,}18 \pm 1{,}64$ | 96,7 | 86,7 | 0,0917 | −0,35 |
| Ackley (10D) | $1{,}13\!\times\!10^{-1} \pm 3{,}72\!\times\!10^{-2}$ | $3{,}44\!\times\!10^{-2} \pm 9{,}58\!\times\!10^{-3}$ | 40,0 | 100,0 | $<10^{-4}$ | 1,00 |
| Rastrigin (30D) | $1{,}01\!\times\!10^{2} \pm 1{,}46\!\times\!10^{1}$ | $4{,}11\!\times\!10^{1} \pm 9{,}70\!\times\!10^{0}$ | 0,0 | 90,0 | $<10^{-4}$ | 1,00 |
| KP-100-NonCorr | $7{,}03 \pm 3{,}58$ | $6{,}13 \pm 3{,}79$ | 20,0 | 33,3 | 0,3727 | 0,19 |
| KP-200-FaibleCorr | $5{,}33 \pm 3{,}22$ | $4{,}47 \pm 3{,}59$ | 56,7 | 76,7 | 0,3312 | 0,21 |
| TSP-25-Uniforme | $538{,}97 \pm 28{,}04$ | $529{,}79 \pm 30{,}96$ | 56,7 | 76,7 | 0,1880 | 0,28 |
| TSP-40-Groupé | $537{,}83 \pm 41{,}41$ | $539{,}70 \pm 34{,}44$ | 56,7 | 60,0 | 0,8050 | −0,05 |

**À retenir.** Le gain est net et statistiquement significatif sur les
paysages multimodaux (Rastrigin 10D/30D, Ackley), nul sur Rosenbrock
(difficulté géométrique) et sur le TSP (opérateurs de permutation limitants),
marginal sur le sac à dos (réparation gloutonne qui écrase l'espace de
recherche). L'hybride n'est jamais le meilleur sur une instance donnée —
sur Sphere, l'exploitation pure le devance de deux ordres de grandeur — mais
c'est le seul à rester compétitif sur les quatre problèmes continus. Le
surcoût est de 1–2 % du temps (6–8 % sur le TSP).

## 4. Figures

Toutes les figures sont produites par `code/make_plots.py` à partir de
`code/results/all_results.npz` (30 exécutions, moyenne ± 1 écart-type).

### 4.1 Courbes de convergence — problèmes continus 10D

![Courbes de convergence sur les problèmes continus 10D](figures/conv_continuous.png)

GA de base (bleu) contre GA hybride (rouge). Sur Sphere et Ackley l'hybride
atteint un plateau plus bas et plus stable ; sur Rastrigin le GA de base
plafonne vers 6,5 (convergence prématurée) quand l'hybride continue jusqu'à
3,7 ; sur Rosenbrock les courbes se confondent. Échelle logarithmique pour
Sphere, Rosenbrock et Ackley.

### 4.2 Courbes de convergence — Rastrigin 30D, sac à dos et TSP

![Courbes de convergence sur Rastrigin 30D, le sac à dos et le TSP](figures/conv_30d_comb.png)

L'écart se creuse avec la dimension sur Rastrigin 30D (101 → 41). Sur le TSP,
la ligne pointillée est la référence 2-opt : les deux algorithmes restent
loin de cette borne, ce qui confirme que le goulot d'étranglement est la
puissance des opérateurs de permutation.

### 4.3 Évolution des proportions de stratégies

![Évolution moyenne des proportions de stratégies p1, p2, p3](figures/strategy_evolution.png)

Proportions moyennes des trois stratégies au fil des générations (30
exécutions), ligne pointillée = plancher $p_{\min} = 0{,}05$. Sur Sphere
l'exploitation monte à 0,39, sur Ackley à 0,50 (les petites mutations sont
immédiatement rentables) ; sur Rosenbrock les proportions restent proches de
l'uniforme (0,28 / 0,37 / 0,35), ce qui explique l'absence de gain ; sur
Rastrigin 30D, $p_3$ atteint 0,59.

### 4.4 Comparaison aux stratégies fixes

![Fitness finale des stratégies fixes et du GA hybride](figures/fixed_vs_hybrid.png)

Fitness finale (moyenne ± écart-type, 30 exécutions) des GA à stratégie fixe
$s_1$, $s_2$, $s_3$ et du GA hybride sur les 4 problèmes continus 10D.
$s_1$ (mutation trop forte) est très mauvaise partout ; $s_3$ écrase l'hybride
sur Sphere, mais l'hybride domine sur Rastrigin et Ackley. Cette figure
isole l'apport de l'**adaptation** de celui d'un bon réglage fixe.

### 4.5 Sensibilité à α et p_min

![Analyse de sensibilité aux paramètres alpha et p_min](figures/sensitivity_alpha_pmin.png)

Fitness finale en fonction du taux d'apprentissage $\alpha$ et du plancher de
diversité $p_{\min}$ (30 exécutions), et trajectoires correspondantes de
$p_1(t)$ sur Rastrigin 10D. $\alpha$ trop faible Adaptation trop lente
(proportions figées à $1/K$) ; $\alpha$ trop élevé, mise à jour brutale. Le
réglage $\alpha = 0{,}3$, $p_{\min} = 0{,}05$ retenu est un compromis prudent,
et aucune valeur unique ne convient à tous les paysages.

## 5. Reproduire les résultats

```bash
cd code

# 1. Démonstration rapide (quelques secondes)
python3 main.py

# 2. Expériences complètes : 30 exécutions par configuration (~20 min, 1 cœur)
python3 run_experiments.py

# 3. Figures et tableaux à partir des résultats sauvegardés
python3 make_plots.py      # -> ../figures/*.png
python3 make_tables.py     # -> results/tab_*.tex

# 4. Vérification statique du rapport (sans compilateur TeX)
python3 check_report.py
```

Reconstruire uniquement `summary.json` depuis les historiques sauvegardés
(après une exécution interrompue) :

```bash
python3 rebuild_results.py
```

Compilation du rapport (nécessite LaTeX + `graphicx`, `babel` français) :

```bash
tectonic -X compile main.tex      # ou pdflatex main.tex
```

## 6. Vérifications

| Vérification | Commande | Résultat |
| --- | --- | --- |
| Rapport LaTeX cohérent (labels, références, environnements) | `python3 code/check_report.py` | ✅ valide — 13 labels, 13 références, 3 bibliographies |
| Compilation du rapport | `tectonic -X compile main.tex` | ✅ 27 pages A4, 5 figures et 8 tableaux inclus |
| Régénération des tableaux depuis les données brutes | `python3 code/make_tables.py` | ✅ `results/tab_*.tex` réécrits à l'identique |
| Régénération des figures depuis les données brutes | `python3 code/make_plots.py` | ✅ `figures/*.png` réécrits à l'identique |
| Démonstration rapide (benchmark table) | `python3 code/main.py` | ✅ Sphere et Rastrigin, fitness et proportions finales |
| Reproductibilité | `python3 code/run_experiments.py` | ✅ 30 exécutions appariées, graines `0..29` (déterministe) |

## 7. Structure du dépôt

```
.
├── main.tex                 # rapport complet (LaTeX)
├── main.pdf                 # rapport compilé
├── figures/                 # figures PNG (300 dpi) utilisées par le rapport
├── usthb_logo.jpg           # logo de l'université (page de garde)
└── code/
    ├── ga.py                # GA de base et GA hybride (problèmes continus)
    ├── ga_combinatorial.py  # opérateurs sac à dos / TSP, stratégies fixes, 2-opt
    ├── benchmarks.py        # Sphere, Rastrigin, Rosenbrock, Ackley, instances KP
    ├── problems.py          # démo Sphere / Rastrigin
    ├── main.py              # démonstration rapide
    ├── run_experiments.py   # protocole complet (30 exécutions, parties E et F)
    ├── rebuild_results.py   # reconstruction de summary.json depuis le .npz
    ├── stats_utils.py       # Wilcoxon apparié, taille d'effet, indicateurs
    ├── make_plots.py        # figures
    ├── make_tables.py       # tableaux LaTeX
    ├── check_report.py      # vérification statique de main.tex
    └── results/             # all_results.npz, summary.json, tab_*.tex
```

## 8. Répartition du travail

| Partie du rapport | Chapitres | Responsable |
| --- | --- | --- |
| A — État de l'art | 1. État de l'art | Étudiant 1 — Recherche |
| B — Modélisation mathématique | 2. Modélisation | Étudiant 2 — Mathématiques |
| C — Implémentation | 3. Implémentation | Étudiant 3 — Développement |
| D — Protocole et problèmes de test | 4. Expérimentation (§4.1–4.3) | Étudiant 4 — Expérimentation |
| E — Résultats expérimentaux | 4. Expérimentation (§4.4–4.5) | Étudiant 4 — Expérimentation |
| F — Analyse et conclusion | 5. Analyse et discussion | Étudiant 4 — Expérimentation |

Étudiant 4 — Expérimentation et analyse : choix et préparation des problèmes
de test, 30 exécutions indépendantes appariées, comparaison GA de base / GA
hybride, moyennes, écarts-types, taux de succès, tests de Wilcoxon,
graphiques de convergence, analyse des résultats et conclusions (parties E
et F).

## 9. Limites connues

- Les instances de sac à dos et de TSP sont **générées localement** (graines
  fixées) et non extraites de TSPLIB / OR-Library : reproductibilité totale,
  mais comparaison indirecte avec la littérature.
- La référence 2-opt multi-départ est une **borne supérieure**, pas l'optimum :
  les écarts relatifs au TSP sont donc optimistes.
- Les tolérances de succès $\tau$ sont fixées *a priori* et conditionnent le
  taux de succès ; le test de Wilcoxon, indépendant de tout seuil, reste
  l'élément principal de la comparaison.
- 9 tests de Wilcoxon sont réalisés : une correction de Bonferroni porterait
  le seuil à $0{,}05/9 \approx 0{,}0056$.
- Un seul jeu de stratégies est étudié ; la sensibilité n'est couverte que
  pour $\alpha$ et $p_{\min}$.

## 10. Références

- Li, J., & Li, L. (2020). *A Hybrid Genetic Algorithm Based on Information
  Entropy and Game Theory*. IEEE Access, 8, 36602–36611.
- Pereira, R. L., Souza, D. L., Mollinetti, M. A. F., Serra Neto, M. T. R.,
  Yasojima, E. K. T., Teixeira, O. N., & de Oliveira, R. C. L. (2020). *Game
  Theory and Social Interaction for Selection and Crossover Pressure Control
  in Genetic Algorithms*. IEEE Access, 8, 144839–144865.
- Chen, S., Chen, C., Liu, J., Wang, X., Xu, Z., Liu, Y., Liang, H., Zhang, L.,
  & Liu, Y. (2026). *Adaptive Bitterling Fish Optimization with Evolutionary
  Game Theory*. Symmetry, 18(7), 1240.
