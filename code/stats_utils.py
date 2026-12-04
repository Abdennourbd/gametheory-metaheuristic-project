"""Outils statistiques et métriques pour l'analyse expérimentale (Partie E/F)."""
import math
import numpy as np


def _normal_cdf(z):
    """Fonction de répartition de la loi normale standard N(0,1)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _exact_wilcoxon_two_sided(n, w_stat):
    """p-value exacte bilatérale par programmation dynamique (cas sans ex-aequo, n <= 25)."""
    max_sum = n * (n + 1) // 2
    dp = np.zeros(max_sum + 1, dtype=np.float64)
    dp[0] = 1.0
    for rank in range(1, n + 1):
        dp[rank:] += dp[:-rank]
    total = 2.0 ** n
    w_int = int(round(w_stat))
    tail = float(dp[:w_int + 1].sum()) / total
    return min(1.0, 2.0 * tail)


def wilcoxon_signed_rank(x, y, alpha=0.05):
    """Test des rangs signés de Wilcoxon apparié (bilatéral).

    Convention : d = x - y (pour minimisation, d < 0 signifie x meilleur que y).
    Retourne un dictionnaire avec :
      - n_eff : nombre de paires non nulles
      - W_plus, W_minus, W : sommes des rangs positifs/négatifs et min(W+, W-)
      - p_value : p-value bilatérale (exacte si n_eff <= 25 sans ex-aequo, sinon normale avec correction de continuité et d'ex-aequo)
      - significant : booléen (p_value < alpha)
      - r_rb : corrélation rang-bisériale (taille d'effet dans [-1, 1])
      - wins_x, ties, wins_y : comptages sur les paires brutes
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")

    diff = x - y
    wins_x = int(np.sum(diff < -1e-15))
    wins_y = int(np.sum(diff > 1e-15))
    ties_zero = int(diff.size - wins_x - wins_y)

    nz = diff[np.abs(diff) > 1e-15]
    n_eff = int(nz.size)
    if n_eff == 0:
        return {
            "n_eff": 0,
            "W_plus": 0.0,
            "W_minus": 0.0,
            "W": 0.0,
            "p_value": 1.0,
            "significant": False,
            "r_rb": 0.0,
            "wins_x": wins_x,
            "ties": ties_zero,
            "wins_y": wins_y,
        }

    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz, kind="mergesort")
    sorted_abs = abs_nz[order]

    # Attribution des rangs moyens en cas d'ex-aequo
    ranks = np.empty(n_eff, dtype=float)
    tie_counts = []
    i = 0
    while i < n_eff:
        j = i + 1
        while j < n_eff and np.isclose(sorted_abs[j], sorted_abs[i], rtol=0.0, atol=1e-15):
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        if j - i > 1:
            tie_counts.append(j - i)
        i = j

    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    w_stat = min(w_plus, w_minus)
    total_rank = 0.5 * n_eff * (n_eff + 1)
    r_rb = (w_minus - w_plus) / total_rank  # > 0 => x (hybride) meilleur (valeurs plus petites)

    if n_eff <= 25 and not tie_counts:
        p_val = _exact_wilcoxon_two_sided(n_eff, w_stat)
    else:
        mean_w = n_eff * (n_eff + 1) / 4.0
        tie_corr = sum(t ** 3 - t for t in tie_counts) / 48.0
        var_w = n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24.0 - tie_corr
        if var_w <= 0:
            p_val = 1.0
        else:
            se = math.sqrt(var_w)
            # Correction de continuité de 0.5 vers la moyenne
            z = (abs(w_stat - mean_w) - 0.5) / se
            z = max(0.0, z)
            p_val = min(1.0, 2.0 * (1.0 - _normal_cdf(z)))

    return {
        "n_eff": n_eff,
        "W_plus": w_plus,
        "W_minus": w_minus,
        "W": w_stat,
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
        "r_rb": float(r_rb),
        "wins_x": wins_x,
        "ties": ties_zero,
        "wins_y": wins_y,
    }


def summarize_runs(histories, target_tol, opt_value=0.0):
    """Calcule les métriques expérimentales sur un tableau (n_runs, T+1)."""
    histories = np.asarray(histories, dtype=float)
    finals = histories[:, -1]
    gaps = finals - opt_value
    T = histories.shape[1] - 1

    # Génération d'atteinte du seuil de succès (T+1 si non atteint)
    reached = (histories - opt_value) <= target_tol
    conv_gens = []
    for row in reached:
        hits = np.where(row)[0]
        conv_gens.append(int(hits[0]) if hits.size > 0 else T)

    # Génération à 95% de l'amélioration relative (indépendant du seuil)
    gen_95 = []
    for row in histories:
        f0, fend = row[0], row[-1]
        if f0 - fend <= 1e-15:
            gen_95.append(0)
        else:
            thresh = f0 - 0.95 * (f0 - fend)
            hits = np.where(row <= thresh)[0]
            gen_95.append(int(hits[0]) if hits.size > 0 else T)

    return {
        "best": float(np.min(finals)),
        "median": float(np.median(finals)),
        "mean": float(np.mean(finals)),
        "std": float(np.std(finals, ddof=1)),
        "iqr": float(np.percentile(finals, 75) - np.percentile(finals, 25)),
        "success_rate": float(100.0 * np.mean(gaps <= target_tol)),
        "conv_gen_tol": float(np.mean(conv_gens)),
        "conv_gen_95": float(np.mean(gen_95)),
    }
