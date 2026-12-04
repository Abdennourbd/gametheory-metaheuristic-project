"""GA de base et GA hybride (théorie des jeux évolutive) pour le sac à dos 0-1.

Utilise exactement la même dynamique du réplicateur que ga.py, avec
des opérateurs combinatoires (croisement uniforme et mutation de delta bits).
"""
import numpy as np
from ga import tournament

# Stratégies combinatoires : (p_c, p_m, delta_bits)
# Ordre respecté : p_m^(1) > p_m^(2) > p_m^(3) et delta_1 > delta_2 > delta_3
KP_STRATEGIES = [
    (0.9, 0.80, 5),  # s1 : exploration
    (0.8, 0.40, 2),  # s2 : équilibre (GA de base)
    (0.7, 0.15, 1),  # s3 : exploitation
]


def repair_knapsack(x, weights, ratios_order, capacity):
    """Répare une solution binaire dépassant la capacité en retirant les pires ratios v/w."""
    total_w = int(np.dot(x, weights))
    if total_w <= capacity:
        return x
    y = x.copy()
    for idx in ratios_order:
        if total_w <= capacity:
            break
        if y[idx] == 1:
            y[idx] = 0
            total_w -= int(weights[idx])
    return y


def make_child_kp(p1, p2, strat, weights, ratios_order, capacity, rng):
    """Croisement uniforme puis mutation de delta bits (avec probabilité p_m), puis réparation."""
    pc, pm, delta = strat
    n = p1.size
    if rng.random() < pc:
        mask = rng.random(n) < 0.5
        child = np.where(mask, p1, p2)
    else:
        child = p1.copy()

    if rng.random() < pm:
        flip_idx = rng.choice(n, size=min(delta, n), replace=False)
        child[flip_idx] = 1 - child[flip_idx]

    return repair_knapsack(child, weights, ratios_order, capacity)


def run_knapsack(instance, N=50, T=200, hybrid=True,
                 alpha=0.3, p_min=0.05, eps=1e-3, eta=1e-12, seed=None):
    """Lance le GA sur une instance de sac à dos 0-1.

    Minimise l'écart à l'optimum : f(x) = V* - valeur(x) >= 0.
    Retourne (meilleur x, historique best gap, historique p).
    """
    rng = np.random.default_rng(seed)
    n = instance["n"]
    weights = instance["weights"]
    values = instance["values"]
    capacity = instance["capacity"]
    opt_value = instance["opt_value"]
    ratios_order = np.argsort(values / weights)  # ordre croissant du ratio v/w

    def eval_gap(x):
        return float(opt_value - int(np.dot(x, values)))

    K = len(KP_STRATEGIES)
    pop = np.empty((N, n), dtype=np.int8)
    for k in range(N):
        raw = (rng.random(n) < 0.5).astype(np.int8)
        pop[k] = repair_knapsack(raw, weights, ratios_order, capacity)

    fit = np.array([eval_gap(x) for x in pop], dtype=float)
    p = np.full(K, 1.0 / K)
    u = np.full(K, 1.0 + eps)
    best_hist, p_hist = [fit.min()], [p.copy()]

    for t in range(T):
        s = rng.choice(K, size=N, p=p) if hybrid else np.full(N, 1)
        children = np.empty_like(pop)
        child_fit = np.empty(N, dtype=float)
        gain = np.zeros(N, dtype=float)

        for k in range(N):
            i, j = tournament(fit, rng), tournament(fit, rng)
            children[k] = make_child_kp(
                pop[i], pop[j], KP_STRATEGIES[s[k]],
                weights, ratios_order, capacity, rng
            )
            child_fit[k] = eval_gap(children[k])
            gain[k] = max(0.0, min(fit[i], fit[j]) - child_fit[k])

        if hybrid:
            span = fit.max() - fit.min() + eta
            for i in range(K):
                used = s == i
                if used.any():
                    u[i] = eps + min(1.0, gain[used].mean() / span)
            u_bar = np.dot(p, u)
            p_tilde = p * (1.0 + alpha * (u / u_bar - 1.0))
            p = p_min + (1.0 - K * p_min) * p_tilde

        best = np.argmin(fit)
        worst = np.argmax(child_fit)
        children[worst], child_fit[worst] = pop[best], fit[best]
        pop, fit = children, child_fit
        best_hist.append(fit.min())
        p_hist.append(p.copy())

    return pop[np.argmin(fit)], np.array(best_hist), np.array(p_hist)
