"""Extension combinatoire du GA (Sac à dos 0-1 et TSP euclidien) + stratégies fixes.

Réutilise exactement la même dynamique du réplicateur que ga.py (Partie B),
sans dupliquer la logique de mise à jour des proportions ni le code de ga.py.
"""
import numpy as np
from ga import STRATEGIES, tournament, make_child

# Stratégies combinatoires : (p_c, p_m, delta_ops)
# Ordre respecté : p_m^(1) > p_m^(2) > p_m^(3) et delta_1 > delta_2 > delta_3
KP_STRATEGIES = [
    (0.9, 0.80, 5),  # s1 : exploration
    (0.8, 0.40, 2),  # s2 : équilibre (GA de base)
    (0.7, 0.15, 1),  # s3 : exploitation
]

TSP_STRATEGIES = [
    (0.9, 0.80, 4),  # s1 : exploration (4 inversions 2-opt)
    (0.8, 0.40, 2),  # s2 : équilibre (2 inversions 2-opt, GA de base)
    (0.7, 0.15, 1),  # s3 : exploitation (1 inversion 2-opt)
]


def replicator_step(p, u, gain, s, fit, alpha, p_min, eps, eta):
    """Met à jour les gains u et les proportions p selon la dynamique du réplicateur."""
    K = len(p)
    span = fit.max() - fit.min() + eta
    for i in range(K):
        used = s == i
        if used.any():
            u[i] = eps + min(1.0, float(gain[used].mean()) / span)
    u_bar = float(np.dot(p, u))
    p_tilde = p * (1.0 + alpha * (u / u_bar - 1.0))
    return p_min + (1.0 - K * p_min) * p_tilde


def _run_ga_loop(init_pop, eval_pop, make_offspring, strategies,
                 N=50, T=200, strategy_mode="hybrid",
                 alpha=0.3, p_min=0.05, eps=1e-3, eta=1e-12, seed=None):
    """Boucle générique de GA (de base, stratégie fixe, ou hybride EGT)."""
    rng = np.random.default_rng(seed)
    K = len(strategies)
    hybrid = (strategy_mode == "hybrid")
    fixed_idx = 1 if strategy_mode == "base" else strategy_mode

    pop = init_pop(N, rng)
    fit = eval_pop(pop)
    p = np.full(K, 1.0 / K)
    u = np.full(K, 1.0 + eps)
    best_hist, p_hist = [float(fit.min())], [p.copy()]
    u_hist = [u.copy()]

    for _ in range(T):
        s = rng.choice(K, size=N, p=p) if hybrid else np.full(N, fixed_idx)
        children = np.empty_like(pop)
        child_fit = np.empty(N, dtype=float)
        gain = np.zeros(N, dtype=float)

        for k in range(N):
            i, j = tournament(fit, rng), tournament(fit, rng)
            children[k] = make_offspring(pop[i], pop[j], strategies[s[k]], rng)
            child_fit[k] = eval_pop(children[k:k + 1])[0]
            gain[k] = max(0.0, float(min(fit[i], fit[j]) - child_fit[k]))

        if hybrid:
            p = replicator_step(p, u, gain, s, fit, alpha, p_min, eps, eta)

        best = int(np.argmin(fit))
        worst = int(np.argmax(child_fit))
        children[worst], child_fit[worst] = pop[best].copy(), fit[best]
        pop, fit = children, child_fit
        best_hist.append(float(fit.min()))
        p_hist.append(p.copy())
        u_hist.append(u.copy())

    return pop[int(np.argmin(fit))], np.array(best_hist), np.array(p_hist), np.array(u_hist)


def run_continuous_fixed(f, lb, ub, strat_idx=1, dim=10, N=50, T=200, seed=None):
    """Exécute le GA continu avec une stratégie fixe (0=s1, 1=s2, 2=s3)."""
    def init_pop(n_ind, rng):
        return rng.uniform(lb, ub, (n_ind, dim))

    def eval_pop(pop):
        return np.array([f(x) for x in pop], dtype=float)

    def make_off(p1, p2, strat, rng):
        return make_child(p1, p2, strat, lb, ub, rng)

    best_x, best_h, p_h, _ = _run_ga_loop(
        init_pop, eval_pop, make_off, STRATEGIES,
        N=N, T=T, strategy_mode=strat_idx, seed=seed
    )
    return best_x, best_h, p_h


# ---------------- Sac à dos 0-1 ---------------- #

def _repair_knapsack(x, weights, ratios_order, capacity):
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


def run_knapsack(instance, N=50, T=200, hybrid=True, strategy_mode=None,
                 alpha=0.3, p_min=0.05, eps=1e-3, eta=1e-12, seed=None):
    """Lance le GA sur le sac à dos 0-1 (minimise l'écart V* - valeur(x))."""
    if strategy_mode is None:
        strategy_mode = "hybrid" if hybrid else "base"

    n = instance["n"]
    weights = instance["weights"]
    values = instance["values"]
    capacity = instance["capacity"]
    opt_value = instance["opt_value"]
    ratios_order = np.argsort(values / weights)

    def init_pop(n_ind, rng):
        pop = np.empty((n_ind, n), dtype=np.int8)
        for k in range(n_ind):
            raw = (rng.random(n) < 0.5).astype(np.int8)
            pop[k] = _repair_knapsack(raw, weights, ratios_order, capacity)
        return pop

    def eval_pop(pop):
        return (opt_value - pop @ values).astype(float)

    def make_off(p1, p2, strat, rng):
        pc, pm, delta = strat
        if rng.random() < pc:
            mask = rng.random(n) < 0.5
            child = np.where(mask, p1, p2)
        else:
            child = p1.copy()
        if rng.random() < pm:
            flip_idx = rng.choice(n, size=min(delta, n), replace=False)
            child[flip_idx] = 1 - child[flip_idx]
        return _repair_knapsack(child, weights, ratios_order, capacity)

    best_x, best_h, p_h, _ = _run_ga_loop(
        init_pop, eval_pop, make_off, KP_STRATEGIES,
        N=N, T=T, strategy_mode=strategy_mode,
        alpha=alpha, p_min=p_min, eps=eps, eta=eta, seed=seed
    )
    return best_x, best_h, p_h


# ---------------- TSP euclidien ---------------- #

def generate_tsp_instance(n, kind="uniform", seed=42):
    """Génère une instance euclidienne reproductible de TSP à n villes."""
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        coords = rng.uniform(0.0, 100.0, size=(n, 2))
    elif kind == "clustered":
        n_clusters = 4
        centers = rng.uniform(15.0, 85.0, size=(n_clusters, 2))
        coords = np.empty((n, 2))
        for i in range(n):
            c = centers[i % n_clusters]
            coords[i] = np.clip(c + rng.normal(0.0, 7.0, size=2), 0.0, 100.0)
    else:
        raise ValueError(f"Unknown TSP kind: {kind}")

    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    return {"name": f"TSP-{n}-{kind}", "n": n, "coords": coords, "dist": dist}


def tour_length(tour, dist):
    return float(dist[tour, np.roll(tour, -1)].sum())


def compute_tsp_2opt_ref(instance, n_restarts=100, seed=0):
    """Calcule une borne supérieure de référence par recherche locale 2-opt multi-départ."""
    rng = np.random.default_rng(seed)
    dist = instance["dist"]
    n = instance["n"]
    best_len = float("inf")
    for _ in range(n_restarts):
        tour = rng.permutation(n)
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[(i + 1) % n]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    delta = (dist[a, c] + dist[b, d]) - (dist[a, b] + dist[c, d])
                    if delta < -1e-9:
                        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                        improved = True
                        break
                if improved:
                    break
        L = tour_length(tour, dist)
        if L < best_len:
            best_len = L
    return best_len


def _order_crossover(p1, p2, rng):
    n = p1.size
    a, b = sorted(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=p1.dtype)
    child[a:b + 1] = p1[a:b + 1]
    in_seg = set(child[a:b + 1].tolist())
    pos = (b + 1) % n
    for idx in range(n):
        gene = int(p2[(b + 1 + idx) % n])
        if gene not in in_seg:
            child[pos] = gene
            pos = (pos + 1) % n
    return child


def run_tsp(instance, N=50, T=300, hybrid=True, strategy_mode=None,
            alpha=0.3, p_min=0.05, eps=1e-3, eta=1e-12, seed=None):
    """Lance le GA sur une instance de TSP euclidien."""
    if strategy_mode is None:
        strategy_mode = "hybrid" if hybrid else "base"

    n = instance["n"]
    dist = instance["dist"]

    def init_pop(n_ind, rng):
        return np.array([rng.permutation(n) for _ in range(n_ind)], dtype=np.int32)

    def eval_pop(pop):
        return np.array([tour_length(t, dist) for t in pop], dtype=float)

    def make_off(p1, p2, strat, rng):
        pc, pm, delta = strat
        child = _order_crossover(p1, p2, rng) if rng.random() < pc else p1.copy()
        if rng.random() < pm:
            for _ in range(delta):
                i, j = sorted(rng.choice(n, size=2, replace=False))
                child[i:j + 1] = child[i:j + 1][::-1]
        return child

    best_x, best_h, p_h, _ = _run_ga_loop(
        init_pop, eval_pop, make_off, TSP_STRATEGIES,
        N=N, T=T, strategy_mode=strategy_mode,
        alpha=alpha, p_min=p_min, eps=eps, eta=eta, seed=seed
    )
    return best_x, best_h, p_h
