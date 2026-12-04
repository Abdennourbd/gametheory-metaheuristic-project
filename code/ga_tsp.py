"""GA de base et GA hybride (théorie des jeux évolutive) pour le TSP euclidien."""
import numpy as np
from ga import tournament

# Stratégies combinatoires TSP : (p_c, p_m, delta_ops)
# delta_ops = nombre de perturbations (2-opt / inversion ou swap) appliquées
TSP_STRATEGIES = [
    (0.9, 0.80, 4),  # s1 : exploration
    (0.8, 0.40, 2),  # s2 : équilibre (GA de base)
    (0.7, 0.15, 1),  # s3 : exploitation
]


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
    """Longueur totale d'un cycle hamiltonien."""
    return float(dist[tour, np.roll(tour, -1)].sum())


def order_crossover(p1, p2, rng):
    """Croisement OX (Order Crossover) pour permutations."""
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


def make_child_tsp(p1, p2, strat, rng):
    """OX crossover puis delta inversions/swaps avec probabilité p_m."""
    pc, pm, delta = strat
    n = p1.size
    if rng.random() < pc:
        child = order_crossover(p1, p2, rng)
    else:
        child = p1.copy()

    if rng.random() < pm:
        for _ in range(delta):
            i, j = sorted(rng.choice(n, size=2, replace=False))
            # Inversion (2-opt move) : préserve bien les sous-chemins tout en explorant selon delta
            child[i:j + 1] = child[i:j + 1][::-1]
    return child


def run_tsp(instance, N=50, T=200, hybrid=True,
            alpha=0.3, p_min=0.05, eps=1e-3, eta=1e-12, seed=None):
    """Lance le GA sur une instance TSP. Retourne (meilleur tour, hist best, hist p)."""
    rng = np.random.default_rng(seed)
    n = instance["n"]
    dist = instance["dist"]

    K = len(TSP_STRATEGIES)
    pop = np.array([rng.permutation(n) for _ in range(N)])
    fit = np.array([tour_length(t, dist) for t in pop], dtype=float)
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
            children[k] = make_child_tsp(pop[i], pop[j], TSP_STRATEGIES[s[k]], rng)
            child_fit[k] = tour_length(children[k], dist)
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
