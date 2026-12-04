"""GA de base et GA hybride (théorie des jeux évolutive), minimisation.

Une stratégie = (p_c, p_m, delta), delta étant l'écart-type de la
mutation exprimé en fraction de l'étendue du domaine.
"""
import numpy as np

STRATEGIES = [
    (0.9, 0.30, 0.50),  # s1 : exploration
    (0.8, 0.10, 0.10),  # s2 : équilibre (paramètres du GA de base)
    (0.7, 0.02, 0.01),  # s3 : exploitation
]


def tournament(fit, rng, k=2):
    """Indice du gagnant d'un tournoi de taille k."""
    idx = rng.integers(len(fit), size=k)
    return idx[np.argmin(fit[idx])]


def make_child(p1, p2, strat, lb, ub, rng):
    """Croisement arithmétique puis mutation gaussienne."""
    pc, pm, delta = strat
    if rng.random() < pc:
        a = rng.random(p1.size)
        child = a * p1 + (1 - a) * p2
    else:
        child = p1.copy()
    mask = rng.random(p1.size) < pm
    child[mask] += rng.normal(0, delta * (ub - lb), mask.sum())
    return np.clip(child, lb, ub)


def run(f, lb, ub, dim=10, N=50, T=200, hybrid=True,
        alpha=0.3, p_min=0.05, eps=1e-3, eta=1e-12, seed=None):
    """Lance le GA. Retourne (meilleur x, historique best f, historique p).

    hybrid=False : GA de base, toujours la stratégie s2.
    hybrid=True  : chaque individu tire sa stratégie selon p (réplicateur).
    """
    rng = np.random.default_rng(seed)
    K = len(STRATEGIES)
    pop = rng.uniform(lb, ub, (N, dim))
    fit = np.array([f(x) for x in pop])
    p = np.full(K, 1 / K)            # proportions des stratégies
    u = np.full(K, 1 + eps)          # derniers gains connus
    best_hist, p_hist = [fit.min()], [p.copy()]

    for t in range(T):
        # 1) chaque joueur choisit une stratégie
        s = rng.choice(K, size=N, p=p) if hybrid else np.full(N, 1)
        children = np.empty_like(pop)
        child_fit = np.empty(N)
        gain = np.zeros(N)
        for k in range(N):
            # 2) il produit un descendant avec les paramètres de sa stratégie
            i, j = tournament(fit, rng), tournament(fit, rng)
            children[k] = make_child(pop[i], pop[j], STRATEGIES[s[k]], lb, ub, rng)
            child_fit[k] = f(children[k])
            gain[k] = max(0.0, min(fit[i], fit[j]) - child_fit[k])  # Delta_k

        if hybrid:
            # 3) gains des stratégies
            span = fit.max() - fit.min() + eta
            for i in range(K):
                used = s == i
                if used.any():          # sinon : on garde u_i précédent
                    u[i] = eps + min(1.0, gain[used].mean() / span)
            # 4) réplicateur lissé + plancher de diversité
            u_bar = np.dot(p, u)
            p_tilde = p * (1 + alpha * (u / u_bar - 1))
            p = p_min + (1 - K * p_min) * p_tilde

        # 5) nouvelle population avec élitisme (le meilleur remplace le pire)
        best = np.argmin(fit)
        worst = np.argmax(child_fit)
        children[worst], child_fit[worst] = pop[best], fit[best]
        pop, fit = children, child_fit
        best_hist.append(fit.min())
        p_hist.append(p.copy())

    return pop[np.argmin(fit)], np.array(best_hist), np.array(p_hist)
