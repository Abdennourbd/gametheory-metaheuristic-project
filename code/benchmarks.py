"""Problèmes de test supplémentaires pour l'expérimentation (Partie E).

Famille 1 : Fonctions continues (Sphere, Rastrigin, Rosenbrock, Ackley).
Famille 2 : Optimisation combinatoire — Sac à dos 0-1 (Knapsack) avec
optimum exact calculé par programmation dynamique.
"""
import numpy as np
from problems import sphere, rastrigin


def rosenbrock(x):
    """Fonction de Rosenbrock (non séparable, vallée étroite). Optimum f(1,...,1) = 0."""
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def ackley(x):
    """Fonction d'Ackley (multimodale non séparable). Optimum f(0) = 0."""
    d = len(x)
    s1 = np.sum(x ** 2)
    s2 = np.sum(np.cos(2.0 * np.pi * x))
    return float(-20.0 * np.exp(-0.2 * np.sqrt(s1 / d)) - np.exp(s2 / d) + 20.0 + np.e)


CONTINUOUS_PROBLEMS = {
    "Sphere": (sphere, -5.12, 5.12, 10, 1e-2),
    "Rastrigin": (rastrigin, -5.12, 5.12, 10, 1.0),
    "Rosenbrock": (rosenbrock, -5.12, 5.12, 10, 10.0),
    "Ackley": (ackley, -5.12, 5.12, 10, 1e-1),
    "Rastrigin_30D": (rastrigin, -5.12, 5.12, 30, 15.0),
}


def solve_knapsack_dp(weights, values, capacity):
    """Résout exactement le sac à dos 0-1 par programmation dynamique."""
    dp = np.zeros(capacity + 1, dtype=np.int64)
    for w, v in zip(weights, values):
        if w <= capacity:
            dp[w:] = np.maximum(dp[w:], dp[:-w] + v)
    return int(dp[capacity])


def generate_knapsack_instance(n, kind="uncorrelated", seed=42):
    """Génère une instance reproductible de sac à dos 0-1 et son optimum exact."""
    rng = np.random.default_rng(seed)
    if kind == "uncorrelated":
        weights = rng.integers(1, 51, size=n)
        values = rng.integers(1, 101, size=n)
    elif kind == "weakly_correlated":
        weights = rng.integers(1, 101, size=n)
        noise = rng.integers(-10, 11, size=n)
        values = np.maximum(1, weights + noise)
    elif kind == "strongly_correlated":
        weights = rng.integers(1, 101, size=n)
        values = weights + 10
    else:
        raise ValueError(f"Unknown knapsack kind: {kind}")

    capacity = int(0.5 * np.sum(weights))
    opt_value = solve_knapsack_dp(weights, values, capacity)
    return {
        "name": f"KP-{n}-{kind}",
        "n": n,
        "weights": weights,
        "values": values,
        "capacity": capacity,
        "opt_value": opt_value,
    }


def get_knapsack_instances():
    """Retourne les 3 instances de sac à dos 0-1 retenues."""
    return {
        "KP-30-NonCorr": generate_knapsack_instance(30, "uncorrelated", seed=101),
        "KP-50-FaibleCorr": generate_knapsack_instance(50, "weakly_correlated", seed=202),
        "KP-50-ForteCorr": generate_knapsack_instance(50, "strongly_correlated", seed=303),
    }
