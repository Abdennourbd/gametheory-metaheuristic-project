"""Fonctions de test (minimisation). Optimum global : f(0) = 0."""
import numpy as np


def sphere(x):
    return float(np.sum(x ** 2))


def rastrigin(x):
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


# nom -> (fonction, borne inf, borne sup)
PROBLEMS = {
    "sphere": (sphere, -5.12, 5.12),
    "rastrigin": (rastrigin, -5.12, 5.12),
}
