"""Compare le GA de base et le GA hybride sur sphere et rastrigin."""
from problems import PROBLEMS
from ga import run

for name, (f, lb, ub) in PROBLEMS.items():
    _, base, _ = run(f, lb, ub, hybrid=False, seed=1)
    _, hyb, p = run(f, lb, ub, hybrid=True, seed=1)
    print(f"{name:10s} base: {base[-1]:.4e}   hybride: {hyb[-1]:.4e}   "
          f"p final (s1,s2,s3): {p[-1].round(3)}")
