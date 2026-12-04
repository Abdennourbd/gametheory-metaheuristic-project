"""Reconstruit results/summary.json à partir des historiques sauvegardés.

Le fichier results/all_results.npz contient les 30 historiques de fitness et
de proportions pour chaque instance (comparaison principale) ainsi que les
tableaux de l'étude de sensibilité. Ce script :

  1. recalcule les indicateurs et les tests de Wilcoxon de la comparaison
     principale à partir de ces historiques ;
  2. réexécute uniquement la comparaison aux stratégies fixes (s1 et s3),
     qui n'était pas stockée dans le fichier .npz ;
  3. mesure le temps moyen par exécution (5 exécutions par configuration) ;
  4. reconstruit l'étude de sensibilité à partir des tableaux sauvegardés ;
  5. réécrit summary.json et complète all_results.npz avec les tableaux
     des stratégies fixes.

Utile pour reprendre une exécution interrompue sans relancer les 30
répétitions déjà calculées.
"""
import json
import os
import time
import numpy as np

from ga import run as run_continuous
from benchmarks import CONTINUOUS_PROBLEMS, get_knapsack_instances
from ga_combinatorial import (
    run_continuous_fixed,
    run_knapsack,
    generate_tsp_instance,
    compute_tsp_2opt_ref,
    run_tsp,
)
from stats_utils import wilcoxon_signed_rank, summarize_runs

N_RUNS = 30
SEEDS = list(range(N_RUNS))
N_TIME = 5
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

TSP_CONFIGS = [
    ("TSP-25-Uniforme", 25, "uniform", 501, 1.25),
    ("TSP-40-Groupé", 40, "clustered", 502, 1.65),
]
KP_TOLS = {"KP-100-NonCorr": 5.0, "KP-200-FaibleCorr": 5.0}


def key_continuous(name):
    return name.replace(" ", "_").replace("(", "").replace(")", "")


def key_tsp(name):
    return name.replace("-", "_").replace("é", "e")


def measure_time(kind, config):
    """Temps moyen (ms) sur N_TIME exécutions, base et hybride."""
    t0 = time.perf_counter()
    for s in range(N_TIME):
        if kind == "continuous":
            f, lb, ub, dim, _ = config
            run_continuous(f, lb, ub, dim=dim, N=50, T=200, hybrid=False, seed=s)
        elif kind == "knapsack":
            run_knapsack(config, N=50, T=200, hybrid=False, seed=s)
        else:
            run_tsp(config, N=50, T=300, hybrid=False, seed=s)
    t_base = 1000.0 * (time.perf_counter() - t0) / N_TIME

    t0 = time.perf_counter()
    for s in range(N_TIME):
        if kind == "continuous":
            f, lb, ub, dim, _ = config
            run_continuous(f, lb, ub, dim=dim, N=50, T=200, hybrid=True, seed=s)
        elif kind == "knapsack":
            run_knapsack(config, N=50, T=200, hybrid=True, seed=s)
        else:
            run_tsp(config, N=50, T=300, hybrid=True, seed=s)
    t_hyb = 1000.0 * (time.perf_counter() - t0) / N_TIME
    return t_base, t_hyb


def main_records(data):
    records = {}

    for name, (f, lb, ub, dim, tol) in CONTINUOUS_PROBLEMS.items():
        key = key_continuous(name)
        b, h = data[f"{key}__base"], data[f"{key}__hyb"]
        print(f"[rebuild] temps : {name} ...", flush=True)
        tb, th = measure_time("continuous", (f, lb, ub, dim, tol))
        records[name] = {
            "family": "Continu", "opt_value": 0.0, "tol": tol,
            "base": summarize_runs(b, tol, 0.0),
            "hybrid": summarize_runs(h, tol, 0.0),
            "time_base_ms": tb, "time_hyb_ms": th,
            "wilcoxon": wilcoxon_signed_rank(h[:, -1], b[:, -1]),
        }

    for name, inst in get_knapsack_instances().items():
        key = name.replace("-", "_")
        b, h = data[f"{key}__base"], data[f"{key}__hyb"]
        tol = KP_TOLS[name]
        print(f"[rebuild] temps : {name} ...", flush=True)
        tb, th = measure_time("knapsack", inst)
        records[name] = {
            "family": "Sac à dos 0-1", "opt_value": float(inst["opt_value"]),
            "tol": tol,
            "base": summarize_runs(b, tol, 0.0),
            "hybrid": summarize_runs(h, tol, 0.0),
            "time_base_ms": tb, "time_hyb_ms": th,
            "wilcoxon": wilcoxon_signed_rank(h[:, -1], b[:, -1]),
        }

    for name, n_cities, kind, inst_seed, tol_mult in TSP_CONFIGS:
        inst = generate_tsp_instance(n_cities, kind, seed=inst_seed)
        ref_2opt = compute_tsp_2opt_ref(inst, n_restarts=100, seed=0)
        tol = (tol_mult - 1.0) * ref_2opt
        key = key_tsp(name)
        b, h = data[f"{key}__base"], data[f"{key}__hyb"]
        print(f"[rebuild] temps : {name} ...", flush=True)
        tb, th = measure_time("tsp", inst)
        records[name] = {
            "family": "TSP", "opt_value": float(ref_2opt), "tol": float(tol),
            "base": summarize_runs(b, tol, ref_2opt),
            "hybrid": summarize_runs(h, tol, ref_2opt),
            "time_base_ms": tb, "time_hyb_ms": th,
            "wilcoxon": wilcoxon_signed_rank(h[:, -1], b[:, -1]),
        }

    return records


def fixed_records(data):
    records = {}
    fixed_arrays = {}
    targets = ["Sphere (10D)", "Rastrigin (10D)", "Rosenbrock (10D)", "Ackley (10D)"]
    for name in targets:
        print(f"[rebuild] stratégies fixes : {name} ...", flush=True)
        f, lb, ub, dim, tol = CONTINUOUS_PROBLEMS[name]
        key = key_continuous(name)
        hyb_finals = data[f"{key}__hyb"][:, -1]

        strat_res = {}
        for idx, label in [(0, "s1"), (1, "s2"), (2, "s3")]:
            if idx == 1:
                arr = data[f"{key}__base"]
            else:
                arr = np.array([
                    run_continuous_fixed(f, lb, ub, strat_idx=idx, dim=dim,
                                         N=50, T=200, seed=s)[1]
                    for s in SEEDS
                ])
                fixed_arrays[f"{key}__{label}"] = arr
            strat_res[label] = {
                "summary": summarize_runs(arr, tol, 0.0),
                "wilcoxon_vs_hybrid": wilcoxon_signed_rank(hyb_finals, arr[:, -1]),
            }
        records[name] = strat_res
    return records, fixed_arrays


def summarize_finals(finals, tol, opt_value=0.0):
    """Indicateurs calculés à partir des seules valeurs finales (tableaux 1-D)."""
    finals = np.asarray(finals, dtype=float)
    gaps = finals - opt_value
    return {
        "best": float(np.min(finals)),
        "median": float(np.median(finals)),
        "mean": float(np.mean(finals)),
        "std": float(np.std(finals, ddof=1)),
        "iqr": float(np.percentile(finals, 75) - np.percentile(finals, 25)),
        "success_rate": float(100.0 * np.mean(gaps <= tol)),
    }


def sensitivity_records(data):
    alphas = [0.1, 0.3, 0.5, 0.8, 1.0]
    p_mins = [0.00, 0.02, 0.05, 0.10, 0.15]
    tol_ras = CONTINUOUS_PROBLEMS["Rastrigin (10D)"][4]

    sens = {"Rastrigin_10D": {"alpha": {}, "p_min": {}},
            "KP_100_NonCorr": {"alpha": {}, "p_min": {}}}
    for a in alphas:
        sens["Rastrigin_10D"]["alpha"][str(a)] = summarize_finals(
            data[f"sens_ras_alpha_{a}_fit"], tol_ras, 0.0)
        sens["KP_100_NonCorr"]["alpha"][str(a)] = summarize_finals(
            data[f"sens_kp_alpha_{a}_fit"], 5.0, 0.0)
    for pm in p_mins:
        sens["Rastrigin_10D"]["p_min"][str(pm)] = summarize_finals(
            data[f"sens_ras_pmin_{pm}_fit"], tol_ras, 0.0)
        sens["KP_100_NonCorr"]["p_min"][str(pm)] = summarize_finals(
            data[f"sens_kp_pmin_{pm}_fit"], 5.0, 0.0)
    return sens


def main():
    npz_path = os.path.join(RESULTS_DIR, "all_results.npz")
    data = np.load(npz_path)

    main_rec = main_records(data)
    fixed_rec, fixed_arrays = fixed_records(data)
    sens_rec = sensitivity_records(data)

    summary = {
        "n_runs": N_RUNS,
        "n_time": N_TIME,
        "main_comparison": main_rec,
        "fixed_strategies": fixed_rec,
        "sensitivity": sens_rec,
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    arrays = {k: data[k] for k in data.files}
    arrays.update(fixed_arrays)
    np.savez_compressed(npz_path, **arrays)
    print("\nsummary.json reconstruit, all_results.npz complété.")


if __name__ == "__main__":
    main()
