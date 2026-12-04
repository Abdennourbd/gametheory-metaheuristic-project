"""Script d'expérimentation complet (Étudiant 4 — Parties E et F).

Exécute :
  1. Comparaison principale (30 exécutions appariées, graines 0..29) entre
     GA de base et GA hybride sur 3 familles de problèmes :
       - Optimisation continue (Sphere, Rastrigin, Rosenbrock, Ackley, Rastrigin 30D)
       - Sac à dos 0-1 (KP-100-NonCorr, KP-200-FaibleCorr)
       - TSP euclidien (TSP-25-Uniforme, TSP-40-Groupé)
  2. Comparaison aux stratégies fixes (s1, s2, s3) sur les 4 problèmes continus 10D.
  3. Étude de sensibilité sur alpha et p_min (30 exécutions par configuration)
     sur Rastrigin (10D) et KP-100-NonCorr.

Sauvegarde les historiques complets dans results/all_results.npz et les métriques
dans results/summary.json.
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
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def run_main_comparison():
    """Expérience 1 : GA de base vs GA hybride sur les 3 familles (30 runs)."""
    records = {}
    arrays = {}

    # 1. Famille continue
    for name, (f, lb, ub, dim, tol) in CONTINUOUS_PROBLEMS.items():
        print(f"[Exp 1] Continu : {name} ...", flush=True)
        b_hist, h_hist, p_hist = [], [], []
        t0 = time.perf_counter()
        for s in SEEDS:
            _, bh, _ = run_continuous(f, lb, ub, dim=dim, N=50, T=200, hybrid=False, seed=s)
            b_hist.append(bh)
        t_base = (time.perf_counter() - t0) / N_RUNS

        t0 = time.perf_counter()
        for s in SEEDS:
            _, hh, ph = run_continuous(f, lb, ub, dim=dim, N=50, T=200, hybrid=True, seed=s)
            h_hist.append(hh)
            p_hist.append(ph)
        t_hyb = (time.perf_counter() - t0) / N_RUNS

        b_arr, h_arr, p_arr = np.array(b_hist), np.array(h_hist), np.array(p_hist)
        key = name.replace(" ", "_").replace("(", "").replace(")", "")
        arrays[f"{key}__base"] = b_arr
        arrays[f"{key}__hyb"] = h_arr
        arrays[f"{key}__p"] = p_arr

        w = wilcoxon_signed_rank(h_arr[:, -1], b_arr[:, -1])
        records[name] = {
            "family": "Continu",
            "opt_value": 0.0,
            "tol": tol,
            "base": summarize_runs(b_arr, tol, 0.0),
            "hybrid": summarize_runs(h_arr, tol, 0.0),
            "time_base_ms": 1000.0 * t_base,
            "time_hyb_ms": 1000.0 * t_hyb,
            "wilcoxon": w,
        }

    # 2. Famille Sac à dos 0-1 (gap à l'optimum exact DP)
    kp_tols = {"KP-100-NonCorr": 5.0, "KP-200-FaibleCorr": 5.0}
    for name, inst in get_knapsack_instances().items():
        print(f"[Exp 1] Sac à dos : {name} (opt={inst['opt_value']}) ...", flush=True)
        tol = kp_tols[name]
        b_hist, h_hist, p_hist = [], [], []
        t0 = time.perf_counter()
        for s in SEEDS:
            _, bh, _ = run_knapsack(inst, N=50, T=200, hybrid=False, seed=s)
            b_hist.append(bh)
        t_base = (time.perf_counter() - t0) / N_RUNS

        t0 = time.perf_counter()
        for s in SEEDS:
            _, hh, ph = run_knapsack(inst, N=50, T=200, hybrid=True, seed=s)
            h_hist.append(hh)
            p_hist.append(ph)
        t_hyb = (time.perf_counter() - t0) / N_RUNS

        b_arr, h_arr, p_arr = np.array(b_hist), np.array(h_hist), np.array(p_hist)
        key = name.replace("-", "_")
        arrays[f"{key}__base"] = b_arr
        arrays[f"{key}__hyb"] = h_arr
        arrays[f"{key}__p"] = p_arr

        w = wilcoxon_signed_rank(h_arr[:, -1], b_arr[:, -1])
        records[name] = {
            "family": "Sac à dos 0-1",
            "opt_value": float(inst["opt_value"]),
            "tol": tol,
            "base": summarize_runs(b_arr, tol, 0.0),
            "hybrid": summarize_runs(h_arr, tol, 0.0),
            "time_base_ms": 1000.0 * t_base,
            "time_hyb_ms": 1000.0 * t_hyb,
            "wilcoxon": w,
        }

    # 3. Famille TSP euclidien (référence 2-opt multi-départ)
    tsp_configs = [
        ("TSP-25-Uniforme", 25, "uniform", 501, 1.25),
        ("TSP-40-Groupé", 40, "clustered", 502, 1.65),
    ]
    for name, n_cities, kind, inst_seed, tol_mult in tsp_configs:
        inst = generate_tsp_instance(n_cities, kind, seed=inst_seed)
        ref_2opt = compute_tsp_2opt_ref(inst, n_restarts=100, seed=0)
        tol = (tol_mult - 1.0) * ref_2opt  # écart relatif autorisé par rapport à ref_2opt
        print(f"[Exp 1] TSP : {name} (ref 2-opt={ref_2opt:.2f}) ...", flush=True)

        b_hist, h_hist, p_hist = [], [], []
        t0 = time.perf_counter()
        for s in SEEDS:
            _, bh, _ = run_tsp(inst, N=50, T=300, hybrid=False, seed=s)
            b_hist.append(bh)
        t_base = (time.perf_counter() - t0) / N_RUNS

        t0 = time.perf_counter()
        for s in SEEDS:
            _, hh, ph = run_tsp(inst, N=50, T=300, hybrid=True, seed=s)
            h_hist.append(hh)
            p_hist.append(ph)
        t_hyb = (time.perf_counter() - t0) / N_RUNS

        b_arr, h_arr, p_arr = np.array(b_hist), np.array(h_hist), np.array(p_hist)
        key = name.replace("-", "_").replace("é", "e")
        arrays[f"{key}__base"] = b_arr
        arrays[f"{key}__hyb"] = h_arr
        arrays[f"{key}__p"] = p_arr

        w = wilcoxon_signed_rank(h_arr[:, -1], b_arr[:, -1])
        records[name] = {
            "family": "TSP",
            "opt_value": float(ref_2opt),
            "tol": float(tol),
            "base": summarize_runs(b_arr, tol, ref_2opt),
            "hybrid": summarize_runs(h_arr, tol, ref_2opt),
            "time_base_ms": 1000.0 * t_base,
            "time_hyb_ms": 1000.0 * t_hyb,
            "wilcoxon": w,
        }

    return records, arrays


def run_fixed_strategies_comparison(main_arrays):
    """Expérience 2 : Comparaison à s1 (exploration), s2 (base), s3 (exploitation) sur 10D."""
    records = {}
    targets = ["Sphere (10D)", "Rastrigin (10D)", "Rosenbrock (10D)", "Ackley (10D)"]
    for name in targets:
        print(f"[Exp 2] Stratégies fixes : {name} ...", flush=True)
        f, lb, ub, dim, tol = CONTINUOUS_PROBLEMS[name]
        key = name.replace(" ", "_").replace("(", "").replace(")", "")
        hyb_finals = main_arrays[f"{key}__hyb"][:, -1]

        strat_res = {}
        for idx, label in [(0, "s1"), (1, "s2"), (2, "s3")]:
            if idx == 1:
                arr = main_arrays[f"{key}__base"]
            else:
                arr = np.array([
                    run_continuous_fixed(f, lb, ub, strat_idx=idx, dim=dim, N=50, T=200, seed=s)[1]
                    for s in SEEDS
                ])
            w = wilcoxon_signed_rank(hyb_finals, arr[:, -1])
            strat_res[label] = {
                "summary": summarize_runs(arr, tol, 0.0),
                "wilcoxon_vs_hybrid": w,
            }
        records[name] = strat_res
    return records


def run_sensitivity_study():
    """Expérience 3 : Sensibilité à alpha et p_min (30 runs par config)."""
    alphas = [0.1, 0.3, 0.5, 0.8, 1.0]
    p_mins = [0.00, 0.02, 0.05, 0.10, 0.15]

    f_ras, lb, ub, dim, tol_ras = CONTINUOUS_PROBLEMS["Rastrigin (10D)"]
    kp_inst = get_knapsack_instances()["KP-100-NonCorr"]

    sens = {"Rastrigin_10D": {"alpha": {}, "p_min": {}}, "KP_100_NonCorr": {"alpha": {}, "p_min": {}}}
    sens_arrays = {}

    # Variation de alpha (p_min = 0.05 fixé)
    for a in alphas:
        print(f"[Exp 3] Sensibilité alpha={a} ...", flush=True)
        ras_runs = [
            run_continuous(f_ras, lb, ub, dim=dim, N=50, T=200, hybrid=True, alpha=a, p_min=0.05, seed=s)
            for s in SEEDS
        ]
        ras_h = np.array([r[1] for r in ras_runs])
        ras_p = np.array([r[2] for r in ras_runs])
        kp_h = np.array([
            run_knapsack(kp_inst, N=50, T=200, hybrid=True, alpha=a, p_min=0.05, seed=s)[1]
            for s in SEEDS
        ])
        sens["Rastrigin_10D"]["alpha"][str(a)] = summarize_runs(ras_h, tol_ras, 0.0)
        sens["KP_100_NonCorr"]["alpha"][str(a)] = summarize_runs(kp_h, 5.0, 0.0)
        sens_arrays[f"sens_ras_alpha_{a}_fit"] = ras_h[:, -1]
        sens_arrays[f"sens_ras_alpha_{a}_p"] = ras_p
        sens_arrays[f"sens_kp_alpha_{a}_fit"] = kp_h[:, -1]

    # Variation de p_min (alpha = 0.3 fixé)
    for pm in p_mins:
        print(f"[Exp 3] Sensibilité p_min={pm} ...", flush=True)
        ras_runs = [
            run_continuous(f_ras, lb, ub, dim=dim, N=50, T=200, hybrid=True, alpha=0.3, p_min=pm, seed=s)
            for s in SEEDS
        ]
        ras_h = np.array([r[1] for r in ras_runs])
        ras_p = np.array([r[2] for r in ras_runs])
        kp_h = np.array([
            run_knapsack(kp_inst, N=50, T=200, hybrid=True, alpha=0.3, p_min=pm, seed=s)[1]
            for s in SEEDS
        ])
        sens["Rastrigin_10D"]["p_min"][str(pm)] = summarize_runs(ras_h, tol_ras, 0.0)
        sens["KP_100_NonCorr"]["p_min"][str(pm)] = summarize_runs(kp_h, 5.0, 0.0)
        sens_arrays[f"sens_ras_pmin_{pm}_fit"] = ras_h[:, -1]
        sens_arrays[f"sens_ras_pmin_{pm}_p"] = ras_p
        sens_arrays[f"sens_kp_pmin_{pm}_fit"] = kp_h[:, -1]

    return sens, sens_arrays


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_start = time.perf_counter()

    main_records, main_arrays = run_main_comparison()
    fixed_records = run_fixed_strategies_comparison(main_arrays)
    sens_records, sens_arrays = run_sensitivity_study()

    all_arrays = {}
    all_arrays.update(main_arrays)
    all_arrays.update(sens_arrays)
    np.savez_compressed(os.path.join(RESULTS_DIR, "all_results.npz"), **all_arrays)

    summary = {
        "n_runs": N_RUNS,
        "main_comparison": main_records,
        "fixed_strategies": fixed_records,
        "sensitivity": sens_records,
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    elapsed = time.perf_counter() - t_start
    print(f"\nToutes les expériences terminées en {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
