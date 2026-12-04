"""Génère les graphiques de convergence, dynamique du jeu et sensibilité (Parties E/F)."""
import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(os.path.dirname(BASE_DIR), "figures")


def setup_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


def _plot_conv_panel(ax, base_arr, hyb_arr, title, ylabel, log_y=False, ref_line=None):
    gens = np.arange(base_arr.shape[1])
    b_mean, b_std = base_arr.mean(axis=0), base_arr.std(axis=0)
    h_mean, h_std = hyb_arr.mean(axis=0), hyb_arr.std(axis=0)

    ax.plot(gens, b_mean, label="GA de base ($s_2$)", color="#1f77b4", lw=2.0)
    ax.plot(gens, h_mean, label="GA hybride (EGT)", color="#d62728", lw=2.0)

    if log_y:
        ax.set_yscale("log")
        # Bande inférieure bornée à mi-hauteur de la moyenne (lisibilité en log)
        b_lo = np.maximum(b_mean - b_std, b_mean * 0.5)
        h_lo = np.maximum(h_mean - h_std, h_mean * 0.5)
        ax.fill_between(gens, b_lo, b_mean + b_std, color="#1f77b4", alpha=0.14)
        ax.fill_between(gens, h_lo, h_mean + h_std, color="#d62728", alpha=0.14)
    else:
        ax.fill_between(gens, b_mean - b_std, b_mean + b_std, color="#1f77b4", alpha=0.14)
        ax.fill_between(gens, h_mean - h_std, h_mean + h_std, color="#d62728", alpha=0.14)

    if ref_line is not None:
        ax.axhline(ref_line, color="#2ca02c", ls=":", lw=1.5, label=f"Réf. 2-opt ({ref_line:.1f})")

    ax.set_title(title)
    ax.set_xlabel("Génération $t$")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)


def plot_convergence(data, summary):
    # 1) 4 fonctions continues 10D
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    specs = [
        ("Sphere_10D", "Sphere (10D)", "Meilleure fitness $f(x^*_t)$", True),
        ("Rastrigin_10D", "Rastrigin (10D)", "Meilleure fitness $f(x^*_t)$", False),
        ("Rosenbrock_10D", "Rosenbrock (10D)", "Meilleure fitness $f(x^*_t)$", True),
        ("Ackley_10D", "Ackley (10D)", "Meilleure fitness $f(x^*_t)$", True),
    ]
    for ax, (key, title, ylab, log_y) in zip(axes.flat, specs):
        _plot_conv_panel(ax, data[f"{key}__base"], data[f"{key}__hyb"], title, ylab, log_y=log_y)

    fig.suptitle("Courbes de convergence moyennes ($\\pm 1\\sigma$, 30 exécutions) — Problèmes continus 10D",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "conv_continuous.png"))
    plt.close(fig)

    # 2) Rastrigin 30D + Combinatoire (Sac à dos + TSP)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    tsp25_ref = summary["main_comparison"]["TSP-25-Uniforme"]["opt_value"]
    tsp40_ref = summary["main_comparison"]["TSP-40-Groupé"]["opt_value"]
    specs2 = [
        ("Rastrigin_30D", "Rastrigin (30D)", "Meilleure fitness $f(x^*_t)$", False, None),
        ("KP_100_NonCorr", "Sac à dos KP-100-NonCorr", "Écart à l'optimum exact $V^* - V$", False, None),
        ("TSP_25_Uniforme", "TSP-25-Uniforme", "Longueur du meilleur tour", False, tsp25_ref),
        ("TSP_40_Groupe", "TSP-40-Groupé", "Longueur du meilleur tour", False, tsp40_ref),
    ]
    for ax, (key, title, ylab, log_y, ref) in zip(axes.flat, specs2):
        _plot_conv_panel(ax, data[f"{key}__base"], data[f"{key}__hyb"], title, ylab, log_y=log_y, ref_line=ref)

    fig.suptitle("Courbes de convergence moyennes ($\\pm 1\\sigma$, 30 exécutions) — Haute dimension et combinatoire",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "conv_30d_comb.png"))
    plt.close(fig)


def plot_strategy_evolution(data):
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), sharey=True)
    panels = [
        ("Sphere_10D", "Sphere (10D)"),
        ("Rastrigin_10D", "Rastrigin (10D)"),
        ("Rosenbrock_10D", "Rosenbrock (10D)"),
        ("Ackley_10D", "Ackley (10D)"),
        ("KP_100_NonCorr", "Sac à dos KP-100-NonCorr"),
        ("TSP_25_Uniforme", "TSP-25-Uniforme"),
    ]
    colors = ["#e67e22", "#2980b9", "#27ae60"]
    labels = ["$p_1(t)$ : Exploration ($s_1$)", "$p_2(t)$ : Équilibre ($s_2$)", "$p_3(t)$ : Exploitation ($s_3$)"]

    for ax, (key, title) in zip(axes.flat, panels):
        p_arr = data[f"{key}__p"]  # (30, T+1, 3)
        gens = np.arange(p_arr.shape[1])
        p_mean = p_arr.mean(axis=0)
        p_std = p_arr.std(axis=0)
        for i in range(3):
            ax.plot(gens, p_mean[:, i], color=colors[i], lw=2.0, label=labels[i])
            ax.fill_between(gens, np.maximum(0.0, p_mean[:, i] - p_std[:, i]),
                            np.minimum(1.0, p_mean[:, i] + p_std[:, i]), color=colors[i], alpha=0.12)
        ax.axhline(0.05, color="black", ls=":", lw=1.1, label="$p_{\\min} = 0{,}05$" if key == "Sphere_10D" else None)
        ax.set_title(title)
        ax.set_xlabel("Génération $t$")
        ax.set_ylim(0.0, 0.72)

    axes[0, 0].set_ylabel("Proportion moyenne $p_i(t)$")
    axes[1, 0].set_ylabel("Proportion moyenne $p_i(t)$")
    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.94), frameon=True)
    fig.suptitle("Évolution moyenne des proportions de stratégies $p_i(t)$ (30 exécutions)",
                 fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(os.path.join(FIG_DIR, "strategy_evolution.png"))
    plt.close(fig)


def plot_fixed_strategies(data, summary):
    # Recompute/load? Wait: let's check if we saved s1, s3 arrays! Let's make sure run_experiments saves them or plot from summary?
    # Actually let's plot mean +/- std and medians OR save s1/s3 in run_experiments!
    # Wait: let's check if fixed arrays are in data; if not, plot bar+error or wait until we add them.
    pass


def plot_sensitivity(data, summary):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

    # Top-left: alpha impact on Rastrigin 10D & KP-100
    alphas = ["0.1", "0.3", "0.5", "0.8", "1.0"]
    ras_means = [summary["sensitivity"]["Rastrigin_10D"]["alpha"][a]["mean"] for a in alphas]
    ras_stds = [summary["sensitivity"]["Rastrigin_10D"]["alpha"][a]["std"] for a in alphas]
    kp_means = [summary["sensitivity"]["KP_100_NonCorr"]["alpha"][a]["mean"] for a in alphas]
    kp_stds = [summary["sensitivity"]["KP_100_NonCorr"]["alpha"][a]["std"] for a in alphas]

    ax = axes[0, 0]
    x = np.arange(len(alphas))
    l1 = ax.errorbar(x - 0.08, ras_means, yerr=ras_stds, fmt="-o", capsize=4, color="#d62728", label="Rastrigin (10D)")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace(".", ",") for a in alphas])
    ax.set_xlabel("Taux d'apprentissage $\\alpha$ ($p_{\\min} = 0{,}05$)")
    ax.set_ylabel("Fitness finale Rastrigin (moy. $\\pm \\sigma$)", color="#d62728")
    ax2 = ax.twinx()
    l2 = ax2.errorbar(x + 0.08, kp_means, yerr=kp_stds, fmt="--s", capsize=4, color="#1f77b4", label="KP-100-NonCorr")
    ax2.set_ylabel("Écart final KP-100 (moy. $\\pm \\sigma$)", color="#1f77b4")
    ax2.grid(False)
    lines = [l1, l2]
    ax.legend(lines, ["Rastrigin (10D)", "KP-100-NonCorr"], loc="upper right", frameon=True)
    ax.set_title("Sensibilité au taux d'apprentissage $\\alpha$")

    # Top-right: p_min impact
    pmins = ["0.0", "0.02", "0.05", "0.1", "0.15"]
    pmin_labels = ["0,00", "0,02", "0,05", "0,10", "0,15"]
    ras_pm_m = [summary["sensitivity"]["Rastrigin_10D"]["p_min"][p]["mean"] for p in pmins]
    ras_pm_s = [summary["sensitivity"]["Rastrigin_10D"]["p_min"][p]["std"] for p in pmins]
    kp_pm_m = [summary["sensitivity"]["KP_100_NonCorr"]["p_min"][p]["mean"] for p in pmins]
    kp_pm_s = [summary["sensitivity"]["KP_100_NonCorr"]["p_min"][p]["std"] for p in pmins]

    ax = axes[0, 1]
    x = np.arange(len(pmins))
    l1 = ax.errorbar(x - 0.08, ras_pm_m, yerr=ras_pm_s, fmt="-o", capsize=4, color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(pmin_labels)
    ax.set_xlabel("Plancher de diversité $p_{\\min}$ ($\\alpha = 0{,}3$)")
    ax.set_ylabel("Fitness finale Rastrigin (moy. $\\pm \\sigma$)", color="#d62728")
    ax2 = ax.twinx()
    l2 = ax2.errorbar(x + 0.08, kp_pm_m, yerr=kp_pm_s, fmt="--s", capsize=4, color="#1f77b4")
    ax2.set_ylabel("Écart final KP-100 (moy. $\\pm \\sigma$)", color="#1f77b4")
    ax2.grid(False)
    ax.legend([l1, l2], ["Rastrigin (10D)", "KP-100-NonCorr"], loc="upper left", frameon=True)
    ax.set_title("Sensibilité au plancher de diversité $p_{\\min}$")

    # Bottom-left: trajectory of p_3 (exploitation) vs alpha on Rastrigin 10D
    ax = axes[1, 0]
    for a, col in [(0.1, "#2ca02c"), (0.3, "#1f77b4"), (1.0, "#d62728")]:
        p_arr = data[f"sens_ras_alpha_{a}_p"]
        gens = np.arange(p_arr.shape[1])
        ax.plot(gens, p_arr.mean(axis=0)[:, 2], color=col, lw=2.0, label=f"$\\alpha = {str(a).replace('.', ',')}$")
    ax.set_title("Rastrigin (10D) : évolution de $p_3(t)$ selon $\\alpha$")
    ax.set_xlabel("Génération $t$")
    ax.set_ylabel("Proportion d'exploitation $p_3(t)$")
    ax.legend(frameon=True)

    # Bottom-right: trajectory of p_1 (exploration) vs p_min on Rastrigin 10D
    ax = axes[1, 1]
    for pm, lbl, col in [(0.0, "0,00", "#d62728"), (0.05, "0,05", "#1f77b4"), (0.15, "0,15", "#2ca02c")]:
        p_arr = data[f"sens_ras_pmin_{pm}_p"]
        gens = np.arange(p_arr.shape[1])
        ax.plot(gens, p_arr.mean(axis=0)[:, 0], color=col, lw=2.0, label=f"$p_{{\\min}} = {lbl}$")
    ax.set_title("Rastrigin (10D) : évolution de $p_1(t)$ selon $p_{\\min}$")
    ax.set_xlabel("Génération $t$")
    ax.set_ylabel("Proportion d'exploration $p_1(t)$")
    ax.legend(frameon=True)

    fig.suptitle(r"Analyse de sensibilité des paramètres du jeu ($\alpha$ et $p_{\min}$, 30 exécutions)",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "sensitivity_alpha_pmin.png"))
    plt.close(fig)


def plot_fixed_vs_hybrid(summary):
    """Comparaison des moyennes (+écart-type) de s1, s2, s3 et Hybride sur 10D."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6))
    probs = ["Sphere (10D)", "Rastrigin (10D)", "Rosenbrock (10D)", "Ackley (10D)"]
    methods = [("s1", "$s_1$ (Expl.)", "#e67e22"),
               ("s2", "$s_2$ (Base)", "#1f77b4"),
               ("s3", "$s_3$ (Exploit.)", "#2ca02c"),
               ("hyb", "Hybride", "#d62728")]

    for ax, pname in zip(axes.flat, probs):
        means, stds, colors, xlabels = [], [], [], []
        for mkey, mlbl, col in methods:
            if mkey == "hyb":
                st = summary["main_comparison"][pname]["hybrid"]
            else:
                st = summary["fixed_strategies"][pname][mkey]["summary"]
            means.append(st["mean"])
            stds.append(st["std"])
            colors.append(col)
            xlabels.append(mlbl)
        x = np.arange(len(methods))
        ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.85,
               edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=18, ha="right", fontsize=8)
        ax.set_title(pname, fontsize=10.5)
        if pname in ("Sphere (10D)", "Rosenbrock (10D)", "Ackley (10D)"):
            ax.set_yscale("log")
        ax.set_ylabel("Fitness finale (moy. $\\pm \\sigma$)")

    fig.suptitle("Comparaison du GA hybride aux stratégies fixes $s_1$, $s_2$, $s_3$ (30 exécutions)",
                 fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "fixed_vs_hybrid.png"))
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_style()
    data = np.load(os.path.join(RESULTS_DIR, "all_results.npz"))
    with open(os.path.join(RESULTS_DIR, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)

    plot_convergence(data, summary)
    plot_strategy_evolution(data)
    plot_sensitivity(data, summary)
    plot_fixed_vs_hybrid(summary)
    print("Graphiques générés dans :", FIG_DIR)


if __name__ == "__main__":
    main()
