"""Génère les versions README des figures (un graphique par panneau).

Les figures du rapport (`figures/*.png`) sont des planches multi-panneaux en
300 dpi, dimensionnées pour une impression pleine page : réduites par GitHub à
la largeur de colonne du README, leurs étiquettes deviennent illisibles. Ce
script reprend exactement les mêmes données (`results/all_results.npz` et
`results/summary.json`) et les mêmes courbes, mais produit une image par
panneau, avec des polices plus grandes et une largeur adaptée à un affichage
web (lecture à taille réelle sur GitHub).

Sortie : `figures/readme_*.png` — les planches du rapport ne sont pas touchées.
"""
import json
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_plots import _plot_conv_panel, RESULTS_DIR, FIG_DIR


def setup_readme_style():
    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "legend.fontsize": 11.5,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.autolayout": True,
    })


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("écrit :", path)


def readme_convergence(data, summary):
    """Un PNG par problème : 4 continus 10D + Rastrigin 30D + KP/TSP."""
    specs = [
        ("Sphere_10D", "Sphere (10D)", "Meilleure fitness $f(x^*_t)$", True, None, "readme_conv_sphere_10d.png"),
        ("Rastrigin_10D", "Rastrigin (10D)", "Meilleure fitness $f(x^*_t)$", False, None, "readme_conv_rastrigin_10d.png"),
        ("Rosenbrock_10D", "Rosenbrock (10D)", "Meilleure fitness $f(x^*_t)$", True, None, "readme_conv_rosenbrock_10d.png"),
        ("Ackley_10D", "Ackley (10D)", "Meilleure fitness $f(x^*_t)$", True, None, "readme_conv_ackley_10d.png"),
        ("Rastrigin_30D", "Rastrigin (30D)", "Meilleure fitness $f(x^*_t)$", False, None, "readme_conv_rastrigin_30d.png"),
        ("KP_100_NonCorr", "Sac à dos KP-100-NonCorr", "Écart à l'optimum $V^* - V$", False, None, "readme_conv_kp100.png"),
        ("TSP_25_Uniforme", "TSP-25-Uniforme", "Longueur du meilleur tour", False,
         summary["main_comparison"]["TSP-25-Uniforme"]["opt_value"], "readme_conv_tsp25.png"),
        ("TSP_40_Groupe", "TSP-40-Groupé", "Longueur du meilleur tour", False,
         summary["main_comparison"]["TSP-40-Groupé"]["opt_value"], "readme_conv_tsp40.png"),
    ]
    for key, title, ylab, log_y, ref, fname in specs:
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        _plot_conv_panel(ax, data[f"{key}__base"], data[f"{key}__hyb"], title, ylab,
                         log_y=log_y, ref_line=ref)
        save(fig, fname)


def readme_strategy_evolution(data):
    """Un PNG par problème : proportions de stratégies."""
    panels = [
        ("Sphere_10D", "Sphere (10D)", "readme_p_sphere.png"),
        ("Rastrigin_10D", "Rastrigin (10D)", "readme_p_rastrigin_10d.png"),
        ("Rosenbrock_10D", "Rosenbrock (10D)", "readme_p_rosenbrock.png"),
        ("Ackley_10D", "Ackley (10D)", "readme_p_ackley.png"),
        ("KP_100_NonCorr", "Sac à dos KP-100-NonCorr", "readme_p_kp100.png"),
        ("TSP_25_Uniforme", "TSP-25-Uniforme", "readme_p_tsp25.png"),
    ]
    colors = ["#e67e22", "#2980b9", "#27ae60"]
    labels = ["$p_1(t)$ : Exploration ($s_1$)", "$p_2(t)$ : Équilibre ($s_2$)",
              "$p_3(t)$ : Exploitation ($s_3$)"]
    for key, title, fname in panels:
        p_arr = data[f"{key}__p"]
        gens = np.arange(p_arr.shape[1])
        p_mean, p_std = p_arr.mean(axis=0), p_arr.std(axis=0)
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for i in range(3):
            ax.plot(gens, p_mean[:, i], color=colors[i], lw=2.2, label=labels[i])
            ax.fill_between(gens, np.maximum(0.0, p_mean[:, i] - p_std[:, i]),
                            np.minimum(1.0, p_mean[:, i] + p_std[:, i]),
                            color=colors[i], alpha=0.12)
        ax.axhline(0.05, color="black", ls=":", lw=1.3, label="$p_{\\min} = 0{,}05$")
        ax.set_title(title)
        ax.set_xlabel("Génération $t$")
        ax.set_ylabel("Proportion moyenne $p_i(t)$")
        ax.set_ylim(0.0, 0.72)
        ax.legend(loc="upper right", frameon=True, framealpha=0.95)
        save(fig, fname)


def readme_fixed_strategies(summary):
    """Un PNG par problème : s1 / s2 / s3 / hybride."""
    probs = [
        ("Sphere (10D)", "readme_fixed_sphere.png"),
        ("Rastrigin (10D)", "readme_fixed_rastrigin.png"),
        ("Rosenbrock (10D)", "readme_fixed_rosenbrock.png"),
        ("Ackley (10D)", "readme_fixed_ackley.png"),
    ]
    methods = [("s1", "$s_1$ (Expl.)", "#e67e22"),
               ("s2", "$s_2$ (Base)", "#1f77b4"),
               ("s3", "$s_3$ (Exploit.)", "#2ca02c"),
               ("hyb", "Hybride", "#d62728")]
    for pname, fname in probs:
        means, stds, colors, xlabels = [], [], [], []
        for mkey, mlbl, col in methods:
            st = (summary["main_comparison"][pname]["hybrid"] if mkey == "hyb"
                  else summary["fixed_strategies"][pname][mkey]["summary"])
            means.append(st["mean"])
            stds.append(st["std"])
            colors.append(col)
            xlabels.append(mlbl)
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        x = np.arange(len(methods))
        ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.85,
               edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=12, ha="right")
        ax.set_title(pname)
        if pname in ("Sphere (10D)", "Rosenbrock (10D)", "Ackley (10D)"):
            ax.set_yscale("log")
        ax.set_ylabel("Fitness finale (moy. $\\pm \\sigma$)")
        save(fig, fname)


def readme_sensitivity(data, summary):
    """Un PNG par panneau de l'étude de sensibilité."""
    alphas = ["0.1", "0.3", "0.5", "0.8", "1.0"]
    pmins = ["0.0", "0.02", "0.05", "0.1", "0.15"]
    pmin_labels = ["0,00", "0,02", "0,05", "0,10", "0,15"]
    ras = summary["sensitivity"]["Rastrigin_10D"]
    kp = summary["sensitivity"]["KP_100_NonCorr"]

    # alpha
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    x = np.arange(len(alphas))
    l1 = ax.errorbar(x - 0.08, [ras["alpha"][a]["mean"] for a in alphas],
                     yerr=[ras["alpha"][a]["std"] for a in alphas],
                     fmt="-o", capsize=5, color="#d62728", label="Rastrigin (10D)")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace(".", ",") for a in alphas])
    ax.set_xlabel("Taux d'apprentissage $\\alpha$ ($p_{\\min} = 0{,}05$)")
    ax.set_ylabel("Fitness finale Rastrigin (moy. $\\pm \\sigma$)", color="#d62728")
    ax2 = ax.twinx()
    l2 = ax2.errorbar(x + 0.08, [kp["alpha"][a]["mean"] for a in alphas],
                      yerr=[kp["alpha"][a]["std"] for a in alphas],
                      fmt="--s", capsize=5, color="#1f77b4", label="KP-100-NonCorr")
    ax2.set_ylabel("Écart final KP-100 (moy. $\\pm \\sigma$)", color="#1f77b4")
    ax2.grid(False)
    ax.set_title("Sensibilité au taux d'apprentissage $\\alpha$")
    ax.legend([l1, l2], ["Rastrigin (10D)", "KP-100-NonCorr"], loc="upper right",
              frameon=True, framealpha=0.95)
    save(fig, "readme_sens_alpha.png")

    # p_min
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    l1 = ax.errorbar(x - 0.08, [ras["p_min"][p]["mean"] for p in pmins],
                     yerr=[ras["p_min"][p]["std"] for p in pmins],
                     fmt="-o", capsize=5, color="#d62728", label="Rastrigin (10D)")
    ax.set_xticks(x)
    ax.set_xticklabels(pmin_labels)
    ax.set_xlabel("Plancher de diversité $p_{\\min}$ ($\\alpha = 0{,}3$)")
    ax.set_ylabel("Fitness finale Rastrigin (moy. $\\pm \\sigma$)", color="#d62728")
    ax2 = ax.twinx()
    l2 = ax2.errorbar(x + 0.08, [kp["p_min"][p]["mean"] for p in pmins],
                      yerr=[kp["p_min"][p]["std"] for p in pmins],
                      fmt="--s", capsize=5, color="#1f77b4", label="KP-100-NonCorr")
    ax2.set_ylabel("Écart final KP-100 (moy. $\\pm \\sigma$)", color="#1f77b4")
    ax2.grid(False)
    ax.set_title("Sensibilité au plancher de diversité $p_{\\min}$")
    ax.legend([l1, l2], ["Rastrigin (10D)", "KP-100-NonCorr"], loc="upper left",
              frameon=True, framealpha=0.95)
    save(fig, "readme_sens_pmin.png")

    # trajectoire de p_3 selon alpha
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for a, col in [(0.1, "#2ca02c"), (0.3, "#1f77b4"), (1.0, "#d62728")]:
        p_arr = data[f"sens_ras_alpha_{a}_p"]
        gens = np.arange(p_arr.shape[1])
        ax.plot(gens, p_arr.mean(axis=0)[:, 2], color=col, lw=2.2,
                label=f"$\\alpha = {str(a).replace('.', ',')}$")
    ax.set_title("Rastrigin (10D) : évolution de $p_3(t)$ selon $\\alpha$")
    ax.set_xlabel("Génération $t$")
    ax.set_ylabel("Proportion d'exploitation $p_3(t)$")
    ax.legend(frameon=True, framealpha=0.95)
    save(fig, "readme_sens_p3_alpha.png")

    # trajectoire de p_1 selon p_min
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for pm, lbl, col in [(0.0, "0,00", "#d62728"), (0.05, "0,05", "#1f77b4"),
                         (0.15, "0,15", "#2ca02c")]:
        p_arr = data[f"sens_ras_pmin_{pm}_p"]
        gens = np.arange(p_arr.shape[1])
        ax.plot(gens, p_arr.mean(axis=0)[:, 0], color=col, lw=2.2,
                label=f"$p_{{\\min}} = {lbl}$")
    ax.set_title("Rastrigin (10D) : évolution de $p_1(t)$ selon $p_{\\min}$")
    ax.set_xlabel("Génération $t$")
    ax.set_ylabel("Proportion d'exploration $p_1(t)$")
    ax.legend(frameon=True, framealpha=0.95)
    save(fig, "readme_sens_p1_pmin.png")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_readme_style()
    data = np.load(os.path.join(RESULTS_DIR, "all_results.npz"))
    with open(os.path.join(RESULTS_DIR, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)

    readme_convergence(data, summary)
    readme_strategy_evolution(data)
    readme_fixed_strategies(summary)
    readme_sensitivity(data, summary)
    print("Figures README générées dans :", FIG_DIR)


if __name__ == "__main__":
    main()