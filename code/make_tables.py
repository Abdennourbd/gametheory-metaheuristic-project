"""Génère les tableaux LaTeX de la partie expérimentale à partir de summary.json.

Les fichiers produits (results/tab_*.tex) sont inclus dans main.tex avec
\\input{results/tab_...}. Les nombres sont formatés à la française
(virgule décimale) et en notation scientifique LaTeX.
"""
import json
import os
import numpy as np

BASE_DIR = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def fr(x, nd=2):
    """Formate un nombre à la française (virgule décimale)."""
    return f"{x:.{nd}f}".replace(".", ",")


def sci(x, nd=2):
    """Notation scientifique LaTeX : 1,23\\times10^{-3}."""
    if x == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(x))))
    mant = x / 10 ** exp
    if round(mant, nd) >= 10:
        mant /= 10
        exp += 1
    return f"${fr(mant, nd)}\\!\\times\\!10^{{{exp}}}$"


def pval(p):
    if p < 1e-4:
        return "$<10^{-4}$"
    return fr(p, 4)


def stat_cell(s, kind="real"):
    """Cellule moyenne +/- écart-type."""
    if kind == "sci":
        return f"{sci(s['mean'])} $\\pm$ {sci(s['std'])}"
    return f"{fr(s['mean'])} $\\pm$ {fr(s['std'])}"


def main_table(summary):
    rows = []
    families = [("Continu", "Fonctions continues"),
                ("Sac à dos 0-1", "Sac à dos 0-1"),
                ("TSP", "TSP euclidien")]
    for fam_key, fam_label in families:
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{fam_label}}}}} \\\\")
        for name, r in summary["main_comparison"].items():
            if r["family"] != fam_key:
                continue
            kind = "sci" if fam_key == "Continu" else "real"
            w = r["wilcoxon"]
            rows.append(
                f"\\quad {name} & {stat_cell(r['base'], kind)} & "
                f"{stat_cell(r['hybrid'], kind)} & {fr(r['base']['success_rate'], 1)} & "
                f"{fr(r['hybrid']['success_rate'], 1)} & {pval(w['p_value'])} & "
                f"{fr(w['r_rb'], 2)} \\\\"
            )
        rows.append("\\midrule" if fam_key != "TSP" else "")
    body = "\n".join(x for x in rows if x)
    return r"""\begin{table}[H]
\centering
\caption{Comparaison GA de base / GA hybride (30 exécutions appariées par instance).}
\label{tab:main-results}
\scriptsize
\renewcommand{\arraystretch}{1.15}
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\textbf{Instance} & \textbf{GA de base} & \textbf{GA hybride} &
\textbf{Succ. base} & \textbf{Succ. hyb.} & $\boldsymbol{p}$ & $\boldsymbol{r_{rb}}$ \\
 & (moy. $\pm$ $\sigma$) & (moy. $\pm$ $\sigma$) & (\%) & (\%) & (Wilcoxon) & \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""


def num(x):
    """Format compact : réel si l'ordre de grandeur est raisonnable, sinon scientifique."""
    if x == 0:
        return "0"
    if abs(x) < 1e-2 or abs(x) >= 1e3:
        return sci(x)
    return fr(x, 3) if abs(x) < 1 else fr(x, 2)


def fixed_table(summary):
    rows = []
    for name, r in summary["fixed_strategies"].items():
        hyb = summary["main_comparison"][name]["hybrid"]
        cells = [name]
        for key in ("s1", "s2", "s3"):
            cells.append(num(r[key]["summary"]["mean"]))
        cells.append(num(hyb["mean"]))
        cells.append(pval(r["s1"]["wilcoxon_vs_hybrid"]["p_value"]))
        cells.append(pval(r["s3"]["wilcoxon_vs_hybrid"]["p_value"]))
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    return r"""\begin{table}[H]
\centering
\caption{GA hybride face aux stratégies fixes (30 exécutions, problèmes continus 10D).}
\label{tab:fixed-strategies}
\small
\renewcommand{\arraystretch}{1.2}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\textbf{Problème} & $\boldsymbol{s_1}$ (expl.) & $\boldsymbol{s_2}$ (base) &
$\boldsymbol{s_3}$ (exploit.) & \textbf{Hybride} &
$\boldsymbol{p}$ vs $\boldsymbol{s_1}$ & $\boldsymbol{p}$ vs $\boldsymbol{s_3}$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""


def sens_table(summary, param, caption, label):
    rows = []
    for value, s_ras in summary["sensitivity"]["Rastrigin_10D"][param].items():
        s_kp = summary["sensitivity"]["KP_100_NonCorr"][param][value]
        rows.append(
            f"{value.replace('.', ',')} & {stat_cell(s_ras, 'sci')} & "
            f"{stat_cell(s_kp)} & {fr(s_ras['success_rate'], 1)} & "
            f"{fr(s_kp['success_rate'], 1)} \\\\"
        )
    body = "\n".join(rows)
    return r"""\begin{table}[H]
\centering
\caption{""" + caption + r"""}
\label{""" + label + r"""}
\small
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{lcccc}
\toprule
\textbf{Valeur} & \textbf{Rastrigin (10D)} & \textbf{KP-100-NonCorr} &
\textbf{Succ. Rast.} & \textbf{Succ. KP} \\
 & (moy. $\pm$ $\sigma$) & (moy. $\pm$ $\sigma$) & (\%) & (\%) \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def time_table(summary):
    rows = []
    for name, r in summary["main_comparison"].items():
        tb, th = r["time_base_ms"], r["time_hyb_ms"]
        rows.append(
            f"{name} & {fr(tb, 1)} & {fr(th, 1)} & {fr(th / tb, 2)} \\\\"
        )
    body = "\n".join(rows)
    return r"""\begin{table}[H]
\centering
\caption{Temps de calcul moyen par exécution (ms).}
\label{tab:times}
\small
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{lccc}
\toprule
\textbf{Instance} & \textbf{GA de base} & \textbf{GA hybride} & \textbf{Rapport} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""


INSTANCE_INFO = {
    "Sphere (10D)": ("Continu", "$d=10$", "sci"),
    "Rastrigin (10D)": ("Continu", "$d=10$", "sci"),
    "Rosenbrock (10D)": ("Continu", "$d=10$", "sci"),
    "Ackley (10D)": ("Continu", "$d=10$", "sci"),
    "Rastrigin (30D)": ("Continu", "$d=30$", "sci"),
    "KP-100-NonCorr": ("Sac à dos 0-1", "$n=100$", "real"),
    "KP-200-FaibleCorr": ("Sac à dos 0-1", "$n=200$", "real"),
    "TSP-25-Uniforme": ("TSP", "$n=25$", "real"),
    "TSP-40-Groupé": ("TSP", "$n=40$", "real"),
}


def instances_table(summary):
    rows = []
    for name, r in summary["main_comparison"].items():
        fam, size, kind = INSTANCE_INFO[name]
        ref = r["opt_value"]
        ref_s = sci(ref) if kind == "sci" else fr(ref)
        tol = r["tol"]
        tol_s = sci(tol) if kind == "sci" else fr(tol)
        rows.append(f"{fam} & {name} & {size} & {ref_s} & {tol_s} \\\\")
    body = "\n".join(rows)
    return r"""\begin{table}[H]
\centering
\caption{Instances retenues et seuils de succès.}
\label{tab:instances}
\small
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{llccc}
\toprule
\textbf{Famille} & \textbf{Instance} & \textbf{Taille} &
\textbf{Référence $V^*$} & \textbf{Tolérance $\tau$} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def speed_table(summary):
    rows = []
    for name, r in summary["main_comparison"].items():
        rows.append(
            f"{name} & {fr(r['base']['conv_gen_95'], 1)} & "
            f"{fr(r['hybrid']['conv_gen_95'], 1)} & "
            f"{fr(r['base']['conv_gen_tol'], 1)} & "
            f"{fr(r['hybrid']['conv_gen_tol'], 1)} \\\\"
        )
    body = "\n".join(rows)
    return r"""\begin{table}[H]
\centering
\caption{Vitesse de convergence moyenne (en générations, 30 exécutions).}
\label{tab:speed}
\small
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{lcccc}
\toprule
\textbf{Instance} & \multicolumn{2}{c}{\textbf{95 \% de l'amélioration}} &
\multicolumn{2}{c}{\textbf{Atteinte du seuil $\tau$}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
 & \textbf{Base} & \textbf{Hybride} & \textbf{Base} & \textbf{Hybride} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def best_table(summary):
    rows = []
    for name, r in summary["main_comparison"].items():
        kind = "sci" if r["family"] == "Continu" else "real"
        bb, bh = r["base"]["best"], r["hybrid"]["best"]
        if kind == "sci":
            bbs, bhs = sci(bb), sci(bh)
        else:
            bbs, bhs = fr(bb), fr(bh)
        gain = 100.0 * (bb - bh) / bb if bb != 0 else 0.0
        rows.append(f"{name} & {bbs} & {bhs} & {fr(gain, 1)} \\\\")
    body = "\n".join(rows)
    return r"""\begin{table}[H]
\centering
\caption{Meilleure valeur trouvée sur les 30 exécutions.}
\label{tab:best}
\small
\renewcommand{\arraystretch}{1.2}
\begin{tabular}{lccc}
\toprule
\textbf{Instance} & \textbf{Meilleure (base)} & \textbf{Meilleure (hybride)} &
\textbf{Gain relatif} \\
 & & & (\%) \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def main():
    with open(os.path.join(RESULTS_DIR, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)

    outputs = {
        "tab_instances.tex": instances_table(summary),
        "tab_main.tex": main_table(summary),
        "tab_best.tex": best_table(summary),
        "tab_speed.tex": speed_table(summary),
        "tab_fixed.tex": fixed_table(summary),
        "tab_times.tex": time_table(summary),
        "tab_sens_alpha.tex": sens_table(
            summary, "alpha",
            "Sensibilité au taux d'apprentissage $\\alpha$ ($p_{\\min} = 0{,}05$).",
            "tab:sens-alpha"),
        "tab_sens_pmin.tex": sens_table(
            summary, "p_min",
            "Sensibilité au plancher de diversité $p_{\\min}$ ($\\alpha = 0{,}3$).",
            "tab:sens-pmin"),
    }
    for fname, content in outputs.items():
        path = os.path.join(RESULTS_DIR, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print("écrit :", path)


if __name__ == "__main__":
    main()
