"""
Generate publication-quality IEEE figures (300 DPI PNG + vector PDF) directly
from raw experimental JSON logs in experiments/results/.
Uses colorblind-safe Okabe-Ito palette and crisp academic typography.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# Clean publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

COLORS = {
    "DI-CF-DFL (Ours)": "#0072B2",          # strong blue
    "Online DI-ACF-DFL (g=0.05)": "#0072B2",
    "DI-CF-TwoStage (Abl.)": "#56B4E9",     # sky blue
    "Static DI-CF-DFL": "#56B4E9",
    "Param-Conf RO (Joint)": "#D55E00",     # vermillion
    "Param-Conf RO (Marg.)": "#E69F00",     # orange
    "QSLO (q=1-a)": "#009E73",              # bluish green
    "QSLO (Static q=0.90)": "#009E73",
    "QSLO (Bonf. q)": "#006B4E",
    "FA-DFL (lam=0.9)": "#CC79A7",          # reddish purple
    "FA-DFL (Static, lam=0.85)": "#CC79A7",
    "FA-DFL (lam=0.7)": "#AA4499",
    "Post-hoc Penalty (Hu)": "#882255",
    "SPO+ (Mean Constr.)": "#999933",
    "Two-Stage (MSE)": "#666666",
}


def save_fig(fig, basename):
    os.makedirs("paper/figures", exist_ok=True)
    fig.savefig(f"paper/figures/{basename}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"paper/figures/{basename}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved paper/figures/{basename}.png and .pdf")


def make_fig1_scaling(exp1):
    ms = [1, 3, 5, 10]
    m_keys = [str(m) for m in ms]
    data = exp1["exp1a_scaling"]

    plot_methods = [
        ("DI-CF-DFL (Ours)", "o-", 2.2),
        ("DI-CF-TwoStage (Abl.)", "s--", 1.6),
        ("Param-Conf RO (Joint)", "^-", 1.9),
        ("Param-Conf RO (Marg.)", "v:", 1.5),
        ("QSLO (q=1-a)", "D-.", 1.6),
        ("FA-DFL (lam=0.9)", "P--", 1.6),
        ("Two-Stage (MSE)", "x:", 1.4),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Panel (a): Joint Feasibility Rate vs m
    ax = axes[0]
    ax.axhline(0.90, color="#111111", linestyle="-", linewidth=1.3, label="Target $1-\\alpha = 0.90$")
    for meth, fmt, lw in plot_methods:
        means = [data[k][meth]["jfr"]["mean"] for k in m_keys]
        stds = [data[k][meth]["jfr"]["std"] for k in m_keys]
        ax.errorbar(ms, means, yerr=stds, fmt=fmt, linewidth=lw, markersize=5.5,
                    capsize=2.5, color=COLORS.get(meth, "#333333"), label=meth)
    ax.set_xlabel("Number of Coupled Uncertain Constraints ($m$)")
    ax.set_ylabel("Joint Feasibility Rate (JFR)")
    ax.set_title("(a) Joint Feasibility Scaling ($\\alpha = 0.10$)")
    ax.set_xticks(ms)
    ax.set_ylim(0.0, 1.04)

    # Panel (b): Feasible Normalized Value (FNV) vs m
    ax = axes[1]
    for meth, fmt, lw in plot_methods:
        means = [data[k][meth]["fnv"]["mean"] for k in m_keys]
        stds = [data[k][meth]["fnv"]["std"] for k in m_keys]
        ax.errorbar(ms, means, yerr=stds, fmt=fmt, linewidth=lw, markersize=5.5,
                    capsize=2.5, color=COLORS.get(meth, "#333333"), label=meth)
    ax.set_xlabel("Number of Coupled Uncertain Constraints ($m$)")
    ax.set_ylabel("Feasible Normalized Value (FNV, higher = better)")
    ax.set_title("(b) Safe Effective Decision Value vs. Constraint Coupling")
    ax.set_xticks(ms)
    ax.set_ylim(0.0, 1.02)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig1_multiconstraint_scaling")


def make_fig2_pareto_and_ablation(exp1):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # Panel (a): Feasibility vs. Safe Regret (1 - FNV) scatter at m=5
    ax = axes[0]
    d5 = exp1["exp1a_scaling"]["5"]
    ax.axvspan(0.90, 1.02, color="#E8F4FA", alpha=0.75, label="Certified Region ($\\mathrm{JFR} \\geq 0.90$)")
    ax.axvline(0.90, color="#0072B2", linestyle="--", linewidth=1.2)

    markers = {
        "DI-CF-DFL (Ours)": ("*", 170),
        "DI-CF-TwoStage (Abl.)": ("s", 65),
        "Param-Conf RO (Joint)": ("^", 75),
        "Param-Conf RO (Marg.)": ("v", 65),
        "QSLO (q=1-a)": ("D", 65),
        "QSLO (Bonf. q)": ("d", 65),
        "FA-DFL (lam=0.9)": ("P", 70),
        "FA-DFL (lam=0.7)": ("p", 60),
        "Post-hoc Penalty (Hu)": ("X", 65),
        "SPO+ (Mean Constr.)": ("h", 65),
        "Two-Stage (MSE)": ("o", 55),
    }

    label_offsets = {
        "Param-Conf RO (Joint)": (0.72, 0.93, "right"),
        "Two-Stage (MSE)": (0.37, 0.69, "left"),
        "SPO+ (Mean Constr.)": (0.43, 0.59, "left"),
        "QSLO (Bonf. q)": (0.83, 0.50, "right"),
        "FA-DFL (lam=0.7)": (0.55, 0.45, "right"),
        "FA-DFL (lam=0.9)": (0.67, 0.36, "right"),
        "QSLO (q=1-a)": (0.82, 0.39, "right"),
        "Param-Conf RO (Marg.)": (0.82, 0.31, "right"),
        "DI-CF-TwoStage (Abl.)": (0.78, 0.23, "right"),
        "Post-hoc Penalty (Hu)": (0.80, 0.14, "right"),
        "DI-CF-DFL (Ours)": (0.75, 0.06, "right"),
    }

    for meth, (mk, sz) in markers.items():
        if meth not in d5:
            continue
        x = d5[meth]["jfr"]["mean"]
        y = d5[meth]["safe_regret"]["mean"]
        ax.scatter(x, y, s=sz, marker=mk, color=COLORS.get(meth, "#444444"),
                   edgecolor="black", linewidth=0.6, zorder=4)
        short = meth.replace(" (Abl.)", "").replace(" (Mean Constr.)", "")
        tx, ty, ha = label_offsets.get(meth, (x + 0.015, y + 0.01, "left"))
        fw = "bold" if meth == "DI-CF-DFL (Ours)" else "normal"
        ax.annotate(
            short, (x, y), xytext=(tx, ty), fontsize=7.1, ha=ha, fontweight=fw,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3)
            if abs(tx - x) > 0.04 or abs(ty - y) > 0.04 else None,
        )

    ax.set_xlabel("Joint Feasibility Rate (JFR, higher = safer)")
    ax.set_ylabel("Safe Regret ($1 - \\mathrm{FNV}$, lower = better)")
    ax.set_title("(a) Feasibility–Regret Frontier ($m=5, \\alpha=0.10$)")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(0.0, 1.02)

    # Panel (b): Exp 1B Ablation (ConstraintOnly vs Joint Linear vs Joint Nonlin)
    ax = axes[1]
    ab = exp1["exp1b_ablation"]
    regimes = ["ConstraintOnly_deg3", "Joint_deg1_Linear", "Joint_deg3_Nonlin"]
    r_labels = ["Constraint-Only\n($c$ Known)", "Joint Uncertain\n(Linear, deg=1)", "Joint Uncertain\n(Misspec., deg=3)"]
    comp_meths = ["DI-CF-DFL (Ours)", "DI-CF-TwoStage (Abl.)", "QSLO (q=1-a)", "Param-Conf RO (Joint)"]
    x_pos = np.arange(len(regimes))
    width = 0.19

    for j, meth in enumerate(comp_meths):
        means = [ab[r][meth]["fnv"]["mean"] for r in regimes]
        stds = [ab[r][meth]["fnv"]["std"] for r in regimes]
        offset = (j - 1.5) * width
        ax.bar(x_pos + offset, means, width, yerr=stds, capsize=2.5,
               color=COLORS.get(meth, "#555555"), edgecolor="black", linewidth=0.5, label=meth)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(r_labels)
    ax.set_ylabel("Feasible Normalized Value (FNV)")
    ax.set_title("(b) Joint Uncertainty & Misspecification Ablation ($m=5$)")
    ax.set_ylim(0.0, 1.08)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "fig2_pareto_and_ablation")


def make_fig3_calibration_alpha(exp1):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))

    # Panel (a): Target Risk Level alpha sweep
    ax = axes[0]
    al_data = exp1["exp1c_alpha"]
    alphas = [0.05, 0.10, 0.20]
    targets = [1.0 - a for a in alphas]
    x_pos = np.arange(len(alphas))
    w = 0.24

    for j, meth in enumerate(["DI-CF-DFL (Ours)", "Param-Conf RO (Joint)", "QSLO (q=1-a)"]):
        jfrs = [al_data[str(a)][meth]["jfr"]["mean"] for a in alphas]
        jfr_s = [al_data[str(a)][meth]["jfr"]["std"] for a in alphas]
        fnvs = [al_data[str(a)][meth]["fnv"]["mean"] for a in alphas]
        ax.bar(x_pos + (j - 1) * w, jfrs, w, yerr=jfr_s, capsize=2.5,
               color=COLORS.get(meth, "#444"), edgecolor="black", linewidth=0.5, label=meth)
        for xi, (jf, fn) in enumerate(zip(jfrs, fnvs)):
            ax.text(xi + (j - 1) * w, jf + 0.025, f"FNV\n{fn:.2f}", ha="center", va="bottom", fontsize=6.5)

    for xi, tgt in enumerate(targets):
        ax.plot([xi - 0.38, xi + 0.38], [tgt, tgt], color="black", linestyle="--", linewidth=1.4)
    ax.plot([], [], color="black", linestyle="--", linewidth=1.4, label="Target $1-\\alpha$")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"$\\alpha={a:.2f}$\n(target {1-a:.2f})" for a in alphas])
    ax.set_ylabel("Empirical Joint Feasibility Rate (JFR)")
    ax.set_title("(a) Target Risk Calibration ($m=5$, Annotated w/ FNV)")
    ax.set_ylim(0.0, 1.15)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.9)

    # Panel (b): Calibration sample size n_cal sweep + NMR & Envelope Slack
    ax = axes[1]
    nc_data = exp1["exp1c_ncal"]
    ncs = [40, 100, 200, 400]
    jfr_m = [nc_data[str(n)]["DI-CF-DFL (Ours)"]["jfr"]["mean"] for n in ncs]
    jfr_s = [nc_data[str(n)]["DI-CF-DFL (Ours)"]["jfr"]["std"] for n in ncs]
    fnv_m = [nc_data[str(n)]["DI-CF-DFL (Ours)"]["fnv"]["mean"] for n in ncs]
    fnv_s = [nc_data[str(n)]["DI-CF-DFL (Ours)"]["fnv"]["std"] for n in ncs]
    nmr_m = [nc_data[str(n)]["DI-CF-DFL (Ours)"]["nmr"]["mean"] for n in ncs]
    slk_m = [nc_data[str(n)]["DI-CF-DFL (Ours)"]["cal_env_slack"]["mean"] for n in ncs]

    ax.axhline(0.90, color="black", linestyle="--", linewidth=1.2, label="Target $1-\\alpha=0.90$")
    ax.errorbar(ncs, jfr_m, yerr=jfr_s, fmt="o-", color="#0072B2", linewidth=2.0, capsize=3, label="DI-CF-DFL JFR")
    ax.errorbar(ncs, fnv_m, yerr=fnv_s, fmt="s-", color="#009E73", linewidth=1.8, capsize=3, label="DI-CF-DFL FNV")
    ax.plot(ncs, nmr_m, "^--", color="#D55E00", linewidth=1.5, label="Non-Monotonicity Rate (NMR)")
    ax.plot(ncs, slk_m, "d:", color="#CC79A7", linewidth=1.5, label="Envelope Slack $\\Delta_{\\mathrm{env}}$")
    ax.set_xlabel("Calibration Set Size ($n_{\\mathrm{cal}}$)")
    ax.set_ylabel("Rate / Normalized Metric")
    ax.set_title("(b) Finite-Sample Stability & Monotonicity Audit ($m=5$)")
    ax.set_xticks(ncs)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="center right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig3_calibration_and_alpha")


def make_fig4_india_grid(exp2):
    dates = [datetime.strptime(d, "%Y-%m-%d") for d in exp2["dates_test"]]
    monsoon = np.array(exp2["monsoon_mask"], dtype=bool)
    trajs = exp2["trajectories_seed0"]
    alpha = exp2["alpha"]
    T = len(dates)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    # Panel (a): Rolling 60-day Joint Feasibility Rate across 2024-2025 monsoons
    ax = axes[0]
    w = 60
    # Shade monsoon periods (Jun-Sep 2024 & Jun-Sep 2025)
    in_seg = False
    seg_start = None
    first_shade = True
    for i, flag in enumerate(monsoon):
        if flag and not in_seg:
            seg_start = dates[i]
            in_seg = True
        elif not flag and in_seg:
            ax.axvspan(seg_start, dates[i - 1], color="#D6EAF8", alpha=0.55,
                       label="Southwest Monsoon Shift" if first_shade else None)
            first_shade = False
            in_seg = False
    if in_seg:
        ax.axvspan(seg_start, dates[-1], color="#D6EAF8", alpha=0.55)

    ax.axhline(1.0 - alpha, color="black", linestyle="--", linewidth=1.3, label="Target $1-\\alpha=0.90$")

    for meth, ls, lw in [
        ("Online DI-ACF-DFL (g=0.05)", "-", 2.2),
        ("Static DI-CF-DFL", "--", 1.8),
        ("QSLO (Static q=0.90)", "-.", 1.6),
        ("FA-DFL (Static, lam=0.85)", ":", 1.7),
        ("Two-Stage (MSE)", ":", 1.3),
    ]:
        if meth not in trajs:
            continue
        f_arr = np.array(trajs[meth]["feas"], dtype=np.float64)
        roll = np.convolve(f_arr, np.ones(w) / w, mode="valid")
        ax.plot(dates[w - 1 :], roll, linestyle=ls, linewidth=lw,
                color=COLORS.get(meth, "#444"), label=meth)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_ylabel("60-Day Rolling Joint Feasibility Rate")
    ax.set_title("(a) India ERA5 Grid Dispatch Under Monsoon Shift")
    ax.set_ylim(0.15, 1.03)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.92)

    # Panel (b): Cumulative violation rate vs exact Theorem 2 analytical upper bound
    ax = axes[1]
    t_axis = np.arange(1, T + 1)
    ax.axhline(alpha, color="black", linestyle=":", linewidth=1.2, label="Target Risk $\\alpha = 0.10$")

    gam_styles = [
        (0.02, "#56B4E9"),
        (0.05, "#0072B2"),
        (0.10, "#009E73"),
    ]
    for gam, col in gam_styles:
        key = f"Online DI-ACF-DFL (g={gam:.2f})"
        if key not in trajs:
            continue
        v_act = 1.0 - np.array(trajs[key]["feas"], dtype=np.float64)
        cum_v = np.cumsum(v_act) / t_axis
        thm2 = alpha + (alpha + gam * (1.0 - alpha)) / (gam * t_axis)
        ax.plot(t_axis, cum_v, "-", color=col, linewidth=2.0, label=f"Empirical Viol. ($\\gamma={gam:.2f}$)")
        ax.plot(t_axis, np.minimum(thm2, 0.55), "--", color=col, linewidth=1.1, alpha=0.8,
                label=f"Thm. 2 Bound ($\\gamma={gam:.2f}$)")

    # Static DI-CF-DFL cumulative violation for stark contrast
    if "Static DI-CF-DFL" in trajs:
        v_st = 1.0 - np.array(trajs["Static DI-CF-DFL"]["feas"], dtype=np.float64)
        ax.plot(t_axis, np.cumsum(v_st) / t_axis, "-.", color="#D55E00", linewidth=1.8, label="Static DI-CF-DFL Viol.")

    ax.set_xlabel("Online Deployment Horizon $t$ (Consecutive Days, May 2024–Dec 2025)")
    ax.set_ylabel("Cumulative Joint Violation Rate")
    ax.set_title("(b) Empirical Violation vs. Exact Theorem 2 Bound")
    ax.set_ylim(0.0, 0.42)
    ax.legend(loc="upper right", fontsize=7.0, ncol=1, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig4_india_grid_shift")


def make_fig5_solver_ablation(exp3):
    configs = ["m1_d14", "m3_d14", "m5_d14", "m5_d24"]
    c_labels = ["$m=1, d=14$", "$m=3, d=14$", "$m=5, d=14$", "$m=5, d=24$"]
    solvers = [
        ("Exact MILP (HiGHS)", "#0072B2"),
        ("LP-Relax + Rounding", "#009E73"),
        ("bSB + Feasibility Repair", "#E69F00"),
        ("bSB Pure QUBO (Goto 2021)", "#D55E00"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    x = np.arange(len(configs))
    w = 0.19

    # Panel (a): FNV with JFR annotated
    ax = axes[0]
    for j, (sname, col) in enumerate(solvers):
        means = [exp3[c][sname]["fnv"]["mean"] for c in configs]
        stds = [exp3[c][sname]["fnv"]["std"] for c in configs]
        jfrs = [exp3[c][sname]["jfr"]["mean"] for c in configs]
        offset = (j - 1.5) * w
        ax.bar(x + offset, means, w, yerr=stds, capsize=2.2, color=col, edgecolor="black", linewidth=0.5, label=sname)
        for xi, (mv, jf) in enumerate(zip(means, jfrs)):
            ax.text(xi + offset, mv + 0.025, f"{jf:.2f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_ylabel("Feasible Normalized Value (FNV)")
    ax.set_title("(a) Decision Quality Across Solvers (Bar Labels = JFR)")
    ax.set_ylim(0.0, 1.12)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (b): Calibration runtime (log scale)
    ax = axes[1]
    for j, (sname, col) in enumerate(solvers):
        means = [exp3[c][sname]["cal_time_s"]["mean"] for c in configs]
        stds = [exp3[c][sname]["cal_time_s"]["std"] for c in configs]
        offset = (j - 1.5) * w
        ax.bar(x + offset, means, w, yerr=stds, capsize=2.2, color=col, edgecolor="black", linewidth=0.5, label=sname)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_ylabel("Calibration Wall-Clock Time (s, log scale)")
    ax.set_title("(b) Calibration Runtime Scaling Across Solvers")

    fig.tight_layout()
    save_fig(fig, "fig5_solver_ablation")


def main():
    with open("experiments/results/exp1_jmdkp_results.json", encoding="utf-8") as f:
        exp1 = json.load(f)
    with open("experiments/results/exp2_india_grid_shift_results.json", encoding="utf-8") as f:
        exp2 = json.load(f)
    with open("experiments/results/exp3_solver_ablation_results.json", encoding="utf-8") as f:
        exp3 = json.load(f)

    make_fig1_scaling(exp1)
    make_fig2_pareto_and_ablation(exp1)
    make_fig3_calibration_alpha(exp1)
    make_fig4_india_grid(exp2)
    make_fig5_solver_ablation(exp3)
    print("All 5 publication figures generated successfully.")


if __name__ == "__main__":
    main()
