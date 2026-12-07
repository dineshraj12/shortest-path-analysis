from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_FIG = ROOT / "report" / "figures"
OUT_TAB = ROOT / "report" / "tables"

ALGS = ["Dijkstra", "A* Zero", "A* Euclidean", "Bidirectional Dijkstra"]
SHORT = {
    "Dijkstra": "Dijkstra",
    "A* Zero": "A$^*$-Zero",
    "A* Euclidean": "A$^*$-Euclid",
    "Bidirectional Dijkstra": "Bidir.\\ Dijkstra",
}
PLOT_LABEL = {
    "Dijkstra": "Dijkstra",
    "A* Zero": "A* Zero",
    "A* Euclidean": "A* Euclidean",
    "Bidirectional Dijkstra": "Bidirectional Dijkstra",
}
COLORS = {
    "Dijkstra": "tab:blue",
    "A* Zero": "tab:orange",
    "A* Euclidean": "tab:green",
    "Bidirectional Dijkstra": "tab:red",
}
K_VALUES = [4, 8, 16]
SIDE = 1000.0  # side length of the synthetic coordinate square

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "font.family": "serif",
    "mathtext.fontset": "cm",
})


def wide(df, metric, index):
    return df.pivot_table(index=index, columns="algorithm", values=metric)


def save(fig, name):
    fig.savefig(OUT_FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_table(name, text):
    (OUT_TAB / f"{name}.tex").write_text(text, encoding="utf-8")


def ellipse_ratio(detour, samples=2_000_000, seed=0):
    """Area of {v : detour*|sv| + |vt| <= detour*|st|} divided by the
    Dijkstra disk area pi*|st|^2, for |st| = 1 (Monte Carlo estimate)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.6, 2.6, size=(samples, 2))
    r1 = np.hypot(pts[:, 0], pts[:, 1])
    r2 = np.hypot(pts[:, 0] - 1.0, pts[:, 1])
    inside = (detour * r1 + r2) <= detour
    return inside.mean() * 4.2 ** 2 / np.pi


# ---------------------------------------------------------------------------
# Synthetic benchmark
# ---------------------------------------------------------------------------

def synthetic(df):
    idx = ["vertices", "k", "seed"]
    rt = wide(df, "runtime_ms", idx)
    ex = wide(df, "expanded", idx)
    mem = wide(df, "peak_memory_mib", idx)
    inst = df.drop_duplicates(idx).set_index(idx).sort_index()
    rt, ex, mem = rt.sort_index(), ex.sort_index(), mem.sort_index()
    n = pd.Series(ex.index.get_level_values("vertices"), index=ex.index)
    detour = inst["cost"] / inst["straight_line_distance"]
    stats = {}

    # --- Table: overall paired comparison --------------------------------
    rows = []
    for a in ALGS[1:]:
        sp = rt["Dijkstra"] / rt[a]
        exr = ex[a] / ex["Dijkstra"]
        memr = mem[a] / mem["Dijkstra"]
        p = wilcoxon(rt["Dijkstra"], rt[a]).pvalue
        wins = int((rt[a] < rt["Dijkstra"]).sum())
        q1, q3 = sp.quantile([0.25, 0.75])
        stats[a] = dict(speedup=sp.median(), exr=exr.median(),
                        memr=memr.median(), wins=wins, p=p)
        p_txt = f"{p:.1e}".replace("e-0", "e-").split("e")
        p_txt = f"${p_txt[0]}\\times10^{{{int(p_txt[1])}}}$"
        rows.append(
            f"{SHORT[a]} & {sp.median():.2f} & [{q1:.2f}, {q3:.2f}] & "
            f"{exr.median():.3f} & {memr.median():.2f} & {wins}/240 & {p_txt} \\\\"
        )
    write_table("overall_paired", "\n".join(rows))

    # --- Table: ratios by (n, k) ------------------------------------------
    g = ["vertices", "k"]
    a_ex = (ex["A* Euclidean"] / ex["Dijkstra"]).groupby(level=g).median()
    b_ex = (ex["Bidirectional Dijkstra"] / ex["Dijkstra"]).groupby(level=g).median()
    a_sp = (rt["Dijkstra"] / rt["A* Euclidean"]).groupby(level=g).median()
    b_sp = (rt["Dijkstra"] / rt["Bidirectional Dijkstra"]).groupby(level=g).median()
    lines = []
    for nv in sorted(df["vertices"].unique()):
        cells = []
        for k in K_VALUES:
            cells.append(f"{a_ex[(nv, k)]:.3f} & {a_sp[(nv, k)]:.2f}")
        for k in K_VALUES:
            cells.append(f"{b_ex[(nv, k)]:.2f} & {b_sp[(nv, k)]:.2f}")
        lines.append(f"{nv:,} & " + " & ".join(cells) + " \\\\")
    write_table("ratios_by_config", "\n".join(lines).replace(",", "{,}"))

    # --- Table: per-expansion cost by k -----------------------------------
    us = rt * 1000.0 / ex
    big = us[us.index.get_level_values("vertices") >= 5000]
    lines = []
    for k in K_VALUES:
        sub = big.xs(k, level="k")
        deg = inst.xs(k, level="k")["average_degree"].mean()
        vals = " & ".join(f"{sub[a].median():.1f}" for a in ALGS)
        lines.append(f"{k} & {deg:.1f} & {vals} \\\\")
    write_table("per_expansion", "\n".join(lines))
    stats["us_k"] = {k: big.xs(k, level="k").median().to_dict() for k in K_VALUES}

    # --- Table: empirical scaling exponents (log-log OLS, 95% CI) ---------
    lines = []
    logn = np.log(n.values)
    for a in ALGS:
        cells = []
        for frame in (ex, rt, mem):
            y = np.log(frame[a].values)
            X = np.column_stack([np.ones_like(logn), logn])
            beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
            s2 = resid @ resid / (len(y) - 2)
            se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
            cells.append(f"{beta[1]:.2f} $\\pm$ {1.96 * se:.2f}")
        lines.append(f"{SHORT[a]} & " + " & ".join(cells) + " \\\\")
    write_table("scaling_exponents", "\n".join(lines))

    # --- Table: heuristic tightness by k ----------------------------------
    a_ratio = ex["A* Euclidean"] / ex["Dijkstra"]
    lines = []
    for k in K_VALUES:
        dk = detour.xs(k, level="k").median()
        obs = a_ratio.xs(k, level="k").median()
        pred = ellipse_ratio(dk)
        stats.setdefault("detour", {})[k] = (dk, obs, pred)
        lines.append(f"{k} & {dk:.3f} & {obs:.3f} & {pred:.3f} \\\\")
    stats["spearman"] = pd.Series(detour.values).corr(
        pd.Series(a_ratio.values), method="spearman")
    write_table("heuristic_tightness", "\n".join(lines))

    # --- Table: bidirectional ratio by query distance ---------------------
    d = (inst["straight_line_distance"] / SIDE)
    b_ratio = ex["Bidirectional Dijkstra"] / ex["Dijkstra"]
    frac = ex["Dijkstra"] / n
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.5]
    labels = ["$<0.2$", "$0.2$--$0.4$", "$0.4$--$0.6$", "$0.6$--$0.8$", "$\\ge 0.8$"]
    cut = pd.cut(d.values, bins, labels=labels)
    tab = pd.DataFrame({"bi": b_ratio.values, "frac": frac.values,
                        "pred": np.minimum(np.pi * d.values ** 2, 1.0)})
    grp = tab.groupby(cut, observed=True)
    lines = []
    for lab, sub in grp:
        lines.append(f"{lab} & {len(sub)} & {sub['frac'].median():.3f} & "
                     f"{sub['pred'].median():.3f} & {sub['bi'].median():.3f} \\\\")
    write_table("bidir_by_distance", "\n".join(lines))

    # --- Figure: log-log runtime and expansions vs n ----------------------
    summ = df.groupby(["vertices", "k", "algorithm"]).agg(
        rt_med=("runtime_ms", "median"),
        rt_q1=("runtime_ms", lambda s: s.quantile(0.25)),
        rt_q3=("runtime_ms", lambda s: s.quantile(0.75)),
        ex_med=("expanded", "median"),
        mem_med=("peak_memory_mib", "median"),
    ).reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True)
    for j, k in enumerate(K_VALUES):
        for a in ALGS:
            s = summ[(summ.k == k) & (summ.algorithm == a)].sort_values("vertices")
            ls = "--" if a == "A* Zero" else "-"
            axes[0, j].plot(s.vertices, s.rt_med, ls, marker="o", ms=3,
                            color=COLORS[a], label=PLOT_LABEL[a])
            axes[0, j].fill_between(s.vertices, s.rt_q1, s.rt_q3,
                                    color=COLORS[a], alpha=0.12, lw=0)
            axes[1, j].plot(s.vertices, s.ex_med, ls, marker="o", ms=3,
                            color=COLORS[a])
        axes[0, j].set_title(f"$k={k}$")
        for i in range(2):
            axes[i, j].set_xscale("log")
            axes[i, j].set_yscale("log")
            axes[i, j].grid(True, which="major", alpha=0.3)
        axes[1, j].set_xlabel("Number of vertices $n$")
    axes[0, 0].set_ylabel("Runtime (ms)")
    axes[1, 0].set_ylabel("Vertices expanded")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    save(fig, "scaling_loglog")

    # --- Figure: speedup vs expansion reduction ---------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    styles = {4: "o", 8: "s", 16: "^"}
    for ax, a, sp, er in [
        (axes[0], "A* Euclidean", a_sp, a_ex),
        (axes[1], "Bidirectional Dijkstra", b_sp, b_ex),
    ]:
        for k in K_VALUES:
            x = sorted(df["vertices"].unique())
            ax.plot(x, [1 / er[(v, k)] for v in x], "--", marker=styles[k],
                    ms=3.5, color=COLORS[a], alpha=0.5)
            ax.plot(x, [sp[(v, k)] for v in x], "-", marker=styles[k],
                    ms=3.5, color=COLORS[a], label=f"$k={k}$")
        ax.axhline(1, color="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(PLOT_LABEL[a] + " vs. Dijkstra")
        ax.set_xlabel("Number of vertices $n$")
        ax.grid(True, which="major", alpha=0.3)
    axes[0].set_ylabel("Median paired ratio")
    handles = [plt.Line2D([], [], color="k", ls="-", label="runtime speedup"),
               plt.Line2D([], [], color="k", ls="--", alpha=0.5,
                          label="expansion reduction")]
    handles += [plt.Line2D([], [], color="k", ls="", marker=styles[k],
                           label=f"$k={k}$") for k in K_VALUES]
    axes[1].legend(handles=handles, loc="upper left", frameon=False, ncol=1)
    fig.tight_layout()
    save(fig, "speedup_vs_expansion")

    # --- Figure: search region vs query distance --------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for a, mk in [("Dijkstra", "o"), ("Bidirectional Dijkstra", "s"),
                  ("A* Euclidean", "^")]:
        axes[0].scatter(d.values, (ex[a] / n).values, s=7, marker=mk,
                        color=COLORS[a], alpha=0.55, lw=0, label=PLOT_LABEL[a])
    r = np.linspace(0, 1.4, 200)
    axes[0].plot(r, np.minimum(np.pi * r ** 2, 1), "k-", lw=0.9,
                 label=r"$\pi r^2$ (disk)")
    axes[0].plot(r, np.minimum(np.pi * r ** 2 / 2, 1), "k--", lw=0.9,
                 label=r"$\pi r^2/2$ (two half-disks)")
    axes[0].set_xlabel(r"Normalised straight-line distance $r=\|st\|/L$")
    axes[0].set_ylabel("Fraction of vertices expanded")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlim(0, 1.75)
    axes[0].legend(frameon=False, loc="center right", fontsize=6.5)
    axes[0].grid(True, alpha=0.3)

    for k, mk in zip(K_VALUES, ["o", "s", "^"]):
        m = detour.index.get_level_values("k") == k
        axes[1].scatter(detour.values[m], a_ratio.values[m], s=8, marker=mk,
                        alpha=0.6, lw=0, label=f"$k={k}$")
    grid = 1.0 + np.geomspace(0.003, detour.max() - 1.0, 30)
    axes[1].plot(grid, [ellipse_ratio(g, samples=1_000_000) for g in grid],
                 "k-", lw=0.9, label="ellipse model")
    axes[1].set_xlim(0.99, detour.max() + 0.05)
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"Detour ratio $\delta = c(s,t)/\|st\|$")
    axes[1].set_ylabel("A* Euclidean / Dijkstra expansions")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    save(fig, "search_geometry")

    # --- Figure: memory vs n (k = 8) ------------------------------------
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for a in ALGS:
        s = summ[(summ.k == 8) & (summ.algorithm == a)].sort_values("vertices")
        ls = "--" if a == "A* Zero" else "-"
        ax.plot(s.vertices, s.mem_med, ls, marker="o", ms=3, color=COLORS[a],
                label=PLOT_LABEL[a])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of vertices $n$")
    ax.set_ylabel("Peak traced memory (MiB)")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, "memory_k8")

    stats["n_records"] = len(df)
    stats["all_match"] = bool(df["cost_matches"].all())
    stats["frac_dijkstra"] = frac.median()
    return stats


# ---------------------------------------------------------------------------
# Road network
# ---------------------------------------------------------------------------

def road(df):
    rt = wide(df, "runtime_ms", "seed")
    ex = wide(df, "expanded", "seed")
    mem = wide(df, "peak_memory_mib", "seed")
    inst = df.drop_duplicates("seed").set_index("seed").sort_index()
    detour = inst["cost"] / inst["heuristic_distance_m"]
    stats = {"detour_median": detour.median(), "detour_min": detour.min(),
             "detour_max": detour.max(), "all_match": bool(df["cost_matches"].all())}

    lines = []
    for a in ALGS:
        sp = (rt["Dijkstra"] / rt[a]).median()
        er = (ex[a] / ex["Dijkstra"]).median()
        mr = (mem[a] / mem["Dijkstra"]).median()
        wins = "--" if a == "Dijkstra" else f"{int((rt[a] < rt['Dijkstra']).sum())}/10"
        lines.append(
            f"{SHORT[a]} & {rt[a].mean():.2f} & {rt[a].median():.2f} & "
            f"{ex[a].mean():.0f} & {mem[a].mean() * 1024:.0f} & "
            f"{sp:.2f} & {er:.3f} & {mr:.2f} & {wins} \\\\"
        )
        stats[a] = dict(speedup=sp, exr=er, memr=mr)
    write_table("road_summary", "\n".join(lines))

    # Per-query figure
    order = inst["cost"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(order))
    width = 0.2
    for i, a in enumerate(ALGS):
        axes[0].bar(x + (i - 1.5) * width, ex.loc[order, a], width,
                    color=COLORS[a], label=PLOT_LABEL[a])
        axes[1].plot(x, rt.loc[order, a], "--o" if a == "A* Zero" else "-o",
                     ms=3, color=COLORS[a])
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c / 1000:.1f}" for c in inst.loc[order, "cost"]],
                           rotation=45)
        ax.set_xlabel("Query (sorted by shortest-path length, km)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Vertices expanded")
    axes[1].set_ylabel("Median runtime (ms)")
    axes[0].set_ylim(0, ex.values.max() * 1.35)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, "road_per_query")
    return stats


def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    syn = synthetic(pd.read_csv(RESULTS / "experiment_results.csv"))
    rd = road(pd.read_csv(RESULTS / "road_experiment_results.csv"))

    print("Synthetic records:", syn["n_records"], "all costs match:", syn["all_match"])
    for a in ALGS[1:]:
        print(f"  {a}: {syn[a]}")
    print("  detour (k: median detour, observed A* ratio, model):", syn["detour"])
    print("  spearman(detour, A* ratio):", round(syn["spearman"], 3))
    print("  per-expansion us by k:", syn["us_k"])
    print("Road:", rd)


if __name__ == "__main__":
    main()
