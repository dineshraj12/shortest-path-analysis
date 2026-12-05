from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

ALGORITHMS = [
    "Dijkstra",
    "A* Zero",
    "A* Euclidean",
    "Bidirectional Dijkstra"
]


def load_results():
    df = pd.read_csv(
        RESULTS_DIR / "experiment_results.csv"
    )

    return df


def summarize_results(df):
    metrics = [
        "runtime_ms",
        "peak_memory_mib",
        "expanded",
        "cost"
    ]

    summary = df.groupby(
        ["vertices", "k", "algorithm"]
    )[metrics].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        RESULTS_DIR / "summary_by_configuration.csv",
        index=False
    )

    overall = df.groupby("algorithm")[metrics].agg(
        ["mean", "std"]
    )

    overall.to_csv(
        RESULTS_DIR / "overall_summary.csv"
    )

    return summary


def plot_scaling(summary, metric, ylabel, title):

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5)
    )

    for ax, k in zip(axes, [4, 8, 16]):

        subset = summary[summary["k"] == k]

        for algorithm in ALGORITHMS:

            data = subset[
                subset["algorithm"] == algorithm
            ].sort_values("vertices")

            ax.errorbar(
                data["vertices"],
                data[f"{metric}_mean"],
                yerr=data[f"{metric}_std"],
                marker="o",
                capsize=3,
                label=algorithm
            )

        ax.set_xscale("log")
        ax.set_xlabel("Number of vertices")
        ax.set_ylabel(ylabel)
        ax.set_title(f"k = {k}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{metric}_scaling.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_speedup(df):

    paired = df.pivot(
        index=["vertices", "k", "seed"],
        columns="algorithm",
        values="runtime_ms"
    ).reset_index()

    paired["speedup"] = (
        paired["Dijkstra"] / paired["A* Euclidean"]
    )

    speedup = paired.groupby(
        ["vertices", "k"]
    )["speedup"].median().reset_index()

    speedup.to_csv(
        RESULTS_DIR / "median_paired_speedup.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for k in [4, 8, 16]:

        data = speedup[
            speedup["k"] == k
        ].sort_values("vertices")

        ax.plot(
            data["vertices"],
            data["speedup"],
            marker="o",
            label=f"k = {k}"
        )

    ax.axhline(
        1,
        linestyle="--",
        color="gray",
        label="Equal performance"
    )

    ax.set_xscale("log")
    ax.set_xlabel("Number of vertices")
    ax.set_ylabel("Median runtime speedup")
    ax.set_title("A* Euclidean Speedup over Dijkstra")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "astar_speedup.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    FIGURES_DIR.mkdir(
        parents=True, exist_ok=True
    )

    df = load_results()

    summary = summarize_results(df)

    plot_scaling(
        summary,
        "runtime_ms",
        "Runtime (ms)",
        "Runtime vs Graph Size"
    )

    plot_scaling(
        summary,
        "peak_memory_mib",
        "Peak traced memory (MiB)",
        "Memory Usage vs Graph Size"
    )

    plot_scaling(
        summary,
        "expanded",
        "Vertex processing events",
        "Search Effort vs Graph Size"
    )

    plot_speedup(df)

    print("Analysis completed successfully!")
    print("Records analyzed:", len(df))
    print("Configurations:", len(summary))
    print("Figures saved to:", FIGURES_DIR)
    print("Summary files saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()