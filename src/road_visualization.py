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


def main():

    FIGURES_DIR.mkdir(
        parents=True, exist_ok=True
    )

    df = pd.read_csv(
        RESULTS_DIR / "road_experiment_results.csv"
    )

    metrics = [
        "runtime_ms",
        "peak_memory_mib",
        "expanded",
        "cost"
    ]

    summary = df.groupby(
        "algorithm"
    )[metrics].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reindex(ALGORITHMS)

    summary.to_csv(
        RESULTS_DIR / "road_summary.csv"
    )

    labels = [
        "Dijkstra",
        "A* Zero",
        "A* Euclidean",
        "Bidirectional\nDijkstra"
    ]

    colors = [
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red"
    ]

    comparisons = [
        (
            "runtime_ms",
            "Runtime (ms)",
            "Average Runtime"
        ),
        (
            "peak_memory_mib",
            "Peak traced memory (MiB)",
            "Average Memory Usage"
        ),
        (
            "expanded",
            "Vertex processing events",
            "Average Search Effort"
        )
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 6)
    )

    for ax, (metric, ylabel, title) in zip(
        axes, comparisons
    ):

        means = summary[f"{metric}_mean"]
        deviations = summary[f"{metric}_std"]

        ax.bar(
            labels,
            means,
            yerr=deviations,
            capsize=5,
            color=colors
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(
            axis="y",
            alpha=0.3
        )

    fig.suptitle(
        "Shortest-Path Performance on Ajax Road Network",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "road_performance_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    paired = df.pivot(
        index="seed",
        columns="algorithm",
        values="runtime_ms"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    for algorithm, color in zip(
        ALGORITHMS, colors
    ):
        ax.plot(
            paired.index + 1,
            paired[algorithm],
            marker="o",
            color=color,
            label=algorithm
        )

    ax.set_xlabel("Query number")
    ax.set_ylabel("Runtime (ms)")
    ax.set_title("Runtime Across 10 Road Network Queries")
    ax.set_xticks(range(1, 11))
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "road_query_runtime.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Road network analysis completed!")
    print("Records analyzed:", len(df))
    print("All costs match:", df["cost_matches"].all())

    print("\nAverage performance:")
    print(
        df.groupby("algorithm")[
            ["runtime_ms", "peak_memory_mib", "expanded"]
        ].mean().round(4).to_string()
    )

    print("\nFigures and summary saved successfully.")


if __name__ == "__main__":
    main()
