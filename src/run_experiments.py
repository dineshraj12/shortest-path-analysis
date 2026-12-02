
import argparse
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.graph_generator import generate_graph
from src.dijkstra import dijkstra
from src.astar import (
    astar,
    zero_heuristic,
    euclidean_heuristic
)
from src.bidirectional import bidirectional_dijkstra
from src.metrics import benchmark_algorithm


GRAPH_SIZES = [
    100, 500, 1000, 5000,
    10000, 25000, 50000, 100000
]

K_VALUES = [4, 8, 16]
SEEDS = list(range(10))

RESULTS_DIR = Path("results")


def select_source_target(n_vertices, seed):
    rng = random.Random(seed)

    source, target = rng.sample(
        range(n_vertices), 2
    )

    return source, target


def get_algorithms(
    graph, coordinates, source, target
):
    return [
        (
            "Dijkstra",
            dijkstra,
            (graph, source, target)
        ),
        (
            "A* Zero",
            astar,
            (
                graph, coordinates,
                source, target,
                zero_heuristic
            )
        ),
        (
            "A* Euclidean",
            astar,
            (
                graph, coordinates,
                source, target,
                euclidean_heuristic
            )
        ),
        (
            "Bidirectional Dijkstra",
            bidirectional_dijkstra,
            (graph, source, target)
        )
    ]


def run_experiments(
    graph_sizes,
    k_values,
    seeds,
    repeats=3,
    output_file="experiment_results.csv"
):
    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    output_path = RESULTS_DIR / output_file

    records = []

    total_runs = (
        len(graph_sizes)
        * len(k_values)
        * len(seeds)
        * 4
    )

    completed = 0

    for n_vertices in graph_sizes:

        for k in k_values:

            for seed in seeds:

                print(
                    f"\nGenerating graph: "
                    f"n={n_vertices}, "
                    f"k={k}, seed={seed}",
                    flush=True
                )

                graph, coordinates = generate_graph(
                    n_vertices=n_vertices,
                    k=k,
                    seed=seed
                )

                n_edges = sum(
                    len(neighbors)
                    for neighbors in graph.values()
                ) // 2

                average_degree = (
                    2 * n_edges / n_vertices
                )

                density = (
                    2 * n_edges
                    / (n_vertices * (n_vertices - 1))
                )

                source, target = select_source_target(
                    n_vertices, seed + 10000
                )

                straight_line_distance = math.dist(
                    coordinates[source],
                    coordinates[target]
                )

                algorithms = get_algorithms(
                    graph,
                    coordinates,
                    source,
                    target
                )

                # Reproducibly vary execution order
                order_rng = random.Random(
                    seed + n_vertices + k
                )

                order_rng.shuffle(algorithms)

                instance_records = []

                for name, algorithm, arguments in algorithms:

                    metrics = benchmark_algorithm(
                        algorithm,
                        *arguments,
                        repeats=repeats
                    )

                    record = {
                        "dataset": "synthetic",
                        "vertices": n_vertices,
                        "edges": n_edges,
                        "k": k,
                        "average_degree": average_degree,
                        "density": density,
                        "seed": seed,
                        "source": source,
                        "target": target,
                        "straight_line_distance":
                            straight_line_distance,
                        "algorithm": name,
                        **metrics
                    }

                    instance_records.append(record)

                    completed += 1

                    print(
                        f"[{completed}/{total_runs}] "
                        f"{name} | "
                        f"Runtime: "
                        f"{metrics['runtime_ms']:.4f} ms | "
                        f"Memory: "
                        f"{metrics['peak_memory_mib']:.4f} MiB | "
                        f"Expanded: "
                        f"{metrics['expanded']}",
                        flush=True
                    )

                # Verify optimal path cost agreement
                reference = next(
                    record["cost"]
                    for record in instance_records
                    if record["algorithm"] == "Dijkstra"
                )

                if not math.isfinite(reference):
                    raise ValueError(
                        "No finite path on a connected graph"
                    )

                for record in instance_records:

                    correct = math.isclose(
                        record["cost"],
                        reference,
                        rel_tol=1e-9,
                        abs_tol=1e-9
                    )

                    record["cost_matches"] = correct

                    if not correct:
                        raise ValueError(
                            "Shortest-path cost mismatch: "
                            f"{record['algorithm']}, "
                            f"n={n_vertices}, "
                            f"k={k}, seed={seed}"
                        )

                records.extend(instance_records)

                # Save progress after every graph
                pd.DataFrame(records).to_csv(
                    output_path,
                    index=False
                )

                # Release references before the next graph
                del algorithms
                del arguments
                del graph
                del coordinates

    results = pd.DataFrame(records)

    print("\nExperiments completed successfully!")
    print("Total records:", len(results))
    print("Results saved to:", output_path)

    print("\nAll path costs match:",
          results["cost_matches"].all())

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Shortest-path performance experiments"
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller experiment for verification"
    )

    args = parser.parse_args()

    if args.quick:

        run_experiments(
            graph_sizes=[100, 500, 1000],
            k_values=[4, 8],
            seeds=[0, 1],
            repeats=3,
            output_file="quick_results.csv"
        )

    else:

        run_experiments(
            graph_sizes=GRAPH_SIZES,
            k_values=K_VALUES,
            seeds=SEEDS,
            repeats=3,
            output_file="experiment_results.csv"
        )


if __name__ == "__main__":
    main()
