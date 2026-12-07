import math
import random
from pathlib import Path

import networkx as nx
import pandas as pd

from src.road_network import (
    load_road_network,
    convert_road_network
)

from src.dijkstra import dijkstra

from src.astar import (
    astar,
    zero_heuristic,
    euclidean_heuristic
)

from src.bidirectional import bidirectional_dijkstra
from src.metrics import benchmark_algorithm


RESULTS_DIR = Path("results")
SEEDS = range(10)
REPEATS = 3


def run_road_experiments():

    G = load_road_network()
    graph, coordinates = convert_road_network(G)

    n_vertices = len(graph)

    n_edges = sum(
        len(neighbors)
        for neighbors in graph.values()
    ) // 2

    average_degree = 2 * n_edges / n_vertices

    density = (
        2 * n_edges /
        (n_vertices * (n_vertices - 1))
    )

    reference_graph = nx.Graph()
    reference_graph.add_nodes_from(graph)

    for u, neighbors in graph.items():
        for v, weight in neighbors:
            reference_graph.add_edge(
                u, v, weight=weight
            )

    records = []

    for seed in SEEDS:

        rng = random.Random(seed + 10000)

        source, target = rng.sample(
            range(n_vertices), 2
        )

        direct_distance = math.dist(
            coordinates[source],
            coordinates[target]
        )

        reference_cost = nx.shortest_path_length(
            reference_graph,
            source=source,
            target=target,
            weight="weight"
        )

        algorithms = [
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

        rng.shuffle(algorithms)

        print(f"\nQuery {seed + 1}/10")
        print("Source:", source)
        print("Target:", target)

        for name, algorithm, args in algorithms:

            result = benchmark_algorithm(
                algorithm,
                *args,
                repeats=REPEATS
            )

            cost_matches = math.isclose(
                result["cost"],
                reference_cost,
                rel_tol=1e-9,
                abs_tol=1e-9
            )

            if not cost_matches:
                raise ValueError(
                    f"Incorrect path cost: {name}"
                )

            record = {
                "dataset": "Ajax OSM",
                "vertices": n_vertices,
                "edges": n_edges,
                "average_degree": average_degree,
                "density": density,
                "seed": seed,
                "source": source,
                "target": target,
                "heuristic_distance_m": direct_distance,
                "algorithm": name,
                **result,
                "cost_matches": cost_matches
            }

            records.append(record)

            print(
                f"{name:25s} | "
                f"Runtime: {result['runtime_ms']:.4f} ms | "
                f"Memory: {result['peak_memory_mib']:.4f} MiB | "
                f"Expanded: {result['expanded']} | "
                f"Cost: {result['cost']:.2f} m"
            )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    df = pd.DataFrame(records)

    output_file = (
        RESULTS_DIR / "road_experiment_results.csv"
    )

    df.to_csv(output_file, index=False)

    print("\nReal-world experiments completed!")
    print("Total records:", len(df))
    print("All costs match:", df["cost_matches"].all())
    print("Results saved to:", output_file)


if __name__ == "__main__":
    run_road_experiments()
