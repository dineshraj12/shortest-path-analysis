
import gc
import math
import statistics
import time
import tracemalloc


def measure_runtime(algorithm, *args, repeats=3, **kwargs):
    """Measure algorithm runtime in milliseconds."""

    if repeats < 1:
        raise ValueError("Repeats must be at least 1")

    runtimes = []
    result = None

    for _ in range(repeats):
        result = None
        gc.collect()

        start = time.perf_counter()

        result = algorithm(*args, **kwargs)

        end = time.perf_counter()

        runtime_ms = (end - start) * 1000
        runtimes.append(runtime_ms)

    return {
        "runtime_ms": statistics.median(runtimes),
        "runtime_mean_ms": statistics.mean(runtimes),
        "runtime_std_ms": statistics.pstdev(runtimes),
        "result": result
    }


def measure_memory(algorithm, *args, **kwargs):
    """Measure peak traced Python memory in MiB."""

    gc.collect()
    tracemalloc.start()

    try:
        result = algorithm(*args, **kwargs)

        _, peak = tracemalloc.get_traced_memory()

    finally:
        tracemalloc.stop()

    peak_memory_mib = peak / (1024 ** 2)

    return {
        "peak_memory_mib": peak_memory_mib,
        "result": result
    }


def benchmark_algorithm(
    algorithm, *args, repeats=3, **kwargs
):
    """Collect performance metrics for one algorithm."""

    runtime = measure_runtime(
        algorithm,
        *args,
        repeats=repeats,
        **kwargs
    )

    memory = measure_memory(
        algorithm,
        *args,
        **kwargs
    )

    runtime_result = runtime["result"]
    memory_result = memory["result"]

    if not math.isclose(
        runtime_result["cost"],
        memory_result["cost"],
        rel_tol=1e-9,
        abs_tol=1e-9
    ):
        raise ValueError(
            "Inconsistent path costs between trials"
        )

    if runtime_result["expanded"] != memory_result["expanded"]:
        raise ValueError(
            "Inconsistent expansion counts between trials"
        )

    return {
        "runtime_ms": runtime["runtime_ms"],
        "runtime_mean_ms": runtime["runtime_mean_ms"],
        "runtime_std_ms": runtime["runtime_std_ms"],
        "peak_memory_mib": memory["peak_memory_mib"],
        "expanded": runtime_result["expanded"],
        "cost": runtime_result["cost"],
        "path_vertices": len(runtime_result["path"])
    }


if __name__ == "__main__":
    from src.graph_generator import generate_graph
    from src.dijkstra import dijkstra
    from src.astar import (
        astar,
        zero_heuristic,
        euclidean_heuristic
    )
    from src.bidirectional import bidirectional_dijkstra

    graph, coordinates = generate_graph(
        n_vertices=10000,
        k=4,
        seed=42
    )

    source = 0
    target = 9999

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
                graph, coordinates, source,
                target, zero_heuristic
            )
        ),
        (
            "A* Euclidean",
            astar,
            (
                graph, coordinates, source,
                target, euclidean_heuristic
            )
        ),
        (
            "Bidirectional Dijkstra",
            bidirectional_dijkstra,
            (graph, source, target)
        )
    ]

    print("Performance benchmark")
    print("Vertices:", len(graph))
    print("Source:", source)
    print("Target:", target)

    for name, algorithm, arguments in algorithms:

        metrics = benchmark_algorithm(
            algorithm,
            *arguments,
            repeats=3
        )

        print(f"\n{name}")

        print(
            f"Runtime: {metrics['runtime_ms']:.4f} ms"
        )

        print(
            f"Peak memory: "
            f"{metrics['peak_memory_mib']:.4f} MiB"
        )

        print(
            f"Expanded vertices: {metrics['expanded']}"
        )

        print(
            f"Path cost: {metrics['cost']:.6f}"
        )

        print(
            f"Path vertices: {metrics['path_vertices']}"
        )
