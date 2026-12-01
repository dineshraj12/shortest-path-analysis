import math

import networkx as nx
import pytest

from src.dijkstra import dijkstra
from src.graph_generator import generate_graph


def small_graph():
    return {
        0: [(1, 4), (2, 2)],
        1: [(0, 4), (2, 1), (3, 5)],
        2: [(0, 2), (1, 1), (3, 8)],
        3: [(1, 5), (2, 8)]
    }


def test_dijkstra_known_path():
    graph = small_graph()

    result = dijkstra(graph, 0, 3)

    assert result["path"] == [0, 2, 1, 3]
    assert math.isclose(result["cost"], 8.0)


def test_dijkstra_same_source_target():
    graph = small_graph()

    result = dijkstra(graph, 0, 0)

    assert result["path"] == [0]
    assert result["cost"] == 0
    assert result["expanded"] == 1


def test_dijkstra_disconnected_graph():
    graph = {
        0: [(1, 2)],
        1: [(0, 2)],
        2: []
    }

    result = dijkstra(graph, 0, 2)

    assert result["path"] == []
    assert math.isinf(result["cost"])


def test_dijkstra_zero_weight():
    graph = {
        0: [(1, 0), (2, 5)],
        1: [(0, 0), (2, 1)],
        2: [(0, 5), (1, 1)]
    }

    result = dijkstra(graph, 0, 2)

    assert result["path"] == [0, 1, 2]
    assert result["cost"] == 1


def test_dijkstra_path_cost():
    graph, _ = generate_graph(100, k=4, seed=42)

    result = dijkstra(graph, 0, 99)

    path = result["path"]

    assert path[0] == 0
    assert path[-1] == 99

    total_cost = 0.0

    for u, v in zip(path, path[1:]):
        neighbors = dict(graph[u])

        assert v in neighbors

        total_cost += neighbors[v]

    assert math.isclose(total_cost, result["cost"])


@pytest.mark.parametrize("seed", range(10))
def test_dijkstra_against_networkx(seed):
    graph, _ = generate_graph(
        500, k=4, seed=seed
    )

    G = nx.Graph()
    G.add_nodes_from(graph)

    for u, neighbors in graph.items():
        for v, weight in neighbors:
            G.add_edge(u, v, weight=weight)

    source = 0
    target = 499

    result = dijkstra(graph, source, target)

    expected_cost = nx.shortest_path_length(
        G,
        source=source,
        target=target,
        weight="weight",
        method="dijkstra"
    )

    assert math.isclose(
        result["cost"],
        expected_cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    assert 1 <= result["expanded"] <= len(graph)