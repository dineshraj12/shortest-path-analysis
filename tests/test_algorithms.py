
import math

import networkx as nx
import pytest

from src.dijkstra import dijkstra
from src.graph_generator import generate_graph
from src.astar import (
    astar,
    zero_heuristic,
    euclidean_heuristic
)


# Helper functions

def small_graph():
    return {
        0: [(1, 4), (2, 2)],
        1: [(0, 4), (2, 1), (3, 5)],
        2: [(0, 2), (1, 1), (3, 8)],
        3: [(1, 5), (2, 8)]
    }


def to_networkx(graph):
    G = nx.Graph()
    G.add_nodes_from(graph)

    for u, neighbors in graph.items():
        for v, weight in neighbors:
            G.add_edge(u, v, weight=weight)

    return G


def calculate_path_cost(graph, path):
    total_cost = 0.0

    for u, v in zip(path, path[1:]):
        neighbors = dict(graph[u])
        assert v in neighbors
        total_cost += neighbors[v]

    return total_cost


# Dijkstra tests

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
    graph, _ = generate_graph(
        100, k=4, seed=42
    )

    result = dijkstra(graph, 0, 99)

    path = result["path"]

    assert path[0] == 0
    assert path[-1] == 99

    total_cost = calculate_path_cost(graph, path)

    assert math.isclose(
        total_cost,
        result["cost"],
        rel_tol=1e-9,
        abs_tol=1e-9
    )


@pytest.mark.parametrize("seed", range(10))
def test_dijkstra_against_networkx(seed):
    graph, _ = generate_graph(
        500, k=4, seed=seed
    )

    G = to_networkx(graph)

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


# A* zero heuristic tests

@pytest.mark.parametrize("seed", range(10))
def test_astar_zero_matches_dijkstra(seed):
    graph, coordinates = generate_graph(
        500, k=4, seed=seed
    )

    source = 0
    target = 499

    dijkstra_result = dijkstra(
        graph, source, target
    )

    astar_result = astar(
        graph,
        coordinates,
        source,
        target,
        heuristic=zero_heuristic
    )

    assert math.isclose(
        dijkstra_result["cost"],
        astar_result["cost"],
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    assert (
        dijkstra_result["expanded"]
        == astar_result["expanded"]
    )

    assert (
        dijkstra_result["path"]
        == astar_result["path"]
    )


# A* Euclidean heuristic tests

@pytest.mark.parametrize("seed", range(10))
def test_astar_euclidean_against_networkx(seed):
    graph, coordinates = generate_graph(
        500, k=4, seed=seed
    )

    G = to_networkx(graph)

    source = 0
    target = 499

    result = astar(
        graph,
        coordinates,
        source,
        target,
        heuristic=euclidean_heuristic
    )

    expected_cost = nx.shortest_path_length(
        G,
        source=source,
        target=target,
        weight="weight"
    )

    assert math.isclose(
        result["cost"],
        expected_cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    assert result["path"][0] == source
    assert result["path"][-1] == target

    total_cost = calculate_path_cost(
        graph, result["path"]
    )

    assert math.isclose(
        total_cost,
        result["cost"],
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    assert 1 <= result["expanded"] <= len(graph)


# A* edge-case tests

def test_astar_same_source_target():
    graph, coordinates = generate_graph(100)

    result = astar(
        graph,
        coordinates,
        0,
        0
    )

    assert result["path"] == [0]
    assert result["cost"] == 0
    assert result["expanded"] == 1


def test_astar_disconnected_graph():
    graph = {
        0: [(1, 2)],
        1: [(0, 2)],
        2: []
    }

    coordinates = [
        (0, 0),
        (2, 0),
        (5, 5)
    ]

    result = astar(
        graph,
        coordinates,
        0,
        2
    )

    assert result["path"] == []
    assert math.isinf(result["cost"])


# Heuristic property tests

def test_euclidean_heuristic_consistency():
    graph, coordinates = generate_graph(
        100, k=4, seed=42
    )

    target = 99

    for u, neighbors in graph.items():
        for v, weight in neighbors:
            h_u = euclidean_heuristic(
                coordinates, u, target
            )

            h_v = euclidean_heuristic(
                coordinates, v, target
            )

            assert h_u <= weight + h_v + 1e-9


def test_heuristic_at_target():
    _, coordinates = generate_graph(100)

    assert euclidean_heuristic(
        coordinates, 99, 99
    ) == 0.0

from src.bidirectional import bidirectional_dijkstra


# Bidirectional Dijkstra tests

def test_bidirectional_known_path():
    graph = small_graph()

    result = bidirectional_dijkstra(graph, 0, 3)

    assert result["path"] == [0, 2, 1, 3]
    assert math.isclose(result["cost"], 8.0)


def test_bidirectional_same_source_target():
    graph = small_graph()

    result = bidirectional_dijkstra(graph, 0, 0)

    assert result["path"] == [0]
    assert result["cost"] == 0
    assert result["expanded"] == 1


def test_bidirectional_disconnected_graph():
    graph = {
        0: [(1, 2)],
        1: [(0, 2)],
        2: []
    }

    result = bidirectional_dijkstra(graph, 0, 2)

    assert result["path"] == []
    assert math.isinf(result["cost"])


def test_bidirectional_zero_weight():
    graph = {
        0: [(1, 0), (2, 5)],
        1: [(0, 0), (2, 1)],
        2: [(0, 5), (1, 1)]
    }

    result = bidirectional_dijkstra(graph, 0, 2)

    assert result["path"] == [0, 1, 2]
    assert math.isclose(result["cost"], 1.0)


def test_bidirectional_early_meeting():
    graph = {
        0: [(1, 1), (2, 5)],
        1: [(0, 1), (3, 100)],
        2: [(0, 5), (3, 5)],
        3: [(1, 100), (2, 5)]
    }

    result = bidirectional_dijkstra(graph, 0, 3)

    assert result["path"] == [0, 2, 3]
    assert math.isclose(result["cost"], 10.0)


@pytest.mark.parametrize("seed", range(10))
def test_bidirectional_against_networkx(seed):
    graph, _ = generate_graph(
        500, k=4, seed=seed
    )

    G = to_networkx(graph)

    source = 0
    target = 499

    result = bidirectional_dijkstra(
        graph, source, target
    )

    expected_cost = nx.shortest_path_length(
        G,
        source=source,
        target=target,
        weight="weight"
    )

    assert math.isclose(
        result["cost"],
        expected_cost,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    assert result["path"][0] == source
    assert result["path"][-1] == target

    total_cost = calculate_path_cost(
        graph, result["path"]
    )

    assert math.isclose(
        total_cost,
        result["cost"],
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    assert 1 <= result["expanded"] <= 2 * len(graph)


@pytest.mark.parametrize("seed", range(10))
def test_all_algorithms_agree(seed):
    graph, coordinates = generate_graph(
        1000, k=8, seed=seed
    )

    source = 0
    target = 999

    results = [
        dijkstra(graph, source, target),

        astar(
            graph, coordinates,
            source, target,
            zero_heuristic
        ),

        astar(
            graph, coordinates,
            source, target,
            euclidean_heuristic
        ),

        bidirectional_dijkstra(
            graph, source, target
        )
    ]

    expected_cost = results[0]["cost"]

    for result in results:
        assert math.isclose(
            result["cost"],
            expected_cost,
            rel_tol=1e-9,
            abs_tol=1e-9
        )

        assert result["path"][0] == source
        assert result["path"][-1] == target

        assert math.isclose(
            calculate_path_cost(
                graph, result["path"]
            ),
            result["cost"],
            rel_tol=1e-9,
            abs_tol=1e-9
        )
