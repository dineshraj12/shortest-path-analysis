import math
import numpy as np
import networkx as nx
from src.graph_generator import generate_graph


def test_vertex_count():
    graph, coordinates = generate_graph(100)

    assert len(graph) == 100
    assert coordinates.shape == (100, 2)


def test_graph_connectivity():
    graph, _ = generate_graph(100)

    G = nx.Graph()
    G.add_nodes_from(graph)

    for u, neighbors in graph.items():
        for v, weight in neighbors:
            G.add_edge(u, v, weight=weight)

    assert nx.is_connected(G)


def test_undirected_edges():
    graph, _ = generate_graph(100)

    for u, neighbors in graph.items():
        for v, weight in neighbors:
            assert (u, weight) in graph[v]


def test_edge_weights():
    graph, coordinates = generate_graph(100)

    for u, neighbors in graph.items():
        for v, weight in neighbors:
            expected = math.dist(
                coordinates[u],
                coordinates[v]
            )

            assert weight >= 0
            assert math.isclose(weight, expected)


def test_reproducibility():
    graph1, coords1 = generate_graph(100, seed=42)
    graph2, coords2 = generate_graph(100, seed=42)

    assert graph1 == graph2
    assert np.array_equal(coords1, coords2)


def test_edge_density():
    sparse, _ = generate_graph(100, k=2)
    dense, _ = generate_graph(100, k=8)

    sparse_edges = sum(map(len, sparse.values()))
    dense_edges = sum(map(len, dense.values()))

    assert dense_edges > sparse_edges


def test_no_duplicate_edges():
    graph, _ = generate_graph(100)

    for u, neighbors in graph.items():
        vertices = [v for v, weight in neighbors]

        assert u not in vertices
        assert len(vertices) == len(set(vertices))


def test_large_graph():
    graph, coordinates = generate_graph(
        10000, k=4, seed=42
    )

    assert len(graph) == 10000
    assert coordinates.shape == (10000, 2)