import numpy as np
from scipy.spatial import cKDTree

def generate_graph(n_vertices, k=4, seed=42):
    if n_vertices < 2:
        raise ValueError("At least two vertices are required")

    if not 1 <= k < n_vertices:
        raise ValueError("k must be between 1 and n_vertices - 1")

    rng = np.random.default_rng(seed)

    coordinates = rng.uniform(
        0, 1000, size=(n_vertices, 2)
    )

    graph = {
        i: [] for i in range(n_vertices)
    }

    edges = set()

    def add_edge(u, v):
        u, v = int(u), int(v)

        if u == v:
            return

        edge = (min(u, v), max(u, v))

        if edge in edges:
            return

        weight = float(
            np.linalg.norm(
                coordinates[u] - coordinates[v]
            )
        )

        graph[u].append((v, weight))
        graph[v].append((u, weight))

        edges.add(edge)

    # Guarantee that the graph is connected
    sorted_nodes = np.argsort(coordinates[:, 0])

    for i in range(n_vertices - 1):
        add_edge(
            sorted_nodes[i],
            sorted_nodes[i + 1]
        )

    # Connect each vertex to nearby vertices
    tree = cKDTree(coordinates)

    _, neighbors = tree.query(
        coordinates, k=k + 1
    )

    for u in range(n_vertices):
        for v in neighbors[u]:
            add_edge(u, v)

    return graph, coordinates


if __name__ == "__main__":
    graph, coordinates = generate_graph(
        n_vertices=100,
        k=4,
        seed=42
    )

    n_edges = sum(
        len(neighbors)
        for neighbors in graph.values()
    ) // 2

    print("Graph generated successfully!")
    print("Vertices:", len(graph))
    print("Edges:", n_edges)
    print("Average degree:", 2 * n_edges / len(graph))
    print("First 5 coordinates:")
    print(coordinates[:5])
    print("Neighbors of vertex 0:")
    print(graph[0])