
import math
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox


DATA_DIR = Path("data")
GRAPH_FILE = DATA_DIR / "ajax_road_network.graphml"

PLACE = "Ajax, Ontario, Canada"


def load_road_network():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if GRAPH_FILE.exists():
        print("Loading saved road network...")
        G = ox.load_graphml(GRAPH_FILE)

    else:
        print("Downloading road network...")

        G = ox.graph_from_place(
            PLACE,
            network_type="drive",
            simplify=True
        )

        ox.save_graphml(G, GRAPH_FILE)

        print("Road network saved.")

    return G


def convert_road_network(G):
    # Convert to a simple undirected graph
    H = nx.Graph()

    H.add_nodes_from(G.nodes(data=True))

    for u, v, data in G.edges(data=True):

        if u == v:
            continue

        weight = float(data["length"])

        if not H.has_edge(u, v):
            H.add_edge(u, v, weight=weight)

        elif weight < H[u][v]["weight"]:
            H[u][v]["weight"] = weight

    # Keep the largest connected component
    largest_component = max(
        nx.connected_components(H),
        key=len
    )

    H = H.subgraph(largest_component).copy()

    # Convert original OSM node IDs into sequential IDs
    nodes = sorted(H.nodes())

    node_mapping = {
        node: i for i, node in enumerate(nodes)
    }

    # Convert geographic coordinates into 3D coordinates
    # on a spherical Earth, using metres
    radius = 6371009.0

    coordinates = []

    for node in nodes:
        lat = math.radians(H.nodes[node]["y"])
        lon = math.radians(H.nodes[node]["x"])

        x = radius * math.cos(lat) * math.cos(lon)
        y = radius * math.cos(lat) * math.sin(lon)
        z = radius * math.sin(lat)

        coordinates.append((x, y, z))

    coordinates = np.array(coordinates)

    graph = {
        i: [] for i in range(len(nodes))
    }

    heuristic_scale = 1.0

    for u, v, data in H.edges(data=True):

        i = node_mapping[u]
        j = node_mapping[v]

        weight = float(data["weight"])

        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Invalid road length")

        graph[i].append((j, weight))
        graph[j].append((i, weight))

        direct_distance = math.dist(
            coordinates[i],
            coordinates[j]
        )

        if direct_distance > 0:
            heuristic_scale = min(
                heuristic_scale,
                weight / direct_distance
            )

    # Preserve heuristic consistency without altering road weights
    coordinates *= heuristic_scale

    print("Heuristic scale:", heuristic_scale)

    return graph, coordinates


def main():
    G = load_road_network()

    graph, coordinates = convert_road_network(G)

    n_vertices = len(graph)

    n_edges = sum(
        len(neighbors)
        for neighbors in graph.values()
    ) // 2

    print("\nRoad network prepared successfully!")
    print("Location:", PLACE)
    print("Vertices:", n_vertices)
    print("Edges:", n_edges)
    print("Average degree:", 2 * n_edges / n_vertices)
    print("Coordinate shape:", coordinates.shape)
    print("Graph saved to:", GRAPH_FILE)


if __name__ == "__main__":
    main()
