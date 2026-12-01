import heapq
import math


def zero_heuristic(coordinates, node, target):
    return 0.0


def euclidean_heuristic(coordinates, node, target):
    return math.dist(
        coordinates[node],
        coordinates[target]
    )


def astar(graph, coordinates, source, target,
          heuristic=euclidean_heuristic):
    """Find the shortest path using A* search."""

    distances = {source: 0.0}
    previous = {}

    initial_h = heuristic(
        coordinates, source, target
    )

    queue = [(initial_h, source, 0.0)]
    expanded = 0

    while queue:
        _, u, current_distance = heapq.heappop(queue)

        # Skip outdated queue entries
        if current_distance > distances[u]:
            continue

        expanded += 1

        # Stop when the target is reached
        if u == target:
            path = [target]

            while path[-1] != source:
                path.append(previous[path[-1]])

            path.reverse()

            return {
                "path": path,
                "cost": current_distance,
                "expanded": expanded
            }

        # Explore neighboring vertices
        for v, weight in graph[u]:
            new_distance = current_distance + weight

            if new_distance < distances.get(v, math.inf):
                distances[v] = new_distance
                previous[v] = u

                h = heuristic(
                    coordinates, v, target
                )

                priority = new_distance + h

                heapq.heappush(
                    queue,
                    (priority, v, new_distance)
                )

    return {
        "path": [],
        "cost": math.inf,
        "expanded": expanded
    }


if __name__ == "__main__":
    from src.graph_generator import generate_graph
    from src.dijkstra import dijkstra

    graph, coordinates = generate_graph(
        n_vertices=100,
        k=4,
        seed=42
    )

    source = 0
    target = 99

    algorithms = {
        "Dijkstra": dijkstra(
            graph, source, target
        ),

        "A* Zero": astar(
            graph, coordinates, source, target,
            heuristic=zero_heuristic
        ),

        "A* Euclidean": astar(
            graph, coordinates, source, target,
            heuristic=euclidean_heuristic
        )
    }

    for name, result in algorithms.items():
        print(f"\n{name}")
        print("Shortest path:", result["path"])
        print("Path cost:", result["cost"])
        print("Expanded vertices:", result["expanded"])