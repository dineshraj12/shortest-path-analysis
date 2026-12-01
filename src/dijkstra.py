import heapq
import math


def dijkstra(graph, source, target):
    """Find the shortest path between source and target."""

    distances = {source: 0.0}
    previous = {}

    queue = [(0.0, source)]
    expanded = 0

    while queue:
        current_distance, u = heapq.heappop(queue)

        # Ignore outdated queue entries
        if current_distance > distances[u]:
            continue

        expanded += 1

        # Stop when the destination is reached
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

                heapq.heappush(
                    queue, (new_distance, v)
                )

    # No path exists
    return {
        "path": [],
        "cost": math.inf,
        "expanded": expanded
    }


if __name__ == "__main__":
    from src.graph_generator import generate_graph

    graph, coordinates = generate_graph(
        n_vertices=100,
        k=4,
        seed=42
    )

    result = dijkstra(
        graph,
        source=0,
        target=99
    )

    print("Dijkstra's algorithm")
    print("Source: 0")
    print("Target: 99")
    print("Shortest path:", result["path"])
    print("Path cost:", result["cost"])
    print("Expanded vertices:", result["expanded"])