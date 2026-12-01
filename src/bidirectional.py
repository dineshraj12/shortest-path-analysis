
import heapq
import math


def bidirectional_dijkstra(graph, source, target):
    """Find a shortest path in an undirected,
    nonnegative weighted graph."""

    if source == target:
        return {
            "path": [source],
            "cost": 0.0,
            "expanded": 1
        }

    dist_f = {source: 0.0}
    dist_b = {target: 0.0}

    prev_f = {}
    prev_b = {}

    queue_f = [(0.0, source)]
    queue_b = [(0.0, target)]

    settled_f = set()
    settled_b = set()

    best_cost = math.inf
    meeting_node = None
    expanded = 0

    def clean_queue(queue, distances, settled):
        while queue:
            distance, node = queue[0]

            if node in settled or distance > distances[node]:
                heapq.heappop(queue)
            else:
                break

    while queue_f and queue_b:
        clean_queue(queue_f, dist_f, settled_f)
        clean_queue(queue_b, dist_b, settled_b)

        if not queue_f or not queue_b:
            break

        min_f = queue_f[0][0]
        min_b = queue_b[0][0]

        if min_f + min_b >= best_cost:
            break

        if min_f <= min_b:
            queue = queue_f
            distances = dist_f
            other_distances = dist_b
            previous = prev_f
            settled = settled_f
        else:
            queue = queue_b
            distances = dist_b
            other_distances = dist_f
            previous = prev_b
            settled = settled_b

        current_distance, u = heapq.heappop(queue)

        settled.add(u)
        expanded += 1

        if u in other_distances:
            candidate = (
                current_distance + other_distances[u]
            )

            if candidate < best_cost:
                best_cost = candidate
                meeting_node = u

        for v, weight in graph[u]:
            new_distance = current_distance + weight

            if new_distance < distances.get(v, math.inf):
                distances[v] = new_distance
                previous[v] = u

                heapq.heappush(
                    queue, (new_distance, v)
                )

                if v in other_distances:
                    candidate = (
                        new_distance + other_distances[v]
                    )

                    if candidate < best_cost:
                        best_cost = candidate
                        meeting_node = v

    if meeting_node is None:
        return {
            "path": [],
            "cost": math.inf,
            "expanded": expanded
        }

    forward_path = [meeting_node]

    while forward_path[-1] != source:
        forward_path.append(
            prev_f[forward_path[-1]]
        )

    forward_path.reverse()

    backward_path = []
    node = meeting_node

    while node != target:
        node = prev_b[node]
        backward_path.append(node)

    path = forward_path + backward_path

    return {
        "path": path,
        "cost": best_cost,
        "expanded": expanded
    }


if __name__ == "__main__":
    from src.graph_generator import generate_graph
    from src.dijkstra import dijkstra
    from src.astar import (
        astar,
        zero_heuristic,
        euclidean_heuristic
    )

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
            graph, coordinates, source,
            target, zero_heuristic
        ),
        "A* Euclidean": astar(
            graph, coordinates, source,
            target, euclidean_heuristic
        ),
        "Bidirectional Dijkstra": bidirectional_dijkstra(
            graph, source, target
        )
    }

    for name, result in algorithms.items():
        print(f"\n{name}")
        print("Shortest path:", result["path"])
        print("Path cost:", result["cost"])
        print("Expanded vertices:", result["expanded"])
