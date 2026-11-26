
"""Benchmark sorting, knapsack, Dijkstra and nearest-neighbor route planning."""

import csv
import random
import time
from pathlib import Path

# Use non-GUI backend to save charts directly as PNG files.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sorting import merge_sort_parcels
from knapsack import choose_parcels
from graph import build_graph, all_pairs_shortest_paths
from route import nearest_neighbor_route


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def make_connected_graph(n, rng):
    nodes = ["Depot"] + [f"L{i}" for i in range(1, n)]
    edges = []

    # A chain guarantees connectivity.
    for i in range(n - 1):
        edges.append(
            (nodes[i], nodes[i + 1], rng.randint(1, 20))
        )

    # Add extra edges to create alternative routes.
    for i in range(n):
        for j in range(i + 2, n):
            if rng.random() < 0.12:
                edges.append(
                    (nodes[i], nodes[j], rng.randint(1, 25))
                )

    return nodes, edges


def benchmark():

    rng = random.Random(17)
    rows = []

    # Different parcel input sizes.
    for n in (10, 50, 100, 200, 400):

        parcels = [
            {
                "id": f"P{i:04}",
                "destination": "L1",
                "weight": rng.randint(1, 10),
                "priority": rng.randint(1, 100),
                "deadline": rng.randint(1, 30)
            }
            for i in range(n)
        ]

        # 1. Merge Sort
        t = time.perf_counter()
        ordered = merge_sort_parcels(parcels)
        sort_t = time.perf_counter() - t

        # 2. 0/1 Knapsack
        t = time.perf_counter()
        choose_parcels(ordered, 100)
        dp_t = time.perf_counter() - t

        # 3. Graph generation
        v = min(max(6, n // 5), 80)

        nodes, edges = make_connected_graph(v, rng)
        graph = build_graph(nodes, edges)

        # 4. All-pairs Dijkstra
        t = time.perf_counter()
        distances, paths = all_pairs_shortest_paths(graph)
        dijkstra_t = time.perf_counter() - t

        # 5. Nearest Neighbor
        stops = nodes[1:min(6, v)]

        t = time.perf_counter()
        nearest_neighbor_route(
            "Depot", stops, distances, paths
        )
        tsp_t = time.perf_counter() - t

        rows.append([
            n,
            sort_t,
            dp_t,
            v,
            len(edges),
            dijkstra_t,
            tsp_t
        ])

        print(
            f"n={n:3} | "
            f"sort={sort_t:.6f}s | "
            f"knapsack={dp_t:.6f}s | "
            f"V={v}, E={len(edges)} | "
            f"all-Dijkstra={dijkstra_t:.6f}s | "
            f"nearest-neighbor={tsp_t:.6f}s"
        )

    # Save benchmark data in CSV.
    output = RESULTS / "runtime_results.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "parcel_count",
            "merge_sort_seconds",
            "knapsack_seconds",
            "graph_vertices",
            "graph_edges",
            "all_pairs_dijkstra_seconds",
            "nearest_neighbor_seconds"
        ])

        writer.writerows(rows)

    # Generate runtime charts.
    x = [row[0] for row in rows]

    chart_series = [
        (1, "Merge Sort", "merge_sort_runtime.png"),
        (2, "0/1 Knapsack", "0-1_knapsack_runtime.png"),
        (5, "All-pairs Dijkstra", "all_pairs_dijkstra_runtime.png"),
        (6, "Nearest Neighbor", "nearest_neighbor_runtime.png")
    ]

    # Generate four individual charts.
    for index, label, filename in chart_series:

        plt.figure(figsize=(8, 5))

        plt.plot(
            x,
            [row[index] for row in rows],
            marker="o",
            linewidth=2,
            label=label
        )

        plt.xlabel("Input Parcel Count")
        plt.ylabel("Runtime (seconds)")
        plt.title(label + " Runtime")

        plt.xticks(x)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            RESULTS / filename,
            dpi=160
        )

        plt.close()

    # Generate combined runtime comparison chart.
    plt.figure(figsize=(10, 6))

    for index, label, filename in chart_series:

        plt.plot(
            x,
            [row[index] for row in rows],
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xlabel("Input Parcel Count")
    plt.ylabel("Runtime (seconds)")
    plt.title(
        "Mini-Courier Planner: Algorithm Runtime Comparison"
    )

    # Log scale helps show algorithms with very different runtimes.
    plt.yscale("log")

    plt.xticks(x)
    plt.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.6
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "runtime_chart.png",
        dpi=160
    )

    plt.close()

    print("\nBenchmark completed successfully!")
    print("Four individual charts and one combined chart saved in results/.")
    print(f"Runtime data saved to {output}")


if __name__ == "__main__":
    benchmark()
