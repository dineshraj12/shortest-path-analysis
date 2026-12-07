# Empirical Analysis of Shortest-Path Algorithms

## Course Information

- Course: DS8001 - Design of Algorithms and Programming for Massive Data
- University: Toronto Metropolitan University
- Project Type: Empirical Analysis
- Authors: Dinesh Raj Rajesh and Samyog Subedi

## Project Overview

This project investigates the computational performance of shortest-path algorithms on synthetic geometric graphs and a real-world road network.

The main objective is to understand how graph size, connectivity and heuristic guidance influence running time, memory usage and search effort while maintaining shortest-path correctness.

Four algorithm variants are evaluated:

- Dijkstra's algorithm
- A\* search with a zero heuristic
- A\* search with a Euclidean heuristic
- Bidirectional Dijkstra

The core shortest-path search routines are implemented in Python using adjacency lists and binary-heap priority queues. NetworkX is used as a reference for correctness verification rather than as the benchmarked implementation.

## Research Questions

1. How does graph size affect shortest-path algorithm performance?
2. How does graph connectivity influence running time and search effort?
3. How does Euclidean heuristic guidance affect A\* performance?
4. Does bidirectional search reduce computational effort?
5. Do the performance differences observed on synthetic graphs also occur on a real-world road network?

## Repository Structure

    shortest-path-analysis/
    |-- data/
    |   `-- ajax_road_network.graphml
    |-- src/
    |   |-- __init__.py
    |   |-- graph_generator.py
    |   |-- dijkstra.py
    |   |-- astar.py
    |   |-- bidirectional.py
    |   |-- metrics.py
    |   |-- run_experiments.py
    |   |-- visualization.py
    |   |-- road_network.py
    |   |-- run_road_experiments.py
    |   `-- road_visualization.py
    |-- tests/
    |   |-- test_graph_generator.py
    |   `-- test_algorithms.py
    |-- results/
    |-- figures/
    |-- docs/
    |-- requirements.txt
    `-- README.md

## Installation

Python 3.11 or later is required.

Clone the repository:

    git clone https://github.com/dineshraj12/shortest-path-analysis.git
    cd shortest-path-analysis

Create a virtual environment:

    python -m venv .venv

Activate the virtual environment on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

For Linux or macOS:

    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

The requirements.txt file contains the dependency versions used in the experimental environment.

## Main Dependencies

| Library    | Version | Purpose                                       |
| ---------- | ------- | --------------------------------------------- |
| NumPy      | 2.5.5   | Numerical operations and coordinates          |
| SciPy      | 1.18.1  | Nearest-neighbor graph generation             |
| Pandas     | 3.1.1   | Experimental result processing                |
| Matplotlib | 3.11.2  | Performance visualization                     |
| NetworkX   | 3.7     | Graph processing and correctness verification |
| Pytest     | 9.2.0   | Automated testing                             |
| OSMnx      | 2.2.0   | Road network acquisition                      |

## Automated Testing

Run the complete test suite from the repository root:

    python -m pytest -q

The test suite contains 72 tests covering graph generation, shortest-path correctness, heuristic properties, edge cases and comparisons with NetworkX.

## Synthetic Graph Experiments

Synthetic graphs are generated using randomly distributed geometric coordinates. Connectivity is introduced through nearest-neighbor edges and an additional connecting chain.

All graphs are weighted, connected and undirected. Edge weights represent Euclidean distances between connected vertices.

The experimental configuration is:

| Parameter                                | Values                                            |
| ---------------------------------------- | ------------------------------------------------- |
| Number of vertices                       | 100, 500, 1000, 5000, 10000, 25000, 50000, 100000 |
| Nearest-neighbor parameter               | 4, 8, 16                                          |
| Independent graph seeds                  | 0 to 9                                            |
| Algorithms                               | 4                                                 |
| Runtime repetitions                      | 3 per algorithm and query                         |
| Total graph configurations and instances | 240                                               |
| Total benchmark records                  | 960                                               |

The nearest-neighbor parameter controls graph connectivity but does not directly represent the exact average vertex degree.

All algorithms are evaluated on identical graphs and source-target pairs within each trial.

### Quick Experiment

To perform a smaller experiment for verification:

    python -m src.run_experiments --quick

Output:

    results/quick_results.csv

The quick experiment produces 48 benchmark records.

### Full Synthetic Experiment

To reproduce the complete synthetic benchmark:

    python -m src.run_experiments

Output:

    results/experiment_results.csv

The full experiment produces 960 benchmark records. Execution time depends on the available hardware.

The complete experimental results are already included in the repository. Re-running the experiments will regenerate and overwrite the corresponding results file.

### Synthetic Performance Analysis

To generate statistical summaries and performance figures:

    python -m src.visualization

Generated statistical summaries:

- results/summary_by_configuration.csv
- results/overall_summary.csv
- results/median_paired_speedup.csv

Generated figures:

- figures/runtime_ms_scaling.png
- figures/peak_memory_mib_scaling.png
- figures/expanded_scaling.png
- figures/astar_speedup.png

The scalability figures report means and standard deviations across the ten graph seeds for each size and connectivity configuration.

## Real-World Road Network

The real-world dataset represents the driving road network of Ajax, Ontario, Canada, obtained from OpenStreetMap using OSMnx.

The downloaded network is stored in:

    data/ajax_road_network.graphml

The network is converted into a simple undirected weighted graph, with the largest connected component retained.

The processed road network contains:

- 2,122 vertices
- 2,990 undirected edges
- Average degree of approximately 2.8181

Road segment lengths are measured in metres.

Geographic coordinates are converted into three-dimensional Cartesian coordinates. A scaling factor is applied when necessary to preserve the consistency of the Euclidean heuristic.

### Prepare the Road Network

    python -m src.road_network

The program loads the included GraphML dataset when available. Otherwise, it downloads the road network from OpenStreetMap.

An internet connection is required only when downloading the dataset.

### Run Road Network Experiments

    python -m src.run_road_experiments

The experiment evaluates four algorithm variants using ten reproducible source-target queries on the same road network.

The output contains 40 benchmark records:

    results/road_experiment_results.csv

Shortest-path costs are independently verified using NetworkX.

### Generate Road Network Visualizations

    python -m src.road_visualization

Generated outputs:

- results/road_summary.csv
- figures/road_performance_comparison.png
- figures/road_query_runtime.png

## Evaluation Metrics

The following metrics are used throughout the study:

1. Runtime: Median execution time across three repeated runs, measured in milliseconds using a high-resolution performance counter.

2. Peak traced memory: Peak Python memory allocations during algorithm execution, measured in MiB using tracemalloc. This excludes the preloaded input graph and is not a measure of total process memory.

3. Search effort: Number of vertex processing events during search. For Bidirectional Dijkstra, processing events from both search directions are counted.

4. Shortest-path cost: Sum of the edge weights along the returned path.

Runtime and memory measurements are conducted separately to reduce the influence of memory tracing on execution-time measurements.

## Reproducibility

Synthetic graph generation uses graph seeds ranging from 0 to 9.

Source-target query generation uses reproducible random seeds derived by adding 10000 to the corresponding trial seed.

Algorithm execution order is randomized using controlled random seeds.

All algorithms are evaluated using the same graph and source-target pair within each comparison.

The included GraphML file preserves the road network used in the reported experiments. Downloading the network again may produce a different graph because OpenStreetMap data can change over time.

Runtime and memory measurements may vary across hardware, operating systems and background workloads.

## Experimental Environment

- Processor: 11th Gen Intel Core i5-11320H at 3.20 GHz
- Physical cores: 4
- Logical processors: 8
- Available physical RAM: approximately 7.79 GB
- Operating system: Microsoft Windows 11 Home Single Language
- Operating system version: 10.0.26100
- Computer model: Lenovo 82K1
- Python Version : 3.12.1

## Summary of Results

The full evaluation consists of:

- 960 synthetic benchmark records
- 40 real-world benchmark records
- 1,000 final benchmark records in total
- 72 passing automated tests

All recorded shortest-path costs agreed with the corresponding reference costs.

A\* with the Euclidean heuristic generally reduced search effort and memory usage relative to conventional Dijkstra.

Bidirectional Dijkstra reduced search effort in many experiments, although maintaining two search frontiers introduces additional overhead.

The performance advantages depend on graph structure, query characteristics and graph size.

## Limitations

- Synthetic geometric graphs do not capture every property of real transportation networks.
- The real-world evaluation uses only one road network and ten source-target queries.
- The road network is converted into an undirected graph, so one-way traffic restrictions are not preserved.
- Road weights represent distance rather than travel time or traffic conditions.
- Peak traced memory does not include the preloaded input graph or total system memory usage.
- Runtime measurements are sensitive to hardware and background processes.
- The findings should not be interpreted as guarantees for all possible graph structures.

## Data Sources and References

- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. Numerische Mathematik, 1, 269-271.
- Hart, P. E., Nilsson, N. J., and Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. IEEE Transactions on Systems Science and Cybernetics, 4(2), 100-107.
- OpenStreetMap contributors. Road network data. https://www.openstreetmap.org/copyright
- OSMnx documentation: https://osmnx.readthedocs.io/
- NetworkX documentation: https://networkx.org/documentation/
- Python documentation: https://docs.python.org/3/

Road network data copyright OpenStreetMap contributors, available under the Open Database License (ODbL).

## Academic Purpose

This repository was developed for the DS8001 course project at Toronto Metropolitan University to investigate the theoretical and empirical behavior of shortest-path algorithms.
