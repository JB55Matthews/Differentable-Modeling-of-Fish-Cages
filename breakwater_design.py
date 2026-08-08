"""Command entry point for the breakwater design example.

The core hydrodynamic solver lives in Solver3D and the kernel modules. This
file intentionally contains no solver equations; future fish-farm coupling
should compose around the solver through separate modules.
"""

from simulation_runner_3d import run_simulation
from topology_optimizer_3d import run_topology_optimization_3d
from visualization_3d import plot_optimization_results, visualize_3d_results


def main(mode="sim"):
    if mode == "sim":
        snapshots, params = run_simulation(steps=3000, save_interval=100)
        visualize_3d_results(snapshots, params)
    elif mode == "opt":
        history, base_state = run_topology_optimization_3d(steps=3000, epochs=5)
        plot_optimization_results(history, base_state)
        print("Optimization complete.")
    else:
        print("Usage: python breakwater_design.py [sim|opt]")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "sim")
