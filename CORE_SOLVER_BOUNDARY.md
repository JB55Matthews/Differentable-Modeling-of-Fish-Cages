# Core Solver Boundary

The 3D hydrodynamic solver is the stable physics core. Fish-farm, mooring,
optimization, forcing, visualization, and scenario code should compose around
this core instead of changing it.

## Core Hydrodynamics

Treat these files as equation-level code:

- `sim_params_3d.py`
- `sim_state_3d.py`
- `solver_3d.py`
- `kernels_3d.py`
- `kernel_continuity_3d.py`
- `kernel_advection_3d.py`
- `kernel_diffusion_3d.py`
- `kernel_pressure_3d.py`
- `kernel_boundary_3d.py`

Changes here should be deliberate solver changes and should be checked with the
MMS benchmark.

## Application Layer

These files configure and run the breakwater/fish-farm problem around the core:

- `breakwater_config.py`
- `breakwater_setup.py`
- `simulation_runner_3d.py`
- `topology_optimizer_3d.py`
- `visualization_3d.py`
- `breakwater_design.py`
- `fish_farm.py`
- `fish_farm_dynamics.py`
- `fish_farm_visualization.py`
- `fish_farm_dynamics_visualization.py`

New fish-farm physics should live in application-layer modules unless it changes
the governing water equations themselves.

## Benchmarking

`mms_benchmark_3d.py` verifies the core solver using the method of manufactured
solutions. Run it after any deliberate core-solver change.
