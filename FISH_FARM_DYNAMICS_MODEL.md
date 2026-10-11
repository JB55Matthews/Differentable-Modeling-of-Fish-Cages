# Fish-cage dynamics model

## Scope

The first moving-cage implementation is a **one-way coupled** model:

1. `Solver3D.step` advances the existing water solution.
2. `FishCageDynamics.step` samples that flow and advances the cage.
3. Cage forces are not yet applied back to the water.

This keeps every fish-farm equation outside the protected hydrodynamic solver.
It is enough to study whether a sourced structural model responds correctly to
the simulated flow before adding two-way porous resistance.

## Geometry

The structural mesh has a floating circular collar, a cylindrical net section,
a conical bottom, a weighted sinker ring, and independent mooring lines running
to seabed anchors. The net itself is not attached to the seabed. This geometry
matches the cylindrical cage with a conical bottom and sinker-tube arrangement
studied by Endresen and Klebert (2020).

The older `FishFarmMasks` arrays are still retained. They are Eulerian grid
regions for later porous forcing and diagnostics, not the structural cage.

## Equations implemented

The cage is discretized into net panels connected at lumped-mass nodes. For
each node $i$,

\[
m_i \ddot{\mathbf{x}}_i =
\mathbf{F}_{\mathrm{screen},i}
+ \mathbf{F}_{\mathrm{net},i}
+ \mathbf{F}_{\mathrm{mooring},i}
+ \mathbf{F}_{\mathrm{weight},i}
+ \mathbf{F}_{\mathrm{surface},i}
+ \mathbf{F}_{\mathrm{damping},i}.
\]

This is the lumped-mass construction described by Huang, Tang, and Liu (2006):
loads are calculated on net surface elements, distributed to their nodes, and
combined with line and other external forces in the nodal equations of motion.

For each triangular net panel, flow is evaluated relative to panel motion,

\[
\mathbf{u}_r = \mathbf{u}_{\mathrm{water}} - \mathbf{u}_{\mathrm{panel}},
\qquad
\mathbf{u}_n=(\mathbf{u}_r\cdot\mathbf{n})\mathbf{n},
\qquad
\mathbf{u}_t=\mathbf{u}_r-\mathbf{u}_n,
\]

and the reduced screen load is

\[
\mathbf{F}_{\mathrm{screen}} =
\frac{1}{2}\rho S_n A
\left(C_n\lVert\mathbf{u}_n\rVert\mathbf{u}_n
+C_t\lVert\mathbf{u}_t\rVert\mathbf{u}_t\right).
\]

The normal/tangential decomposition follows the screen-model approach of
Kristiansen and Faltinsen (2012). Their complete coefficients depend on
solidity, inflow angle, and twine Reynolds number. The current implementation
keeps $C_n$ and $C_t$ configurable and therefore must be calibrated before
the model is treated as predictive.

Net and mooring elements carry axial tension. For an element of rest length
$L_0$, current length $L$, and axial rigidity $EA$,

\[
T = EA\max\left(\frac{L-L_0}{L_0},0\right).
\]

The max makes flexible net and mooring elements tension-only. The floating
collar is represented by stiffer bidirectional ring elements, and its vertical
position is stabilized by linear hydrostatic restoring about the local free
surface. A semi-implicit Euler method with structural substeps advances the
node positions and velocities.

## Current limitations

- Coupling is one-way, so the moving cage does not yet create a wake.
- The solver's `omega` is a sigma-coordinate velocity, not physical vertical
  velocity; only horizontal water velocity drives the first cage model.
- The net coefficients and structural properties are starting values, not a
  calibrated real-cage parameter set.
- The reference scenario uses one incident solitary wave; irregular seas and
  background currents are outside this first case.
- Mesh convergence, time-step convergence, and comparison with measured cage
  deformation and drag remain required validation steps.

## Running the moving cage

The reference case uses a 300 m by 80 m domain, a seabed that slopes from 12 m
to 9 m depth, and a 12 m diameter by 6 m deep cage centred at (200 m, 40 m).
The cage dimensions match the full-scale cage tested by Gansel et al. (2018).
Use the reference-layout helper so the plotting and simulation calls share the
same geometry:

```python
params = create_params()
h = build_bathymetry()
layout = create_default_single_cage_layout(params)

fig, masks = plot_fish_farm_masks(layout, params, h=h)

snapshots, params = run_simulation(
    steps=3000,
    save_interval=100,
    farm_layout=layout,
)
visualize_3d_results(snapshots, params)
```

This produces the solver cross-sections with the structural cage overlaid and a
separate `fish_cage_motion.png` showing the cage mesh through time. Pass
`move_cage=False` to retain only the static grid masks.

## Primary references

- Huang, C.-C., Tang, H.-J., and Liu, J.-Y. (2006). *Dynamical analysis of net
  cage structures for marine aquaculture: Numerical simulation and model
  testing*. Aquacultural Engineering, 35(3), 258-270.
  <https://doi.org/10.1016/j.aquaeng.2006.03.003>
- Kristiansen, T., and Faltinsen, O. M. (2012). *Modelling of current loads on
  aquaculture net cages*. Journal of Fluids and Structures, 34, 218-235.
  <https://doi.org/10.1016/j.jfluidstructs.2012.04.001>
- Endresen, P. C., and Klebert, P. (2020). *Loads and response on flexible
  conical and cylindrical fish cages: A numerical and experimental study based
  on full-scale values*. Ocean Engineering, 216, 107672.
  <https://doi.org/10.1016/j.oceaneng.2020.107672>
- Lader, P. F., and Enerhaug, B. (2005). *Experimental investigation of forces
  and geometry of a net cage in uniform flow*. IEEE Journal of Oceanic
  Engineering, 30(1), 79-84. <https://doi.org/10.1109/JOE.2004.841390>
- Gansel, L. C., McClimans, T. A., and Myrhaug, D. (2018). *Drag forces and
  deformation of aquaculture cages---Full-scale towing tests in the field*.
  Aquacultural Engineering, 81, 46-56.
  <https://doi.org/10.1016/j.aquaeng.2018.02.001>
