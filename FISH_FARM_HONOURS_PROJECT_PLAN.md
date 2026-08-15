# Fish Farm Simulation Honours Project Plan

## Project Direction

The project should build a fish-farm simulation tool around the existing 3D
hydrostatic solver, without changing the core water equations. The useful
research contribution is not to make a full commercial offshore design package,
but to build a defensible coupled model that can answer:

- How do fish-cage arrays alter local flow and wave energy?
- What hydrodynamic loads do cages and moorings experience?
- How do layout, cage draft, net solidity, current, and wave conditions affect
  mooring tension and water exchange?
- Can differentiable simulation support design optimization or sensitivity
  analysis for fish-farm placement and configuration?

The core solver should remain the hydrodynamic environment model. Fish-farm
physics should be added as external coupled modules: cage geometry, porous/net
drag, mooring dynamics, and diagnostics.

## Literature Basis

### Net Hydrodynamics

Fish-farm nets carry a large share of total hydrodynamic load and strongly
affect flow exchange through the cage. Fan et al. review net hydrodynamic loads,
dynamic response, flow/wake fields, and fish-school effects, and note that nets
are flexible structures with large displacement and deformation under waves and
current.

- Fan, Liang, and Zhao, 2023, "Review of the research on the hydrodynamics of
  fishing cage nets", Ocean Engineering.
  https://www.sciencedirect.com/science/article/pii/S0029801823005760

Kristiansen and Faltinsen propose a screen-force model for current loads on
aquaculture nets, dividing the net into panels/screens and modelling normal and
tangential forces as functions of solidity, inflow angle, and Reynolds number.
This is highly relevant because our grid cannot resolve individual net twines.

- Kristiansen and Faltinsen, 2012, "Modelling of current loads on aquaculture
  net cages", Journal of Fluids and Structures.
  https://www.sciencedirect.com/science/article/pii/S0889974612000783

Experimental net-panel studies show drag/lift depend strongly on solidity,
twine material, knot pattern, current angle, and Reynolds number. These papers
support using net solidity as a first model parameter.

- "Experimental analysis of the hydrodynamic coefficients of net panels in
  current", Applied Ocean Research, 2018.
  https://www.sciencedirect.com/science/article/pii/S0141118718301214
- "Variations in hydrodynamic characteristics of netting panels with various
  twine materials, knot types, and weave patterns at small attack angles",
  Scientific Reports, 2018.
  https://www.nature.com/articles/s41598-018-35907-1
- Føre et al., 2021, "Hydrodynamic loads on net panels with different
  solidities", Journal of Offshore Mechanics and Arctic Engineering.
  https://www.sintef.no/en/publications/publication/0198cc927e4b-8e0610bb-e47e-430f-8ea4-6c83bb7d8047/

### Cage, Mooring, and Array Dynamics

Classic open-ocean aquaculture work combines numerical simulation, physical
models, and field measurements for cage/mooring dynamics. This suggests the
honours project should include at least one validation-style comparison against
published trends: current speed vs mooring load, cage array position vs flow
reduction, or submergence/draft vs tension.

- Fredriksson et al., 2003, "Fish cage and mooring system dynamics using
  physical and numerical models with field measurements", Aquacultural
  Engineering.
  https://www.sciencedirect.com/science/article/pii/S0144860902000432
- Fredriksson et al., 2004, "The design and analysis of a four-cage grid
  mooring for open ocean aquaculture", Aquacultural Engineering.
  https://www.sciencedirect.com/science/article/pii/S0144860904000305

Submersible net-cage and mooring studies use lumped-mass or Morison-equation
models and compare with physical model tests. They report that cage depth,
mooring-grid depth, and array size materially change cage deformation and line
tensions.

- Xu et al., 2013, "Analysis of hydrodynamic behavior of a submersible net cage
  and mooring system in waves and current", Applied Ocean Research.
  https://www.sciencedirect.com/science/article/pii/S0141118713000424
- "Modeling of dynamic behavior of a single-point moored submersible fish cage
  under currents", Aquacultural Engineering, 2010.
  https://www.sciencedirect.com/science/article/pii/S0144860910000312
- Tang et al., 2020, "Numerical study of the mooring system failure of
  aquaculture net cages under irregular waves and current", Ocean Engineering.
  https://researchoutput.ncku.edu.tw/en/publications/numerical-study-of-the-mooring-system-failure-of-aquaculture-net-

Physical experiments on multiple cages show array layout affects both flow
velocity and mooring loads. That directly supports using cage layout as one of
the project's design variables.

- "Experimental study on flow velocity and mooring loads for multiple net cages
  in steady current", Aquacultural Engineering, 2015.
  https://doi.org/10.1016/j.aquaeng.2015.05.005

### Porous-Media and Wake Modelling

Several recent studies represent nets, fish schools, or whole cage arrays as
porous media in CFD. This is the most natural first coupling for our solver:
apply a localized momentum sink in the cage/net volume or on the cage surface,
then measure wake, water exchange, and mooring loads.

- "Numerical Investigations on Wake Effects of Fish Cages", Journal of Offshore
  Mechanics and Arctic Engineering.
  https://www.citedrive.com/en/discovery/numerical-investigations-on-wake-effects-of-fish-cages/
- "Experimental and numerical analysis of a bottom-supported aquaculture
  platform in uniform flow", Ocean Engineering, 2024.
  https://www.sciencedirect.com/science/article/pii/S0029801824021978
- Bi, Zhou, and Wang, 2026, "An improved porous-media model for evaluating the
  impact of fish school on the hydrodynamics of net cage", Ocean Engineering.
  https://www.sciencedirect.com/science/article/pii/S0029801825033712

### Biofouling and Safety Margins

Biofouling can greatly increase drag and motion response. This is probably too
large for the first implementation, but it is a strong honours-project extension:
vary an effective solidity/drag coefficient over time or compare clean vs
fouled cage load.

- "Experimental investigation on the hydrodynamic performance of plane nets
  fouled by hydroids in waves", Ocean Engineering, 2020.
  https://www.sciencedirect.com/science/article/pii/S002980182030809X
- "Hydrodynamic forces in marine-fouled floating aquaculture cages: Physical
  modelling under irregular waves", Journal of Fluids and Structures, 2021.
  https://www.sciencedirect.com/science/article/pii/S0889974621001146
- "Impact of the biological fouling on the hydrodynamic characteristics of nets
  under different current and attack angle conditions", Aquacultural
  Engineering, 2024.
  https://www.sciencedirect.com/science/article/abs/pii/S014486092400027X

### Engineering Standards and Design Context

The project should be framed around practical aquaculture engineering concerns:
site conditions, load effects, mooring analysis, cage containment, and fish
escape risk. NS 9415 is a useful design-context reference even if the project
does not attempt certification-level analysis.

- NS 9415, "Floating aquaculture farms - Site survey, design, execution and use".
  https://standard.no/en/sectors/fisheries-and-aquaculture/floating-aquaculture-farms/
- NYTEK/NS9415 English summary.
  https://nytekandns9415.com/english
- DNV aquaculture infrastructure and farm technology.
  https://www.dnv.com/services/aquaculture-infrastructure-and-farm-technology/

## Recommended Project Scope

### Core Research Question

Can a differentiable 3D hydrostatic flow solver coupled to a reduced-order
fish-cage/mooring model predict useful trends in cage wake, water exchange, and
mooring load for offshore fish-farm layouts?

### Minimum Viable Contribution

Build and validate a reduced-order fish-farm module with:

1. A cage geometry model.
2. A net/porous drag model coupled into the water solver as a momentum sink.
3. A simple mooring model that estimates line tension from cage drag and
   displacement.
4. Diagnostics for wake reduction, cage water exchange, and max mooring load.
5. Sensitivity or optimization experiments using JAX differentiation.

This is ambitious but focused. It avoids trying to simulate every twine, every
fish, or every mooring component in full structural detail.

## Proposed Implementation Plan

### Phase 1: Preserve and Verify the Hydrodynamic Core

Status: mostly complete.

Deliverables:

- Keep `Solver3D` and kernel modules isolated as the core water solver.
- Maintain `mms_benchmark_3d.py` for PDE convergence.
- Maintain `taylor_gradient_benchmark_3d.py` for differentiability validation.
- Add a short report figure showing MMS convergence and Taylor-test second-order
  gradient convergence.

Success criteria:

- MMS plot shows credible spatial convergence.
- Taylor gradient test shows second-order corrected Taylor remainder.
- No fish-farm code modifies core solver equations directly.

### Phase 2: Cage Geometry and Diagnostics

Add a module such as `fish_farm_geometry.py`.

Represent each cage by:

- center `(x, y)`
- radius or rectangular footprint
- draft/depth range
- net solidity
- drag coefficient
- optional biofouling multiplier

Diagnostics:

- mean upstream velocity
- mean in-cage velocity
- downstream wake velocity
- water-exchange ratio
- force on each cage
- array-level drag

Initial target:

- circular or square cages on a fixed grid
- no cage motion yet
- cages affect flow through a static porous drag term

### Phase 3: Porous/Screen Drag Coupling

Add a fish-farm forcing layer around the solver, not inside `Solver3D.step`.

For each cage/net region, apply a momentum sink:

\[
    \mathbf{F}_d =
    -\frac{1}{2}\rho C_d A_{\mathrm{eff}}
    |\mathbf{u}_{rel}|\mathbf{u}_{rel}
\]

or, in grid-cell acceleration form:

\[
    \frac{\partial \mathbf{u}}{\partial t}
    \leftarrow
    \frac{\partial \mathbf{u}}{\partial t}
    -
    C_{\mathrm{porous}} |\mathbf{u}|\mathbf{u}.
\]

Start with a calibrated dimensionless coefficient. Later, relate it to solidity
using net-panel literature.

Experiments:

- one cage in steady current
- multiple cages in line
- multiple cages in grid layout
- compare wake reduction trends against published experiments

Why this matters:

- This directly tests what the literature says is important: net drag, wake,
  water exchange, and downstream cage loading.

### Phase 4: Mooring Load Estimator

Add `mooring_model.py`.

Start simple:

- cage drag force is summed over the net/cage region
- distribute load to mooring lines based on geometry
- represent each line as linear spring-damper or quasi-static catenary estimate
- output line tensions and max tension safety metric

Possible model levels:

1. Static load split:
   \[
   T_i \approx \max(0, \mathbf{F}_{cage}\cdot\hat{\ell}_i)
   \]
2. Linear spring moorings:
   \[
   \mathbf{F}_i = k_i(|\ell_i| - L_{0,i})\hat{\ell}_i - c_i \dot{\ell}_i
   \]
3. Later extension: lumped-mass/catenary line.

Experiments:

- current speed sweep vs max tension
- cage array orientation vs max tension
- mooring stiffness sweep
- one-line failure scenario inspired by Tang et al. 2020

### Phase 5: Floating Cage Motion

Add cage state:

- horizontal displacement
- velocity
- optional heave or submergence

Use reduced rigid-body dynamics:

\[
    M\ddot{x} = F_{hydro} + F_{moor} + F_{buoyancy} - F_{damping}.
\]

For honours scope, keep this 2D horizontal first. Full 6-DOF motion is likely
too large unless the hydrodynamic coupling is simplified.

Useful outputs:

- cage displacement time series
- maximum offset
- maximum mooring tension
- net load vs wave/current condition

### Phase 6: Differentiable Design Experiments

This is where the project can be distinctive.

Because the solver is JAX-based, define differentiable objectives such as:

\[
    J =
    w_1(\text{max mooring load})
    + w_2(\text{low water exchange penalty})
    + w_3(\text{farm footprint penalty})
\]

Potential design variables:

- cage spacing
- cage layout angle relative to current
- cage radius/draft
- porous drag coefficient / solidity
- breakwater or shielding structure if that remains relevant

Deliverables:

- sensitivity maps
- gradient-based layout improvement
- compare optimized vs baseline cage array

## Validation Plan

### Solver Validation

- MMS spatial convergence: verifies PDE implementation.
- Taylor gradient benchmark: verifies differentiability through time stepping.

### Fish-Farm Module Validation

Use trend validation rather than exact reproduction at first:

- Drag increases with current speed roughly quadratically.
- Drag increases with net solidity.
- Downstream cages see reduced inflow due to wake.
- Mooring tension increases with current speed and wave/current forcing.
- Submergence/draft changes alter mooring loads and deformation trends.
- Fouling increases drag and mooring load.

Published comparison targets:

- multiple net cage flow/mooring experiments from Aquacultural Engineering 2015
- net-panel drag/solidity trends from Kristiansen and Faltinsen 2012 and Føre
  et al. 2021
- submersible cage/mooring trends from Xu et al. 2013
- fouling load amplification trends from 2020/2021 fouling experiments

## Suggested Report Structure

1. Introduction: offshore aquaculture engineering problem.
2. Background: hydrostatic solver, cage/net hydrodynamics, mooring concerns.
3. Numerical model:
   - water solver
   - porous cage drag
   - mooring model
   - diagnostics
4. Verification:
   - MMS
   - Taylor gradient test
5. Case studies:
   - single cage
   - cage row / cage array
   - current speed sweep
   - spacing/layout sensitivity
   - optional fouling or mooring failure
6. Discussion:
   - what reduced model captures
   - what it cannot capture
   - comparison to literature trends
7. Conclusion and future work.

## Practical Deliverables

By the end of the honours project, aim to have:

- a working fish-farm simulation module
- a reduced-order mooring load estimator
- at least three benchmark figures:
  - MMS convergence
  - Taylor gradient validation
  - cage-array wake/mooring-load comparison
- one optimization/sensitivity example
- a clear statement that the model is a research prototype, not a certified
  design tool

## Recommended First Coding Tasks

1. Add `fish_farm_geometry.py` with cage masks and depth ranges.
2. Add `fish_farm_forcing.py` with porous drag applied outside `Solver3D.step`.
3. Add `fish_farm_diagnostics.py` for wake, exchange, force, and tension
   metrics.
4. Add `fish_farm_benchmark.py` with one-cage and multi-cage current tests.
5. Add a simple mooring-load estimator.
6. Compare trends to one or two published papers.

## Scope Guardrails

Do not attempt all of these at once:

- fully resolved twine-scale CFD
- fully flexible net structural dynamics
- full catenary/mooring finite-element solver
- fish-school agent simulation
- certification-level NS 9415/DNV compliance

Those are valid research directions, but too broad for the current solver and
honours timeline. The strongest project is a carefully validated reduced-order
coupled model.
