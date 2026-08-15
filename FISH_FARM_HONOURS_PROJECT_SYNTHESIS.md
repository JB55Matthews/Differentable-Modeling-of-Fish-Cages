# Synthesized Fish Farm Honours Project Plan

This document reconciles `FISH_FARM_HONOURS_PROJECT_PLAN.md` and
`FISH_FARM_HONOURS_PROJECT_README.md`.

## Main Recommendation

The strongest honours-project direction is:

> Build a reduced-order fish-farm module around the verified 3D hydrostatic
> solver, represent cage nets as porous/screen momentum resistance, validate
> against plane-net and single-cage benchmarks, then study how cage layout
> affects water exchange and dissolved oxygen risk.

The concrete build order should be:

1. Build cage/farm geometry.
2. Add net drag / porous cage resistance.
3. Validate single-cage flow reduction, wake, and drag.
4. Measure water exchange / flushing for one cage, then layouts if time allows.
5. Model dissolved oxygen inside cages and identify low-oxygen regions.

Mooring loads are important, but they should enter first as a force diagnostic
derived from the cage drag model, not as a full structural dynamics problem.
Full mooring dynamics pull the project toward waves, line mechanics,
catenary/spring models, and certification-style engineering. Water exchange and
oxygen use the solver's existing strengths: 3D velocity, cage wake, advection,
transport, layout sensitivity, and differentiability.

## Why This Direction Is Stronger

The literature points to a clean modelling ladder:

1. Net panels create drag and velocity reduction.
2. Cage geometry turns that resistance into inside-cage flow reduction and wake.
3. Water exchange/flushing links the flow field to cage operating conditions.
4. Poor exchange affects dissolved oxygen and fish welfare.
5. Cage arrays add sheltering and unequal exchange between cages if time allows.
6. Drag/load/mooring questions can be added once hydrodynamic resistance is
   validated.

That ladder maps directly onto the current codebase. It avoids starting with
full flexible-net FSI or mooring dynamics before the hydrodynamic cage model is
validated.

## Revised Research Question

Primary, single-cage version:

> Can a differentiable 3D hydrostatic solver with a porous/screen cage
> representation reproduce published cage-flow resistance trends and predict
> how cage resistance affects internal flow, wake, flushing, and dissolved
> oxygen?

Farm-layout extension:

> Can a differentiable 3D hydrostatic solver with a porous/screen cage
> representation reproduce published cage-flow resistance trends and predict
> how farm layout affects water exchange and dissolved oxygen?

Secondary:

> How sensitive are cage wake, internal velocity, flushing time, and oxygen
> deficit to cage spacing, net solidity/fouling, and ambient current?

Optional structural extension:

> Given the predicted hydrodynamic drag, what first-order mooring-load trends
> follow for different layouts?

## What To Build First

### 1. Cage/Farm Geometry

Create the geometry tools before adding any new physics.

Represent each cage by:

- center position
- radius or rectangular footprint
- draft/depth range
- side-net mask
- optional bottom-net mask
- net solidity / resistance coefficient
- cage ID for per-cage diagnostics

Represent farm layouts such as:

- single cage
- two cages in tandem
- side-by-side cages
- 2x2 farm
- staggered/diamond layout

Success criterion:

- Cage masks and depth masks are visualizable.
- Per-cage regions can be used by forcing and diagnostics.
- A single cage can be simulated end-to-end.
- Multiple cages can be placed later without modifying the core solver.

### 2. Net Drag / Porous Cage Resistance

Implement a net-panel/cage source term before building advanced fish-farm
physics.

Start with a plane-net benchmark, then use the same resistance model on cage
surfaces or cage volumes.

Model:

$$
    \mathbf{S}_{net}
    =
    -\left(\alpha \mathbf{u}
    +
    \beta |\mathbf{u}|\mathbf{u}\right)
$$

Start with the quadratic term:

$$
    \mathbf{S}_{net}
    =
    -C_{net} |\mathbf{u}|\mathbf{u}.
$$

Diagnostics:

- integrated drag force
- velocity reduction behind the panel
- sensitivity to current speed
- sensitivity to net solidity / resistance coefficient

Validation target:

- Patursson et al. 2010 porous-media net-panel model:
  https://scholars.unh.edu/mecheng_facpub/38/
- Balash et al. 2006 drag relationships:
  https://doi.org/10.1016/j.aquaeng.2005.08.013
- Zhao et al. 2013 porous plane-net simulations:
  https://doi.org/10.1016/j.oceaneng.2013.01.009

Success criterion:

- Drag increases approximately with $U^2$.
- Higher net resistance gives stronger downstream velocity deficit.
- Simulated velocity-reduction trends are plausible compared with published
  net-panel results.

### 3. Flow Reduction And Wake

Represent a circular or square cage as a fixed porous surface/volume.

Start simple:

- rigid cylindrical cage
- side net and optional bottom net
- fixed cage shape
- no structural deformation
- no mooring motion

Diagnostics:

- $U_{inside}/U_0$
- centreline downstream wake profile
- wake recovery length
- total cage drag
- cage flushing/exchange time

Validation target:

- Zhao et al. 2013 gravity-cage flow field:
  https://doi.org/10.1016/j.aquaeng.2012.06.001
- Patursson thesis / net-cage velocity-reduction work
- Klebert et al. 2015 field deformation/flow observations:
  https://doi.org/10.1016/j.oceaneng.2015.04.045
- Bi et al. 2014 coupled cage-flow model:
  https://doi.org/10.1016/j.aquaeng.2014.01.002

Success criterion:

- A cage reduces internal velocity.
- Wake recovers downstream.
- Drag and velocity reduction increase with net solidity or fouling.

Mooring relevance:

- This is where the first mooring-related quantity appears.
- Once cage drag is computed, estimate total hydrodynamic load on each cage.
- That load can later be mapped to simple mooring-line tension estimates.

### 4. Water Exchange / Passive Scalar Flushing

Before oxygen, add passive scalar transport:

$$
    \frac{\partial C}{\partial t}
    + \nabla\cdot(\mathbf{u}C)
    =
    \nabla\cdot(K\nabla C).
$$

Use this to measure flushing/exchange without biological assumptions.

Diagnostics:

- cage flushing half-life
- time to reach 90 percent ambient replacement
- slow-exchange regions inside a single cage
- volume fraction below an exchange threshold
- cage-to-cage differences in arrays, if multiple cages are added

Success criterion:

- Scalar transport passes a simple analytic/advection benchmark.
- A single cage with stronger flow blockage flushes more slowly.
- Downstream cages in tandem layouts flush differently than upstream cages if
  farm layouts are added.

This can be the core single-cage study. If there is time, extend it into a
farm-layout study.

For a single cage, vary:

- current speed
- cage size
- cage draft
- net resistance / solidity
- clean vs fouled coefficient

For multiple cages, compare layouts using exchange/wake metrics:

Compare:

- single cage
- two cages in tandem
- two cages side-by-side
- 2x2 square array
- staggered/diamond array

Vary:

- streamwise spacing
- lateral spacing
- current direction
- net resistance / solidity
- clean vs fouled coefficient

Primary outputs:

- per-cage internal velocity
- per-cage flushing time
- farm wake length
- total drag
- slowest-flushing region for a single cage
- worst-cage exchange metric for farm arrays

Success criterion:

- Single-cage parameters create measurable differences in exchange and wake.
- Layout creates measurable differences in exchange and wake if multiple cages
  are added.
- Downstream sheltering is visible for tandem arrays.

Mooring relevance:

- Layouts that improve exchange may not minimize drag/load.
- A simple drag-derived mooring-load metric can be included as a tradeoff
  alongside flushing time.

### 5. Dissolved Oxygen

Add oxygen only after scalar transport is stable.

Equation:

$$
    \frac{\partial C}{\partial t}
    + \nabla\cdot(\mathbf{u}C)
    =
    \nabla\cdot(K\nabla C)
    - R_{fish}.
$$

Start with:

- prescribed ambient oxygen
- uniform fish oxygen sink inside each cage
- optional biomass parameter
- optional current-dependent or temperature-dependent sink later

Diagnostics:

- mean cage oxygen
- minimum cage oxygen
- low-oxygen regions inside a single cage
- worst-cage oxygen deficit for farm arrays
- percentage of cage volume below threshold
- sensitivity to biomass/current/layout

Validation target:

- Alver et al. 2022 oxygen model for Atlantic salmon cages:
  https://doi.org/10.1016/j.aquaculture.2021.737720
- Alver et al. 2024 multi-cage oxygen modelling:
  https://doi.org/10.1016/j.aquaculture.2024.741291
- Jonsdottir et al. 2021 full-scale cage current/oxygen/skirt observations:
  https://doi.org/10.1016/j.apor.2020.102509

Success criterion:

- Lower current, stronger cage blockage, and higher biomass reduce oxygen
  availability.
- Low-oxygen regions can be identified inside a single cage.
- If farm arrays are added, downstream placement should reduce oxygen
  availability relative to upstream cages.

## Where Moorings Fit

Moorings fit naturally after Step 2 or Step 3, once the model computes net/cage
drag. They do not need to wait for oxygen, but they also should not be the first
thing implemented.

Useful minimum mooring model:

$$
    \mathbf{F}_{cage}
    =
    \int_{\Omega_{net}} \rho V_{cell}\mathbf{S}_{net}\,dV
$$

Then distribute cage drag to mooring directions:

$$
    T_i \approx \max(0, \mathbf{F}_{cage}\cdot\hat{\ell}_i).
$$

This gives a first-order load trend without pretending to be a full mooring
solver. It can support plots like:

- current speed vs total cage drag
- layout vs total farm drag
- clean/fouled net vs estimated max line tension

Save spring-damper lines, cage displacement, catenary effects, and line failure
for stretch work.

In the five-point build order:

- Step 1: no mooring load yet; only geometry.
- Step 2: net drag creates the force that moorings must resist.
- Step 3: cage drag and wake diagnostics can report estimated load per cage.
- Step 4: flushing studies can compare exchange benefits against drag/load cost.
- Step 5: oxygen metrics can be compared against drag/load as an operational
  tradeoff, but oxygen itself does not require mooring physics.

## Code Architecture

Keep the core water solver unchanged.

Recommended new modules:

```text
fish_farm_geometry.py
fish_farm_forcing.py
fish_farm_diagnostics.py
scalar_transport_3d.py
oxygen_model.py
fish_farm_benchmark.py
mooring_load_estimator.py       # secondary
```

Do not put cage drag directly into `Solver3D.step`. Instead create a coupled
runner:

```text
state -> Solver3D.step(state) -> apply_fish_farm_forcing(state) -> diagnostics
```

For stronger two-way coupling later, this can become:

```text
state -> hydro tendencies -> cage drag source -> update state
```

but that should still live outside the core solver equations.

## Validation Ladder

1. Core solver verification:
   - MMS benchmark
   - Taylor-gradient benchmark
2. Passive scalar:
   - advection of a smooth tracer
   - diffusion/decay if diffusion is implemented
3. Plane net:
   - drag and velocity deficit
4. Single cage:
   - internal velocity and wake
5. Passive flushing:
   - single-cage flushing
   - layout flushing if arrays are added
6. Cage array:
   - sheltering and farm wake
7. Oxygen:
   - single-cage oxygen
   - multi-cage oxygen interaction
8. Optional:
   - biofouling
   - mooring load estimator
   - waste particles
   - prescribed cage deformation

## Suggested Thesis Story

1. The 3D hydrostatic solver is verified and differentiable.
2. A porous/screen net model is added and benchmarked.
3. A single cage reproduces expected velocity reduction and wake behaviour.
4. Passive scalar flushing connects cage hydrodynamics to water exchange.
5. Dissolved oxygen modelling identifies low-oxygen regions inside the cage.
6. If time allows, cage arrays produce unequal water exchange depending on
   spacing and layout.
7. The tool can therefore support early-stage fish-farm design and sensitivity
   analysis.

## Decision Compared With The Two Existing Plans

What the first plan got right:

- protect the core solver
- add porous cage drag around the solver
- include mooring loads as an engineering concern
- use differentiability for sensitivity/optimization

What the second README got right:

- put water exchange and oxygen at the centre
- use a validation ladder
- make FSI/moorings/waste stretch goals
- identify plane-net and single-cage benchmarks before farm arrays

The synthesis:

- main objective: cage resistance, wake, exchange, oxygen
- secondary objective: simple drag-based mooring estimate
- stretch goals: FSI, waste particles, detailed mooring, fish-school dynamics

## Immediate Next Papers To Read First

Read these before implementing the farm module:

1. Patursson et al. 2010, porous-media net-panel model:
   https://scholars.unh.edu/mecheng_facpub/38/
2. Balash et al. 2006, net drag formulas:
   https://doi.org/10.1016/j.aquaeng.2005.08.013
3. Zhao et al. 2013, plane-net porous model:
   https://doi.org/10.1016/j.oceaneng.2013.01.009
4. Zhao et al. 2013, gravity-cage flow field:
   https://doi.org/10.1016/j.aquaeng.2012.06.001
5. Bi et al. 2014, flow/flexible-net interaction:
   https://doi.org/10.1016/j.aquaeng.2014.01.002
6. Klebert et al. 2015, full-scale cage deformation and current reduction:
   https://doi.org/10.1016/j.oceaneng.2015.04.045
7. Alver et al. 2022, single-cage oxygen model:
   https://doi.org/10.1016/j.aquaculture.2021.737720
8. Alver et al. 2024, multi-cage oxygen model:
   https://doi.org/10.1016/j.aquaculture.2024.741291
9. Jonsdottir et al. 2021, flow and oxygen with/without shielding skirt:
   https://doi.org/10.1016/j.apor.2020.102509

## Concrete Next Coding Task

Implement `fish_farm_benchmark.py` for a plane net and then a single rigid cage
in steady current:

- initialize a steady inflow-like velocity field
- insert a planar porous net region
- apply quadratic drag outside the core solver
- measure integrated drag
- measure downstream velocity deficit
- sweep `C_net`
- produce a benchmark plot
- reuse the same forcing on a single cage mask
- measure $U_{inside}/U_0$, wake profile, and total cage drag

This is the smallest useful fish-farm feature and directly connects to the
strongest literature base. A complete single-cage version is already a valid
honours-project core; cage arrays, oxygen, and mooring estimates can be layered
on top as time allows.
