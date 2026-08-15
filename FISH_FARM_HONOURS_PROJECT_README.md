# Honours Project Roadmap: 3-D Hydrodynamic Modelling of Marine Fish Farms

## 1. Proposed project in one sentence

Extend the existing 3-D hydrostatic/Navier–Stokes shallow-water solver with an engineering-scale representation of aquaculture net cages, validate the cage-induced flow resistance against published experiments, then use the model to quantify cage/farm water exchange and its consequences for dissolved oxygen; treat flexible-net FSI and waste deposition as stretch goals.

## 2. Why this is a good honours-project scope

The literature has a mature progression that maps cleanly onto an honours project:

1. **Net panel hydrodynamics** — empirical/screen/porous resistance laws.
2. **Rigid cage hydrodynamics** — internal velocity reduction and downstream wake.
3. **Multiple cages** — sheltering, spacing, layout and farm-scale water exchange.
4. **Fish-farm utility layer** — dissolved oxygen, passive tracers, or particulate waste.
5. **Advanced structural coupling** — flexible nets, floaters, sinkers and moorings.

The first four stages use capabilities that are close to an existing Eulerian 3-D flow solver. Full fluid–structure interaction (FSI) is valuable but substantially increases project risk.

---

## 3. Recommended research question

> **How do net-cage resistance, cage spacing/layout, and ambient current affect water exchange and dissolved-oxygen availability within and downstream of a marine fish farm?**

A strong engineering sub-question is:

> **Can a computationally inexpensive porous/screen representation of cage nets reproduce published velocity deficits and drag trends sufficiently well for farm-layout studies?**

This gives you both a solver-development contribution and an application contribution.

---

## 4. Recommended model hierarchy

### Level A — Baseline flow solver

Demonstrate the existing solver on:
- uniform current;
- vertical shear/current profile;
- optionally oscillatory/tidal inflow;
- optional vertical stratification if density is already supported.

Output:
- velocity field;
- free surface;
- turbulence/diffusivity fields if available;
- mass-conservation and grid-convergence checks.

### Level B — Net panel as a momentum sink

Represent a net as a thin volumetric region or immersed surface that adds momentum resistance. A useful generic law is

\[
\mathbf{S}_{net}=-\left(\alpha\mathbf{u}+\beta|\mathbf{u}|\mathbf{u}\right),
\]

where the coefficients depend on net solidity, twine/mesh Reynolds number, attack angle, and effective porous-zone thickness.

For an honours project, begin with the quadratic term only if that is enough to reproduce the benchmark data. Add anisotropy or angle dependence once the base implementation is validated.

**Implementation requirements**
- geometric mask / immersed cage surface;
- local net normal;
- net solidity parameter;
- resistance coefficient model;
- integrated force diagnostic;
- velocity upstream, inside, immediately downstream and in the wake.

### Level C — Rigid circular cage

Build a cylindrical cage with side net and bottom net. Start with a fixed undeformed shape.

Run parameter sweeps over:
- inflow velocity;
- net solidity;
- cage diameter/depth;
- cage orientation if non-axisymmetric;
- optional biofouling represented as increased solidity/resistance.

Measure:
- normalized internal velocity `U_inside/U_0`;
- downstream velocity deficit `(U_0-U)/U_0`;
- wake recovery length;
- net drag;
- recirculation/turbulence changes if the solver resolves them;
- cage flushing/exchange time using a passive tracer.

### Level D — Cage arrays / farm layout

This should be the core application study.

Compare layouts such as:
- 2 cages in tandem;
- 2 cages side-by-side;
- 2x2 square;
- staggered/diamond;
- one realistic farm row if time permits.

Vary:
- streamwise spacing `L/D`;
- lateral spacing `S/D`;
- current direction relative to the farm;
- net solidity / fouling level.

Primary metrics:
- per-cage velocity deficit;
- farm wake length;
- per-cage drag and total farm drag;
- exchange/flushing time;
- fraction of cage volume below a chosen velocity threshold;
- dissolved-oxygen minimum and mean once Level E is added.

### Level E — Dissolved oxygen transport

Add an Eulerian advection–diffusion equation:

\[
\frac{\partial C}{\partial t}+\nabla\cdot(\mathbf{u}C)
=\nabla\cdot(K\nabla C)-R_{fish}.
\]

Start with a spatially uniform oxygen sink inside each stocked cage. Then allow `R_fish` to depend on biomass and, if data are available, temperature/feeding.

Useful outputs:
- minimum oxygen concentration inside each cage;
- spatial mean oxygen concentration;
- oxygen deficit relative to ambient;
- percentage of cage volume below a chosen threshold;
- sensitivity to biomass, ambient current and layout.

This is a particularly good fit for the project because it converts a hydrodynamic result into an operational/fish-welfare result without requiring individual-fish simulation.

### Level F — Stretch: Lagrangian waste transport

Seed particles representing feed/fecal material and integrate

\[
\frac{d\mathbf{x}_p}{dt}=\mathbf{u}(\mathbf{x}_p,t)+\mathbf{u}'-w_s\hat{\mathbf{z}}.
\]

Include distributions of settling velocity, turbulent random walk, seabed deposition, and perhaps resuspension only if time permits.

Output a seabed deposition footprint and compare how farm layout changes the footprint.

### Level G — Stretch: flexible net / FSI

Only attempt this after Levels B–E are working.

A practical hierarchy is:
1. prescribed deformed cage geometry;
2. quasi-static structural deformation;
3. one-way coupling from flow to net;
4. iterative/two-way FSI using a lumped-mass or truss net model.

The literature repeatedly shows that flexible cages can lose substantial volume at high currents, so deformation matters for structural design, but it is a large project by itself.

---

## 5. What I would NOT make the main honours objective

### Fully resolved individual net twines
Too expensive and unnecessary for farm-scale studies. Use it only as a conceptual reference or tiny validation case.

### Full wave-resolving hydroelastic FSI
Your present hydrostatic solver is naturally suited to current/tidal circulation and transport. Explicit wave loading on floaters, moorings and flexible nets usually requires additional free-surface/wave and structural machinery. Treat this as future work unless waves are already a core capability.

### Individual fish CFD
Recent studies show fish schools can alter cage flow, but resolving individual fish or fully coupled fish behaviour is too ambitious for the first farm integration. A porous fish-school term or oxygen-consumption sink is a better reduced model.

---

## 6. Validation ladder

Do not validate only the final farm geometry. Build a ladder where each new physical ingredient has a benchmark.

### V1 — Empty solver
- manufactured/analytic test where possible;
- uniform-current preservation;
- conservation;
- grid/time-step convergence.

### V2 — Single plane net
Reproduce drag / downstream velocity for a plane net for several:
- solidities;
- current velocities;
- attack angles.

Target sources: Patursson et al. (2010); Balash et al. (2006); Zhao et al. (2013).

### V3 — Single rigid cage
Compare:
- internal velocity reduction;
- wake velocity;
- total drag.

Target sources: Zhao et al. (2013); Bi et al. (2014); full-scale observations by Klebert et al. (2015) and later field studies.

### V4 — Multiple cages
Compare trends in sheltering and wake interaction for tandem / array cases.

Target sources: Zhao et al. (2013); Bi et al. (2014); recent cage-array water-exchange studies.

### V5 — Tracer / oxygen
Before adding biological oxygen consumption, validate passive advection–diffusion against an analytic transport problem. Then reproduce at least one published cage-level oxygen trend.

### V6 — Optional particle tracker
Validate particle settling in still water, uniform current, and an oscillatory/tidal analytic case before a farm simulation.

---

## 7. Suggested numerical experiments for the dissertation

A coherent final results chapter could contain these experiments.

### Experiment 1 — Net resistance calibration
Question: Which resistance formulation best reproduces plane-net drag/velocity reduction?

Parameters:
- 3 net solidities;
- 3 current speeds;
- 3 attack angles.

Result:
- error curves and final calibrated/default parameterisation.

### Experiment 2 — Single cage hydrodynamics
Question: How much does a cage reduce internal flow and how quickly does its wake recover?

Parameters:
- Reynolds/current sweep;
- solidity sweep;
- optional clean vs fouled net.

Result:
- centreline velocity profiles;
- slices/isosurfaces of velocity deficit;
- drag coefficient;
- flushing time.

### Experiment 3 — Two-cage sheltering
Question: How does spacing change the downstream cage environment?

Parameters:
- tandem spacing around 1D–6D;
- optionally side-by-side spacing.

Result:
- upstream/downstream cage velocity;
- drag ratio;
- exchange time.

### Experiment 4 — Farm-layout comparison
Question: Which arrangement gives the best balance between water exchange and hydrodynamic load?

Compare square / aligned rows / staggered or diamond layouts under several current directions.

Create one aggregate performance figure based on:
- normalized water exchange;
- minimum oxygen;
- total drag;
- worst-cage oxygen/velocity.

### Experiment 5 — Oxygen sensitivity
Question: At what combination of current speed, net resistance and biomass does oxygen availability become strongly constrained?

Sweep:
- ambient current;
- biomass / oxygen sink rate;
- net solidity;
- cage spacing.

Result:
- response surfaces / regime map.

### Experiment 6 — Optional environmental footprint
Question: Does cage-induced flow blockage materially change where farm waste settles?

Compare deposition with and without cage drag, rather than merely running a generic particle tracker. This directly demonstrates the value of coupling the farm representation into your hydrodynamic solver.

---

## 8. Deliverables

### Minimum viable honours thesis
- robust net-drag source term;
- validated plane net;
- validated/credible single rigid cage;
- two- or four-cage interaction study;
- water-exchange metric;
- grid and parameter sensitivity;
- literature-backed discussion.

### Strong target
Everything above plus:
- oxygen advection–diffusion and fish consumption;
- farm-layout optimisation/comparison;
- clean vs biofouled nets.

### Excellent / stretch target
One of:
- Lagrangian waste deposition;
- prescribed cage deformation study;
- quasi-static/one-way net deformation;
- porous fish-school resistance.

Do not try to complete all stretch goals.

---

## 9. Proposed code architecture

```text
solver/
  flow/
  turbulence/
  free_surface/
  transport/
    passive_scalar.*
    oxygen.*
  aquaculture/
    cage_geometry.*
    net_resistance.*
    cage_diagnostics.*
    farm_layout.*
    fish_oxygen_sink.*
    particles.*              # stretch
    structural_net.*         # stretch
  validation/
    plane_net/
    single_cage/
    cage_array/
    scalar_transport/
  cases/
    single_cage/
    tandem_cages/
    farm_layouts/
    oxygen/
    waste_particles/         # stretch
```

Keep the aquaculture physics modular. The flow solver should only see source/sink terms and geometry masks, while aquaculture modules compute those terms and diagnostics.

---

## 10. Suggested project milestones

### Milestone 1 — Literature + benchmark specification
- choose cage geometry and reference experiments;
- define resistance law;
- collect validation quantities and parameter ranges.

### Milestone 2 — Net source term
- implement porous/screen resistance;
- reproduce plane-net results;
- document convergence.

### Milestone 3 — Single cage
- geometry tools;
- wake / velocity reduction / drag;
- validate against published cage data.

### Milestone 4 — Farm arrays
- multiple-cage geometry;
- spacing/layout/current-direction study;
- define and compute water-exchange metrics.

### Milestone 5 — Oxygen
- scalar transport verification;
- cage biomass sink;
- oxygen sensitivity experiments.

### Milestone 6 — Final extension and thesis
Pick only one extension based on progress: biofouling, waste particles, prescribed deformation, or simple FSI.

---

## 11. Key modelling decisions and why

| Decision | Recommendation | Why |
|---|---|---|
| Net representation | Porous/screen momentum sink | Widely used, computationally affordable, suited to farm scale |
| Cage geometry initially | Rigid cylindrical net | Separates hydrodynamic validation from structural complexity |
| Primary farm metric | Water exchange / flushing | Links directly to oxygen and waste removal |
| Biological extension | Dissolved oxygen sink | Natural Eulerian extension of a 3-D flow solver |
| Environmental stretch | Lagrangian particles | Strong literature base for feed/fecal deposition |
| Biofouling | Change effective solidity/resistance | Important engineering and welfare sensitivity with low implementation cost |
| Flexible net | Stretch goal | Important but materially increases numerical and modelling complexity |
| Waves | Future/optional | Full wave loads are not the natural first application of a hydrostatic current solver |

---

## 12. Reading list, grouped by purpose

### A. Net drag, screen and porous-media models

1. **Balash, C., Colbourne, B., Bose, N., Raman-Nair, W. (2006).** “Analytical and experimental investigation of drag on nets of fish cages.” *Aquacultural Engineering*, 35(1), 91–101. DOI: https://doi.org/10.1016/j.aquaeng.2005.08.013
   - Experimental drag relationships; solidity, Reynolds number, mesh pattern and flow direction.

2. **Patursson, Ø., Swift, M.R., Tsukrov, I., Simonsen, K., Baldwin, K., Fredriksson, D.W., Celikkol, B. (2010).** “Development of a porous media model with application to flow through and around a net panel.” *Ocean Engineering*, 37, 314–324. DOI: https://doi.org/10.1016/j.oceaneng.2009.10.001
   - One of the most directly relevant papers for implementing net resistance as a porous term.

3. **Kristiansen, T., Faltinsen, O.M. (2012).** “Modelling of current loads on aquaculture net cages.” *Journal of Fluids and Structures*, 34, 218–235. DOI: https://doi.org/10.1016/j.jfluidstructs.2012.04.001
   - Screen-type net force model, flexible cage application, hydrodynamic shadowing.

4. **Zhao, Y.-P., Bi, C.-W., Dong, G.-H., Gui, F.-K., Cui, Y., Guan, C.-T., Xu, T.-J. (2013).** “Numerical simulation of the flow around fishing plane nets using the porous media model.” *Ocean Engineering*. DOI: https://doi.org/10.1016/j.oceaneng.2013.01.009
   - Direct benchmark for porous-net CFD.

### B. Single cages and cage arrays

5. **Zhao, Y.-P. et al. (2013).** “Numerical simulation of the flow field inside and around gravity cages.” *Aquacultural Engineering*, 52, 1–13. DOI: https://doi.org/10.1016/j.aquaeng.2012.06.001
   - 3-D cage flow, multiple cages, cage spacing and number.

6. **Bi, C.-W. et al. (2014).** “A numerical analysis on the hydrodynamic characteristics of net cages using coupled fluid–structure interaction model.” *Aquacultural Engineering*, 59, 1–12. DOI: https://doi.org/10.1016/j.aquaeng.2014.01.002
   - Porous fluid model + lumped-mass structural model; includes multiple cages and validation.

7. **Yao et al. (2017).** “Development of a numerical model for fluid-structure interaction analysis of flow through and around an aquaculture net cage.” *Ocean Engineering*, 142, 597–615. DOI: https://doi.org/10.1016/j.oceaneng.2017.07.033
   - Detailed description of moving porous zones coupled to a lumped-mass net model in OpenFOAM.

8. **Bi, C.-W., Zhou, Y.-X., Wang, Z. (2026).** “An improved porous-media model for evaluating the impact of fish school on the hydrodynamics of net cage.” *Ocean Engineering*, 344, 123689. DOI: https://doi.org/10.1016/j.oceaneng.2025.123689
   - Very recent farm-scale extension: fish school as porous medium and comparison of cage-array layouts.

9. **“Hydrodynamic assessment of offshore aquaculture cage array layouts based on water exchange indicators” (2026).** *Ocean Engineering*.
   - Recent paper focused directly on farm layout and water-exchange indicators; highly relevant to your final experiments.

### C. Field measurements and wake validation

10. **Klebert, P., Patursson, Ø., Endresen, P.C., Rundtop, P., Birkevold, J., Rasmussen, H.W. (2015).** “Three-dimensional deformation of a large circular flexible sea cage in high currents: Field experiment and modeling.” *Ocean Engineering*, 104, 511–520. DOI: https://doi.org/10.1016/j.oceaneng.2015.04.045
   - Full-scale cage deformation and current-reduction measurements.

11. **“Visualisation of the wake behind fish farming sea cages” (2015).** *Aquacultural Engineering*.
   - Full-scale farm-wake measurements and instrumentation; useful for qualitative/quantitative validation targets.

12. **“Turbulence and flow field alterations inside a fish sea cage and its wake” (2020).** *Applied Ocean Research* / associated SINTEF publication.
   - Field observations of cage/wake flow and turbulence.

13. **“Hydrodynamic implications in and around a caged finfish farm and its implications on the dispersal of farm debris” (2021).** *Aquacultural Engineering*.
   - Observed farm-scale changes in currents, stratification and dissolved oxygen.

### D. Structural engineering, deformation, moorings and waves

14. **Moe, H., Fredheim, A., Hopperstad, O.S. (2010).** “Structural analysis of aquaculture net cages in current.” *Journal of Fluids and Structures*. DOI: https://doi.org/10.1016/j.jfluidstructs.2010.01.007
   - Deformation, loads, net-cage volume loss and structural modelling.

15. **Kristiansen, T., Faltinsen, O.M. (2015).** “Experimental and numerical study of an aquaculture net cage with floater in waves and current.” *Journal of Fluids and Structures*, 54, 1–26. DOI: https://doi.org/10.1016/j.jfluidstructs.2014.08.015
   - Benchmark-quality coupled wave/current cage and mooring study.

16. **Shen, Y., Greco, M., Faltinsen, O.M., Nygaard, I. (2018).** “Numerical and experimental investigations on mooring loads of a marine fish farm in waves and current.” *Journal of Fluids and Structures*, 79, 115–136. DOI: https://doi.org/10.1016/j.jfluidstructs.2018.02.004
   - Realistic cage/floater/net/mooring system under waves and current.

17. **“Experimental and numerical investigations of a mooring line failure of an aquaculture net cage subjected to currents” (2021).** *Ocean Engineering*, 238, 109707. DOI: https://doi.org/10.1016/j.oceaneng.2021.109707
   - Engineering failure scenario; demonstrates why load distribution matters.

### E. Biofouling

18. **“Hydrodynamic effect of biofouling in fish cage aquaculture netting” (2020).** *Aquaculture*, 526, 735367. DOI: https://doi.org/10.1016/j.aquaculture.2020.735367
   - Shows strong effects of fouling on local velocity and cage flushing.

19. **“Impact of the biological fouling on the hydrodynamic characteristics of nets under different current and attack angle conditions” (2024).** *Aquacultural Engineering*, 106, 102416. DOI: https://doi.org/10.1016/j.aquaeng.2024.102416
   - Detailed modern drag/flow study for fouled nets.

20. **“Analysis of drag force, deformation and stress distribution of biofouled flexible nets” (2026).** *Aquacultural Engineering*, 113, 102698. DOI: https://doi.org/10.1016/j.aquaeng.2026.102698
   - Recent structural/hydrodynamic evidence for biofouling as an engineering concern.

21. **Madin et al. (2010).** “Effects of water flow velocity and fish culture on net biofouling in fish cages.” *Aquaculture Research*. DOI: https://doi.org/10.1111/j.1365-2109.2010.02567.x
   - Connects flow environment and biofouling development.

### F. Fish-school effects

22. **“Numerical simulation of the effects of fish behavior on flow dynamics around net cage” (2017).** *Applied Ocean Research*, 64, 258–280. DOI: https://doi.org/10.1016/j.apor.2017.03.006
   - Demonstrates that stocking density and swimming can alter flow and cage loading.

23. **He, Z., Faltinsen, O.M., Fredheim, A., Kristiansen, T. (2018).** “The influence of fish on the mooring loads of a floating net cage.” *Journal of Fluids and Structures*, 76, 384–395. DOI: https://doi.org/10.1016/j.jfluidstructs.2017.10.016
   - Experimental/numerical evidence that fish can influence cage-system loads.

24. **“Characteristics of the flow field inside and around a square fish cage considering the circular swimming pattern of a farmed fish school: Laboratory experiments and field observations” (2022/2023).** *Ocean Engineering*.
   - Useful if adding a reduced fish-school momentum term.

### G. Dissolved oxygen / water exchange

25. **“Predicting oxygen levels in Atlantic salmon (Salmo salar) sea cages” (2022).** *Aquaculture*.
   - Oxygen model driven by farm geometry, ambient oxygen, current, feeding, fish distribution and biomass; tested against Ocean Farm 1 observations.

26. **“Effect of cage size on oxygen levels in Atlantic salmon sea cages: A model study” (2023).** *Aquaculture*.
   - Directly relevant to geometry/scale sensitivity.

27. **Alver et al. / associated authors (2024).** “Mathematical modelling of dissolved oxygen levels in a multi-cage salmon farm.” *Aquaculture*.
   - Particularly relevant to your proposed Eulerian oxygen sink; neighbouring cages materially affect oxygen in a monitored cage.

28. **Berntsson et al. (2026).** “Modelling cage-level dissolved oxygen variation within salmon farms.” *Frontiers in Aquaculture*. DOI: https://doi.org/10.3389/faquc.2026.1813350
   - Recent cage-level advection–diffusion oxygen modelling using hydrodynamic current input and fish oxygen consumption.

29. **“Current flow and dissolved oxygen in a full-scale stocked fish-cage with and without lice shielding skirts” (2021).** *Applied Ocean Research*.
   - Strong demonstration of flow restriction and oxygen consequences caused by cage attachments.

30. **Johansson et al. (2007).** “The influence of the pycnocline and cage resistance on current flow, oxygen flux and swimming behaviour of Atlantic salmon (Salmo salar L.) in production cages.” *Aquaculture*.
   - Classic field-scale connection between hydrodynamics, oxygen flux and fish behaviour.

### H. Waste dispersion and environmental impact

31. **Cromey, C.J., Nickell, T.D., Black, K.D. (2002).** “DEPOMOD—modelling the deposition and biological effects of waste solids from marine cage farms.” *Aquaculture*, 214.
   - Foundational cage-farm deposition model.

32. **Doglioli, A.M., Magaldi, M.G., Vezzulli, L., Tucci, S. (2004).** “Development of a numerical model to study the dispersion of wastes coming from a marine fish farm in the Ligurian Sea.” *Aquaculture*, 231, 215–235.
   - Hydrodynamics + Lagrangian waste modelling.

33. **Ali, A., Thiem, Ø., Berntsen, J. (2011).** “Numerical modelling of organic waste dispersion from fjord located fish farms.” *Ocean Dynamics*, 61, 977–989. DOI: https://doi.org/10.1007/s10236-011-0393-8
   - Excellent implementation reference: 3-D hydrodynamics + Lagrangian particles + settling velocity + tidal transport.

34. **“Application of 3D hydrodynamic and particle tracking models for better environmental management of finfish culture” (2011).** *Estuarine, Coastal and Shelf Science*.
   - Demonstrates 3-D circulation + particle tracking for site selection and environmental management.

35. **“Spatiotemporal Dispersal and Deposition of Fish Farm Wastes: A Model Study from Central Norway” (2017).** *Frontiers in Marine Science*. DOI: https://doi.org/10.3389/fmars.2017.00199
   - High-resolution hydrodynamics coupled to waste dispersion/deposition.

36. **“Real-world waste dispersion modelling for benthic integrated multi-trophic aquaculture” (2024).** *PLOS ONE*. DOI: https://doi.org/10.1371/journal.pone.0303538
   - Recent applied farm-scale particulate-output/transport model.

---

## 13. The thesis story I would aim for

A clean dissertation narrative is:

1. Existing 3-D hydrostatic flow solver is verified.
2. A net-cage resistance model is added and validated.
3. The model reproduces the expected velocity reduction and wake behind a cage.
4. Multiple cages create non-trivial sheltering and unequal water exchange across a farm.
5. Those hydrodynamic differences translate into measurable differences in oxygen availability.
6. Therefore, the solver can be used as an engineering tool for testing cage spacing/layout and operating conditions.

That is a much tighter thesis than attempting to model nets, moorings, fish behaviour, oxygen, waste, waves and sediment simultaneously.

---

## 14. Immediate next tasks

1. Read Patursson (2010), Balash (2006), Zhao (2013 plane net), Zhao (2013 gravity cage), Bi (2014), Klebert (2015), the 2024 multi-cage oxygen paper, and the 2026 cage-array water-exchange paper first.
2. Pick one plane-net benchmark and one cage benchmark with enough numerical/experimental data to reproduce.
3. Decide whether your cage resistance will be a thin 3-D porous zone, immersed surface force, or cell-face pressure jump.
4. Implement integrated force and `U_inside/U_0` diagnostics before building a whole farm.
5. Add passive scalar flushing before oxygen; it gives a physics-only water-exchange metric and verifies the scalar transport module.
6. Add oxygen consumption only after passive scalar transport is stable.
7. Reserve FSI and particulate deposition for the final extension.

