# Hydraulic Network Analysis with Newton-Type Solving and Pump Continuation

**HYDRAULICS · NUMERICAL METHODS**  
[Research portfolio](https://github.com/AmirHajibeygi) · [All projects](https://github.com/AmirHajibeygi?tab=repositories)

---

<div align="center">

<img src="figures/network-medium.png" alt="Example generated network from the project report." width="680">

<sub>Example generated network from the project report.</sub>

</div>

## Project at a glance

| | |
| --- | --- |
| **Problem** | How can flows and pressures in an interconnected hydraulic network be calculated? |
| **Method** | Solve mass and energy balances using a Newton-type method with optional pump continuation. |
| **Result and scope** | The repository includes network visualizations and solver information; convergence alone does not ensure physically feasible withdrawals. |

**Contents:** [Project overview](#project-overview) · [Hydraulic problem](#hydraulic-problem) · [Governing equations](#governing-equations) · [Network generation](#network-generation) · [Nonlinear solver](#nonlinear-solver) · [Optional pumps and continuation](#optional-pumps-and-continuation) · [Examples from the project report](#examples-from-the-project-report) · [Interactive interface](#interactive-interface) · [Running locally](#running-locally) · [Files](#files) · [Limitations and checks before using results](#limitations-and-checks-before-using-results)

**Related projects:** [numerical methods exercises](https://github.com/AmirHajibeygi/Numerical-Methods-Exercises)

---

> **Python setup:** Install the project dependencies with `python -m pip install -r requirements.txt`. Versions are unpinned; see the setup and limitations below for external software and configuration.

## Project overview

This project models steady-state flow in a pressurized liquid network and solves the resulting nonlinear equations for junction pressures and pipe flows. A randomized connected graph is generated from a chosen number of nodes and pipes, assigned boundary pressures and pipe properties, and displayed in a browser alongside solver convergence information.

The numerical workflow combines a finite-difference Jacobian, a Newton-type iteration with inverse-Jacobian updates, an adaptive line search, and an optional continuation procedure that introduces pump head gradually. The application is intended for exploring numerical behavior across randomly generated network configurations.

![Example hydraulic network visualization](figures/network-small.png)

*An example from the supplied project report. The interface displays sources, internal nodes, demand nodes, and connected pipes. Node labels and flow directions should be inspected together with convergence and physical-feasibility checks.*

## Hydraulic problem

The network is a graph with `N` nodes and `E` pipes. Nodes are classified as:

| Node type | Boundary condition in the supplied code |
| --- | --- |
| Source | Pressure is fixed to a generated source value. |
| Demand | Pressure is fixed to a common delivery pressure. Net withdrawal is determined by the solved pipe flows. |
| Internal junction | Pressure is unknown and the net flow balance is zero. |

**Demand withdrawals are not independently specified in this implementation.** Because source and demand pressures are prescribed, the calculated flow at a demand node must be checked afterward to see whether it is actually a withdrawal. A converged algebraic solution can still contain a demand node with net injection.

The unknown vector consists of internal-node pressures and the flow rate in every pipe. Each pipe has a chosen reference orientation. Positive flow follows that orientation; a negative solution means actual flow is in the reverse direction. Thus, a negative pipe-flow value alone is not evidence that a demand node is injecting fluid.

## Governing equations

### Junction continuity

An incidence matrix records the reference orientation of each pipe. The residual enforces steady-state continuity at **internal nodes**:

```text
B_internal Q = 0
```

Source and demand nodes have fixed pressure rather than an imposed continuity equation with a specified withdrawal. Their net supply or withdrawal can be computed from the solved flows using the same incidence convention.

### Pipe energy balance

For each pipe, the residual combines the pressure difference, elevation contribution, friction loss, and, when enabled, pump head. The code uses Darcy–Weisbach friction with a direction-sensitive `Q |Q|` term. The friction factor uses `64/Re` for its laminar branch and an explicit turbulent correlation for the other branch. Pump head follows the quadratic form `Hₚ = H₀ − aₚ Q²`, multiplied by a direction flag and a continuation factor.

The project treats the fluid as steady and isothermal. Pipe diameters, lengths, roughness values, inclinations, source pressures, and the graph are generated for the chosen random seed. The code's pressure and flow conventions should be checked when comparing results with another hydraulic simulator.

## Network generation

The generator first constructs a connected spanning structure and then adds unique edges. It selects source, demand, and internal nodes subject to topology and count constraints, and assigns random pipe parameters. These rules improve connectivity but do not by themselves guarantee a physically feasible flow pattern or convergence.

For a simple undirected graph, valid edge counts satisfy `N − 1 ≤ E ≤ N(N − 1)/2`. The interface checks the lower bound but the supplied generator does **not** check the upper bound; an impossible edge count can leave its edge-generation loop running indefinitely. Some small or sparse combinations can also fail the node-selection rules. Start with moderate settings and inspect status before increasing the network size.

## Nonlinear solver

The solver concatenates the internal pressures and all pipe flows, then forms a residual vector containing internal mass balances and pipe energy balances. Energy residuals are scaled before being combined with mass residuals, so the displayed solver norm is a norm of the **scaled** system; it is not a single residual in physical units.

The implementation proceeds as follows:

1. Estimate a Jacobian by finite differences.
2. Form an inverse using the supplied Gauss–Jordan routine.
3. Compute a Newton-type correction and use a line search to seek a reduction in residual norm.
4. Apply a rank-one inverse update; recompute the Jacobian when the update or line search is unsuitable.
5. Stop on the configured scaled-residual tolerance or iteration limit.

The report calls this a Householder–Newton method. In the supplied implementation, the relevant operation is an inverse-Jacobian rank-one update; it is not a Householder QR factorization. The matrix is handled densely, so memory and computational cost can increase substantially with network size. The inverse routine accepts a pivot-tolerance argument but does not explicitly reject a near-zero pivot before division; ill-conditioned systems require particular care.

## Optional pumps and continuation

Random pump placement is **disabled by default** (`Enable_Random_Pumps = False`). When enabled, the application first solves a no-pump baseline, selects candidate pipes based on baseline flow magnitudes, assigns pump directions from those flows, and resolves a sequence of problems as the pump multiplier increases through `0.0, 0.2, 0.45, 0.7, 1.0`. Each solution initializes the next stage.

Continuation can make a difficult pump case easier to initialize, but it does not guarantee convergence, feasible demand withdrawals, or a physically valid pump operating point. Some status text in the supplied program includes “with pumps” even when random pumps are disabled, so inspect the configuration and pipe flags rather than relying on that phrase alone.

## Examples from the project report

![Medium network example](figures/network-medium.png)

*The report shows a larger randomly generated network, with source, internal, and demand nodes drawn in separate regions. Dense layouts can make individual labels and edges difficult to inspect.*

![Dense network example](figures/network-dense.png)

*This example uses more connections relative to the number of nodes. Topology changes both the nonlinear problem and possible flow paths; it is not sufficient by itself to guarantee acceptable withdrawals.*

![Large network example](figures/network-large.png)

*The report also illustrates a larger network. Reported convergence for an example does not establish scalability or accuracy for every network of that size.*

The report discusses possible demand back-flow in sparse networks and illustrates cases at several sizes. The screenshots are supplied results; timings, convergence, and physical feasibility have not been independently reproduced for this repository. In particular, verify node mass balances, pipe energy residuals, pressure ranges, pump states, and the sign of **net demand-node flow** for each new case.

## Interactive interface

The local web interface allows the user to enter `N` and `E`, regenerate and solve the network, observe solver status, and inspect node/pipe information. The code starts with `N = 80`, `E = 100`, and a default random seed of 43. The reported figures may use different settings. The background solver may run for a long time as the system grows.

## Running locally

The program imports Python, NumPy, and Flask. Install the external dependencies in a suitable environment:

```bash
python -m pip install numpy flask
python "Final HW2.py"
```

Open `http://127.0.0.1:5000` and choose valid node and edge counts. The application uses Flask's development server in debug mode; keep it local and disable debug mode before any deployment. Package versions are not pinned.

The Python source passed a syntax check, but Flask was unavailable during repository preparation. The web interface, numerical solver, reported performance, and pump continuation were therefore not independently executed or validated here.

## Files

| Path | Purpose |
| --- | --- |
| `Final HW2.py` | Network generation, hydraulic residual, nonlinear solver, optional pump continuation, and Flask interface. |
| `figures/` | Selected network screenshots from the supplied report. |
| `README.md` | Model explanation, usage, and interpretation. |

## Limitations and checks before using results

- A fixed-pressure demand boundary does not ensure a specified demand or positive withdrawal. Compute net flow at each demand node.
- Pipe-flow signs follow arbitrary reference orientations; check node balances rather than interpreting negative pipe flow in isolation.
- The network generator and solver do not guarantee a solution for every requested topology. Respect the maximum possible edge count and check convergence.
- Use unscaled mass and energy residuals, pressure bounds, and pump operating conditions to assess physical consistency; a small scaled solver norm alone is insufficient.
- The dense finite-difference Jacobian and explicit inverse can become expensive and numerically fragile. Results are not a substitute for independent validation against a trusted hydraulic model.

**Authors:** Amir Hajibeygi and Mobin Vandalvand, Department of Chemical and Petroleum Engineering, Sharif University of Technology.
