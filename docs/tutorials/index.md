# Tutorials

Every tutorial is one complete script that runs on a CPU and ends by checking its own answer against
a reference: an exact solution, a published benchmark or a conserved quantity. The page explains the
idea; the script is shown in full at the bottom and can be downloaded.

New to jNO? Start with **First steps**: the same Poisson problem solved by finite elements, finite
differences, finite volumes and a PINN, plus one problem each for RCWA and PEEC.

## First steps

<div class="grid cards tutorial-cards" markdown>

-   ![](first-steps/laplace_1d.png)

    **[Laplace 1-D](first-steps/laplace-1d.md)** · PINN

    The smallest complete example: a network with a hard boundary ansatz.

-   ![](first-steps/poisson_2d_fem.png)

    **[Poisson 2-D](first-steps/poisson-2d-fem.md)** · FEM

    The weak form as a list of terms, assembled and solved.

-   ![](first-steps/poisson_2d_fdm.png)

    **[Poisson 2-D](first-steps/poisson-2d-fdm.md)** · FDM

    The same problem in strong form, collocated at the nodes.

-   **[Poisson 2-D](first-steps/poisson-2d-fvm.md)** · FVM

    The same constraint list, solved by cell- and vertex-centred finite volumes.

-   ![](first-steps/heat_2d_fdm.gif)

    **[Transient heat](first-steps/heat-2d-fdm.md)** · FDM

    A time derivative in the term list turns the solve into a march.

-   ![](first-steps/mixed_bc_fdm.png)

    **[Mixed boundary conditions](first-steps/mixed-bc-fdm.md)** · FDM

    Dirichlet, Neumann and Robin conditions on one problem.

-   ![](first-steps/binary_grating_orders.png)

    **[Binary grating](first-steps/binary-grating-orders.md)** · RCWA

    Where the diffraction orders go, from the Helmholtz term list.

-   **[Two-wire loop](first-steps/two-wire-loop.md)** · PEEC

    Resistance and inductance of a conductor, with no air meshed.

</div>

## Fluids

<div class="grid cards tutorial-cards" markdown>

-   ![](fluids/navier_stokes_cavity_2d.gif)

    **[Lid-driven cavity](fluids/navier-stokes-cavity-2d.md)** · FEM

    Transient, nonlinear Navier–Stokes from rest to steady recirculation.

-   ![](fluids/navier_stokes_cylinder_dfg.png)

    **[Cylinder, DFG 2D-1](fluids/navier-stokes-cylinder-dfg.md)** · FEM

    Drag and lift against the published benchmark values.

-   ![](fluids/vortex_shedding_dfg_2d2.gif)

    **[Vortex shedding, DFG 2D-2](fluids/vortex-shedding-dfg-2d2.md)** · FEM

    A von Kármán street at Re = 100 and its Strouhal number.

-   **[Stabilised P1/P1 flow](fluids/navier-stokes-stabilised-2d.md)** · FEM

    Equal-order velocity and pressure with SUPG and PSPG as two terms.

-   ![](fluids/cavity_high_reynolds.gif)

    **[Cavity to Re = 5000](fluids/cavity-high-reynolds.md)** · FEM

    Continuation in the Reynolds number, checked against Ghia et al.

-   **[Equal-order flow in 3-D](fluids/cavity-3d-equal-order.md)** · FEM

    Where the stabilised pair pays for itself.

-   ![](fluids/stokes_3d_duct_sphere.png)

    **[Stokes past a sphere](fluids/stokes-3d-duct-sphere.md)** · FEM

    Creeping flow in a CSG duct; the drag as a reaction.

-   **[Channel at a prescribed flow rate](fluids/channel-flow-rate.md)** · FEM

    The inlet pressure that delivers a set flow rate, as a constant unknown.

-   **[LES subgrid models](fluids/les-subgrid-3d.md)** · FEM

    An eddy viscosity inside a real 3-D solve.

-   ![](fluids/rayleigh_benard_2d.gif)

    **[Rayleigh–Bénard convection](fluids/rayleigh-benard-2d.md)** · FEM

    A layer heated from below rolls into convection cells.

-   **[Advection–diffusion](fluids/advection-diffusion-fvm.md)** · FVM

    Numerical fluxes and limiters on a boundary layer.

-   **[Burgers shock](fluids/burgers-shock-fvm.md)** · FVM

    An inviscid shock marched with an SSP Runge–Kutta scheme.

-   **[Sod shock tube](fluids/sod-shock-tube-fvm.md)** · FVM

    The Euler equations as the flux of a vector unknown.

-   **[Lid-driven cavity](fluids/lid-driven-cavity-fvm.md)** · FVM

    Incompressible flow by finite volumes, against Ghia et al.

</div>

## Solids and fracture

<div class="grid cards tutorial-cards" markdown>

-   ![](solids/linear_elasticity_cantilever.png)

    **[Elastic cantilever](solids/linear-elasticity-cantilever.md)** · FEM

    A vector field, a traction and a clamped root.

-   ![](solids/elastodynamics_cantilever_2d.png)

    **[Ringing cantilever](solids/elastodynamics-cantilever-2d.md)** · FEM

    Elastodynamics, second order in time, checked against the modal frequency.

-   ![](solids/phase_field_fracture_2d.png)

    **[Brittle fracture](solids/phase-field-fracture-2d.md)** · FEM

    A fourth-order phase field on the Morley element.

-   ![](solids/phase_field_fracture_sent.png)

    **[Phase-field fracture, SENT](solids/phase-field-fracture-sent.md)** · FEM

    A notched specimen pulled to failure; the whole study as a term list.

</div>

## Waves and electromagnetics

<div class="grid cards tutorial-cards" markdown>

-   ![](waves-em/wave_membrane_2d.gif)

    **[Vibrating membrane](waves-em/wave-membrane-2d.md)** · FEM

    The wave equation, second order in time.

-   ![](waves-em/helmholtz_pml_2d.png)

    **[Helmholtz with a PML](waves-em/helmholtz-pml-2d.md)** · FEM

    A radiating source and an absorbing layer, in complex arithmetic.

-   ![](waves-em/maxwell_2d_vector.png)

    **[Time-harmonic Maxwell](waves-em/maxwell-2d-vector.md)** · FEM

    A complex vector electric field in the plane.

-   **[Busbar pair at frequency](waves-em/busbar-frequency.md)** · PEEC

    Skin and proximity effect across a frequency sweep.

-   **[Cored transformer](waves-em/cored-transformer.md)** · PEEC

    An open secondary and a lossy magnetic core.

</div>

## Multiphysics and coupling

<div class="grid cards tutorial-cards" markdown>

-   ![](multiphysics/tied_coating_multiscale.png)

    **[Thermal barrier coating](multiphysics/tied-coating-multiscale.md)** · FEM

    A thin coating and a thick substrate on two meshes, tied in one solve.

-   ![](multiphysics/droplet_merge_chns_2d.png)

    **[Droplets merging](multiphysics/droplet-merge-chns-2d.md)** · FEM

    Diffuse-interface flow: Cahn–Hilliard coupled to Navier–Stokes.

-   ![](multiphysics/droplet_coalescence_ale_2d.png)

    **[Droplets coalescing](multiphysics/droplet-coalescence-ale-2d.md)** · FEM

    A sharp interface on a moving mesh that changes topology.

-   **[Laser melt pool](multiphysics/melt-pool-laser.md)** · FEM

    Melting, thermal stress and the distortion left behind.

-   **[Rocket nozzle wall](multiphysics/rocket-nozzle-wall.md)** · FVM + FEM

    Axisymmetric gas flow heating and loading a solid wall.

-   **[Hot gas in a vessel](multiphysics/hot-gas-vessel.md)** · FVM + FEM

    A gas cooling into a thick wall through three interface conditions.

</div>

## Inverse problems and design

<div class="grid cards tutorial-cards" markdown>

-   ![](inverse-design/inverse_parameter.png)

    **[Inverse parameter](inverse-design/inverse-parameter.md)** · PINN

    Unknown coefficients learned from the residual.

-   ![](inverse-design/inverse_source_fdm.png)

    **[Inverse source](inverse-design/inverse-source-fdm.md)** · FDM

    The solve as a node inside a differentiable graph.

-   ![](inverse-design/inverse_diffusivity_field.png)

    **[Diffusivity field](inverse-design/inverse-diffusivity-field.md)** · FEM

    A whole nodal field recovered through the solve.

-   ![](inverse-design/inverse_wave_speed_2d.png)

    **[Full-waveform inversion](inverse-design/inverse-wave-speed-2d.md)** · FEM

    A wave speed recovered from a transient record.

-   **[Inverse corrosion](inverse-design/inverse-corrosion.md)** · PEEC

    How much copper is gone, from the terminal resistance.

-   ![](inverse-design/topology_optimisation_cantilever.png)

    **[Topology optimisation](inverse-design/topology-optimisation-cantilever.md)** · FEM

    Densities and mesh nodes as design variables, with MMA.

</div>

## Machine learning

<div class="grid cards tutorial-cards" markdown>

-   ![](learning/variable_coefficient_poisson_2d.png)

    **[Variable-coefficient Poisson](learning/variable-coefficient-poisson-2d.md)** · PINN

    A PINN with a spatially varying conductivity.

-   ![](learning/allen_cahn_2d.gif)

    **[Allen–Cahn](learning/allen-cahn-2d.md)** · PINN

    A nonlinear reaction term in space and time.

-   ![](learning/burgers_viscous_1d.png)

    **[Viscous Burgers](learning/burgers-viscous-1d.md)** · PINN

    Adaptive resampling of the collocation points.

-   ![](learning/fredholm_integral_equation.png)

    **[Fredholm integral equation](learning/fredholm-integral-equation.md)** · PINN

    The unknown inside and outside an integral.

-   ![](learning/fokker_planck_2d.png)

    **[Fokker–Planck](learning/fokker-planck-2d.md)** · PINN

    A stationary density under drift and diffusion.

-   ![](learning/gradient_conflict.png)

    **[Gradient and sensitivity analysis](learning/gradient-conflict.md)** · PINN

    Watching what a PINN learns while it trains.

-   ![](learning/vpinn_poisson_2d.png)

    **[Variational PINN](learning/vpinn-poisson-2d.md)** · PINN + FEM

    A network trial against the finite-element test space.

-   **[An H⁻¹ residual loss](learning/h-minus-1-residual-loss.md)** · PINN

    One changed line: the residual measured in a weaker norm.

-   ![](learning/deep_ritz_poisson_2d.png)

    **[Deep Ritz](learning/deep-ritz-poisson-2d.md)** · PINN

    Solve by minimising an energy functional.

-   **[Operator learning](learning/operator-learning.md)** · overview

    Learning a solution operator from physics or from data.

-   ![](learning/deeponet_poisson_2d.png)

    **[DeepONet](learning/deeponet-poisson-2d.md)** · operator

    A parametric Poisson family from the residual alone.

-   ![](learning/fno_poisson_2d.png)

    **[FNO](learning/fno-poisson-2d.md)** · operator

    A Fourier neural operator supervised on solution data.

-   **[Bayesian PINNs](learning/bayesian-pinns.md)** · overview

    Posterior sampling for PINNs, and how to read a chain.

-   ![](learning/bayesian_inverse_coefficient.png)

    **[Bayesian inverse coefficient](learning/bayesian-inverse-coefficient.md)** · Bayesian

    A coefficient with its uncertainty.

-   ![](learning/flow_matching_ring_card.png)

    **[Flow matching](learning/flow-matching-ring.md)** · generative

    A generative model trained as one term and sampled as an ODE.

</div>

## Meshes and solvers

<div class="grid cards tutorial-cards" markdown>

-   ![](meshes-solvers/adaptive_l_shape.gif)

    **[Adaptivity: h, r and p](meshes-solvers/adaptive-l-shape.md)** · FEM

    Three ways to adapt, on one singular problem.

-   **[Soft p-enrichment](meshes-solvers/soft-enrichment-l-shape.md)** · FEM

    Where to raise the order, chosen by gradient.

-   ![](meshes-solvers/coarse_spaces_layered_elasticity.png)

    **[Coarse spaces for Schwarz](meshes-solvers/coarse-spaces-layered-elasticity.md)** · FEM

    GenEO against a stiffness contrast of 10⁴.

</div>
