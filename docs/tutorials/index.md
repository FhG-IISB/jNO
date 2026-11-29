# Tutorials

Every tutorial is one complete script that ends by checking its own answer against
a reference: an exact solution, a published benchmark or a conserved quantity. The page explains the
idea; the script is shown in full at the bottom and can be downloaded.

New to jNO? Start with **First steps**: the same Poisson problem solved by finite elements, finite
differences, finite volumes and a PINN, plus one problem each for RCWA and PEEC.

## First steps

<div class="grid cards tutorial-cards" markdown>

-   ![](first-steps/laplace_1d_card.png)

    **[Laplace 1-D](first-steps/laplace-1d.md)** · PINN

    The smallest complete example: a network with a hard boundary ansatz.

-   ![](first-steps/poisson_2d_card.png)

    **[Poisson 2-D, four ways](first-steps/poisson-2d.md)** · FEM · FDM · FVM · spectral

    One problem by finite elements, differences, volumes and a spectral method: second order against geometric.

-   ![](first-steps/heat_2d_fdm_card.png)

    **[Transient heat](first-steps/heat-2d-fdm.md)** · FDM

    A time derivative in the term list turns the solve into a march.

-   ![](first-steps/mixed_bc_fdm_card.png)

    **[Mixed boundary conditions](first-steps/mixed-bc-fdm.md)** · FDM

    Dirichlet, Neumann and Robin conditions on one problem.

-   ![](first-steps/binary_grating_orders_card.png)

    **[Binary grating](first-steps/binary-grating-orders.md)** · RCWA

    Where the diffraction orders go, from the Helmholtz term list.

-   ![](first-steps/two_wire_loop_card.png)

    **[Two-wire loop](first-steps/two-wire-loop.md)** · PEEC

    Resistance and inductance of a conductor, with no air meshed.

</div>

## Fluids

<div class="grid cards tutorial-cards" markdown>

-   ![](fluids/navier_stokes_cavity_2d_card.png)

    **[Lid-driven cavity](fluids/navier-stokes-cavity-2d.md)** · FEM

    Transient, nonlinear Navier–Stokes from rest to steady recirculation.

-   ![](fluids/navier_stokes_cylinder_dfg_card.png)

    **[Cylinder, DFG 2D-1](fluids/navier-stokes-cylinder-dfg.md)** · FEM

    Drag and lift against the published benchmark values.

-   ![](fluids/vortex_shedding_dfg_2d2_card.png)

    **[Vortex shedding, DFG 2D-2](fluids/vortex-shedding-dfg-2d2.md)** · FEM

    A von Kármán street at Re = 100 and its Strouhal number.

-   ![](fluids/navier_stokes_stabilised_2d_card.png)

    **[Stabilised P1/P1 flow](fluids/navier-stokes-stabilised-2d.md)** · FEM

    Equal-order velocity and pressure with SUPG and PSPG as two terms.

-   ![](fluids/cavity_high_reynolds_card.png)

    **[Cavity to Re = 5000](fluids/cavity-high-reynolds.md)** · FEM

    Continuation in the Reynolds number, checked against Ghia et al.

-   ![](fluids/cavity_3d_equal_order_card.png)

    **[Equal-order flow in 3-D](fluids/cavity-3d-equal-order.md)** · FEM

    Where the stabilised pair pays for itself.

-   ![](fluids/stokes_3d_duct_sphere_card.png)

    **[Stokes past a sphere](fluids/stokes-3d-duct-sphere.md)** · FEM

    Creeping flow in a CSG duct; the drag as a reaction.

-   ![](fluids/channel_flow_rate_card.png)

    **[Channel at a prescribed flow rate](fluids/channel-flow-rate.md)** · FEM

    The inlet pressure that delivers a set flow rate, as a constant unknown.

-   ![](fluids/les_subgrid_3d_card.png)

    **[LES subgrid models](fluids/les-subgrid-3d.md)** · FEM

    An eddy viscosity inside a real 3-D solve.

-   ![](fluids/rayleigh_benard_2d_card.png)

    **[Rayleigh–Bénard convection](fluids/rayleigh-benard-2d.md)** · FEM

    A layer heated from below rolls into convection cells.

-   ![](fluids/advection_diffusion_fvm_card.png)

    **[Advection–diffusion](fluids/advection-diffusion-fvm.md)** · FVM

    Numerical fluxes and limiters on a boundary layer.

-   ![](fluids/burgers_shock_fvm_card.png)

    **[Burgers shock](fluids/burgers-shock-fvm.md)** · FVM

    An inviscid shock marched with an SSP Runge–Kutta scheme.

-   ![](fluids/sod_shock_tube_fvm_card.png)

    **[Sod shock tube](fluids/sod-shock-tube-fvm.md)** · FVM

    The Euler equations as the flux of a vector unknown.

-   ![](fluids/lid_driven_cavity_fvm_card.png)

    **[Lid-driven cavity](fluids/lid-driven-cavity-fvm.md)** · FVM

    Incompressible flow by finite volumes, against Ghia et al.

-   ![](fluids/turbulence_2d_spectral_card.png)

    **[2-D turbulence](fluids/turbulence-2d-spectral.md)** · spectral

    Decaying turbulence at 384²: filaments cascade to small scales while vortices merge into large ones.

-   ![](fluids/kelvin_helmholtz_spectral_card.png)

    **[Kelvin–Helmholtz in a channel](fluids/kelvin-helmholtz-spectral.md)** · spectral

    A shear layer rolls up into two vortices that pair, on Fourier × Chebyshev modes between two walls.

-   ![](fluids/forward_facing_step_fvm_card.png)

    **[Mach 3 step](fluids/forward-facing-step-fvm.md)** · FVM

    A bow shock forms in front of a step, reflects and grows a Mach stem, from the Euler equations.

-   ![](fluids/leapfrogging_vortex_rings_3d_card.png)

    **[Leapfrogging vortex rings](fluids/leapfrogging-vortex-rings-3d.md)** · spectral

    Two vortex rings pass through each other twice: 3-D Navier–Stokes, checked against Saffman's ring speed.

-   ![](fluids/taylor_green_vortex_3d_card.png)

    **[Taylor–Green vortex](fluids/taylor-green-vortex-3d.md)** · spectral

    A smooth 3-D vortex array rolls up into tangled vortex tubes at Re 400; the energy budget closes to 3e-7.

-   ![](fluids/pulsatile_aneurysm_3d_card.png)

    **[Blood flow in an aneurysm](fluids/pulsatile-aneurysm-3d.md)** · FEM

    Pulsatile flow through an artery with a saccular aneurysm: the vortex in the sac and the wall shear on the dome.

-   ![](fluids/rayleigh_taylor_3d_card.png)

    **[Rayleigh–Taylor in 3-D](fluids/rayleigh-taylor-3d.md)** · spectral

    Heavy fluid over light: falling columns roll up into mushroom caps; checked against the linear growth rate.

-   ![](fluids/buoyant_plume_3d_card.png)

    **[A buoyant plume in 3-D](fluids/buoyant-plume-3d.md)** · spectral

    A heated disc in still air launches a plume that rises, necks and rolls up into a mushroom head.

</div>

## Solids and fracture

<div class="grid cards tutorial-cards" markdown>

-   ![](solids/crane_hook_3d_card.png)

    **[Crane hook](solids/crane-hook-3d.md)** · FEM

    A 3-D hook loaded in its bend: von Mises stress against curved-beam theory.

-   ![](solids/ringing_bridge_card.png)

    **[Ringing bridge](solids/ringing-bridge.md)** · FEM

    An arch bridge meshed in gmsh and imported: its modes, and its ringing after a release.

-   ![](solids/phase_field_fracture_2d_card.png)

    **[Brittle fracture](solids/phase-field-fracture-2d.md)** · FEM

    A notched plate with holes, pulled until the crack crosses it (fourth-order phase field).

-   ![](solids/phase_field_fracture_sent_card.png)

    **[Phase-field fracture, SENT](solids/phase-field-fracture-sent.md)** · FEM

    A notched specimen pulled until the crack has crossed it; the whole study as a term list.

-   ![](solids/plate_hole_plasticity_card.png)

    **[Plate with a hole past yield](solids/plate-hole-plasticity.md)** · FEM

    J2 plasticity: plastic bands grow from the hole, residual stress after unloading, Kirsch check.

-   ![](solids/inflating_balloon_card.png)

    **[Inflating a rubber balloon](solids/inflating-balloon.md)** · FEM

    A Neo-Hookean balloon inflated through its pressure maximum, against the exact thick sphere.

-   ![](solids/tuning_fork_modes_card.png)

    **[A tuning fork](solids/tuning-fork-modes.md)** · FEM

    A steel fork's modes from a 3-D eigenproblem: the 440 Hz fundamental against beam theory.

</div>

## Waves and electromagnetics

<div class="grid cards tutorial-cards" markdown>

-   ![](waves-em/wave_membrane_2d_card.png)

    **[Vibrating membrane](waves-em/wave-membrane-2d.md)** · FEM

    The wave equation, second order in time.

-   ![](waves-em/helmholtz_pml_2d_card.png)

    **[Helmholtz with a PML](waves-em/helmholtz-pml-2d.md)** · FEM

    A radiating source and an absorbing layer, in complex arithmetic.

-   ![](waves-em/maxwell_2d_vector_card.png)

    **[Time-harmonic Maxwell](waves-em/maxwell-2d-vector.md)** · FEM

    A complex vector electric field in the plane.

-   ![](waves-em/busbar_frequency_card.png)

    **[Busbar pair at frequency](waves-em/busbar-frequency.md)** · PEEC

    Skin and proximity effect across a frequency sweep.

-   ![](waves-em/cored_transformer_card.png)

    **[Cored transformer](waves-em/cored-transformer.md)** · PEEC

    An open secondary and a lossy magnetic core.

-   ![](waves-em/halbach_magnets_card.png)

    **[Halbach magnets](waves-em/halbach-magnets.md)** · FEM

    A ring of permanent magnets: its field lines, and the bore field against the ideal Halbach cylinder.

-   ![](waves-em/schrodinger_double_slit_card.png)

    **[Schrödinger double slit](waves-em/schrodinger-double-slit.md)** · spectral

    A wave packet through two slits: phase as hue, fringes spaced by λL/d.

-   ![](waves-em/spectral_wave_layers_3d_card.png)

    **[Sound pulse in a two-layer room](waves-em/spectral-wave-layers-3d.md)** · spectral elements

    A 3-D pulse on Q5 hexahedra with GLL quadrature: reflection and refraction at a layer, against the exact spherical wave.

-   ![](waves-em/hydrogen_orbitals_3d_card.png)

    **[The hydrogen atom](waves-em/hydrogen-orbitals-3d.md)** · FEM

    Orbitals from a 3-D finite-element eigenproblem, energies against −1/(2n²).

-   ![](waves-em/aircraft_radar_scattering_card.png)

    **[Radar waves and an aircraft](waves-em/radar-aircraft-scattering.md)** · FEM

    Radar waves scatter off a jet; a coating designed through the FEM solve cuts the nose-on echo by about 20 dB.

-   ![](waves-em/radar_absorber_cell_card.png)

    **[A radar absorber cell](waves-em/radar-absorber-unit-cell.md)** · RCWA

    The Salisbury absorber as an RCWA problem, and a patterned sheet optimised over a band and angles.

</div>

## Multiphysics and coupling

<div class="grid cards tutorial-cards" markdown>

-   ![](multiphysics/tied_coating_multiscale_card.png)

    **[Thermal barrier coating](multiphysics/tied-coating-multiscale.md)** · FEM

    A thin coating and a thick substrate on two meshes, tied in one solve.

-   ![](multiphysics/droplet_merge_chns_2d_card.png)

    **[Droplets merging](multiphysics/droplet-merge-chns-2d.md)** · FEM

    Diffuse-interface flow: Cahn–Hilliard coupled to Navier–Stokes.

-   ![](multiphysics/droplet_coalescence_ale_2d_card.png)

    **[Droplets coalescing](multiphysics/droplet-coalescence-ale-2d.md)** · FEM

    A sharp interface on a moving mesh that changes topology.

-   ![](multiphysics/melt_pool_laser_card.png)

    **[Laser melt pool](multiphysics/melt-pool-laser.md)** · FEM

    Melting, thermal stress and the distortion left behind.

-   ![](multiphysics/rocket_nozzle_wall_card.png)

    **[Rocket nozzle wall](multiphysics/rocket-nozzle-wall.md)** · FVM + FEM

    Axisymmetric gas flow heating and loading a solid wall.

-   ![](multiphysics/hot_gas_vessel_card.png)

    **[Hot gas in a vessel](multiphysics/hot-gas-vessel.md)** · FVM + FEM

    A gas cooling into a thick wall through three interface conditions.

-   ![](multiphysics/bimetallic_strip_card.png)

    **[Bimetallic strip](multiphysics/bimetallic-strip.md)** · FEM

    Two bonded metals expand unequally: a heated strip curls, its tip within 0.6 % of Timoshenko.

-   ![](multiphysics/conjugate_heat_sink_card.png)

    **[Conjugate heat sink](multiphysics/conjugate-heat-sink.md)** · FEM

    Air past a heated finned sink: Navier–Stokes in the air, conduction in the metal, one temperature.

-   ![](multiphysics/joule_fuse_card.png)

    **[Joule-heated fuse](multiphysics/joule-fuse.md)** · FEM

    A copper strip heats itself with its own current until the neck melts.

-   ![](multiphysics/footing_consolidation_card.png)

    **[Footing consolidation](multiphysics/footing-consolidation.md)** · FEM

    A footing presses wet soil: the pore pressure jumps, then drains while the ground settles (Terzaghi).

-   ![](multiphysics/piezo_bimorph_card.png)

    **[Piezoelectric bimorph](multiphysics/piezo-bimorph.md)** · FEM

    Two oppositely poled ceramic layers bend a cantilever as the voltage swings.

-   ![](multiphysics/electro_osmotic_flow_card.png)

    **[Electro-osmosis](multiphysics/electro-osmotic-flow.md)** · FEM

    Charged walls drive a flow through a 5 % Debye layer; opposite patches turn it back in recirculation cells.

-   ![](multiphysics/ship_in_waves_card.png)

    **[A ship in ocean waves](multiphysics/ship-in-waves.md)** · FEM · coupling

    A free-floating ship in oblique waves on a 500 m sea: its reflection, shadow and radiated rings, and the deck stress.

-   ![](multiphysics/thermal_shock_cracking_card.png)

    **[Thermal-shock cracking](multiphysics/thermal-shock-cracking.md)** · FEM

    A quenched slab: many short cracks stop, a few run deep (phase field and heat).

-   ![](multiphysics/microwave_oven_runaway_card.png)

    **[Microwave oven](multiphysics/microwave-oven-runaway.md)** · FEM

    A 2.45 GHz field heats a lossy load; a hot spot runs away and detunes the field.

-   ![](multiphysics/gallium_melting_stefan_card.png)

    **[Melting gallium](multiphysics/gallium-melting-stefan.md)** · FEM

    An enthalpy model of melting, checked against the exact two-phase Stefan solution.

-   ![](multiphysics/shaft_flange_thermal_stress_card.png)

    **[Heated shaft on a bolted flange](multiphysics/shaft-flange-thermal-stress.md)** · FEM · CAD

    A NIST CAD part from a STEP file: the shaft heats, the bolted flange holds it, the thermal stress follows.

-   ![](multiphysics/induction_heating_billet_card.png)

    **[Induction heating](multiphysics/induction-heating-billet.md)** · FEM

    A 10 kHz coil heats a steel billet from the surface inward; checked against the exact Bessel skin effect.

</div>

## Inverse problems and design

<div class="grid cards tutorial-cards" markdown>

-   ![](inverse-design/inverse_parameter_card.png)

    **[Inverse parameter](inverse-design/inverse-parameter.md)** · PINN

    Unknown coefficients learned from the residual.

-   ![](inverse-design/inverse_source_fdm_card.png)

    **[Inverse source](inverse-design/inverse-source-fdm.md)** · FDM

    The solve as a node inside a differentiable graph.

-   ![](inverse-design/inverse_diffusivity_field_card.png)

    **[Diffusivity field](inverse-design/inverse-diffusivity-field.md)** · FEM

    A whole nodal field recovered through the solve.

-   ![](inverse-design/inverse_wave_speed_2d_card.png)

    **[Full-waveform inversion](inverse-design/inverse-wave-speed-2d.md)** · FEM

    A wave speed recovered from a transient record.

-   ![](inverse-design/inverse_corrosion_card.png)

    **[Inverse corrosion](inverse-design/inverse-corrosion.md)** · PEEC

    How much copper is gone, from the terminal resistance.

-   ![](inverse-design/topology_optimisation_bracket_card.png)

    **[Topology optimisation](inverse-design/topology-optimisation-bracket.md)** · FEM

    A bolted bracket under a rising load: densities and mesh nodes as design variables, with MMA.

</div>

## Machine learning

<div class="grid cards tutorial-cards" markdown>

-   ![](learning/variable_coefficient_poisson_2d_card.png)

    **[Variable-coefficient Poisson](learning/variable-coefficient-poisson-2d.md)** · PINN

    A conductivity that jumps fivefold along a diagonal, a second scale and a ridge in the solution.

-   ![](learning/allen_cahn_2d_card.png)

    **[Allen–Cahn](learning/allen-cahn-2d.md)** · PINN

    A DeepONet learns a shrinking front three hundredths wide.

-   ![](learning/burgers_viscous_1d_card.png)

    **[Viscous Burgers](learning/burgers-viscous-1d.md)** · PINN

    The shock on the x–t plane: fixed, RAD, RAR-D and R3 collocation points compared as they gather at the shock.

-   ![](learning/fredholm_integral_equation_card.png)

    **[Fredholm integral equation](learning/fredholm-integral-equation.md)** · PINN

    The unknown inside and outside an integral.

-   ![](learning/fokker_planck_2d_card.png)

    **[Fokker–Planck](learning/fokker-planck-2d.md)** · PINN

    A stationary density under drift and diffusion.

-   ![](learning/gradient_conflict_card.png)

    **[Gradient and sensitivity analysis](learning/gradient-conflict.md)** · PINN

    Gradient conflict, alignment and the NTK spectrum, read from jNO's training callbacks.

-   ![](learning/optimizer_comparison_2d_card.png)

    **[Optimizer comparison](learning/optimizer-comparison-2d.md)** · PINN

    Adam, SOAP, SS-ESOAP and SSBroyden on one hard PINN, same start and budget: error and time.

-   ![](learning/vpinn_poisson_2d_card.png)

    **[Variational PINN](learning/vpinn-poisson-2d.md)** · PINN + FEM

    A network trial against the finite-element test space.

-   ![](learning/h_minus_1_residual_loss_card.png)

    **[An H⁻¹ residual loss](learning/h-minus-1-residual-loss.md)** · PINN

    One changed line: the residual measured in a weaker norm.

-   ![](learning/deep_ritz_poisson_2d_card.png)

    **[Deep Ritz](learning/deep-ritz-poisson-2d.md)** · PINN

    Solve by minimising an energy functional.

-   **[Operator learning](learning/operator-learning.md)** · overview

    Learning a solution operator from physics or from data.

-   ![](learning/deeponet_poisson_2d_card.png)

    **[DeepONet](learning/deeponet-poisson-2d.md)** · operator

    A parametric Poisson family from the residual alone.

-   ![](learning/fno_poisson_2d_card.png)

    **[FNO](learning/fno-poisson-2d.md)** · operator

    A Fourier neural operator supervised on solution data.

-   ![](learning/learned_time_stepper_burgers_card.png)

    **[A learned time-stepper](learning/learned-time-stepper-burgers.md)** · operator

    An FNO that advances Burgers by one step, rolled out 160 steps against the solver.

-   ![](learning/neural_hyperelastic_law_card.png)

    **[A neural material law](learning/neural-hyperelastic-law.md)** · FEM

    An input-convex network learns a rubber's strain energy from one stretched plate, then replaces the true law in new solves.

-   **[Bayesian PINNs](learning/bayesian-pinns.md)** · overview

    Posterior sampling for PINNs, and how to read a chain.

-   ![](learning/bayesian_inverse_coefficient_card.png)

    **[Bayesian inverse coefficient](learning/bayesian-inverse-coefficient.md)** · Bayesian

    A coefficient with its uncertainty.

-   ![](learning/bayesian_poisson_source_2d_card.png)

    **[Bayesian PINN in 2-D](learning/bayesian-poisson-source-2d.md)** · Bayesian

    Noisy sensors on half the square: where the posterior is sure and where it is not, with a calibration check.

-   ![](learning/flow_matching_galaxy_card.png)

    **[Flow matching](learning/flow-matching-galaxy.md)** · generative

    Gaussian noise flows into a two-arm spiral galaxy along a learned velocity field.

-   ![](learning/flow_matching_turbulence_card.png)

    **[Flow matching of turbulence](learning/flow-matching-turbulence.md)** · generative

    A U-Net trained on `jno.spectral` vorticity fields turns noise into turbulence.

</div>

## Meshes and solvers

<div class="grid cards tutorial-cards" markdown>

-   ![](meshes-solvers/adaptive_l_shape_card.png)

    **[Adaptivity: h, r and p](meshes-solvers/adaptive-l-shape.md)** · FEM

    Three ways to adapt, on one singular problem.

-   ![](meshes-solvers/soft_enrichment_l_shape_card.png)

    **[Soft p-enrichment](meshes-solvers/soft-enrichment-l-shape.md)** · FEM

    Where to raise the order, chosen by gradient.

-   ![](meshes-solvers/coarse_spaces_layered_elasticity_card.png)

    **[Coarse spaces for Schwarz](meshes-solvers/coarse-spaces-layered-elasticity.md)** · FEM

    GenEO against a stiffness contrast of 10⁴.

-   ![](meshes-solvers/chladni_plate_argyris_card.png)

    **[Chladni figures](meshes-solvers/chladni-plate-argyris.md)** · FEM

    The modes of a free square plate on the C¹ Argyris element, nodal lines drawn as sand; exact against the supported plate.

-   ![](meshes-solvers/swift_hohenberg_spectral_card.png)

    **[Swift–Hohenberg patterns](meshes-solvers/swift-hohenberg-spectral.md)** · spectral

    Noise erupts into fingerprint stripes whose ±½ defects glide and annihilate in pairs; the energy only falls.

</div>
