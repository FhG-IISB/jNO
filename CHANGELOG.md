# Changelog

## [0.4.4] — 2026-12-20

jNO gains a finite-volume method. `jno.fvm` solves the same constraint list as `jno.fdm` by integrating every term over a control volume, so it conserves to round-off and handles convection-dominated flow, shocks, systems of conservation laws and incompressible flow. Nothing in it is specific to a PDE: the fluxes, limiters, well-balancing, boundary conditions and pressure-velocity coupling all read the expressions you write. And `jno.core` couples `jno.fem`, `jno.fdm` and `jno.fvm` problems on their own meshes through interface conditions written as for one problem, differentiably: a `jno.core` loss trains a parameter through the coupling.

### Added
- `jno.fvm(constraints, centering="cell" | "vertex")`: cell-centred control volumes on line, triangle, quad, tet and hex meshes, or the median dual around the nodes. An outer derivative becomes a face flux, and other terms are evaluated at the centroid. Every boundary condition is one equation per face: Dirichlet, Neumann, Robin, any nonlinear flux law, or a slip wall `U·n = 0` on a vector unknown. Second order on every cell type; the problem has `.centroids`, `.volumes` and `.to_nodes(sol)`.
- `jno.fv(flux=, limiter=, recon=, average=, speed=, equilibrium=, smooth=)`: the scheme of a flux, passed as `scheme=` on its outer derivative.
  - Fluxes: Rusanov, HLL and a generic Roe flux (`|A| = sqrt(A^2 + d^2 I)`, no eigendecomposition) for any system, or a callable.
  - Limiters for the MUSCL reconstruction: van Albada, minmod, van Leer, superbee, Barth-Jespersen, Venkatakrishnan, or a callable.
  - `equilibrium=` preserves a given steady state to round-off (Berberich, Chandrashekar & Klingenberg 2021).
  - `smooth=True` rounds the wave speeds' min / max (HLL, Rusanov), so the flux has a derivative at a sonic face and at rest: for steady solves and gradients.
- Saddle pairs found by structure: an equation without its own unknown is a constraint, and its flux gets the Rhie-Chow correction, with a weight probed from the momentum equation. Incompressible Navier-Stokes, Stokes and Darcy run on the same code. On 32 x 32 cells, the Re = 100 lid-driven cavity is within 3.2e-3 of Ghia et al.
- `q.bind(...).inside` (`jno.fvm`): a field read in the cell next to a boundary face, so a condition `qb - G(qb.inside)` gives the face its outer Riemann state: open outflows, outlets at a back pressure, inflows from a plenum, an injector that shuts into a wall. Comparisons (`p >= p0`) on views give the switch for `jnn.where`.
- `jno.fvm(...).solve()` composes into `jno.core` for inverse problems and differentiates under `jax.grad`. `jno.precond.gmg()` runs on the cell lattice of a structured quad or hex mesh, and `jno.info` reports how each equation was read.
- `jno.solve.erk(method, tableau=, cfl=)`: explicit Runge-Kutta for fvm, fdm and fem blocks: SSPRK2, SSPRK3, SSPRK(5,4), RK4, or any Butcher tableau. Zero-mass rows are solved at every stage, and `cfl=` takes the step from the spectral radius of the first-order operator.
- `jno.solve.simple()` and `jno.solve.piso()`: pressure-correction solvers on the assembled tangent of any saddle system. `jno.precond.saddle(schur="simple")`: the SIMPLE Schur approximation, built from the assembled operator alone.
- `jno.solve.ptc(positive=[...])`: pseudo-transient continuation for steady solves Newton cannot start (a steady gas): a pseudo-time step per control volume that grows as the residual falls, the named quantities kept positive, and an implicit gradient at the root (`jax.grad` through a steady solve). A Mach 3 wedge reaches the oblique-shock pressure ratio, and a 25,647-cell nozzle its steady state in 89 s on the GPU against 12 min of explicit march. `jno.solve.imex()`: IMEX Runge-Kutta (ARS(2,2,2), ARS(4,4,3)) with the cell-local terms of a `jno.fvm` problem (reactions, sources, algebraic closures) solved per cell; for stiff chemistry written as species transport.
- `solve(time=..., x0=state, span=(t0, t1))` on fem, fdm and fvm marches a window of `domain.time` from a given state.
- Docs: `docs/fvm.md` and `docs/coupling.md`; five tutorials in `tutorials/14-fvm` (Poisson, advection-diffusion, Burgers shock, Sod shock tube, lid-driven cavity) and two in `tutorials/15-coupling` (a rocket nozzle wall, a hot gas in a thick-walled vessel).
- Coupling of problems on their own meshes: `jno.core([p1, p2, ..., interface conditions]).solve(coupling=jno.solve.coupling(...))` joins `jno.fem`, `jno.fdm` and `jno.fvm` problems through conditions written as for one problem (a value, a flux, a load). Each condition goes to one side by its structure (Dirichlet-Neumann by probed interface stiffness, Robin-Robin with `alpha=`, a floating steady side made Robin, one-way loads); values cross non-matching interfaces by interpolation and fluxes by an L2 (mortar) projection that keeps their total, also axisymmetric (`measure=`). Transient couplings advance window by window (quasi-steady partners, Aitken or IQN-ILS, implicit or loose). Checked against series slabs, two solids in contact, and a thick cylinder under gas pressure and a radial temperature. A flux from a sender that takes several steps per window is its mean over them, so heat crossing between a sub-stepping gas and a wall is conserved.
- `jno.solve.coupling(x0={problem: state})`: where a steady participant starts (its first sweep and the stiffness probe), so a steady gas can take part; the interface data start from the starting states (each sender's value there, or the value that holds its condition at the receiver's start), not from zero.
- `jno.solve.coupling(compile=True)`: a transient coupling runs every window after the first as one compiled program, traced once (`core.coupled.compiles`): a window of one sweep (data flowing one way, or `implicit=False`), or its interface fixed point with Aitken or a fixed relaxation. A coupled solve differentiates by the problems' trainable parameters: every window's fixed point implicitly at its root (`custom_root`, a GMRES tangent), the windows chained through their states.
- `jno.core([...coupled problems, interface conditions]).solve(coupling=...)` returns the coupled solution as trace nodes (one per problem) when a coupled problem has a trainable parameter: a `jno.core` loss on them trains it through the coupling.
- A neural operator's output as the trial of `jno.fem`: `u = net(rho).field.bind(x=xi, y=yi)`, written where the unknown goes, makes `jno.fem` return the FE residual `A u - b(rho)` of the prediction, per sample of a batched domain, and `.solve(precond=...)` preconditions it with any `jno.precond` spec: a physics-informed loss for operator learning without labels (Wen, Mishra & Zeinhofer 2026). Essential rows are imposed on the prediction, not trained for; linear forms only. Example: `docs/tutorial_examples/11_operator_learning/preconditioned_pino_poisson_2d.py`, an FNO for Poisson trained on a multigrid-preconditioned residual.

### Fixed
- `pip install jax-numerical-operators[cudss]` installs a working cuDSS stack again: nvmath-python is capped below 1.1, which requires cuDSS >= 1.0 while the `nvidia-cudss-cu12` wheels stop at 0.8. The pixi `fem` environment carries the cuDSS packages.
- `jno.fdm`: a nodal data field injected as a traced value (`extra_params`, a march's `_override`: how a coupling and a `jno.core` inverse pass it) was read as `(N,)` where its stored value is `(N, 1)`, so a Neumann row `∇u·n - g` broadcast to `(N, N)`, lost its gradient part and the solve was singular (NaN with `lu`); a march read a Dirichlet data value from its stored value and ignored the injected one.
- `jno.fem`: a nodal field parameter in a boundary term failed with a broadcast error; a coupling's nodal data in an essential condition are read at solve time.
- `jno.fem`: a slip wall `n·u = 0` meeting a face whose essential condition already fixes the normal component (a rolling contact beside a clamped face) was refused at build ("prescribed DOF ... was eliminated by a weighted tie"). A prescribed component is never the elimination's pivot now, and a slip condition left with only prescribed components is dropped when their values satisfy it and raises when they contradict it.
- `jno.fem`: `fem.solve(param=value)` on a nonlinear problem whose slip or periodic tie has a prescribed DOF as a tie target (a tilted slip wall meeting a face that prescribes one component) refused a converged Newton as "did not converge": the verdict judged the reduced residual without the re-imposed prescribed rows the solve works on, so those rows kept a reaction no iterate removes. It judges the solve's own residual now.
- `jno.fvm`: an algebraic row beside a vector equation (`T - p/rho` next to `q.t + ...`) was taken for a pin; the time derivative of a bound vector view now keeps its binding. `jno.solve.imex(cfl=)` and `jno.solve.erk(cfl=)` decide their substeps inside a compiled program (a coupling window) instead of failing on a traced state; the IMEX stable step now sees a flux that reads the state through an algebraic unknown (it took one step where several were needed).
- `jno.fvm`: an implicit march inside a compiled program (a coupling window, `jax.jit`) probed its Jacobian's sparsity at zeros, where a gas has negative densities and pressures and no pattern verifies ("could not assemble the residual's Jacobian"); it probes at the initial state now, so a gas steps implicitly in a coupling. A steady solve compiled with a traced start (a coupling participant) probes at the start its caller recorded, and says what to give when the check fails.
- `jno.fvm` / `jno.fdm`: a steady vector equation made only of stacked fluxes (`F.d(x) - jnn.stack(...)`, no bound view on top) had no region, so an algebraic row beside it was taken for a pin and the system refused; it takes the region of its coordinates now.
- `jno.fvm`: a diffusive term inside `jnn.stack` in a vector equation (`jnn.stack([0, k*(T.xx + T.yy)], axis=-1)`) is a face flux of its row; it was evaluated cell by cell, a stencil twice as wide and not conservative. First-order terms (a pressure gradient `jnn.stack([p.x, p.y])`) stay volume terms.
- `jno.fvm`: a nodal data field is read at a site through the mesh's P1/Q1 interpolant (vertex-centred sites were 0.4 % off); the `u.t` coefficient probe reads only the time-derivative terms (an axisymmetric gas's source made it NaN).
- A window copy of a transient block shares the block's compiled marches (the march cache keys scalars by value and leaves out the start state).
- `jno.fem`: a phase-field (history) march written with `domain.unknown()` builds and solves like one written with `fem_symbols()`: `.bounds()` on an unknown, a state update or history read `H.i(-1)` of an unknown, and a history seeded from a coordinate formula `H0(x)` all failed. A repeated march of the same problem reuses its compiled scan and adaptive pilot step, and a staggered sweep is keyed by its fields' order and names, so `[u, d]` and `[d, u]` are different solvers.

- `jno.fem`: a face operator (`jno.np.sqrtm(...)` on a bound trace) refused a first-order `d.unknown()` field ("found 0" unknowns); it takes a field of any order (#464).
- `jno.fem`: `fem.eval(u.t * v, w)` returned `fem.eval(u.x * v, w)`, a silent wrong answer: the element kernel read the time variable as the first spatial direction. A state vector carries no rate, so a time derivative in a readout now raises and names `fem.M @ du_dt` (#403).
- `jno.solve.theta(0.5)` (Crank–Nicolson) returned a Stokes pressure that alternated in sign for ever (relative error 1.5 on the grid, 5e2 adaptive; the velocity was right). A θ-step now stores the pressure it solves for, `θ p⁺ + (1−θ) pⁿ`: the pressure at `t + θΔt`, the midpoint for Crank–Nicolson (#291).
- Docs: `g + shape.sdf(x, y) * net`, recommended for hard boundary conditions, makes a strong-form PINN of a second-order PDE converge to a wrong field (the exact distance is creased inside the domain). The guide and `Shape.sdf` say so and give a smooth R-function factor (#200).

### Changed
- `jno.fdm` and `jno.fvm` share their constraint classification, DOF layout and parameter machinery in `jno._strong_form.StrongFormProblem`. `jno.fdm` behaves as before.
- An automatic-differentiation derivative of a network or data expression that depends on no coordinate (`grad(net(rho), x)` with `rho` per-sample data) raises and names `.field.bind`, instead of returning exactly 0.

## [0.4.3] — 2026-11-22

jNO 0.4.3 adds second-order optimizers for PINNs from the recent literature (Levenberg-Marquardt, dual and Nyström natural gradient, NNCG, SCORE, SS-ESOAP and SPRING momentum for ENGD) and a limited-memory self-scaled Broyden for large networks. Coarse spaces and GenEO make two-level Schwarz a one-line preconditioner, and transient FEM gains variable-order BDF, adaptive steps with rejection and every time scheme on every element family. FEM builds and first solves are several times faster, with cuDSS as the direct default on a GPU. Function-space norms give an H^-1 residual loss for PINNs.

### Breaking changes and migration
- `schwarz(nullspace="rigid")` and `amg(nullspace="rigid")` raise and say what to write instead: `schwarz(coarse=<space>)`, or the rigid modes as formulas (#191).
- `jno.solve.lu()` without a backend is cuDSS where the solve runs on a GPU in float64 with the extension installed, otherwise JAX's `spsolve`; the log line names what ran (#192).
- `adaptive_march` rejects a step whose error is over the tolerance and retries it smaller; it used to commit it and only shrink the next one (#195).
- A linear transient whose step operator has a zero-diagonal saddle row defaults to `jno.solve.lu()` (#195).
- Parameters that nothing read are removed: `Rcwa.solve(inc=)`, `FEM.pinned_solver`'s extras, `TraceEvaluator.evaluate(active_region=)`, `build_single_layer_params(arg_shapes=)` and `Callback.on_training_end`'s arguments (#188).
- `engd` solves from the SVD of the residual Jacobian. Results agree with 0.4.2 up to rounding, but on a near-singular Gram matrix the training path can differ (#214).

### Added
- PINN optimizers in `jno.optimizers`, each module citing its paper: `lm()` (Levenberg-Marquardt with adaptive damping), `dngd()` (Dual Natural Gradient Descent, dense or Nyström-preconditioned CG), `nystrom_ngd()` (matrix-free natural gradient), `dsgnar()` (doubly-sketched Gauss-Newton; not yet validated at the published scale), `nncg()` (NysNewton-CG), `score()` (self-scaled Broyden with a decrement-based step) and `ss_esoap()` (SOAP with a secant-energy scale). The residual-based ones are sentinels like `engd()` and share one detection path in `solve()` (#214).
- `ssbroyden(pairs=m)` and `ssbfgs(pairs=m)`: the self-scaled metric on at most `m` directions, in `m·P` numbers instead of the dense `P × P` matrix, for networks too large for it (a 4 × 256 PINN: 160 MB at `m = 100` instead of 315 GB). The layout is the limited-memory reduced-Hessian method of Gill & Leonard (2003). `pairs=None`, the default, is the dense solver, unchanged (#214).
- `engd(momentum=, damping=)`: SPRING, Gauss-Newton with momentum (Goldshlager, Abrahamsen & Lin 2024), and a Levenberg-Marquardt shift solved by Cholesky (#193).
- `expr.norm(space)`: function-space norms of a field as a loss or metric, `r.norm("H-1")**2` for the H^-1 (Riesz-preconditioned) PINN residual loss, also `L2`, `L1`, `Linf`, `H1`, `H^s`. The backend comes from the domain: per-axis sine/cosine transforms on a structured lattice (any real s), P1 mass and stiffness with one AMG-preconditioned CG solve on a simplex mesh (s = ±1; `solver=`, `precond=`), and on a shape domain without a mesh the point rule (L2, L1) and the Green's kernel of (scale - Laplace) (H^-1), with |Omega| from the geometry. `.norm()` without a space keeps the pointwise norms. Tutorial: `08-fem-and-varpinns/h-minus-1-residual-loss` (#213).
- Coarse spaces as values: `jno.precond.coarse(space, parts=)` turns formulas, arrays, sparse matrices, callables or computed spaces into a preconditioner, and `M1 >> M2` composes corrections, so two-level Schwarz is `Q >> S >> Q`. `jno.space.eigvecs(k)` and `jno.space.geneo(tau=, nev=)` (GenEO, Spillane et al. 2014) solve batched local eigenproblems on the device. Also `fem.eigs(deflate=)`, `jno.solve.trace(deflate=)` and a sparse block-Cholesky factor of large coarse matrices (#191).
- `jno.solve.bdf()`: variable-step, variable-order BDF/NDF (orders 1-5, Shampine & Reichelt 1997), with dense output at the scheme's order. Every time scheme (theta, bdf2, bdf, sdirk, rosenbrock, exponential) marches Lagrange, Hermite, Morley, Argyris, N1E and 1-D line elements (#198).
- Trainables through transient marches: `exponential()` integrates and differentiates a trainable operator, and a parameter, network or data field in the initial condition trains; where the initial state is fixed at build, a trainable there is refused by name (#198).
- Embedded error estimates for `sdirk(2/3)` and `rosenbrock("ros34pw2")` (Alexander 1977; Rang & Angermann 2005): one step per attempt instead of three. Index-2 rows (incompressibility) leave the error norm (#195).
- `jno.fdm`: a repeated `solve()` reuses its traced and compiled march, and `time=rosenbrock()` marches a nonlinear problem (#196).
- RCWA: `field3d` returns a differentiable JAX |E|^2, and `.attach(eps=...)` reaches RCWA per region (#197).
- N1E on periodic cells: an incident face load, a sparse periodic prolongation, an exact periodic DtN boundary through `jno.np.sqrtm(L)`, and tangential-trace face terms in nonlinear coupled forms (#197).
- `.structured()` on a plan of axis-aligned boxes meshes a rectilinear lattice with exact interfaces, as voxels or Kuhn tets (#197).
- `lu(backend="pardiso")` factors a complex form with MKL's complex types, and `jno.solve.gmres` reports its iterations in `fem.stats["linear_iterations"]` (#197).
- Soft cover enrichment: where to raise the order as a differentiable design variable (private module, with a tutorial on the L-shape) (#194).
- Full docstrings on every public object, so editor hovers show the options; `jno.np`/`jno.fn` functions are explicit definitions (#188).
- A loaded `.msh` keeps a named physical point as a node region (#212).

### Fixed: silent wrong answers
- MKL PARDISO returned wrong values or NaN, or corrupted the heap, when a cached factorization was used with a thread count other than its analysis's (compiled and un-compiled solves mixed); every call now runs with the analysis's count (#211).
- A face term coupling two N1E fields was added to the first field's diagonal block instead of its off-diagonal block (#197).
- A test-free summand in a weak form gave a wrong answer on a 1-D line; it is now dropped when it is a literal `0 +` and refused otherwise, on every assembler (#198).
- A transient march on a zero-diagonal saddle at small `dt` returned a NaN trajectory from a broken-down BiCGStab; the step solve now goes through the residual gate and raises by name (#195).

### Fixed
- A solvable saddle-point system was refused as singular by `lu(backend="pardiso")`: the check used only the upper triangle of a symmetric matrix. Symmetric indefinite systems are also factored with scaling and weighted matching (#211).
- An enclosed material in a loaded `.msh` was treated as a boundary; it is a region (#212).
- An unknown inside `expr.integrate(fem)` is the trial, not a parameter.
- `engd` ran out of GPU memory at about a thousand parameters on a Laplacian residual: its Gram matrix comes from the residual Jacobian a chunk of parameters at a time. It solves from the SVD of that Jacobian, since forming G = JᵀJ squared its condition number (#214).
- PARDISO ignores the padding entries of a fixed-length BCOO, as JAX's CSR conversion does (#194).
- Adaptive steps keep the gradient through a rejected attempt, and a zero right-hand side gives a zero step instead of NaN (#195).
- A periodic multi-field reduction inside a traced Newton, a periodic face split by gmsh, and `fem.eval` of a test-free integrand reading an `.attach`-ed coefficient (#197).
- `.auglag()` raised `ImportError` (#191).

### Performance
- FEM builds 6.6-7.7x faster and first solves 8.7-16x faster on P2 problems of 0.7-1M dofs, at about half the XLA peak and host memory: sorted `unique`, hashed mesh promotion, byte-bounded element chunks, staged host-to-device transfers, hoisted program constants, and a CSR matvec that shares the operator's values. A parametric elastic solve with the default solver is 65x faster (#192).

### Tooling
- Tests run as balanced parallel shards with a kept compile cache; the nightly fits its timeout (#199, #211).

## [0.4.2] — 2026-10-23

jNO 0.4.2 adds `jno.peec`, a differentiable partial-element equivalent-circuit solver, and makes a shape's coordinates design variables shared by PEEC and FEM. PINN derivatives are cheaper: every AD derivative on one point set now comes from one shared forward-mode pass. `jno.info` writes the equations in math notation. A comparison against other FEM libraries on the same problems found the FEM fixes below.

### Breaking changes and migration
- `d.stretch()` is removed: geometry moves through `jno.np.parameter` expressions in the shape's own coordinates, and `d.rebuild(when=...)` re-meshes during training (#185).
- A derivative of a target that couples points (it is not pointwise) raises; it used to return a wrong derivative (#186).
- An integer index on the point axis, `net(x, y)[0]`, raises; it picked collocation point 0 and broadcast it, where `[..., 0]` was meant (#186).
- A field parameter of the wrong size in `fem.solve(k=v)` raises (#186).
- A mixed partial of order 3 or more is a weighted sum of univariate Taylor passes and carries a few float32 ulp more round-off than nested passes (#186).

### Added
- `jno.peec`: conductors as bar lattices, round-wire filaments and two-terminal devices in one equation list; readouts `L`, `R`, `Z`, terminal currents and voltages and dissipation, each with its adjoint. FFT operator on uniform lattices, hierarchical (ACA) on graded `faces` grids, matrix-free GMRES with a near-field preconditioner (optionally cuDSS) (#185).
- Geometry design variables: `jno.np.parameter` in box/rect faces, extrusion height, translation, a line's vertices and radius. A PEEC face grid and a FEM mesh on the same domain both follow the design, with exact derivatives; what cannot move is refused by name (#185).
- Electro-thermal coupling through references: a `jno.fem` heated by `em.loss` and a network whose sigma(T) reads that field converge as one differentiable fixed point (#185).
- `d.rebuild(when=...)`: the shape is rebuilt at the current design when a condition holds during `jno.core.solve`; solvers and readouts follow, `keep_opt_state=` decides whether the optimizer state carries over (#185).
- FEM point loads and point values (#185).
- PINN derivatives: one jvp pass per coordinate for all AD derivatives on a point set, Laplacians by a forward-Laplacian pass (`folx`), order 3 and up by univariate Taylor passes (Griewank, Utke & Walther 2000). The Kovasznay Navier–Stokes training step went from 3.3x to 1.3x the FLOPs of a hand-written step (#186).
- `jno.info` writes the equations of a core, a fem and an fdm in math notation, reports what training does with each model's parameters, and with `deep=True` draws every constraint as one expression tree with shapes (#186).

### Fixed: silent wrong answers
- The FEM kernel cache ignored module-level names a coefficient reads: a sweep changing a global between `jno.fem` builds got the first build's solution every time (#185).
- `.msh` 2.2 physical groups were dropped; they now become tags (#186).
- `fem.solve(k=v)` with a field parameter of the wrong length solved with clamped gathers (#186).

### Fixed
- A solve stopped early by a callback advanced the epoch count by the full request, so the next solve's schedules skipped ahead (#185).
- PEEC near-field preconditioner values follow traced geometry; the hierarchical structure cache is keyed on the network (#185).
- `symgrad(u, coords)` accepts a coordinate tuple (#186).
- A direct solver works in a parametric transient march (#186).
- PARDISO and cuDSS keep one plan per matrix type, so a Newton solve switching between symmetric and general values on one pattern no longer redoes the symbolic analysis (#186).
- Newton from rest with large prescribed values takes a first linearised step that moves the interior with the boundary, instead of inverting the cells next to it (#186).
- A tag in `jno.info` reports the points in use, not the mesh pool; a reused step no longer announces a JIT compile (#186).

### Packaging
- New dependency `folx` (forward Laplacian) (#186); the CUDA sources in `jno/_ext` ship with the package (#185).

## [0.4.1] — 2026-10-21

jNO 0.4.1 continues the correctness work of 0.4.0: about thirty more silent wrong answers are fixed, among them RCWA layer thickness and polarisation, a field parameter in a coupled form, properties attached after a build, and early stopping on constrained problems. It adds higher-order Nédélec and Raviart–Thomas elements, matrix-valued and constant unknowns, band structures and contour integration in `fem.eigs`, GCMMA and an augmented Lagrangian for constraints, flow matching, and checkpointed fixed-mesh marches. Repeated nonlinear solves in an optimisation loop do less work: inexact Newton steps, reusable preconditioners and one factorisation per form. Read the breaking changes before upgrading: `cached()` preconditioners are replaced by `reuse=`, and some solves that used to return now raise.

### Breaking changes and migration

**Renamed and removed**
- `jno.precond.cached(spec)` and `spec.cached()` are removed: use `reuse=` on any preconditioner. `cached(spec)` is `spec` with `reuse=True`, `cached(spec, refresh=k)` is `reuse=k` (#170).
- `patch_topology` and `interior_facets` in the topology-optimisation helpers are internal (#155).

**Changed defaults, behaviour and results**
- The default Newton takes inexact steps (Eisenstat–Walker): a nonlinear root is as accurate as Newton's `rtol`/`atol` (default 1e-8) and no more. To compare solves below that, ask for it, e.g. `jno.solve.newton(rtol=1e-12, atol=1e-12)` (#170).
- An explicit `quad_degree` is used as given; it was silently raised to the mass-exact degree (#170).
- `jno.np.dot` in a weak form is the per-point product, chosen from each operand's tensor rank; where the rank is unknown it raises and names `inner`/`matmul`/`einsum` (#170).
- `simp_continuation`'s `mnd_tol` defaults to 1e-4, the cited value, not 1e-2 (#155).
- RCWA results change for any layered problem whose interfaces did not fall on the permittivity's z-samples, and for scalar term lists on 1-D gratings (see below) (#156).
- `relocate(objective="energy")` descends the Ritz functional `a(u,u) - 2 l(u)`; with a load the result differs from 0.4.0 (#161).

**New refusals**
- `jno.solve.eigs(sigma=...)` raises `ShiftInvertNotConverged` (a `RuntimeError`) instead of returning NaN when the residual is concrete; under `jit`/`vmap` it still returns NaN (#157).
- `fem.solve(param=value)` raises when the nonlinear solve does not converge; it returned the unconverged iterate (#163).
- Every Krylov solve that misses its requested tolerance by more than 100x but stays under the hard residual gate warns with `UnconvergedSolveWarning` (#165).
- A `checkpoint=` that no march uses raises, and a checkpointed march raises under `jit`, `grad` and `jno.core` (#161).
- A property attached as an expression and re-attached after `jno.fem(...)` was built refuses to solve; build a new `jno.fem` (#181).
- `core.solve` raises on a non-finite optimisation step and names the next diagnostic (#183).
- A `batchsize` larger than the number of points raises and names `solve(points=N)` (#172).

### Fixed: silent wrong answers
- RCWA: a layer was as thick as the z-samples of its permittivity covered, not as thick as the permittivity says; interfaces now sit where it crosses halfway (#156).
- RCWA: every problem was solved with x-polarised incidence, so a scalar term list on a 1-D grating was solved as TM; it is now solved in the polarisation the scalar equation describes (#156).
- A FEM field parameter in a coupled form was gathered on the surrounding field's numbering, so a P1 parameter inside a P2-tested term read the wrong nodes (#174).
- `domain.attach(...)` after `jno.fem(...)` was built had no effect on the solve; the fem now re-assembles when a property it reads changes (#181).
- `early_stopping` on a problem with `jno.le`/`jno.ge` rows could stop on, and return, an infeasible design; only feasible iterates now count (#179).
- A tau history march with `u.i(-1)` dropped periodic ties (#153).
- A vector Dirichlet value imposed only its first component, broadcast (#153).
- `exponential()` returned a non-zero wall value as 0 (#153).
- `adapt=remesh` counted vertices, not DOFs, against `max_dofs` (#153).
- `fem.solve(k=v)` ignored `v` on transients, load-path marches and remeshing transients (#153).
- A parameter-valued wall dropped a tau-ramped wall on the same form; a `Coupling` shifted essential rows by its own contribution, and was dropped on a `u_tt` or tied single-field transient (#153).
- The term-lowering memo could serve one form's lowered terms to another (#153).
- A constant traction on a reused region name assembled the previous build's value (#155).
- A surface traction on `space="cover"` assembled the wrong number of test rows (#155).
- `fem.solve(checkpoint=...)` on anything but a moving-mesh march wrote nothing (#161).
- `relocate(objective="energy")` descended the bare Dirichlet energy whatever the load, which with a source made the error worse (#161).
- `Placeholder.T` transposed every axis instead of the last two (#162).
- `S @ S`, `dot(u, u)` and `u x u` were classified as linear in the unknown (#162).
- A node on two Dirichlet regions took half of its value; a per-point scalar times a constant matrix was not per point (#162).
- `dom.cell_size` on the non-nodal (H(curl)/H(div)/plate) path was `-1`; `dom.cell_metric` is supported there too (#165).
- A Lagrange form on interior body faces assembled to zero (#165).
- Edges along the junction of a tag were left unpinned when its predicate disagreed between facet centroids and vertices; non-nodal pinning now uses the facet closure (#165).
- A Krylov solve asked for a tight tolerance that stopped at its iteration cap returned silently as long as it was under 1e-4 (#165).
- A rebuilt preconditioner spec was ignored by the compiled solve (#170).
- A non-symmetric coupled pencil in `fem.eigs` returned the wrong spectrum above about 50 DOFs; every returned pair is now checked against the pencil (#173).

### Added

**Elements and spaces**
- N1E, N2E and RT elements of any degree on triangles and tetrahedra, and `space="DG"`, with degree-k AMS, Bloch ties, read-back, `u.across` for thin-layer coupling, and surface terms on a body's faces inside a conforming mesh (#157).
- Matrix-valued fields (`value_shape=(n, m)`), `symmetric=True` storage of a square matrix field, and `A[i, j]`, `A[i]`, `A.T`, `B @ A` on matrix views (#162).
- `d.unknown.scalar()`, `.vector(n)`, `.matrix(n, m, symmetric=)` and `u.test()`: one unknown for FEM and FDM, with its test function derived from it (#162).
- Constant unknowns (`d.unknown.scalar(constant=True)`), tied to a field by `u(region) - U`, pinned by `U - g`, boxed by `U.bounds()` (#162).
- Non-nodal forms take coefficient fields on any element space, including P0 parameters and a field frozen to another form's solve (#183).
- `d.mask(name)`: a boolean mask over the mesh nodes of a named region, e.g. `T[d.mask("core")]` (#171).
- `tag_node_mask(closure=True)` (#165).

**Solvers**
- Inexact Newton in the default assembled-tangent Newton and in Krylov solvers composed through `linear=`/`precond=`, which take a per-call `rtol=` (#170).
- `newton(direct=False)` is Jacobi-preconditioned through `jacobian(..., diag=True)`, without assembling the tangent (#170).
- `reuse=False | True | k` on every preconditioner, and `amg(nullspace="rigid")` (#170).
- `lu(backend="cudss")` runs a differentiable, GPU-resident symmetric LDL^T inside the compiled program, for complex-symmetric and provably symmetric real forms (#183).
- Forms that differ only in their load share one factorisation, forward and adjoint (PARDISO, cuDSS LU) (#183).
- `fem.eigs` on Bloch-tied band structures, warm-started from the previous k-point, and `fem.eigs(contour=jno.solve.contour(...))` for every eigenvalue inside a circle (Beyn 2012) (#173).
- hypre AMS takes `interior_nodes=` and `zero_beta=True` for an H(curl) block with no mass where the conductivity vanishes (#165).
- `fem.stats["linear_iterations"]` reports Krylov iteration counts for an eager steady solve; Newton steps record theirs (#161, #170).

**Marches**
- Periodic ties on every transient path (tau history, `u_tt`, single-field vector, `.bounds`, `p.pin()`), block preconditioners on the reduced system, and time-varying Dirichlet data `g(x, t)` on nonlinear and parametric transients (#153).
- An eager march keeps past states on the host, and its Newton keeps the tangent within and across steps (#153).
- `fem.solve(checkpoint=...)` on transient marches with a built-in scheme and on the fixed-grid `tau` load path; a killed run resumes from its last chunk (#161).
- A trainable amplitude in a `tau`-ramped essential value, e.g. `u(top)[1] - g*tau`, differentiable in `g` (#161).

**Optimisation and training**
- `jno.optimizers.gcmma`: globally convergent MMA (Svanberg 2002), feasible at every accepted step from a feasible start (#179).
- `.auglag()` / `jno.auglag(c)`: an augmented Lagrangian for `jno.le`/`jno.ge` with any optimiser, and equality constraints `jno.eq(g, b).auglag()` (#179).
- `jno.optimizers.bounded(opt, lower=, upper=)`: box bounds for any optax optimiser (#179).
- Every constraint row's multiplier is logged as `λ[name]` and kept in `training_logs[-1]["multipliers"]` (#179).
- `expr.integrate(d)`: integrals of known fields, frozen solutions included, over a domain, also on a moving mesh (#183); `expr.integrate(fem, solver=)` (#155); `fem.eval` and `expr.integrate(fem)` take volume functionals on non-nodal forms (#183).
- One program per optimisation step for the objective gradient and the constraint Jacobian, a solve or integral node evaluated once per evaluation, and `crux.eval([a, b, ...])` as one program; the design step can go into the persistent compile cache (#183).
- `Model.flow` marches a network as an ODE (or an SDE with `noise=`) inside the trace, for conditional flow matching; `noise(like=expr)`; `solve(points=N)` mini-batches collocation points (#172).

**Topology optimisation** (#155)
- Tetrahedral meshes: `transfer_cell_field` onto tets, the patch criterion on tetrahedral edge fans, `cell_angles` as dihedrals; quadrilateral cells for the deformable-mesh geometry.
- `curvature()`: a local surface-smoothness term, one value per ridge, beside the perimeter budget; a density projection with a sharpness ramp a schedule can reach.
- MMA takes the constraint Jacobian over the inequality rows only, reports where every constraint starts, and refuses one no step can satisfy.
- A warning when a boundary condition is anchored to nodes that can move.

### Fixed
- `jno.np.vector(1.0, 0.0, x)` and a region coefficient inside a vector hung `jno.fem` (#157, #164).
- `jno.solve.eigs(sigma=...)` returned NaN next to a wide degenerate cluster (the curl-curl gradient kernel) (#157). A Bloch tie with |c| != 1 crashed `fem.eigs` (#173). ARPACK starts from a fixed vector, so a solve no longer fails depending on what ran before it.
- A singular operator in the host sparse-direct solve fails by name with the system size, and a non-finite Newton residual points at a singular tangent instead of `max_steps` (#163).
- PARDISO aborted the process on a non-finite system; it raises `FloatingPointError` (#155).
- A mutated reparameterisation constant did not reach the step program, and the GPU saturation floor was applied on CPU (#155).
- A coupled linear form with a field parameter assembles; a parameter shared by fields of differing order warns instead of raising (#174).
- An empty array (e.g. a region with no nodes) raised from the FEM cache key (#180).
- The Hessian finite-difference evaluator raised `ConcretizationTypeError` under `jit` (#160).
- `jno.np.dot` in a weak form died on a shape error; contact rounds in an undamped march were reported as oscillating (#170).
- Large mesh arrays are passed to element kernels as arguments instead of compiled in as constants, so a same-sized mesh reuses the compiled kernels; `JNO_ELEM_MAP_LIFT=0` restores the old path (#154).
- Host memory at build: the sparsity plan is built from element blocks, and large boundary regions are resolved in batches (#170).
- Element chunks are rematerialised in reverse mode; `jno.shape` meshes a thin extrusion as one structured layer; a parameter that appears only in a constraint row counts as a model; `core.solve` leaves the persistent compile-cache setting alone (#183).

### Packaging, CI and docs
- numpy and scipy are linked against OpenBLAS instead of the reference BLAS in the pixi environment; set `OPENBLAS_NUM_THREADS` next to other CPU-heavy work (#167).
- The Docker release image is built, smoke-tested in the container, and then pushed; a manual run can publish an existing tag's image (#152).
- CI: a test file killed by a signal runs once more without output capture and warns if it then passes (#176); MPI in the test runner uses shared memory only (`UCX_TLS=self,sm`) (#178).
- Tests: a mesh-file domain round-trips through `jno.save` / `jno.load` (#164).
- New docs: a constraints section in the training guide (#179), `domain.mask` in the API reference and domain guide (#171, #182), limitations of symmetric fields and `d.unknown` (#162), eigensolver limits in `docs/fem/limitations.md` (#173).
- New tutorials: constant unknowns (#162), conditional flow matching (#172); the topology-optimisation tutorial covers 3-D and GCMMA (#155, #179).

## [0.4.0] — 2026-09-29

jNO 0.4.0 is mostly a correctness release. It fixes more than thirty bugs that returned plausible but wrong results, and many former silent failures now raise a named error. It also adds scalable preconditioners, new time integrators, moving-mesh adaptivity with checkpointing, mesh-free geometry sampling, `jno.info` diagnostics and multi-device execution. Read the breaking changes before upgrading: several APIs were renamed or retired and some defaults changed.

### Breaking changes and migration

**Renamed and removed**
- `jno.Shape` is now `jno.shape` (#131). `Shape` remains an alias. `from jno.geometry import shape` now gives the class, not the submodule.
- `d.by_region("steel", k=16.0)` and `d.by_tag(...)` are retired. Use `d.attach("steel", k=16.0)` and read it back as `d.k`. A bare `d.attach(k=1.0)` sets the default for unnamed volume regions (#142).
- `d.summary()` is retired: use `print(jno.info(d))`. `crux.print_tree(path)` and `crux.print_shapes()` are retired: use `print(jno.info(crux, deep=True))` (#142).
- The root exports `jno.dirichlet` / `jno.neumann` are removed. Write the condition as a term; `domain.dirichlet(...)` is unchanged (#132).
- `vec=` is removed from `jno.fem`. Drop the argument; the inferred value is used (#123).
- The grid-built multigrid V-cycle is removed. `jno.precond.gmg()` keeps its name and now builds from the operator being solved (#145).

**Changed defaults, behaviour and shapes**
- The default nonlinear Newton uses the assembled tangent with an iterative inner solve (#149). The inner solve checks its answer and falls back to Jacobi-GMRES (#150). `direct=False` restores the matrix-free Newton.
- A transient march checks every step, and the linear-solve residual check now fires under asynchronous (GPU) dispatch and on the transpose solve used by gradients (#123, #130). Solves that returned a non-converged iterate now raise. An eager `LinearSolver` call blocks on its result.
- `jno.np.transpose` defaults to the tensor transpose of the trailing two axes. An explicit `axes=` is unchanged (#130).
- `jno.callbacks.engd` defaults to `line_search=True`, matching `jno.optimizers.engd` (#129).
- A second `solve()` on the same `jno.core` continues the optimizer state instead of restarting optax schedules. Build a new `jno.core` to restart (#115).
- `shape(...).domain()` is mesh-free until something mesh-derived is read; `.mesh` is built lazily. `variable(tag, sample=(n, None))` draws `n` fresh points instead of clipping to mesh nodes. A shape with `size=` keeps its old meaning (#121).
- Geometry sampling is seeded per domain: a run repeats exactly, and successive draws still differ (#134).
- A march with a geometry term infers runtime connectivity, so a reconnection does not recompile. P2/P3 fields, contact gaps and surface readouts fall back to baked connectivity; an explicit `d.dynamic_topology()` refuses them (#143).
- On a multi-device machine, PINN training and FEM solves and marches use every visible device automatically (#149). `fem.solve(shard=False)` keeps a solve on one device; to train on one device, make only that one visible (`CUDA_VISIBLE_DEVICES`).
- FEM assembly runs on the host by default on a GPU backend, and the finished operator moves to the device once; an explicit `jax.default_device` overrides it (#126).
- A structurally singular system is reported at `solve()`, not at build (#129). Non-convergence errors count steps from 1, and after a failed solve `fem.stats` describes that solve, with `error` (#142).
- On a vector network, `net(x)[..., i]` and `net(x).vector[i]` are component `i` on every trial and path, with shape `(N, 1)`, as are `.real`/`.imag` of a per-point scalar. A bare `[i]` indexes points; FE symbols keep `u[i]` as a component (#150).
- Context tensors `(B, n, k)` and `(B, T, k)` are stored as `(B, 1, n, k)` and `(B, T, 1, k)`. Ambiguous shapes, and lazy sources in these layouts, raise (#150).

**New refusals** (in addition to the silent wrong answers below that now raise)
- `jno.domain(shape, mesh_size=...)` raises; it never applied the size. Use `shape.sized(h)` (#129).
- `domain.variable(tag)` without a count, on a mesh-free domain without `size=`, raises and names both ways out (#121).
- `grad(u, X)[i]` on FE symbols raises at build (use `[..., i]`), as do `fem.eigs` with a trainable, a VPINN on a batched domain, and a time variable evaluated without a time (#150).
- A linear or transient form with a moving slip surface raises at build (#146).

### Fixed: silent wrong answers
- Calling `solve()` in chunks restarted every optax schedule on each call (#115).
- `crux.eval` returned the parameter value from when `jno.core` was built, ignoring later edits to the module; it now raises and names the working spellings (#117).
- The slip condition `n·u = 0` on a nodal field was parsed, then dropped from the solve (#118).
- Slip constraints kept build-time normals when `.trainable()` coordinates moved the surface (#146).
- The matrix-free default under-solved saddle-point systems; `solve()` now warns, naming the field (#119).
- `jno.np.parameter` leaked float32, so under x64 `jno.fdm` round-tripped every residual evaluation through single precision (#123).
- The transpose (adjoint) linear solve behind every gradient, including the default `fem.solve()`, was never checked for convergence (#123).
- `applyfun` degraded silently past the Krylov dimension; `order` is now an upper bound, and `logdet`/`trace`/`diagonal` raise instead of returning NaN (#123).
- A volume term on a named cell region was misplaced; it is now refused (#126).
- Adaptivity indicators assumed field 0 starts at DOF 0 and mixed the components of an interleaved vector field (#127).
- A multi-component `jno.np.parameter` used only its first entry (#128).
- A Neumann flux could fall through a duplicated term classifier into the volume channel and be dropped (#128).
- A transient VPINN ignored the time grid and initial condition, and an inhomogeneous VPINN Dirichlet value did nothing; both now raise (#128).
- `dom.cell_size` off the native path returned `h = 1.0` (#130).
- `jno.np.transpose` also transposed the quadrature axis of a tensor field (#130).
- AMG built a NaN/zero coarse grid on an indefinite operator; it now refuses (#130).
- A transient march returned capped or diverged Newton steps as a trajectory (#130).
- On GPU, a failed linear-solve residual check was swallowed into a log line (#130).
- A curved tied interface fell back to collocation coupling, which fails the patch test, instead of mortar (#133).
- The `every="step"` driver on a periodic transient block sliced the reduced state with full-space offsets; it is now refused (#139).
- A scalar factor on a weak term deleted its stiffness (#140).
- A march that never solved returned its input; it now raises. A mixed-order group the splitter cannot reach is refused (#140).
- On the rebuild path, `Domain.sample` wrote to an alias, so constraints read stale points (#143).
- `jno.fdm`: `u.tt`, flux conditions on structured and coupled grids, unknown region tags, coupled-field order, periodic ties leaking into later problems, and parametric/tracer leaks now work or raise (#145).
- The nonlinear θ-step tangent missed θ, so Crank–Nicolson gradients were wrong (#149).
- Vector-network components meant different things on different trials, so vector PINN residuals were wrong; the coupled VPINN example in the docs coupled point 1 (#150).
- An initial condition mentioning `t0` read `t0` as `x` (FEM nodal, non-nodal, 1-D and FDM) (#150).
- VPINN with P2 test functions divided vertex rows by ∫φ ≈ 0 (#150).
- A trainable `jno.nn` coefficient inside `jno.fdm` stayed at its stored weights (#150).
- Per-node data `(B, n, k)` on a batched domain reached only node 0; per-step data `(B, T, k)` gave every step step 0's value or the whole series (#150).
- The adaptivity criterion divided by the signed ∫φ, ≈ 0 at P2 vertices; from P2 on it is a consistent-mass L2 projection (#150).
- A network given its optimizer after an eager `jno.fdm` solve was never trained; this now raises (#150).

### Added

**FEM solvers and time integration**
- `jno.solve.bdf2()` (#130), also for a state-dependent mass (#139); `jno.solve.sdirk(order=2|3)` and linearly implicit `jno.solve.rosenbrock("ros34pw2"|"ros2")` (#149).
- `jno.solve.continuation`, including a direct Newton on a reduced system (#118).
- `jno.solve.newton(direct=True, reuse=True)`, a lagged-Jacobian Newton; `fem.stats["nonlinear"]["factorizations"]` counts factorizations (#146). It differs from `lu(reuse=...)`, which keeps a factorization cache.
- Anderson acceleration via `picard(anderson=m)` and `staggered(anderson=m)`, and `vmap` batching rules for the LU backends (#149); `jno.solve.cocg` for complex-symmetric systems (#126).
- `fem.solve(k=value)` solves a parametric problem at a value without rebuilding it (#118, #150); `fem.solve(contact=...)` re-searches contact pairs from the deformed configuration (#129).
- `jno.derived(fn, inputs=[...], on=u)`: a nonlocal quantity that enters a weak form as a nodal value, with a lagged sparse tangent (#139).
- `p.pin(mean=True)` re-levels the pressure to zero mean (#119); `dom.cell_metric` and second derivatives of vector fields, for SUPG/PSPG/grad-div (#130).
- Complex non-nodal FEM: the complex steady form assembles once; non-nodal spaces use two-pass sparse assembly (#126).

**Preconditioners**
- `jno.precond.saddle(mass_weight=, laplace_weight=, schur=)`: block-triangular Stokes preconditioner, with Cahouet–Chabard for reaction terms; pair it with `fgmres` (#120, #122, #130).
- `jno.precond.lsc()`, `jno.precond.pcd()`, and `+` / `@` on preconditioner specs (#130).
- `jno.precond.schwarz(parts, overlap, coarse, restricted, nullspace)`: overlapping Schwarz on a METIS partition with a coarse level, for `jno.fem` and `jno.fdm` (#149).
- `jno.precond.fsai(power)` for SPD systems, and `float32=` on every `jno.precond` constructor (#149).
- `jno.precond.real_equivalent(inner)`, `hypre(kind="ams"|"boomeramg")` via PETSc, a host-only `ilu()`, `inner(..., precond=)` and `form(..., inner=)` (#126).
- AMG can precondition a march, built once before the scan; `cached(spec, refresh=k)` rebuilds it every `k` steps (#140).

**Adaptivity and moving meshes**
- p-adaptivity: `space="cover"` elements and `fem.solve(adapt=jno.solve.enrich(criterion=...))` (#127).
- `relocate(objective=)` takes a weak form; `cell_aspect()`; an inequality mesh condition adds nodes when moving them stops helping; moving meshes accept per-step solver slots (#118).
- ALE mesh velocity, `remesh(alpha=...)` reconnection so bodies can merge, and free-surface capillary traction (#139).
- Runtime connectivity (`Domain.dynamic_topology()`), conservative L2 state transfer across a remesh, and a per-node `alpha` length scale (#143).
- `relocate()`, `relocate(escalate=tol)` and `remesh(anisotropic=True)` on a moving mesh; Monge–Ampère on a disconnected mesh (#143).
- `fem.solve(checkpoint=jno.solve.checkpoint(path))` with `keep="last"` and `resume=True`, for `adapt=` marches; `JNO_MARCH_MEMDEBUG=1` and `JNO_RELOCATE_STRICT=1` (#143).
- Named volume regions from a mesh file, carried through local refinement and metric remeshing (#126).

**FDM** (#145)
- Vector and tensor unknowns; coupled, time-dependent and second-order-in-time systems, including algebraic fields.
- `jno.fd(...)` stencils (any order, unstructured local fits, upwinding), `linear=` / `precond=` slots on `jno.fdm`, and affine value conditions.
- Multigrid built from the operator (Galerkin coarse operators, block smoother) behind `jno.precond.gmg()`, the structured linear path and the Newton inner solve.

**NN + FEM / training**
- `fem.eval(F, u)` of a test-free `F` returns ∫F dΩ, or ∮F ds on a tag; `F.integrate(fem)` makes it a differentiable objective for `jno.core` (#144).
- `fem.residual` covers linear forms and accepts a field from any source (#128).
- VPINN in 3-D, with `div`, constant scalar sources and an inverse parameter; a frozen field from another form resolves by space (#128).

**Geometry**
- `shape` domains sample analytically in 1-D, 2-D and 3-D, boundaries, tags and `revolve` included, without gmsh (#121).
- `shape.sdf(points)` / `shape.sdf(x, y)`: signed distance, exact for rect, box, disk, sphere, cylinder and polygon, usable for hard boundary conditions (#137).
- Graded mesh size `size=f(x, y, z)` (#130).

**Diagnostics: `jno.info`** (#142)
- `jno.info(obj)` describes any jNO object; `deep=True` for detail; `jno.info.REGISTRY` for other types.
- `fem.solve()` logs what was built, which solver ran and what came back; new `fem.mode` and `fem.stats` keys `march`, `error`, `solve_index`.

**Multi-device** (#149, including #148)
- PINN collocation points split across devices; each device used to evaluate all of them.
- Linear transient marches split `M` and `A`; nonlinear solves and marches split the element loop, under every time scheme; `schwarz` places one block of subdomains per device under `shard=`.
- An assembled tangent is built on one device. Marches with solver slots, a parametric operator, or inside a trace stay on one device unless `shard=` is given.

### Fixed
- `crux.solve(inner_steps=)` could not run; `lu(backend=)` on a dense operator now logs that the backend is ignored (#123).
- Now accepted instead of raising: `sum(f[k] * v[k] for k in ...)` as a source (#119), a frozen field used only in a boundary term (#139), a surface readout on a volume-only form (#144).
- AMG's Chebyshev smoother no longer trusts a bound that can amplify the residual; it falls back to Gershgorin (#140).
- Preconditioner auxiliary forms assemble sparse, not dense (#130). The factorization cache holds a block preconditioner, `lu(reuse=False)` stops a Newton march leaking a factorization per step, and re-naming a geometry region by tag warns (#140).
- A march rebuild releases its compiled program; two rebuild-path leaks are fixed (#143).
- Pressure gauge after a mesh change, h-adaptivity with several trial functions, surface objectives across a remesh, runtime-parameter kwargs in the moving-mesh driver, differentiating a parametric solve; a perturbed cuDSS pivot is refined, not refused (#118).
- Tied-interface, mortar and tag-ownership fixes; `domain.tag(..., region=)` owns one body's facets and normals (#129).
- Crashes: `fem.solve(continuation=..., x0=...)` on a reduced system (#146); reverse mode through a march whose Newton uses a solver slot (#149); a PINN on a domain that already carries a `jno.fem` problem, and a nonlinear transient on a non-nodal space (#150).
- Resampling on a CPU+GPU build put arrays on two devices (#135); explainability gradient-tracker cosines use full matmul precision (#150).
- AMS on a mixed operator reports it is unbuilt, and the `real_equivalent` inner no longer freezes against the complex operator (#126).
- Unsupported VPINN cases (multi-field, periodic ties, a component-first `stack`, a coordinate-free boundary coefficient) refuse by name instead of failing on an internal tag (#128).
- The JIT warm-up compiles without walking the parameters (6b9f8f0d). A parameter-only fit is not refused as ambiguous between two solve meshes (db171ac3). `sym(grad(u))` stays linear (e57524dc). Triangle-facet membership slack is above float32 eps (8eb9886d).
- An error message and docstrings named the non-existent `init_fem()`; they now name `init_fem_native` (#132, #136).

### Packaging, CI and docs
- `meshio` and `scipy` are direct dependencies (c1c8c069). Optional `pymetis` comes with the new `[metis]` extra, pulled in by `[fem]` and a new `[fdm]` extra (#149). `benchmarks/` is no longer in the repository (163e4a3c).
- `publish-pypi` refuses a tag that does not match the `pyproject` version; `docker-release` runs the suite one process per file (06c89dc7).
- Tests: `jax_enable_x64` is scoped per test, with leak guards (#116); `test_fdm.py` and `test_rcwa.py` join their CI groups (#117); every test file passes on GPU (#135); RCWA tests run in float64 (5e6eba7c).
- New cross-path tests: FEM, VPINN, FDM and PINN on one problem, and trainables through every solve type (#150). The drop-oscillation test no longer pins an over-damping that was an assembly defect (6b7a6ae9).
- Documentation rework: `mkdocs build --strict` clean, the FEM guide split into pages, new domain-decomposition and troubleshooting pages, tutorials embed their verified scripts, a test resolves every `jno.*` reference in `docs/`, and the README gains inverse and coupled Rayleigh–Bénard examples (#123).
- New docs: `docs/info.md` (#142), a VPINN section (#128), moving-mesh sections in `docs/fem/geometry.md` (#143), scope limits in `docs/fem/limitations.md` (#127, #143, #144, #146). Docs and docstrings match the code (5e199722); `jno.fd` parameters are annotated (deb373f2).
- New tutorials: 3-D Stokes and Navier–Stokes and the DFG 2D-1 cylinder (#119); stabilised flow, vortex shedding, high-Re cavity, LES and a laser melt pool (#130); droplets (#139).
