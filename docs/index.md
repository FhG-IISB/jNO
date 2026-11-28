# jNO — jax Numerical Operators

**jNO** is a JAX library for **differentiable numerical methods**. Finite elements, finite differences,
finite volumes, spectral methods, RCWA and PEEC sit next to PINNs, neural operators and Bayesian
inference on **one substrate**: you write the mathematics (a weak form, a strong-form stencil, a PDE
residual, a data loss) and it becomes a single `jit`-compiled, GPU-ready graph that is differentiable
end to end.

Because every solve is differentiable, things that are usually separate tools are the same tool here:
an inverse problem, a PDE-constrained optimisation and a neural-network coefficient are each one
composition away from a forward solve.

![The jNO workflow, and the modules of the two pillars](assets/overview-light.svg#only-light)
![The jNO workflow, and the modules of the two pillars](assets/overview-dark.svg#only-dark)

## Get started

<div class="grid cards" markdown>

-   :material-download-box-outline: **[Install](getting-started/installation.md)**

    Pip, Pixi or Docker. CPU out of the box, GPU one extra away.

-   :material-rocket-launch-outline: **[Quickstart](getting-started/quickstart.md)**

    A 2-D Poisson problem end to end: domain, residual, solve, evaluate.

-   :material-image-multiple-outline: **[Tutorials](tutorials/index.md)**

    59 worked problems, from first steps to coupled multiphysics, each checked against a reference.

-   :material-flash-outline: **[Showcase](getting-started/showcase.md)**

    Eight short programs, each showing a different side of jNO.

-   :material-lightbulb-outline: **[Concepts](getting-started/concepts.md)** and **[Glossary](getting-started/glossary.md)**

    The one tracing system behind PINNs, operators, FEM and FDM, and the words the docs use.

-   :material-language-python: **[API reference](reference/api.md)**

    Generated from the docstrings: `jno.core`, `jno.domain`, `jno.np`, `jno.solve`, `jno.precond` and more.

</div>

## One term list, weak or strong form

The same boundary-value problem — $-\Delta u = 1$ on the unit square, $u = 0$ on the
boundary — written twice. Only the *form* changes; the language does not.

```python
import jno

d = jno.shape.rect(0, 0, 1, 1, size=0.05).domain()
xi, yi, _ = d.variable("interior", split=True)
xb, yb, _ = d.variable("boundary", split=True)

# FEM — the WEAK form is the term list (with a test function v):
u, v = d.fem_symbols()
ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
u_fem = jno.fem([ui.x * vi.x + ui.y * vi.y - 1.0 * vi,   # ∫∇u·∇v − ∫f·v = 0
                 u(xb, yb) - 0.0]).solve()

# FDM — the STRONG form: the same term list, no test function, collocated at the nodes:
w  = d.unknown()
wi = w.bind(x=xi, y=yi)
u_fdm = jno.fdm([-wi.xx - wi.yy - 1.0,                   # −Δu = 1
                 w(xb, yb) - 0.0]).solve()
```

Both are sparse, matrix-free, GPU-ready, and end-to-end differentiable — which is what
makes the next section possible: wrap either in an objective and the gradient comes back
through the solve.

## From the tutorials

<div class="grid cards tutorial-cards" markdown>

-   ![](tutorials/fluids/vortex_shedding_dfg_2d2_card.png)

    **[Vortex shedding](tutorials/fluids/vortex-shedding-dfg-2d2.md)** · FEM

-   ![](tutorials/waves-em/wave_membrane_2d_card.png)

    **[A struck drum](tutorials/waves-em/wave-membrane-2d.md)** · FEM

-   ![](tutorials/inverse-design/topology_optimisation_cantilever_card.png)

    **[Topology optimisation](tutorials/inverse-design/topology-optimisation-cantilever.md)** · FEM

-   ![](tutorials/fluids/rayleigh_benard_2d_card.png)

    **[Rayleigh–Bénard convection](tutorials/fluids/rayleigh-benard-2d.md)** · FEM

-   ![](tutorials/multiphysics/droplet_coalescence_ale_2d_card.png)

    **[Droplets coalescing](tutorials/multiphysics/droplet-coalescence-ale-2d.md)** · FEM

-   ![](tutorials/learning/flow_matching_ring_card.png)

    **[Flow matching](tutorials/learning/flow-matching-ring.md)** · generative

</div>

## What works today

Maturity is stated per capability; each link goes to the page that documents it.

=== "Numerical methods"

    | Capability | Maturity | Notes |
    |------------|----------|-------|
    | **FEM, nodal** — `jno.fem` | [stable](methods/fem/index.md) | Lagrange P1 / P2 / P3+, **2-D & 3-D**; steady (linear + Newton), transient (θ-method), **second-order-in-time** (wave / elastodynamics), complex, periodic, coupled multifield |
    | **FEM, non-nodal** — H(div) / H(curl) / C¹ | [experimental](methods/fem/elements.md) | **Raviart–Thomas** (H(div)) and **Nédélec edge** (H(curl) — Maxwell, eddy currents) elements; **C¹ Hermite / Argyris / Morley** (plates, biharmonic) |
    | **Quadrilateral & hexahedral cells** | [beta](methods/fem/elements.md) | Tensor-product cells with local refinement and hanging nodes |
    | **FDM** — `jno.fdm` | [stable](methods/fdm.md) | Strong-form collocation from a term list; **structured grids + geometric multigrid**; unstructured meshes; periodic, coupled, flux BCs; **vector unknowns** (Navier–Stokes, elasticity); stencils chosen with `jno.fd(order=, points=, upwind=, fit=, …)`; 2-D & 3-D |
    | **Spectral / RCWA** — `jno.rcwa` | [stable](methods/rcwa.md) | Vector-Maxwell RCWA, anisotropic media, Jones / polarization readout |
    | **FVM** — `jno.fvm` | [beta](methods/fvm.md) | The fdm constraint list by finite volumes, cell- or vertex-centred, 1-D to 3-D; Rusanov, HLL and Roe fluxes with limiters; systems of conservation laws; incompressible flow (Rhie–Chow, SIMPLE, PISO) |
    | **PEEC** — `jno.peec` | [beta](methods/peec.md) | Partial-element equivalent circuits: inductance and resistance of conductor layouts, DC to MHz |
    | **Coupling** — problems on their own meshes | [beta](methods/coupling.md) | FEM, FDM and FVM problems joined through interface conditions (values, fluxes, loads), steady or window by window, axisymmetric, differentiable |
    | **Domain decomposition** | [beta](methods/domain-decomposition.md) | FEM, FDM and PINN subdomains in one problem |
    | **Linear & nonlinear solvers** — `jno.solve` / `jno.precond` | [stable](methods/solvers/index.md) | Sparse-direct LU, Jacobi-BiCGStab, GMRES, CG, MINRES, Chebyshev, geometric multigrid, optional GPU **AMG** — matrix-free and differentiable |
    | **Generalized eigenproblems** — `fem.eigs` | [beta](methods/solvers/eigenproblems.md) | `K x = λ M x`, differentiable, M-orthonormal; **photonic band structure** through a Bloch tie; **contour integration** for every mode in a region of the complex plane, differentiable through the eigenvectors |
    | **Time integration** | [stable](methods/solvers/transient.md) | θ-method (backward-Euler / Crank–Nicolson), BDF2, SDIRK, Rosenbrock, exponential integrators, adaptive step size, all through `fem.solve(time=…)`; `jno.fdm` takes the same slot (tested there: θ, BDF2, adaptive; the exponential integrator is refused) |
    | **Adaptive & moving meshes** | [beta](methods/fem/moving-meshes.md) | Hessian-metric remeshing (AFEM), r-adaptivity, moving meshes stated in the term list |
    | **Differentiable inverse / PDE-constrained** | [stable](methods/inverse-problems.md) | Recover a scalar, a field `k(x)`, the geometry, or a **neural coefficient** through any solve — the gradient flows through the whole march |
    | **Geometry** — `jno.shape` / `jno.Path` | [stable](guide/domain-and-geometry.md) | CSG via gmsh-OCC; conforming multi-material regions |

=== "Machine learning"

    | Capability | Maturity | Notes |
    |------------|----------|-------|
    | Forward PINNs (residual minimisation) | [stable](tutorials/first-steps/laplace-1d.md) | Hard or soft BC enforcement |
    | Variational PINNs (weak-form losses) | [stable](tutorials/learning/vpinn-poisson-2d.md) | Network trial functions against the FEM weak form |
    | Residual norms (`r.norm("H-1")`, L2, H^s losses) | [beta](tutorials/learning/h-minus-1-residual-loss.md) | Grid (any s) or P1 mesh (s = ±1) backend, picked from the domain |
    | Operator learning (DeepONet, FNO, U-Net, PROSE via [foundax](https://github.com/FhG-IISB/foundax)) | [stable](tutorials/learning/operator-learning.md) | PDE-residual or data-driven |
    | Adaptive resampling (RAD, RARD, CR3, R3, pinnfluence) | [stable](ml/resampling.md) | |
    | Stochastic PDEs & noise nodes (gaussian / uniform / laplace) | [stable](tutorials/learning/fokker-planck-2d.md) | Fokker–Planck, stochastic forcing |
    | Generative modelling (flow matching) | [beta](tutorials/learning/flow-matching-ring.md) | `Model.flow` marches a network as an ODE velocity; the training objective is one term. Heun fixed-step, no log-density |
    | Bayesian PINNs (NUTS, HMC, MALA, SGLD, SGHMC, VI) | [stable](ml/bayesian.md) | `model.bayesian(kernel_factory)` mirrors `.optimizer()` — per-parameter, mixed freely |
    | Parameter-efficient fine-tuning (LoRA, DoRA, rsLoRA, PiSSA, VeRA, LoKr, OFT, IA3) | [stable](ml/lora.md) | Chain `.lora(...)` on any wrapped model |
    | Training explainability (gradient conflict, NTK, Hessian, loss landscape, input sensitivity) | [stable](ml/explainability.md) | |
    | Foundation-model integration ([foundax](https://github.com/FhG-IISB/foundax) MLPs, transformers, DeepONet, FNO, PROSE) | [stable](ml/models.md) | Wrap any Equinox module via `jno.nn(...)` |
    | Hybrid data + model parallelism | [stable](ml/parallelism.md) | `jno.core(..., mesh=(batch, model))` |
    | Hyperparameter / architecture search | [beta](ml/hyperparameter-tuning.md) | Grid + Nevergrad |
    | W&B logging + Orbax checkpointing | [stable](ml/wandb.md) | |
    | IREE / MLIR compiled inference for deployment | [stable](ml/iree.md) | |

## Cite jNO

Citing helps us justify continued development. See the
[`Cite this repository`](https://github.com/FhG-IISB/jno) button on GitHub (reads
[`CITATION.cff`](https://github.com/FhG-IISB/jno/blob/main/CITATION.cff)) or copy the
BibTeX entry from the [README](https://github.com/FhG-IISB/jno#citation). The design is
described in [`arXiv:2605.10159`](https://arxiv.org/abs/2605.10159).
