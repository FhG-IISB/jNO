# API Reference

This page is auto-generated from in-source docstrings via
[mkdocstrings](https://mkdocstrings.github.io/). When something here
looks wrong, fix the docstring — not this file.

For conceptual prose (what these objects *are* and *why* they exist),
see the [Getting Started](../getting-started/quickstart.md) guide and the
[Concepts](../getting-started/concepts.md) page.

---

## `jno.core`

The top-level solver. Wraps a list of constraint expressions and a
domain, compiles them once, then exposes `solve()` / `eval()`.

::: jno.core.core
    options:
      members:
        - __init__
        - compile
        - solve
        - eval
        - sweep

Mini-batching (`batchsize` against `points`) is described in [Running training](../ml/running.md#mini-batching-batchsize-and-points-are-different-axes).


---

## Domain

`jno.domain` is the entry point for spatial geometry, mesh management,
sampling, and tensor tags.

::: jno.domain.domain
    options:
      members:
        - __init__
        - variable
        - unknown
        - fem_symbols
        - sample
        - summary
        - tag
        - attach
        - attached
        - mask
        - line
        - rect
        - polygon
        - export
        - plot_mesh

### The unknown — `d.unknown`

`d.unknown(...)` is the field you solve for, the same object for `jno.fem`, `jno.fdm` and a PINN
residual; the shape namespace spells the common cases:

```python
u = d.unknown()                                  # scalar, P1 — also d.unknown.scalar()
U = d.unknown.vector(2, order=2)                 # value_shape=(2,), P2
S = d.unknown.matrix(2, 2, symmetric=True)       # 3 stored values per node, a 2x2 in every expression
E = d.unknown.vector(3, space="N1E")             # an edge-element field
v = u.test()                                     # FEM: its test function (same space, shape, order)
```

Keyword options: `name=`, `order=`, `space=`, `complex=` (and `symmetric=` on `matrix`), and
`constant=True` for ONE value (vector, matrix) over the whole domain — see [constant
unknowns](../methods/fem/formulations.md#constant-unknowns-one-value-solved-for). In `jno.fem` the
unknown is the trial function and `u.test()` its test function; the result is bit-identical to the same
problem written with `u, v = d.fem_symbols(...)`, which keeps working.

`jno.fdm` solves for the values of a real P1 nodal unknown with full storage; any other combination
(`order=2`, a non-nodal space, `complex=True`, `symmetric=True`) is FEM-only and `jno.fdm` refuses it.
`space="spectral"` with `order=(nx, ny)` (nodes per axis) is a spectral unknown, solved by
`jno.spectral([...])` (and by `jno.fdm`, which forwards it); `u.basis` gives its nodes, coefficients and
interpolation — see [Spectral Methods](../methods/spectral.md).

::: jno.domain.domain_class._UnknownNamespace
    options:
      show_root_heading: false
      members:
        - scalar
        - vector
        - matrix

### `jno.domain.csg`

::: jno.domain.polygon_domain.PolygonDomain
    options:
      show_root_heading: false
      show_root_toc_entry: false
      show_root_full_path: false

---

## Neural-network controls

`jno.nn` lifts a plain Equinox / foundax module into a jNO
`Model` so it can participate in the trace and accept per-model
optimisers, masks, LoRA, freezing, and so on.

::: jno.architectures.models.nn
    options:
      members:
        - wrap

::: jno.trace.Model
    options:
      members:
        - optimizer
        - lr
        - freeze
        - unfreeze
        - mask
        - lora
        - dtype
        - constrain
        - initialize
        - tune
        - flow

Marching a network as an ODE or an SDE (`Model.flow`, `flow(noise=..., key=...)`) is described in [Models](../ml/models.md#marching-a-network-as-an-ode-modelflow).

---

## Symbolic math (`jno.np`)

A NumPy-compatible namespace that returns traced placeholders instead
of concrete arrays. Use it inside any expression that you intend to
feed into `jno.core(...)`.

::: jno.jnp_ops
    options:
      members:
        - concat
        - sin
        - cos
        - exp
        - log
        - sqrt
        - abs
        - grad
        - pi

---

## Function helpers and loss balancers (`jno.fn`)

`jno.fn` provides PDE-named helpers (`heat`, `wave`, `burgers_1d`, ...),
loss reductions (`mse`, `mae`, `rmse`, `huber`, `log_cosh`, ...), and
the adaptive loss balancers under `jno.fn.adaptive.*`.

::: jno.fn
    options:
      heading_level: 3
      members:
        - _module_call

---

## Training history

`solve()` returns a `statistics` object. The most common operations:

::: jno.utils.statistics.statistics
    options:
      members:
        - total_loss
        - total_loss_history
        - plot
        - save
        - load

---

## Differential and integral operators

These provide the residuals you put inside constraints
(`u.laplacian(x, y)`, `u.d(x)`, `(grad_u * n).integrate()`).

### Scheme strings

Every differential operator (`.d`, `.diff`, `.d2`, `.dd`, `.laplacian`,
`.hessian`) accepts a `scheme=` kwarg that selects the backend:

| Scheme | Backend |
| --- | --- |
| `"automatic_differentiation"` *(default)* | global default — see `jno.setup(diff_type=..., hessian_type=...)` |
| `"automatic_differentiation:forward"` | first-order via `jax.jacfwd` |
| `"automatic_differentiation:reverse"` | first-order via `jax.jacrev` |
| `"automatic_differentiation:fwd-over-rev"` | second-order `jacfwd(jacrev(f))` *(= historical `jax.hessian`)* |
| `"automatic_differentiation:fwd-over-fwd"` | second-order `jacfwd(jacfwd(f))` |
| `"automatic_differentiation:rev-over-rev"` | second-order `jacrev(jacrev(f))` |
| `"automatic_differentiation:rev-over-fwd"` | second-order `jacrev(jacfwd(f))` |
| `"finite_difference"` | central-difference stencils on mesh (with `:lsq` / `:uniform` / `:inverse_distance` / `:cotangent` sub-schemes) |
| `"spectral"` | FFT along the grid axes — exact for band-limited periodic fields; **uniform grid only** |
| `"spectral:cosine"` | even (mirror) extension — for fields with vanishing odd derivatives at both ends |
| `jno.sp(dealias=…)` | a spectral unknown's own basis (`domain.unknown(space="spectral")`, the default there): Fourier / Chebyshev / Legendre on any node set, `dealias=3/2` pads the equation — see [Spectral Methods](../methods/spectral.md) |
| `jno.fd(order=4)`, `jno.fd(points=…)`, `jno.fd(weights=…)`, `boundary=`, `upwind=`, `average=`, `fit=`, `rings=` | any finite-difference stencil: on a structured grid by its order or its points (Fornberg weights), on an unstructured mesh by a local polynomial fit; also `u.bind(x=x, y=y, scheme=jno.fd(...))` for every `.x`/`.xx` of that binding |

Forward-mode is typically cheaper when the input dim (≤ 3 spatial dims for
PINNs) is ≤ the output dim; reverse-mode is cheaper for scalar losses with
many inputs. Set the project-wide default once via `.jno.toml`:

```toml
[jno]
diff_type    = "forward"        # default for first-order operators
hessian_type = "fwd-over-rev"   # default for second-order operators
```

or per script via `jno.setup(__file__, diff_type="forward")`. Per-call
`scheme=` always overrides the default.

`diff_type` accepts a **whole scheme** as well as an AD sub-mode, so
`jno.setup(__file__, diff_type="spectral")` makes every unqualified derivative in the run spectral
— see [Operations → Spectral differentiation](../guide/operations.md#spectral-differentiation) for the
accuracy numbers and the periodicity caveat.

::: jno.differential_operators.DifferentialOperators

::: jno.integration_operators.IntegrationOperators

::: jno.utils.ad_mode

---

## Solvers and preconditioners

`jno.solve` and `jno.precond` are the slots that `fem.solve(linear=…, nonlinear=…,
precond=…, time=…)` composes (see the [FEM guide](../methods/fem/index.md)). The families:

| Kind | `jno.solve` |
| --- | --- |
| **Linear — direct** | `lu` (sparse LU), `dense` |
| **Linear — iterative (Krylov)** | `cg`, `bicgstab`, `gmres`, `fgmres`, `minres`, `cocg` (complex-symmetric); `lstsq` (LSQR, least-squares); `chebyshev` (polynomial) |
| **Linear — multigrid** | `amg` (GPU AMG / NVIDIA AmgX via jaxamg) |
| **Nonlinear** | `newton`, `picard`, `staggered` — `picard`/`staggered` take `anderson=m` (Anderson acceleration) |
| **Eigenproblem** | `eigs` (generalized `Kx = λMx`) — dense reduction, preconditioned LOBPCG with `precond=`, interior modes nearest a shift with `sigma=`, or every eigenvalue inside a circle with `contour` (`FEM.eigs(contour=jno.solve.contour(...))`) |
| **Singular values** | `svd` (partial SVD of a **rectangular**, matrix-free operator — POD bases, inverse-problem ill-posedness) |
| **Matrix functions** (stochastic Lanczos, matrix-free) | `logdet`, `trace`, `applyfun` (`f(A)·v`), `diagonal` |
| **Time integration** | `theta` (θ-method), `bdf2` (2nd-order **and** L-stable), `bdf` (variable-step, variable-order BDF/NDF 1–5), `sdirk` (L-stable SDIRK, order 2/3), `rosenbrock` (linearly implicit, order 3/2 — no Newton), `exponential` (exponential integrator), `adaptive` (step-doubling adaptive step size), `etdrk4` (4th-order exponential time differencing for a `jno.spectral` problem that is Fourier on every axis) |

Matrix functions, eigenproblems, band structure, contour eigensolves and singular values are described in [Eigenproblems](../methods/solvers/eigenproblems.md); what runs compiled, first-run compilation cost, when AMG is worth it and large systems on a GPU are described in [Performance](../methods/solvers/performance.md).

| **Precision** | `float32=True` on every constructor — built and applied in single precision while the solve stays in double; see [Single precision](../methods/solvers/coarse-and-schwarz.md#single-precision-inside-a-double-solve-float32true) |

**Process-wide solver settings** (`jno.setup`, or the same keys under `[jno]` in `.jno.toml`):
`lu_stack=k` stacks `k` systems per call when a batched `jno.solve.lu()` runs on the default `device`
backend (default `1`); `matvec_format="auto" | "csr" | "coo"` fixes the sparse storage the iterative
solvers apply an operator with (default `"auto"`, timed on the running device per operator size class). See the `jno.setup` docstring.

::: jno.solve

::: jno.precond

---

## Tracing primitives

Most users never instantiate these directly — they are what the
expression-building API returns. Documented here for reference and for
authors of custom operators.

::: jno.trace.Variable

::: jno.trace.Integral

::: jno.trace.Noise

::: jno.trace.Flow

---

## Numerical-method front doors

Each takes a **term list** and returns an object carrying the assembled problem. The narrative
guides are [FEM](../methods/fem/index.md), [FDM](../methods/fdm.md) and [RCWA](../methods/rcwa.md); this is the signature-level
reference.

### `jno.fem`

::: jno._fem.fem

### The `FEM` object

::: jno._fem.FEM
    options:
      members:
        - solve
        - eigs
        - eval
        - residual
        - jacobian
        - operator
        - offsets
        - blocks
        - block_index
        - region_dofs
        - points
        - field_points
        - dofs
        - stats
        - is_linear
        - is_transient
        - is_complex

### `jno.fdm`

::: jno.fdm.fdm

### `jno.fd`

::: jno.stencils.fd

### `jno.rcwa`

::: jno.rcwa.rcwa

::: jno.rcwa.Rcwa
    options:
      members:
        - solve
        - spec

::: jno.rcwa.RcwaSpec

#### The RCWA solution

Returned by `rcwa(...).solve()`. Every readout is a differentiable JAX array, so a transmission or
per-order objective can be optimised straight through the modal solve.

::: jno.rcwa._Sol
    options:
      heading_level: 5
      members:
        - efficiency
        - order
        - jones
        - field
        - field3d
        - aerial

::: jno.rcwa.RcwaError

---

## Geometry

::: jno.geometry.shape.shape

::: jno.geometry.path.Path

---

## Optimizers (`jno.optimizers`)

Optax-compatible transformations. Anything optax exposes works too — these are the additions jNO
needs for PDE-constrained and topology-optimisation work.

::: jno.optimizers

---

## Bayesian inference (`jno.bayesian`)

Backs `model.bayesian(...)` / `model.vi(...)`; see [Bayesian Sampling](../ml/bayesian.md).

::: jno.bayesian
    options:
      members:
        - rhat
        - ess
        - priors
        - default_gaussian_prior
        - laplace
        - pathfinder
        - LaplaceInitializer
        - PathfinderInitializer
        - SVGDInitializer

---

## Noise nodes (`jno.noise`)

::: jno.noise._NoiseNamespace
    options:
      members:
        - gaussian
        - uniform
        - laplace
        - grf

### Shape by reference — `like=`

`ndim=` gives a *pointwise* shape, `(N, ndim)` with `N` the active point count. That cannot describe
a **field-valued** draw — the prior a flow-matching path needs when the state is a `(G, G, C)`
tensor rather than a scalar column. `like=` takes a reference expression instead of a shape:

```python
x0 = jno.noise.gaussian(std=1.0, like=x1)     # draw shaped like whatever x1 evaluates to
```

The shape is resolved from the reference's own evaluated shape at evaluation time — only the shape;
the value is dead and XLA drops it. Because it is measured rather than written down, it tracks
`batchsize`, `solve(points=...)` and time windows automatically. A literal shape would go stale
under any of those and fail by *broadcasting* rather than by raising: with `points=8`, a residual
against a hand-written `(1024, 2)` shape silently becomes a `(1024, 8)` outer product, while
`like=x1` already gives `(8, 2)` because `x1` itself was resliced.

`ndim=` and `like=` are mutually exclusive — passing both raises. Two noise nodes sharing one
`like=` reference remain **independent draws**.

---

## Units & non-dimensionalization (`jno.units`)

Annotate the dimension and characteristic magnitude of a leaf with `.unit(...)` / `.scale(...)`, then
audit consistency, extract the dimensionless groups (Fourier, Péclet, …) of a residual, and rewrite
it to a well-scaled `O(1)` form. Worked usage: [Operations → Units &
non-dimensionalization](../guide/operations.md#units-non-dimensionalization).

::: jno.trace.units
    options:
      members:
        - check
        - infer
        - nondimensionalize
        - rescale
        - Unit
        - Rescaler
        - NondimReport
        - UnitLogger

---

## Adaptive resampling (`jno.sampler`)

Residual-adaptive collocation strategies — see [Adaptive Resampling](../ml/resampling.md).

::: jno.utils.adaptive.resampling
    options:
      members:
        - sampler
        - ResamplingStrategy
        - RAD
        - RARD
        - CR3
        - R3
        - PINNFluence
        - HA
        - RandomResampling

---

## Parameter-efficient fine-tuning (`jno.lora`)

Attached with `.lora(...)` on a wrapped model — see [LoRA](../ml/lora.md).

::: jno.lora

---

## Training trackers (`jno.trackers`)

Diagnostics attachable as callbacks — see [Explainability](../ml/explainability.md).

::: jno.trackers

---

## Deployment (`jno.iree`)

::: jno.utils.iree.IREEModel
