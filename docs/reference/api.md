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

### Mini-batching — `batchsize` and `points` are different axes

A context tag is one `(B, [T,] N, D)` array. The two mini-batch arguments cut it along different
axes and compose freely:

| | draws along | built by | typical use |
|---|---|---|---|
| `batchsize` | the **sample** axis `B` | `n * domain` | many realisations of a parametric problem |
| `points` | the **point** axis `N` | the collocation points / a dataset's rows | a large point cloud or dataset |

```python
crux.solve(epochs=4000, points=1024)              # 1024 of the N points per step
crux.solve(epochs=4000, batchsize=8, points=1024) # both, independently
```

A dataset attached with `jno.domain.from_array` has exactly one sample, `B = 1`, so `batchsize`
has nothing to draw from there — that is what `points=` is for. Asking for `batchsize > B`
**raises** and names `points=` as the alternative; it used to sample with replacement and evaluate
duplicate copies of the same full point set, returning the full-batch loss at `batchsize` times the
cost with nothing said.

Two properties worth relying on:

- **Tags stay aligned.** Index sets are keyed on the point *count*, not the tag, so any two tags of
  equal length are sliced identically. An input field and its target cannot drift apart — a failure
  that would otherwise produce a wrong number while every shape still matched.
- **`points` is refused, loudly, when a constraint needs the whole point set** — a finite-difference
  derivative reads a node's neighbours and a FEM assembly integrates over cells. Dropping points
  there would return a plausible wrong answer rather than raise.

`jno.noise.*` follows the sub-sampled count automatically, and `offload_data` /
`accumulation_steps` count `points` as sub-sampling, so neither is silently disabled when it is the
point axis being split.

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
`constant=True` for ONE value (vector, matrix) over the whole domain — see
[constant unknowns](../methods/fem/formulations.md#constant-unknowns-one-value-solved-for). In `jno.fem` the
unknown is the trial function and `u.test()` its test function; the result is bit-identical to the same
problem written with `u, v = d.fem_symbols(...)`, which keeps working. `jno.fdm` solves for the values of
a real P1 nodal unknown with full storage; any other combination (`order=2`, a non-nodal space,
`complex=True`, `symmetric=True`) is FEM-only and `jno.fdm` refuses it. `space="spectral"` with
`order=(nx, ny)` (nodes per axis) is a spectral unknown, solved by `jno.spectral([...])` (and by `jno.fdm`,
which forwards it); `u.basis` gives its nodes, coefficients and interpolation — see
[Spectral Methods](../methods/spectral.md).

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

### Marching a network as an ODE — `Model.flow`

`v.flow(x0, time=...)` integrates the network as a **velocity field**, `dx/dt = v(x, t, *cond)`.
The network is called state-first, time-second.

```python
x  = v.flow(x0_array, time=ts)                     # concrete start -> the marched array
xg = v.flow(jno.noise.gaussian(ndim=2), time=ts)   # symbolic start -> a node for jno.core([...])
```

`time=` takes the grid **points**: an array is the primary form, so a non-uniform schedule needs no
extra argument and a *decreasing* grid marches backwards, mapping a sample back to its latent. A
`(t0, t1, n)` triple is sugar for `linspace`, with `n` counting points exactly as in
`domain(time=...)`. The state is any pytree, so a multi-field generative model marches in one call.

Because the symbolic form is an ordinary trace node, a constraint on *generated* samples is just
another term, and an optimisable latent gets a gradient through the whole march:

```python
# a physics residual on what the model generates
xg = v.flow(jno.noise.gaussian(ndim=D), time=(0.0, 1.0, 17))
crux = jno.core([(v((1 - t) * x0 + t * x1, t) - (x1 - x0)).mse, lam * residual(xg).mse])

# recover the latent behind an observation — v.freeze(), z trainable
z = jno.np.parameter((n, D))
crux = jno.core([(observe(v.flow(z, time=ts)) - y_obs).mse])
```

### Sampling as an SDE — `flow(noise=..., key=...)`

Passing a `jno.noise` spec turns the march into a stochastic one: the deterministic step, then
`draw · √|dt|`, **redrawn independently at every step** (Euler–Maruyama).

```python
x = v.flow(x0, time=ts, key=k, noise=jno.noise.gaussian(std=0.3))
```

Here the noise node names a **distribution, not a draw** — the one place in jNO where it means that.
Its shape comes from the state being marched, so `ndim=`/`like=` are *refused* rather than ignored.
Parameters may be **schedules**, callables of the march time, which is what an SDE sampler's `σ_t`
is:

```python
noise=jno.noise.gaussian(std=lambda t: 0.3 * jnp.sqrt(t / (1 - t)))
```

The per-step redraw is the property to rely on. A single draw shared across the march would not be
Brownian motion at all — the increments would be perfectly correlated and the endpoint variance
would come out a factor of the *step count* too large, getting worse as the step count is raised.
Verified against the Itô isometry: with `std=σ` and zero drift the endpoint variance is `σ²T` and
does not move as the step count goes 10 → 40 → 80.

`key=` is **required on the eager path**. A concrete initial state marches outside the solver, where
there is no step key to inherit, and a noise node evaluated without a key returns zeros — so
omitting it would silently give a deterministic ODE labelled as an SDE. Inside a term list the
solver's step key is used and `key=` may be omitted. A `key=` with no `noise=` also raises, since it
would do nothing.

A backward grid works: the increment scales with `√|dt|`, so a decreasing `time=` is a real backward
SDE rather than a NaN.

**Why this matters.** The per-step Gaussian transition is exactly the policy that RL post-training of
flow models optimises — Flow-GRPO's policy is a per-step Gaussian, not a continuous-time density, so
it needs no divergence. Together with `save=True` for the trajectory, that is the ingredient list.

---

**Limitations.** Heun's method, fixed step, explicit — no adaptive control and no error estimate, so
the step count is the accuracy knob: second order for the ODE, strong order 1/2 for the SDE (the
Euler–Maruyama increment sets it). No log-density: that needs the divergence of `v` with respect
to the *state*, which `jno.np.divergence` (defined over coordinate `Variable`s) does not provide —
note this blocks *exact likelihoods*, not the per-step transition density an SDE sampler gives.
Dropout must still be off. The network is handed `ctx.key`, which is the *same* key at every step of
the march (only the SDE increment folds in the step index), so a dropout mask would be identical
across all steps rather than resampled — and on the eager path that key is `None`. Reverse mode
stores every step, so a march
inside a training loss costs its step count in both compute and activation memory —
`core.solve(checkpoint_gradients=True)` trades roughly 30 % compute back for the memory.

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

### Matrix functions — what `Ax = b` cannot express

`logdet`, `trace`, `applyfun` and `diagonal` touch the operator only through its matvec, so they scale
where a factorization cannot, and they are differentiable. They answer questions a linear solve
cannot: the Bayesian **log-evidence** of a FEM precision, an **effective-degrees-of-freedom** count, a
per-DOF **uncertainty map**, and one exact **exponential-integrator step**.

```python
A, _ = jno.fem([ui * vi + ui.x * vi.x + ui.y * vi.y - 1.0 * vi, u(xb, yb) - 0.0]).operator

jno.solve.logdet(A, samples=64)                          # log det A          — log-evidence
jno.solve.trace(A, fun=lambda z: 1 / z, samples=64)      # tr(A⁻¹)            — effective DOFs
jno.solve.trace(A, samples=16, deflate=Z)                # tr A, exact on span Z, sampled off it
jno.solve.diagonal(A, fun=lambda z: 1 / z, samples=256)  # diag(A⁻¹) as a FIELD, plottable on the mesh
jno.solve.applyfun(A, u0, fun=lambda z: jnp.exp(-dt * z))  # exp(-dt·A)·u₀    — one exact step
```

!!! measured "Accuracy on a 198-DOF FEM precision operator (cond 45)"
    | quantity | estimate | exact | rel |
    |---|---|---|---|
    | `logdet` (samples=64) | 168.99 | 167.22 | 1.1e-02 |
    | `trace(1/z)` (samples=64) | 119.65 | 118.20 | 1.2e-02 |
    | `diagonal(1/z)` (samples=256) | — | — | 1.1e-01 (L2 over the field) |
    | `applyfun` exp step | — | — | **1.1e-15** |

    The first three are **stochastic** — Hutchinson probes plus Lanczos quadrature — so a percent or
    so is the expected accuracy, not a defect: variance falls with `samples`, bias with `order`.
    `applyfun` is **deterministic** (a Krylov approximation, no probes) and essentially exact.

    Differentiating works through the estimator: `d(log det cA)/dc` came back **152.198** against the
    closed form `n/c = 152.308`.

!!! danger "`order` must stay below the Krylov dimension — and a pinned FEM operator's is small"
    Lanczos can only build a subspace as large as the number of **distinct** eigenvalues the probe
    sees. A jNO FEM operator has far fewer than it has rows: every Dirichlet-pinned DOF is an identity
    row, so eigenvalue 1.0 carries the pinned count as its multiplicity.

    Measured on 2-D Poisson at mesh 0.25 — n=30, 16 pinned rows, only **15 distinct** eigenvalues —
    the default `order=25` overran that and `logdet` returned `NaN`. It now raises instead, naming the
    cause. The operator above is fine (198 rows, 151 distinct); a coarse mesh with a large boundary
    fraction is not. Lower `order`, or apply the estimator to the free-DOF operator.

    `applyfun` is **not** affected: its `order` is an upper bound, and it stops at the order that has
    actually converged (see below). The stochastic three have no such ladder, so `order` is a real
    request there.

!!! measured "`applyfun` picks its own order"
    `order` is an upper **bound** on the Krylov dimension, not an exact request — the same meaning
    `maxiter` has for every iterative solver here. Running past the dimension a problem supports used
    to degrade catastrophically and silently, because the Lanczos sub-diagonal does not collapse to
    zero as a textbook "happy breakdown" would; it **explodes** (0.27 → 2.2 → … → 184.7), the
    residual being pure round-off whose normalisation gives basis vectors of noise. On the 30-DOF
    operator above, `exp(A)·1` against a true 49.02:

    | `order` | before | now |
    |---|---|---|
    | 15 | 3.35e-15 | 3.26e-15 |
    | 20 | 1.44e-10 | **3.26e-15** |
    | 25 | **5.11e+35** | **3.17e-15** |
    | 29 | **1.85e+74** | **3.17e-15** |

    Note order 20 — this is not only a fix for the catastrophic end, it is *more accurate* wherever
    round-off has begun to contaminate the basis. The rule is the standard a-posteriori one (Saad,
    *SIAM J. Numer. Anal.* **29**(1), 1992, §4): accept the first order whose approximation agrees
    with its predecessor. Every nested approximation comes from the **same** decomposition, so it
    costs small dense eigendecompositions and **no extra matvecs** — measured overhead 0.17 ms at
    n=513 and 0.41 ms at n=8355.

### Eigenproblems at scale

`jno.solve.eigs` / `FEM.eigs` have three paths for a symmetric pencil, chosen by the arguments (a
fourth, `FEM.eigs(contour=...)`, is below; a non-symmetric pencil goes to ARPACK). With none of the iterative
arguments the pencil is reduced **densely** — exact, and right when you want the whole low spectrum of
a small problem, but it materializes the operator (`O(N²)` memory). Passing `precond=` selects
**preconditioned LOBPCG** (Knyazev, *SIAM J. Sci. Comput.* **23**(2), 517–541, 2001), which only applies
`K`/`M` as matvecs and so runs where the dense reduction cannot. Passing `sigma=` targets the `k`
eigenvalues **nearest the shift** — interior modes (a cavity resonance inside a band, a Brillouin-zone
point away from the band edge), which no extremal-end iteration can reach — by shift-invert with a
depth-2 block Krylov space per sweep (Ericsson & Ruhe, *Math. Comp.* **35**, 1980; Golub & Underwood,
*The block Lanczos method*, 1977): `θ = 1/(λ−σ)` makes the near-σ modes dominant with enormous
transformed gaps, so the transformation is its own preconditioner and `precond=` is rejected there. A
wide degenerate cluster at the same distance as the wanted modes — the hundreds of exact zeros of a
curl-curl (Maxwell) operator, with σ between 0 and the first cavity mode — converges too: the restart
keeps at most `k` copies of any one Ritz value, so the cluster cannot crowd out a wanted mode. The inner solves against `K − σM` default to a
host sparse LU **factorized once** (every sweep is then triangular substitutions); `linear=` swaps in a
different inner solver when a factorization is too big. Constrained pencils (Dirichlet pins, periodic
ties) compose: the reduced `K − σM` is assembled sparsely through the same triplet remap the periodic
solve reduction uses. `log=True` (or `log=N`) prints the LOBPCG or shift-invert iterations while they run;
the dense reduction and the non-symmetric ARPACK path have no loop of their own to report.

`K` is the **source-less** `jno.fem` whose bilinear form is the stiffness; `mass=` takes the mass form
as a plain term list, which `eigs` assembles onto the same space for you:

```python
u, v = d.fem_symbols()
xi, yi, _ = d.variable("interior", split=True)
ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)

K = jno.fem([ui.x * vi.x + ui.y * vi.y])                       # stiffness — no source term
lam, X = K.eigs(mass=[ui * vi], k=6)                           # dense;  λ = ω² on a Neumann box
lam, X = K.eigs(mass=[ui * vi], k=6, precond=jno.precond.amg())  # LOBPCG, never densified
lam, X = K.eigs(mass=[ui * vi], k=4, sigma=60.0)               # the 4 modes nearest λ = 60
```

`jno.solve.eigs(...)` is the lower-level form of the same thing and takes two **assembled operators**
rather than a fem and a term list — `jno.solve.eigs(k=6)(K.operator[0], M)`.

**Sweeps warm-start.** `X0=` seeds the LOBPCG block with eigenvector guesses in the full DOF space
(restricted through any constraint elimination for you) — the classic sweep accelerator: a
parameter/frequency/k-point sweep passes each point the previous point's eigenvectors, so the
iteration only tracks the drift instead of re-finding the subspace from random. Fewer columns than
`k` are padded with the seeded random block. `X0=` is rejected on the dense path (it would be
silently ignored) and not yet wired into `sigma=` (the transformation converges from random in a
handful of sweeps anyway):

```python
lam, X = K.eigs(mass=mass, k=6, precond=jno.precond.jacobi())            # first sweep point
lam2, X2 = K2.eigs(mass=mass, k=6, precond=jno.precond.jacobi(), X0=X)   # next point: warm
```

**Leaving a known subspace out.** `deflate=` keeps LOBPCG M-orthogonal to a space -- written as formulas,
an `(n, m)` array or a callable, the values [`jno.precond.coarse`](../methods/solvers.md#coarse-spaces-and-deflation-jnoprecondcoarse)
takes. A free structure's rigid-body modes then skip its zero eigenvalues, and a Neumann problem's
constant its first; with a `Y` that is not an invariant subspace the result is the constrained
(Courant–Fischer) spectrum on its M-orthogonal complement. LOBPCG path only (`precond=`):

```python
lam, X = K.eigs(mass=mass, k=6, precond=jno.precond.jacobi(), deflate=[(1, 0), (0, 1), (-y, x)])
```

The Rayleigh–Ritz runs in the **M-inner product**, so an ordinary FEM form's consistent (non-lumped)
mass matrix is handled directly, and `XᵀMX = I` holds on both paths. Eigenvalues are differentiable on
both — for **simple** eigenvalues; a degenerate cluster makes `∂λ/∂θ` ill-defined either way (use the
trace of the cluster). LOBPCG freezes the converged eigenvector and differentiates the Rayleigh
quotient, which gives that derivative exactly without differentiating through the sweeps, but its
**eigenvectors** carry no gradient where the dense path's do.

`tol`/`maxiter` tune the iterative paths and are **rejected** without `precond=` or `sigma=`, so a
tolerance can never be silently ignored by the dense path. Do not set `tol` near machine precision: on
an ill-conditioned pencil the residual floors well above it (≈`4.4e-8` on a singular all-Neumann
Laplacian with `cond(K) ≈ 2e16`), and a tolerance below that floor burns the budget and
**NaN-poisons** the LOBPCG result — which is the deliberate contract for an exhausted budget, never a
quietly under-converged spectrum. The shift-invert gate measures the **original pencil's** residual of
the `k` returned pairs (a θ-space gate would flatter it), and a shift landing exactly ON an eigenvalue
makes `K − σM` singular — the garbage its factorization produces fails the same gate; perturb σ off
the eigenvalue. A shift-invert call that fails its gate **raises** `ShiftInvertNotConverged` (in
`jno.utils.solver.eigen`, a `RuntimeError`) naming the cause — exhausted budget or singular shift —
rather than returning NaN (also under a plain `jax.grad`); only under `jit`/`vmap`, where nothing can
be raised, is its result NaN-poisoned instead.

A non-symmetric pencil goes to ARPACK (Arnoldi), and every pair it returns is checked against the
pencil: a set that does not satisfy it **raises** `RuntimeError` instead of returning plausible values
that are not eigenvalues (ARPACK's generalized solve without a shift needs a symmetric `M`, which a
one-sided coupling block breaks). See the `eigs` routing note in [FEM limitations](../methods/fem/limitations.md).

#### Band structure — a Bloch tie in the pencil

A Bloch tie is an ordinary `jno.fem` term, `u(A) - exp(-i k·a) u(B)`, and `eigs` takes it. A band
diagram is then a sweep over `k` with the pencil rebuilt at each point:

```python
fem = jno.fem([
    ui.x * vi.x + ui.y * vi.y,                       # stiffness
    u(xl, yl) - numpy.exp(-1j * kx) * u(xr, yr),     # Bloch tie across x
    u(xb, yb) - numpy.exp(-1j * ky) * u(xt, yt),     # ... and across y
])
lam, X = fem.eigs(mass=[eps * ui * vi], k=6)         # λ = ω² at this k-point
```

A tie factor `c ≠ 1` makes the relation **complex** (the Bloch factor `exp(-i k·a)` has `|c| = 1`; it is
`c ≠ 1`, not the modulus, that matters), so the tied `K` is assembled on the fused real-equivalent
`2n` block over `[Re; Im]`. `mass=` is lifted into the same `[[M_r, −M_i], [M_i, M_r]]` layout — a
mass form assembled on its own carries neither the tie nor the complex literal, and an `n × n` mass
against a `2n × 2n` stiffness is not a pencil — the periodic reduction is taken in that space, and
the doubled spectrum the block carries (every complex pair appears twice, as `[Re; Im]` and as its
`i`-multiple `[−Im; Re]`) is thinned back down. The modes come back **complex on the `n`-space**,
which is what a band diagram wants.

Sweeps warm-start across `k` through the same `X0=`: a complex `n`-space guess is expanded back into
both of its real-equivalent partners for you.

#### Every mode in a region — `jno.solve.contour`

`k`-smallest and "nearest `σ`" both name a **count**. A leaky or lossy mode is naturally specified by
a **region** instead — *everything inside this circle* — which is what contour integration answers
(Beyn, *Linear Algebra Appl.* **436**(10), 2012): the spectral projector is a resolvent integral
around the contour, taken by the trapezoid rule on a circle and reduced through an SVD of a random
probing block.

```python
lam, X = fem.eigs(
    mass=[eps * ui * vi],
    contour=jno.solve.contour(centre=10.0, radius=8.0, points=48, probes=12),
)
```

Three things follow from the construction rather than from extra machinery:

* **Differentiable through the eigenVECTORS.** The method is `points` shifted linear solves, one SVD
  and one small dense eigenproblem, all pure JAX — so `jax.grad` reaches the *modes*, not only the
  eigenvalues. A mode-shape objective (radiative Q, mode volume, field overlap) differentiates here;
  on the Arnoldi path it returns NaN by construction.
* **Non-Hermitian, and even nonlinear pencils, are native.** You name a region; whatever is inside
  comes back. A frequency-dependent material needs no auxiliary field and no polynomial
  linearisation — measured on a Lorentz slab, the dispersive problem solved directly at half the
  system size and `3e-14` relative.
* **The shifted solves are independent**, so they `vmap`: `points × probes` matrix-free solves rather
  than one long serial iteration.

`contour=` names a region, so it **refuses** the arguments that only mean something for a count —
`which`, `sigma`, `precond`, `X0` — rather than ignoring them.

`points` sets accuracy; the trapezoid rule on a circle is spectrally accurate for an analytic
integrand, so digits come quickly (`points=48` measured at ~`1e-5` relative on a near-degenerate
Bloch pair, ~`1e-14` on a well-separated 1-D pencil). `probes` is the width of the probing block and
**must exceed the number of eigenvalues inside** — saturation is detected and raises rather than
returning a quietly wrong answer. `rank` defaults to reading the singular-value gap, which is correct
but data-dependent; pass it explicitly when differentiating, and prefer **one more** than the number
of eigenvalues inside: measured on a pencil with 4 inside, rank 3 is wrong, rank 4 is right, rank 5
is right *and* differentiable, and rank 6 still gives the right values but breaks the gradient by
differentiating the SVD through numerically-zero singular values.

### Singular values — `jno.solve.svd`

`eigs` solves the *symmetric* pencil `Kx = λMx`. The two questions that are **not** eigenproblems need
the SVD of a possibly rectangular map, via Golub–Kahan bidiagonalization (Golub & Kahan,
*J. SIAM Numer. Anal. Ser. B* **2**(2), 1965):

```python
U, s, Vt = jno.solve.svd(snapshots, k=6)      # POD basis from a (n_time, n_dofs) trajectory
U, s, Vt = jno.solve.svd(jacobian_op, k=20)   # ill-posedness of a parameter-to-observable map
```

* **POD / reduced-order models** — the singular vectors are the energy-optimal basis and `s` says how
  many modes the trajectory actually needs.
* **Ill-posedness** — the singular spectrum of the parameter-to-observable map says which parameter
  modes are recoverable at all; those below the noise floor are not, whatever the optimizer does.

`A` is touched only through its matvec, so it can be the JVP of a differentiable FEM solve rather than
an assembled matrix, and `s` differentiates back to whatever that matvec closes over.

`depth` (bidiagonalization steps, default `2k+10`) **must exceed `k`** — the Ritz values converge from
below, so at `depth == k` only the largest singular value is meaningful (measured 95 % error on the
rest, against ~1e-15 at `depth = 2k`). Convergence is fast on the *decaying* spectra that make POD and
ill-posedness analysis worth doing, and slow on clustered ones (~3 % error at `depth = 4k` on a tight
cluster) — inspect `s` for a plateau if the spectrum may be flat.

### What runs compiled

A slot-composed solve runs as **one compiled program** where it can, rather than calling the Krylov
iteration from eager Python and paying dispatch on every step. How much that is worth depends on the
device: the eager cost is host-bound and so barely varies between machines, while the compiled cost
is device-bound — the faster the GPU, the larger the ratio. On an RTX 3070 at 13759 DOFs,
`bicgstab + jacobi` 114.1 ms → 18.1 (6.3x), `cg + jacobi` 97.5 → 14.5, `minres + jacobi` 115.2 →
20.2, `gmres + jacobi` 398.4 → 183.2, `fgmres + jacobi` 536.3 → 300.8 (1.8x — jNO's own restart loop
does more real arithmetic, so less of its time was dispatch). On CPU, 1.8–4.2x; on a faster GPU,
`bicgstab + jacobi` reached 16.6x. Same answers throughout. Nothing to switch on; write the
slots as usual, and
write them inline if you like (`fem.solve(linear=jno.solve.cg(), precond=jno.precond.jacobi())`) —
equivalently configured specs share one compilation, so a solve in a loop compiles once.

These combinations stay **eager**, and are correct but not accelerated:

| Slot | Why |
| --- | --- |
| `solve.chebyshev`, `precond.chebyshev` | measures spectrum bounds, then branches on what it measured |
| `precond.amg` **unbuilt**, `precond.ams`, `precond.form` | assembles an auxiliary operator host-side (scipy / pyamg) |
| `precond.jaxamg`, `solve.amg` | AmgX builds its hierarchy from the matrix values; unverified under a tracer |
| `solve.lu`, `solve.dense`, `solve.amg` | one direct call — no per-iteration dispatch to remove |
| a bare callable in either slot | jNO knows nothing about it, so it makes no assumption |
| a multi-device (`shard=`) solve | already compiles itself, with the operator partitioned |

### First-run compilation cost

Compiling is not free the first time. Building a 13.8k-DOF 2-D Poisson problem issues ~209 XLA
compilations totalling ~3.7 s — assembly evaluates reference-element expressions whose every distinct
operation and shape is its own small program. The cost is paid **once per distinct mesh shape**, and
it is cached within a process: rebuilding the same problem costs ~320 ms, and rebuilding with freshly
constructed term objects costs the same (the cache is keyed on shapes, not on object identity). A
*different* mesh pays it again, so a remeshing loop (`fem.adapt`, a refinement study) pays it per
iteration.

Across **separate processes** — running a script twice, a test suite, CI — nothing is reused by
default. JAX can persist compilations to disk, which takes the same build from 4757 ms to 1143 ms
(measured, 214 entries, 932 KB):

```python
import jax
jax.config.update("jax_compilation_cache_dir", "~/.cache/jax")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)  # REQUIRED here
```

The second line is not optional for this workload: the default threshold is 1.0 s and every one of
these compilations is far below it, so with the cache directory alone nothing is ever written. jNO
does not set either of these for you — a library should not start writing to a user's disk uninvited.

### When AMG is worth it

`jno.precond.amg` has the best asymptotics on offer: Jacobi's iteration count grows as `√n` (79 → 166
→ 288 at n = 3k → 12k → 47k on a 2-D Poisson), AMG's is `O(1)`. **Build the hierarchy once and reuse
it** — an unbuilt spec re-runs pyamg's host-side setup on every solve, and stays off the compiled path
because that setup cannot be traced:

```python
M = jno.precond.amg().build(fem.operator[0])       # or jno.precond.amg(reuse=True)
u = fem.solve(linear=jno.solve.cg(tol=1e-10), precond=M)
```

Per solve, against `cg + jacobi` at the same tolerance — the advantage grows with the problem, which
is the `√n`-vs-`O(1)` law showing up directly:

| DOFs | cg + jacobi | cg + amg (built) | | setup | break-even |
| --- | --- | --- | --- | --- | --- |
| 3,013 | 6.4 ms | 4.4 ms | 1.5x | 135 ms | 66 solves |
| 18,289 | 13.6 ms | 6.6 ms | 2.1x | 317 ms | 45 solves |
| 46,677 | 31.5 ms | 10.0 ms | 3.2x | 303 ms | 14 solves |
| 95,061 | 80.3 ms | 16.4 ms | **4.9x** | 419 ms | **7 solves** |

So AMG is for **repeated solves against the same operator** — a transient run, a parameter sweep, a
Newton loop — where the setup amortises. For a single one-shot solve below ~100k DOFs, Jacobi still
wins on wall clock: you would pay 419 ms of setup to save 64 ms. This is why AMG is not the default;
the right choice depends on how many times you solve, which only you know.

### Large systems on a GPU

Past a few hundred thousand DOFs, what stops a GPU solve is rarely the matrix. Three things bite
first, and only the third is about size at all.

**Assembly runs on the host, automatically.** jNO's element loop allocates temporaries far larger
than the matrix it produces, so assembling on the device runs out of memory at roughly a third of the
size the finished operator would happily occupy. `jno.fem(...)` therefore builds on the CPU whenever
a GPU is the default backend, and the solve moves the operator across:

```python
fem = jno.fem([...])                     # assembled on the host, whatever the default backend
u = fem.solve(linear=jno.solve.fgmres(), precond=M)   # solved on the GPU
```

Nothing is given up for this. `jax.device_put` across backends is traceable and `jax.grad`
differentiates through it, so topology optimisation, neural coefficients and trainable coordinates
all still work across the split. Measured on a 9,970-DOF Poisson, assembly now costs **8 bytes** of
device memory — flat from n=242 to n=3,797 — against 104 MB before. Budget roughly **6 GB of host RAM
per million DOFs**; host memory, not the card, becomes the binding constraint.

It is not slower for a one-shot build, either — the host wins on every first call, because it also
compiles faster:

| | assemble on host | on device |
| --- | --- | --- |
| Poisson, 43k DOFs | **4.02 s** | 4.98 s |
| mixed N1E x Lagrange, 43k DOFs | **9.28 s** | 11.00 s |

The device does win on *repeated* assembly of a heavy form once compilation has amortised (5.60 s on
the host against 3.69 s on the device, mixed N1E at 43k DOFs), which matters in a Newton or
optimisation loop that reassembles many times. There is no jNO argument for this — `jax.default_device`
is JAX's own way of saying where work goes, and an explicit one wins:

```python
with jax.default_device(jax.devices("gpu")[0]):
    fem = jno.fem([...])                 # assemble on the device instead
```

**Set the async allocator.** XLA's default BFC allocator fragments and will refuse an allocation
about a gigabyte below the card's actual free memory — on a GPU shared with a desktop this is the
difference between running and not:

```
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
```

A 2.70 GB operator that BFC rejected ran without complaint under `cuda_async`.

**Sizing.** A BCOO operator costs **16 bytes per nonzero** in `float64` (an 8-byte value plus two
`int32` indices), and peak device memory during a solve is about **1.3x** that, the extra being SpMV
scratch. Measured on an RTX 3070 (7.81 GiB usable, ~3 GB held by a desktop), on the fused real
`2n` block of a complex mixed N1E x Lagrange system at ~50 nonzeros per row:

| DOFs | nonzeros | operator | peak | SpMV | effective |
| --- | --- | --- | --- | --- | --- |
| 1,215,312 | 60.3 M | 0.90 GB | 1.24 GB | 7.9 ms | 114 GB/s |
| 2,216,184 | 113.3 M | 1.69 GB | 2.22 GB | 15.0 ms | 113 GB/s |

Bandwidth holds flat across sizes, so a Krylov solve costs about *iterations x SpMV*: budget from the
iteration count, not from the DOF count.

**`float32` is not a lever.** The same 60.3 M-nonzero operator takes **8.05 ms in `float64` and
9.09 ms in `float32`** — half the value bytes, and slightly slower. Indices stay `int32` either way
and the gather of `x` dominates, so halving precision buys about a quarter of the memory and none of
the time. Reach for a coarser mesh or a better preconditioner instead.

**High-order quadrilaterals and hexahedra need no matrix at all.** A Q8 hexahedral operator stores 256 entries
per DOF; `jno.fem([...], matrix_free=True)` stores none. A linear form's operator is linearised once and applied
through the cells by sum factorisation (`O(k^(d+1))` per cell), `fem.operator` is `(A, b)` with `A` a matvec
(`A @ v`, `A.T`, `A.diag()`), and any Krylov slot solves it; a direct solver or a matrix-based preconditioner has
nothing to factor and raises. A nonlinear form is solved by Newton-Krylov, the tangent applied as a JVP of the residual and preconditioned by its sum-factorised diagonal, never assembled (Q8, 530k DOFs: 2.8 s, where the assembled tangent does not fit the card). On a time domain (`u.t`, `u.tt`) every time scheme marches it; with the diagonal GLL
mass `jno.solve.erk()` takes one stiffness apply per stage (a 2.1M-DOF Q8 wave: 52 ms an RK4 step in float64). `quadrature="gll"` puts the quadrature at the element's own nodes, which makes the mass matrix diagonal. Measured at 2.1M DOFs (Q8, float64, RTX 3070): 6.4 s to build, 11 ms per apply,
0.7 GB on the card, a Jacobi-CG solve in 1.2 s. See [Spectral methods](../methods/spectral.md#spectral-elements-in-jnofem).

**Preconditioners** (`jno.precond`, for the iterative solvers):

| Kind | `jno.precond` |
| --- | --- |
| **Diagonal / polynomial** | `jacobi`, `chebyshev` |
| **Spectral** | `spectral` (for `jno.spectral`: the Fourier-mode block inverse, else fast diagonalisation of the separable part — exact for constant coefficients, 1–3 GMRES iterations) |
| **Between `jacobi` and multigrid** | `nystrom` (randomized low-rank, SPD); `fsai` (factored sparse approximate inverse, SPD — applied as two sparse products, numeric setup in JAX; see [FSAI](../methods/solvers.md#fsai-jnoprecondfsai)) |
| **Multigrid** | `amg` (algebraic, pyamg), `jaxamg` (GPU AmgX), `gmg` (geometric — a structured-grid V-cycle), `ams` (H(curl) auxiliary-space Maxwell), `hypre` (AMS / BoomerAMG via PETSc) |
| **Domain decomposition** | `schwarz` (overlapping Schwarz on a METIS partition, two-level by default; needs the `[metis]` extra — see [Overlapping Schwarz](../methods/solvers.md#overlapping-schwarz-jnoprecondschwarz)) |
| **Coarse spaces / deflation** | `coarse(space, parts=)` — the correction `Z (ZᵀAZ)⁻¹ Zᵀ` on a subspace written as formulas, a dense or sparse array or a callable, combined with `>>` (`Q >> M >> Q` BNN, `M >> Q` A-DEF2); see [Coarse spaces](../methods/solvers.md#coarse-spaces-and-deflation-jnoprecondcoarse). Computed spaces live in `jno.space` (`eigvecs(k)`, `geneo(tau=, nev=)` per Schwarz subdomain; `reuse=k` on the spec holding it recomputes it as the operator moves) |
| **Incomplete factorization** | `ilu` (SuperLU `spilu`, complex-capable) |
| **Block / saddle point** | `block_diag` / `triangular` (block / Schur), `saddle`, `lsc`, `pcd` |
| **Composition** | `M1 + M2`, `M1 @ M2`, `M1 >> M2` (multiplicative: `M2` on the residual `M1` left); `form` (weak-form auxiliary operator), `inner` (any solver as `M⁻¹`), `real_equivalent` (a complex system through its real block); `reuse=True` / `reuse=k` on any of them keeps its setup across solves |
| **Precision** | `float32=True` on every constructor — built and applied in single precision while the solve stays in double; see [Single precision](../methods/solvers.md#single-precision-inside-a-double-solve-float32true) |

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
