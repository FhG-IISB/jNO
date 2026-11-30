# Single precision, FSAI, coarse spaces and Schwarz

## Single precision inside a double solve — `float32=True`

Every `jno.precond` constructor takes `float32=False`. With `True`, the preconditioner is built against a
single-precision copy of the operator and applied in single precision, while the Krylov solve — its
residual, its dot products and its convergence test — stays in double. The answer meets the same
tolerance; only the preconditioner's arithmetic is cheaper.

```python
fem.solve(linear=jno.solve.cg(tol=1e-8), precond=jno.precond.amg(float32=True))
```

A single-precision preconditioner is only approximately symmetric, and standard preconditioned CG
relies on exact symmetry: it lost conjugacy and stopped at a *true* residual of 6e-6 against a requested
1e-8 (float32 FSAI, 3-D elasticity), silently. `jno.solve.cg` therefore switches to **flexible CG**
(Notay, SIAM J. Sci. Comput. 22(4), 2000) whenever the preconditioner is `float32` (or non-symmetric),
which keeps the requested accuracy.

!!! measured "CG to 1e-8, preconditioner in float32 vs float64 (RTX 3070)"
    Measured on 3-D P1 (303k), P2 (142k) and elasticity (206k) operators:

    - `amg`: 1.49×, 1.55×, 1.2–1.3×
    - `chebyshev`: 1.8–3.0×
    - `fsai`: 1.1–1.2×
    - `jacobi`: 1.0× — a single scale, nothing to save

    The gain is memory bandwidth: it is largest where the preconditioner dominates the iteration.
    One device, one precision pair — measure on yours.

## FSAI — `jno.precond.fsai()`

A factored sparse approximate inverse for **SPD** operators: `M⁻¹ = GᵀG ≈ A⁻¹`, with `G` lower
triangular on the pattern of `tril(A)` (or `tril(A²)` with `power=2`) and each row a small independent
dense solve (Kolotilina & Yeremin, SIAM J. Matrix Anal. Appl. 14(1), 1993). Applying it is two sparse
products — no triangular solves and no sequential sweep, unlike ILU — so it runs well on a GPU.

The pattern is computed once on the host; the numeric factor follows the operator's current values
inside a compiled solve, a Newton loop or a march. A non-symmetric operator is refused, and a changed
sparsity pattern poisons the factor with NaN rather than applying a stale one.

!!! measured "CG to 1e-8, RTX 3070, float64"
    | | 3-D P1, 303k | 3-D P2, 142k | 3-D elasticity, 206k |
    |---|---|---|---|
    | `jacobi` | 216 its / 76 ms | 197 its / 58 ms | 778 its / 588 ms |
    | `fsai` | 89 its / 58 ms | 82 its / 39 ms | 325 its / 387 ms |
    | `amg` | 48 ms | 52 ms | |

    The setup costs about one to two solves (101, 115, 530 ms there), so FSAI pays when the factor is
    **reused**: a constant-operator march, `reuse=True` across solves, several right-hand sides.
    `power=2` grows the setup steeply (7.1 s on the P2 case, for 32 iterations) — start with `power=1`.

## Coarse spaces and deflation — `jno.precond.coarse()`

A preconditioner like Jacobi or a Schwarz smoother acts locally, so the few modes that vary slowly across
the whole problem are the ones it leaves: one per stiff inclusion in a high-contrast material, the
rigid-body motions of an elastic body, the constant on each subdomain. A **coarse space** `Z` names them,
and `coarse(Z)` is the operator `Q r = Z (ZᵀAZ)⁻¹ Zᵀ r` that solves the problem exactly on `span Z`.

The space is a **value**, written once and evaluated on whatever problem the solve runs on:

| `space` | what it is |
|---|---|
| `[1]`, `[1, x, y]` | formulas in the domain's coordinates, one per column (`x, y` from `d.variable(...)`) |
| `[(1, 0), (0, 1), (-y, x)]` | a tuple per vector field: here the 2-D rigid-body modes |
| `{p: [1]}` | on a problem with several fields, the field it lives on (zeros elsewhere) |
| an `(n, k)` array | vectors on the system being solved (the reduced one, if a tie reduces it) |
| a sparse `(n, k)` matrix | `scipy.sparse` or a JAX `BCOO`: vectors that live on parts of the domain (GenEO's per-subdomain eigenvectors), stored by their nonzeros. Columns with the same nonzero rows form a group; groups may overlap |
| `ctx -> (n, k)` | computed once, when the solve sets up (`ctx.fem`, `ctx.n`, `ctx.A`) |
| `jno.space.eigvecs(k)` | the `k` lowest eigenvectors of the operator, by LOBPCG at setup -- the classical deflation space, worth it when the operator is reused |
| `jno.space.geneo(tau=0.2)` | GenEO: per Schwarz subdomain, the eigenvectors of a local generalized eigenproblem below `tau`, from the subdomain's own cells (needs `parts=schwarz(coarse=False)`) |

`parts=` splits every vector over subdomains: a whole number (METIS parts), a list of region names, or a
`schwarz(coarse=False)` spec, whose subdomains it then shares. `coarse` combines with another
preconditioner `M` through the spec algebra (Tang, Nabben, Vuik & Erlangga, *J. Sci. Comput.* 39, 2009):

| written | name | symmetric | Krylov method |
|---|---|---|---|
| `Q >> M >> Q` | BNN | yes | `cg` |
| `Q + M` | additive coarse | yes | `cg` |
| `M >> Q` | A-DEF2 (deflation) | no | `gmres` / `fgmres` |
| `Q >> M` | A-DEF1 | no | `gmres` / `fgmres` |

A non-symmetric combination under `cg` runs flexible CG, which handles a slight asymmetry but not
A-DEF's: on a high-contrast problem `amg() >> Q` took 364 flexible-CG iterations, 138 with `fgmres`, and
BNN took 150 under plain `cg`.

```python
R = jno.shape.rect
d = (
    R(0.20, 0.20, 0.30, 0.30).name("inc1").attach(k=1e6)
  + R(0.60, 0.50, 0.70, 0.60).name("inc2").attach(k=1e6)
  + R(0.40, 0.75, 0.50, 0.85).name("inc3").attach(k=1e6)
  + R(0.00, 0.00, 1.00, 1.00).name("matrix").attach(k=1.0)
).sized(0.02).domain()
...
Q = jno.precond.coarse([1], parts=["inc1", "inc2", "inc3"])     # one vector per inclusion
fem.solve(linear=jno.solve.fgmres(), precond=jno.precond.jacobi() >> Q)
```

With Jacobi alone the CG iterations follow the contrast (226 at 1e2, 382 at 1e6); with one vector per
inclusion they barely move (160, 192). Smoothed-aggregation AMG already resolves these modes on this
problem, so there deflation adds nothing; the coarse space pays where the preconditioner is local.

For elasticity the coarse space is the rigid-body modes, on the Schwarz subdomains:

```python
S = jno.precond.schwarz(parts=64, coarse=False)
Q = jno.precond.coarse([(1, 0), (0, 1), (-y, x)], parts=S)
fem.solve(linear=jno.solve.cg(), precond=Q >> S >> Q)
```

Rigid-body modes stop the growth with the number of subdomains, but a stiffness jump that cuts through
the subdomains still costs: a subdomain holding a stiff and a soft layer has more nearly free motions
than the three rigid ones. **GenEO** (Spillane, Dolean, Hauret, Nataf, Pechstein & Scheichl, *Numer.
Math.* 126, 2014) finds them.

For each overlapping subdomain it solves `A_i^N v = λ D_i A_ii D_i v`, where `A_i^N` is the operator
assembled over the subdomain's own cells (natural conditions where it is cut) and `D_i` the partition of
unity, and keeps the eigenvectors with `λ < tau` as coarse vectors:

```python
S = jno.precond.schwarz(parts=64, coarse=False)
Q = jno.precond.coarse(jno.space.geneo(), parts=S)       # or jno.precond.schwarz(parts=64, coarse=jno.space.geneo())
fem.solve(linear=jno.solve.cg(), precond=Q >> S >> Q)
```

On a layered block with stiffness contrast 10⁴ it takes 26, 38 and 40 CG iterations at 4, 16 and 64
subdomains, about the same as the homogeneous block (23, 39, 36), where the rigid modes take 73,
136 and 110. The local eigenproblems are dense and batched over the subdomains on the device.

It needs a real, symmetric positive definite problem on native FEM of any element (a Morley plate with
rigidity contrast 10⁴ goes from 238 iterations at one level to 37 over 64 subdomains), or else a
symmetric diagonally dominant operator (FDM diffusion, say), whose edges stand in for the cells and which
measures the same on a layered problem.

On a system reduced by periodic ties, slip or hanging nodes each cell's matrix is carried over as `Pᵀ K_e
P`, and on a march the cells combine as the step operator does (`M + θΔt A`; a mass that changes, or a
Bloch phase, raises). A short step needs less of it: on layered diffusion at contrast 10⁴ it keeps 54
vectors at a long step, where it halves the iterations, 5 at `Δt = 10⁻³`, where the local solves are
already enough, and none at `Δt = 10⁻⁷`.

In 3-D the iterations hold too, with a larger space. On a layered P1 block at contrast 10⁴, from 7,344 to
42,192 unknowns and 16 to 128 subdomains, it takes 43 to 51 iterations where the rigid modes take 101 to
158, keeping up to 16 % of the unknowns as coarse vectors.

It matters less as subdomains shrink below the layers: at 512 subdomains on 42,192 unknowns the rigid
modes take 57. The eigenproblems are dense, so they run in chunks that fit the device; when the coarse
matrix is what runs out of memory, cap it with `nev=` (`nev=24` at 256 subdomains: 66 iterations).

By default the space is computed once, when the solve sets up; `ZᵀAZ` and the local solves still follow the
operator. When the stiffness pattern itself moves -- a damage band opening, a design changing, a material
yielding -- give the spec that holds it `reuse=k`:

```python
Q = jno.precond.coarse(jno.space.geneo(), parts=S, reuse=1)   # or jno.precond.schwarz(coarse=jno.space.geneo(), reuse=1)
fem.solve(nonlinear=jno.solve.newton(), linear=jno.solve.cg(), precond=Q >> S >> Q)
```

`reuse=1` recomputes the space at every solve and, inside `jno.solve.newton()`,
`jno.solve.staggered(direct=True)` or a nonlinear march's Newton steps, at every linearization, from the
tangent and the iterate it was assembled at (a staggered block step leaves the other fields out).
`reuse=k` recomputes it every k-th solve; inside one compiled loop, which cannot count solves, it raises.

Such a space has a fixed number of columns per subdomain -- `nev`, by default twice what the setup's
operator needs -- and masks the ones above `tau`, so only its values change and the recompute runs inside
the compiled loop; a subdomain that uses all its columns is logged. It pays only when a piece of the body
comes loose.

On a plate pulled by a load with a free top and a prescribed damage band across it (stiffness 10⁻⁶ in the
band), the intact plate's space took 54 iterations where the recomputed one took 40 (64 subdomains; 68
with rigid modes).

On the phase-field notched plate, held by displacements at both ends, the space of the first step lost
nothing: 1375 iterations over the 44 block solves of the load path against 1374 recomputed, and 4444 at
one level. Recomputing is one batch of local eigenproblems per linearization, so measure before paying
for it.

!!! warning "A kernel is not a slow mode"
    A vector the operator maps to zero (the constant of a pure-Neumann problem) makes `ZᵀAZ` singular, and
    `coarse` refuses it: that problem is singular, and the fix is a gauge term in the problem (pin a value,
    a mean-value constraint), not a preconditioner. A vector that vanishes (a part made only of eliminated
    Dirichlet rows) is dropped and logged.

The space, the partition and the entry tables are set up once on the host; `ZᵀAZ` and its inverse follow
the operator's values on every solve, inside a compiled solve, a Newton loop or a march. The tables are
built on every entry the problem's assembly emits, so a spec set up on one operator also serves another
of the same problem whose coefficients do not cancel where the first one's did (a uniform design, then a
graded one).

A global space (`parts=None`) needs only products with the operator, so it also works matrix-free; a
partitioned one needs the assembled matrix. Formulas need nodal Lagrange fields (a Hermite, Morley,
Argyris or edge-element field raises: give an array). The coarse matrix `ZᵀAZ` has one row per kept
direction (at most `parts × k`). Up to 1,000 directions it is dense and factored by a symmetric
eigendecomposition when it is Hermitian, an SVD otherwise (GenEO's: a Cholesky on its kept directions).

Above that, a real symmetric one split over several parts is stored by its nonzero blocks (parts that
meet through the operator) and factored by a sparse block Cholesky over the parts' graph, in a
nested-dissection order, each separator eliminated as one dense supernode. There a direction `ZᵀAZ` does
not see raises even when it only repeats other parts' vectors, which the dense path would drop.

Tutorial: [Coarse spaces for Schwarz (layered elasticity)](../../tutorials/meshes-solvers/coarse-spaces-layered-elasticity.md)
-- rigid-body modes against one-level Schwarz over 4 to 64 subdomains, the gap a stiffness jump leaves, and GenEO.

## Overlapping Schwarz — `jno.precond.schwarz()`

Domain decomposition as a **preconditioner**, built from the assembled operator alone: no mesh, no
physics, so any FEM or FDM system qualifies. (This is not the multi-method coupling of
[Domain decomposition](../domain-decomposition.md), which couples *different solvers* on different regions.)

1. **Partition.** METIS splits the operator's graph into `parts` compact pieces with a minimal cut
   (default: one per ~256 unknowns). Unknowns with no neighbours — eliminated Dirichlet rows — are left
   out and solved by their diagonal.
2. **Overlap.** Each piece grows by `overlap` layers of graph neighbours (default 1).
3. **Local solves.** Each subdomain's matrix is `A` restricted to its unknowns (a zero-Dirichlet problem on
   its grown boundary). All of them are solved exactly and together, as one batched product with their
   inverses. The results are added back, summing where subdomains overlap.
4. **Coarse correction** (`coarse=True`, the default). One small global problem with a few unknowns per
   subdomain carries information across the whole domain in one step. Without it, the iteration count
   grows with the number of parts; with it, it stays flat. It is a [coarse space](#coarse-spaces-and-deflation-jnoprecondcoarse)
   on the subdomains, applied as `Q >> S >> Q`: one constant per part by default, or any space you write.

```python
fem.solve(linear=jno.solve.cg(tol=1e-8), precond=jno.precond.schwarz())
fem.solve(linear=jno.solve.cg(tol=1e-8), precond=jno.precond.schwarz(coarse=[(1, 0), (0, 1), (-y, x)]))  # elasticity
fem.solve(linear=jno.solve.cg(tol=1e-8), precond=jno.precond.schwarz(), shard=4)          # 4 devices
```

On `jno.fdm` it composes the same way, on the operator FDM assembles for the slots
([FDM solver slots](../fdm.md#solver-slots-linear-and-precond)), including inside a `jno.core` training step
and for vector unknowns with a rigid-body coarse space:

```python
jno.fdm([...]).solve(linear=jno.solve.cg(), precond=jno.precond.schwarz())
```

| Argument | Meaning |
|---|---|
| `parts` | number of subdomains; default ~256 unknowns each, rounded up to a multiple of the device count |
| `overlap` | layers of neighbours each subdomain grows by |
| `coarse` | `True` one constant per subdomain (Nicolaides 1987, the default); `False` one level; or a [space](#coarse-spaces-and-deflation-jnoprecondcoarse) split over the subdomains -- formulas such as the rigid-body modes `[(1, 0), (0, 1), (-y, x)]`, which elasticity needs, an `(n, k)` array, or a callable |
| `restricted` | RAS (Cai & Sarkis 1999): usually fewer iterations but **non-symmetric** — `cg` then runs flexible CG |
| `float32` | [single-precision application](#single-precision-inside-a-double-solve-float32true) |

!!! note "On the CPU, set `OMP_NUM_THREADS=1` for this setup"
    In jNO's pixi environment the batched factorizations of a Schwarz or GenEO setup run far slower on the CPU with
    OpenBLAS's default threads. The cause and the cost of the setting are in
    [Troubleshooting](../../reference/troubleshooting.md#schwarz-or-geneo-setup-is-very-slow-on-the-cpu).

!!! measured "CG to 1e-8, two-level, RTX 3070 — iterations at 64 / 256 parts"
    | Problem | Iterations | Solve |
    |---|---|---|
    | 2-D Poisson, 11.8k | 50 / 43 | 32 / 24 ms |
    | 2-D cantilever, rigid-body coarse space | 57 / 41 | 44 / 55 ms |
    | 3-D Poisson, 18.9k | 37 / 34 | 130 / 63 ms |

    On the cantilever the coarse space decides the scaling: at 16 / 64 / 256 parts, one constant per part
    needs 154 / 207 / 256 iterations, the rigid-body modes 103 / 90 / 56.

    On **one** GPU it is slower than `amg` (2-D Poisson 11.8k, 256 parts: 43 its / 24 ms against `amg`'s
    12 its / 3.6 ms). Its value is placement across devices.

**Several devices** (`fem.solve(shard=…)`, a concrete or a traced operator): the subdomains are split
into one block per device. Each device builds, inverts and applies only its own, and their contributions
are combined by an all-reduce of an n-vector (three per application in the two-level form). The coarse
matrix and the vectors stay replicated. Two limits:

- The numeric setup gathers the operator's pattern and values onto every device, once per
  factorisation (O(nnz) there, transiently). The O(parts · m²) local matrices are what gets split.
- Verified on simulated CPU devices (per-device block counts in the compiled program, the all-reduce,
  answers and a gradient through the traced route on 1, 2 and 4 devices). **Not timed on multi-GPU
  hardware.**

**Scope.** Schwarz suits elliptic, positive-definite systems: diffusion, elasticity, implicit time steps.
Indefinite problems (Helmholtz, a saddle point taken as a whole) are outside what it handles robustly.
It needs x64 and an assembled operator, and METIS: `pip install "jax-numerical-operators[fem]"` (or
`[fdm]`, or `[metis]`).

References: Toselli & Widlund, *Domain Decomposition Methods*, Springer 2005; Karypis & Kumar, SIAM J.
Sci. Comput. 20(1), 1998 (METIS); Vaněk, Mandel & Brezina, Computing 56, 1996 (rigid-body near-null
space).
