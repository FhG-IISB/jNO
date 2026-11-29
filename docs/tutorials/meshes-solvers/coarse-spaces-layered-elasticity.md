# Coarse spaces for Schwarz: layered elasticity

<span class="tutorial-tag">FEM</span> [:material-download: `coarse_spaces_layered_elasticity.py`](coarse_spaces_layered_elasticity.py){ .tutorial-download download="coarse_spaces_layered_elasticity.py" }

Overlapping Schwarz solves the problem on many small subdomains at once. Information travels one
subdomain per iteration, so the CG iteration count grows with the number of subdomains. A **coarse space**
fixes this. It names the few slowly varying modes that the local solves cannot reach, and solves for them
globally at every iteration. This tutorial builds the coarse space for elasticity from its rigid-body
modes. It then shows the one case they do not cover, a stiffness jump that cuts through the subdomains, and
the coarse space that does: GenEO.

The problem is plane-strain elasticity on a $4\times1$ block, clamped on the left and loaded by its own
weight. It is made of four layers whose stiffness alternates between $E=10^4$ and $E=10^4/c$. A contrast
$c=1$ is a homogeneous block.

![The layered block at contrast 10^4, 64 subdomains. Three panels one above the other, one per preconditioner (one-level Schwarz, rigid-body coarse space, GenEO coarse space), show the CG error |u_k - u| over the block on one logarithmic colour scale while k grows. The one-level error stays large over the whole block for hundreds of iterations. With rigid-body modes it fades slowly and lingers in the soft layers. With GenEO it is gone after a few dozen iterations.](coarse_spaces_layered_elasticity.gif)

*The CG error $|u_k-u|$ over the block, for the three preconditioners at the same iteration $k$, on one logarithmic scale (relative to the largest displacement of the solution). Layers are marked on the right (stiff and soft), the faint lines are the 64 subdomains, the left edge is the clamp. Each panel names its iteration count and the energy norm of its error relative to the starting one; a preconditioner that has reached the tolerance is marked converged. Contrast $10^4$, 64 subdomains.*

The still below shows the problem itself, so that the picture above has something to refer to.

![The 4 by 1 block sagging under its own weight, clamped at the left edge (hatched). Stiff layers are drawn blue-grey, soft layers orange, the thin outlines are the 64 subdomains and the dashed rectangle is the undeformed block.](coarse_spaces_layered_elasticity.png)

*The solution at contrast $10^4$: the block sags under its own weight, displacement magnified four times. The subdomain outlines (METIS) ignore the layers: most subdomains hold both materials.*

## One value for the rigid-body modes

The coarse space is a **value**. Here it is the three rigid-body modes, written as formulas in the domain's
coordinates. `parts=S` cuts them to the subdomains of the Schwarz preconditioner `S`, which gives three
vectors per subdomain. `Q >> S >> Q` is the balancing Neumann–Neumann combination: coarse solve, local
solves, coarse solve. It is symmetric, so plain CG applies (`cg_iterations` runs it and checks the answer against the sparse-direct one):

```python
rigid = [(1, 0), (0, 1), (-y, x)]  # the 2-D rigid-body modes: two translations, one rotation
for p in PARTS:
    S = jno.precond.schwarz(parts=p, coarse=False)  # one level: local solves on p METIS subdomains
    Q = jno.precond.coarse(rigid, parts=S)  # the same vectors, cut to S's subdomains
    its[contrast, "rigid", p] = cg_iterations(fem, Q >> S >> Q, ref)  # balancing Neumann-Neumann
```

The same `rigid` works for any number of subdomains, any mesh and either material, because it is
evaluated on the problem when the solve sets up. Rows eliminated by the clamp get zeros, and a vector
that vanishes entirely is dropped and logged.

## What to notice

- **One level grows; two levels don't.** For the homogeneous block, one-level Schwarz takes 55, 109
  and 170 iterations at 4, 16 and 64 subdomains. With the rigid-body modes it takes 46, 56 and 45.
- **The contrast leaves a gap that rigid modes cannot close.** At $c=10^4$ the rigid modes still stop
  the growth (73, 136 and 110, against 80, 199 and 291 for one level), but each count stays two
  to three times the homogeneous one. A subdomain that straddles a soft layer has more nearly free
  motions than the three rigid ones: the stiff part can slide on the soft part. Those motions are the
  slow modes left over.
- **GenEO closes the gap.** `jno.space.geneo()` (Spillane et al., *Numer. Math.* 126, 2014) finds those
  motions per subdomain. It solves a local eigenproblem between the subdomain's own operator, assembled
  over its cells with free edges where it is cut, and its block of the global operator, and keeps the
  eigenvectors below `tau = 0.2`. It needs the Schwarz spec it is combined with, so it gets the same
  subdomains:

  ```python
  G = jno.precond.coarse(jno.space.geneo(), parts=S)  # computed from S's subdomains by local eigenproblems
  its[contrast, "geneo", p] = cg_iterations(fem, G >> S >> G, ref)
  ```

  It takes 26, 38 and 40 iterations at contrast $10^4$, against 23, 39 and 36 for the homogeneous block.
  The contrast no longer costs anything. In a homogeneous subdomain it keeps little more than the three
  rigid modes; in one that straddles a soft layer it keeps the sliding motions too.
- **Every solve is checked.** Each one is compared with the sparse-direct `lu` answer. The counts above are from a CPU run; on a GPU they can differ by a few iterations, because the order of floating-point sums changes.

## Result

The animation shows the three runs at contrast $10^4$ and 64 subdomains. One-level Schwarz leaves a smooth
error over the whole block for hundreds of iterations, because information crosses one subdomain per
iteration. The rigid-body modes remove that smooth part, but at the iterations where it is gone the error
that is left sits in the soft layers, the sliding motions the three rigid modes cannot represent. GenEO has
no such leftover: its error is below the plotted range after a few dozen iterations. Across the subdomain
counts the picture is the table. Without a coarse space the iterations grow steadily with the number of
subdomains. The rigid-body modes flatten that growth for both materials, but the high-contrast counts stay
well above the homogeneous ones. With GenEO the two materials land on the same counts:

| CG iterations to $10^{-8}$ | contrast 1: 4 / 16 / 64 parts | contrast $10^4$: 4 / 16 / 64 parts |
|---|---|---|
| one level | 55 / 109 / 170 | 80 / 199 / 291 |
| rigid-body modes | 46 / 56 / 45 | 73 / 136 / 110 |
| GenEO | 23 / 39 / 36 | 26 / 38 / 40 |

The problem has 4,068 DOFs. GenEO's vectors are built from local eigenproblems, so a subdomain that
straddles a soft layer contributes the sliding motion that a translation or a rotation cannot represent.

The animation follows the CG iterates $u_k$ from a zero start. `jno.solve.cg` returns only the final answer,
so the figure code after the listing repeats the same preconditioned CG step by step, with the preconditioner
that jNO builds for the solve, and checks that it takes the same number of iterations (give or take the last
step of the stopping test).

See [Coarse spaces and deflation](../../methods/solvers/coarse-and-schwarz.md#coarse-spaces-and-deflation-jnoprecondcoarse) for
every form a space can take and every way to combine `coarse` with another preconditioner.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/meshes-solvers/coarse_spaces_layered_elasticity.py:code"
    ```
