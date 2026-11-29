# Coarse spaces for Schwarz: layered elasticity

<span class="tutorial-tag">FEM</span> [:material-download: `coarse_spaces_layered_elasticity.py`](coarse_spaces_layered_elasticity.py){ .tutorial-download download="coarse_spaces_layered_elasticity.py" }

Overlapping Schwarz solves a problem on many small subdomains at once, but information travels only one subdomain
per iteration, so the iteration count grows with the number of subdomains. A **coarse space** names the few slowly
varying modes the local solves cannot reach and solves for them globally. For elasticity these are the rigid-body
modes, except when a stiffness jump cuts through the subdomains; then GenEO finds the rest.

![The layered block at contrast 10^4, 64 subdomains. Three panels one above the other, one per preconditioner (one-level Schwarz, rigid-body coarse space, GenEO coarse space), show the CG error |u_k - u| over the block on one logarithmic colour scale while k grows. The one-level error stays large over the whole block for hundreds of iterations. With rigid-body modes it fades slowly and lingers in the soft layers. With GenEO it is gone after a few dozen iterations.](coarse_spaces_layered_elasticity.gif)

The CG error $|u_k-u|$ over the block for the three preconditioners at the same iteration $k$, on one logarithmic
scale; contrast $10^4$, 64 subdomains.

![The 4 by 1 block sagging under its own weight, clamped at the left edge (hatched). Stiff layers are drawn blue-grey, soft layers orange, the thin outlines are the 64 subdomains and the dashed rectangle is the undeformed block.](coarse_spaces_layered_elasticity.png)

The problem: the block sags under its own weight (magnified four times). The subdomains ignore the layers.

## The problem

Plane-strain elasticity on a $4\times1$ block, clamped on the left and loaded by its own weight, made of four layers
whose Young's modulus alternates between $E=10^4$ and $E=10^4/c$. The preconditioned CG solves $A\,u=b$ with the
two-level balancing Neumann–Neumann preconditioner

$$P^{-1} = Q + (I-QA)\,S\,(I-AQ),\qquad Q = Z\,(Z^\top A Z)^{-1} Z^\top,$$

with $S$ the one-level Schwarz preconditioner and $Z$ the coarse space.

## The jNO code

The coarse space is a value: here the three rigid-body modes, written as formulas in the coordinates. `parts=S`
cuts them to the subdomains of the Schwarz preconditioner, and `Q >> S >> Q` is the balancing combination:

```python
rigid = [(1, 0), (0, 1), (-y, x)]  # the 2-D rigid-body modes: two translations, one rotation
for p in PARTS:
    S = jno.precond.schwarz(parts=p, coarse=False)  # one level: local solves on p METIS subdomains
    Q = jno.precond.coarse(rigid, parts=S)  # the same vectors, cut to S's subdomains
    its[contrast, "rigid", p] = cg_iterations(fem, Q >> S >> Q, ref)  # balancing Neumann-Neumann
```

`jno.space.geneo()` (Spillane et al., *Numer. Math.* 126, 2014) builds the coarse space from local eigenproblems: on
each subdomain, its own operator with free edges against its block of the global operator, keeping the eigenvectors
below `tau = 0.2`. A subdomain that straddles a soft layer contributes the sliding motion that no rigid mode
represents:

```python
G = jno.precond.coarse(jno.space.geneo(), parts=S)  # computed from S's subdomains by local eigenproblems
its[contrast, "geneo", p] = cg_iterations(fem, G >> S >> G, ref)
```

## Result

CG iterations to $10^{-8}$, 4,068 unknowns, every solve checked against the sparse-direct answer:

| preconditioner | contrast 1: 4 / 16 / 64 parts | contrast $10^4$: 4 / 16 / 64 parts |
|---|---|---|
| one level | 55 / 109 / 170 | 80 / 199 / 291 |
| rigid-body modes | 46 / 56 / 45 | 73 / 136 / 110 |
| GenEO | 23 / 39 / 36 | 26 / 38 / 40 |

The rigid-body modes stop the growth with the number of subdomains, but at high contrast they leave two to three
times the homogeneous count. With GenEO the contrast costs nothing.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/meshes-solvers/coarse_spaces_layered_elasticity.py:code"
    ```
