# Chladni figures: the vibration modes of a free plate on the Argyris element

<span class="tutorial-tag">FEM</span> [:material-download: `chladni_plate_argyris.py`](chladni_plate_argyris.py){ .tutorial-download download="chladni_plate_argyris.py" }

Sprinkle sand on a square metal plate and draw a bow along its edge: at certain frequencies the sand leaves the
parts that move and collects on the lines that do not, the **nodal lines** of a vibration mode (Chladni, 1787).
A thin plate vibrates as $D\,\Delta^2 w=\rho h\,w_{tt}$, so its modes solve the generalised eigenproblem
$K\,w=\Omega^2 M\,w$ with the bending energy

$$
\int_\Omega (1-\nu)\,|\nabla^2 w|^2+\nu\,(\Delta w)^2 \;\mathrm{d}x ,
\qquad M=\int_\Omega w\,v\;\mathrm{d}x ,
$$

for a unit plate with all four edges free and $\nu=0.3$. The weak form holds second derivatives of $w$, so a
Lagrange element ($C^0$) is useless: the field must be $C^1$. This tutorial uses the **Argyris** triangle.

![Animation of a square plate vibrating in its first seven modes, twelve frames for each period, drawn as a lit surface coloured as a Chladni figure: dark plate, sand-coloured where the plate does not move. The first mode is a saddle with a cross of nodal lines, the second an X, the third a ring, then diagonal bands, a ring with a cross, a grid and an eight-armed star.](chladni_plate_argyris.gif)

Each mode of the animation vibrates for one period, with the amplitude exaggerated; the sand stays where the
nodal lines are. The nodal lines are computed, not painted: each frame is the computed mode, evaluated inside
every triangle from its quintic, and the sand is a density that falls off with $|w|/\max|w|$ over 4.5 % of the
peak. Degenerate pairs (the fourth and fifth, the eighth and ninth modes) show whichever combination of the two the
eigensolver returns.

## Why Argyris, and not Morley or Hermite

`jno.fem` has three $C^1$ families, all on triangles. **Morley** (6 DOF, non-conforming) is the cheapest and is the
choice of the [fracture tutorial](../solids/phase-field-fracture-2d.md), where it buys a fine mesh; but an
eigenvalue computed with it converges only like $h^2$, and it needs the full-Hessian form. **Hermite** (value and gradient at the vertices) is only $C^0$ across edges on a triangle, and its use is the 1-D beam. **Argyris** (21 DOF: value, gradient and Hessian at the three vertices, the normal slope
at the three edge midpoints) is conforming and quintic, so eigenvalues converge at a high order in $h$ and a
mesh of a few hundred unknowns already gives five digits (checked below). A plate's whole spectrum on a modest mesh is what a Chladni
figure needs, so Argyris is the right tool here.

## The plate in four lines

The unknown lives on the Argyris space; the form is the bending energy of the equation above, written as it reads.
**Free edges need nothing** (`supported=True` adds the check's deflection condition): moment and effective shear vanish, which is the natural condition of this energy, so
the list holds no boundary term. `eigs(mass=...)` solves $K\,w=\lambda M\,w$ densely and returns the lowest
$\lambda=\Omega^2$ with $M$-orthonormal DOF vectors:

```python
def plate_modes(size, k, supported=False):
    """The k lowest modes of the unit plate (free edges, or simply supported) on Argyris triangles: Omega and DOF vectors."""
    d = jno.shape.rect(0, 0, 1, 1, size=size).domain()
    x, y, _ = d.variable("interior", split=True)
    b = d.variable("boundary", split=True)
    u = d.unknown(space="Argyris")
    v = u.test()
    ui, vi = u.bind(x=x, y=y), v.bind(x=x, y=y)
    hess = lambda w: jno.np.hessian(w, [x, y])
    lap = lambda w: jno.np.laplacian(w, [x, y])
    ddot = lambda a, b: jno.np.inner(a, b, n_contract=2)
    energy = (1 - NU) * ddot(hess(ui), hess(vi)) + NU * lap(ui) * lap(vi)
    plate = jno.fem([energy, u(*b) - 0.0] if supported else [energy])  # free edges need no boundary term
    lam, X = plate.eigs(mass=[ui * vi], k=k)
    return d, plate.dofs, np.sqrt(np.abs(np.asarray(lam))), np.asarray(X)
```

A free plate can move without bending: the three lowest eigenvalues belong to the rigid-body modes (a lift and
two tilts) and are zero to round-off; the first vibration mode is the fourth. The run needs double precision
(`jax_enable_x64`): a fourth-order operator in single precision returns garbage.

## Checks: the simply supported plate, exactly, and the mesh study

The free plate has no closed form, so the reference is the one plate that has: the **simply supported** square
($w=0$ on all four edges, moments free), whose modes are $w=\sin m\pi x\,\sin n\pi y$ with exactly
$\Omega=\pi^2(m^2+n^2)$. The same code solves it by adding the deflection condition `u(*b) - 0.0` on the boundary
(`b` is the boundary variable); the moment condition stays natural. The free plate has its own exact facts: three
rigid-body modes at zero, and a degenerate pair.

```python
runs = {size: plate_modes(size, MODES) for size in (0.25, 0.15, SIZE, 0.05)}
for size, (_, dofs, omega, _) in runs.items():
    print(f"size {size}: {dofs} DOFs, Omega 1-6 = " + " ".join(f"{o:.4f}" for o in omega[3:9]))
d, dofs, omega, X = runs[SIZE]
assert omega[:3].max() < 1e-2, "the three rigid-body modes (two tilts and a lift) have no frequency"
# exact reference: the simply supported square (w = 0 on the edges, moments free) has Omega = pi^2 (m^2 + n^2)
_, _, ss, _ = plate_modes(SIZE, 4, supported=True)
exact = np.pi**2 * np.array([2, 5, 5, 8])
print(
    "simply supported, Omega 1-4 = " + " ".join(f"{o:.5f}" for o in ss) + "   exact " + " ".join(f"{o:.5f}" for o in exact)
)
assert np.abs(ss / exact - 1).max() < 1e-6, ss
# the free plate's fourth and fifth vibration modes (a symmetric pair) are degenerate
assert abs(omega[7] / omega[6] - 1) < 1e-5, omega[6:8]
```

On the 0.10 mesh the first four simply supported values (19.739, 49.348 twice, 78.957) match the exact ones to
$10^{-8}$ in relative terms. The error of the quintic element falls from $2\times10^{-6}$ on the 0.25 mesh
(260 DOFs) to $6\times10^{-8}$ on the 0.15 mesh and about $10^{-8}$ on the 0.10 mesh, so the assert's
$10^{-6}$ keeps a margin of two orders. The free plate's frequencies are the converged values of the mesh study
(Leissa, J. Sound Vib. 31, 257-293, 1973, is the classic study of this problem):

| mesh size | DOFs | $\Omega_1$ | $\Omega_2$ | $\Omega_3$ | $\Omega_{4,5}$ | $\Omega_6$ |
|---|---|---|---|---|---|---|
| 0.25 | 260 | 13.4682 | 19.5961 | 24.2702 | 34.8011 | 61.0937 |
| 0.15 | 644 | 13.4682 | 19.5961 | 24.2702 | 34.8009 | 61.0932 |
| **0.10 (the figure)** | 1253 | 13.4682 | 19.5961 | 24.2702 | 34.8009 | 61.0932 |
| 0.05 | 4543 | 13.4682 | 19.5961 | 24.2702 | 34.8009 | 61.0932 |

The first three frequencies keep their five digits from 260 unknowns on, and the last digit of $\Omega_6$ is
settled from the 0.15 mesh. The whole run (four free meshes, one supported, dense eigensolves of up to 4 543
unknowns) takes about half a minute on one CPU.

## How the figure is drawn

The eigenvector holds the Argyris DOFs, not a function on a grid. The drawing script rebuilds each triangle's
quintic from its 21 DOFs (a 21 by 21 solve per cell) and evaluates it on a fine grid, so the zero contours are
those of the computed mode inside every cell, and the field is $C^1$: the polynomials of two neighbouring
cells agree along their common edge to $3\times10^{-15}$. The grid of the first twelve modes below shows the
nodal lines of everything the 0.10 mesh holds below $\Omega=105$.

![Twelve Chladni figures of the free square plate, each a dark square with sand-coloured nodal lines and the frequency parameter above it: a cross, an X, a ring, two diagonal bands, two rings with an X, a grid, an eight-armed star and further lattices.](chladni_plate_argyris.png)

## What to notice

- The saddle $\Omega_1=13.47$ (a cross) and the X of $\Omega_2=19.60$ are the two twisting modes; the ring of
  $\Omega_3=24.27$ is the plate's "breathing" mode.
- The sand is thick near a saddle point because $|w|$ stays small over a wide area there, not because the nodal
  line does: the thin line in each figure is the zero contour itself.
- A $C^1$ element makes a plate problem as short as a Poisson problem, but only because the element carries the
  slopes as unknowns: 1 253 DOFs on 246 triangles.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/meshes-solvers/chladni_plate_argyris.py:code"
    ```
