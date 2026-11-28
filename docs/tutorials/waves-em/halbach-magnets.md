# A Halbach cylinder: the field of a ring of magnets

<span class="tutorial-tag">FEM</span> [:material-download: `halbach_magnets.py`](halbach_magnets.py){ .tutorial-download download="halbach_magnets.py" }

A ring of permanent magnets whose magnetisation turns twice as fast as the position around the ring, $\varphi_M=2\theta$,
pushes all its flux into the bore: inside there is a strong, almost uniform dipole field, outside almost none. The
tutorial solves the 2-D magnetostatics of 16 such segments with a **vector potential** $A_z$ and checks the bore field
against the closed form for an ideal Halbach cylinder.

![The field of a 16-segment Halbach ring on a dark-to-bright magma scale: the ring and the bore glow, the air outside is almost black. Thin white lines are the field lines, straight and parallel across the bore and closing inside the magnet ring; each of the sixteen outlined segments carries a white arrow along its magnetisation, which turns twice around the ring.](halbach_magnets.png)

The colour is $|B|$ (tesla). The white lines are contours of $A_z$, spaced equally in $A_z$: in two dimensions these are
exactly the lines of $\mathbf B=\nabla\times(A_z\mathbf e_z)$, and equal spacing in $A_z$ means equal flux between
neighbours, so lines crowd where the field is strong. $\mathbf B$ itself is the nodal average of
$(\partial_yA_z,-\partial_xA_z)$ (a lumped $L^2$ projection of the P1 solution), the one derived quantity in the figure.
The arrows show the magnetisation of each segment.

![The same ring while every magnet's magnetisation turns by the same angle, one full turn: the uniform field in the bore turns with it, its parallel field lines sweeping round, while the air outside the ring stays dark.](halbach_magnets.gif)

Turn every magnetisation by the same angle and the uniform bore field turns with it, while the outside stays almost
field-free. The problem is linear in the magnetisation, so the field for any common turn is
$\cos(\text{turn})$ times the solved field plus $\sin(\text{turn})$ times a second solve with every magnet turned by
$90^\circ$ (`solve(16, turn=np.pi / 2)`): two solves give every frame exactly.

## The formulation

With a remanence $\mathbf B_r$ in the magnets and $\mu_r=1$ everywhere, $\nabla\times\mathbf H=0$ with
$\mathbf H=(\mathbf B-\mathbf B_r)/\mu_0$ and $\mathbf B=\nabla\times(A_z\mathbf e_z)=(\partial_yA_z,-\partial_xA_z)$ gives, after
multiplying by a test function $v$ and integrating by parts,

$$\int\nabla A_z\cdot\nabla v\,d\Omega-\int_{\text{magnets}}(B_{r,x}\,\partial_y v-B_{r,y}\,\partial_x v)\,d\Omega=0 .$$

$\mu_0$ cancels, so $A_z$ is in tesla-metres and the equation is a Poisson problem whose source is the magnets' remanence:
$-\Delta A_z=\partial_xB_{r,y}-\partial_yB_{r,x}=(\nabla\times\mathbf B_r)_z$. It is posed on a disk
of radius 0.2 m (four times the magnet radius) with $A_z=0$ on its rim.

## Geometry: sixteen regions

Each segment is an annular sector, the ring intersected with a wedge, and is its own named region so that its
remanence can differ. `shape.regions` meshes the segments, the bore and the surrounding air conforming to each other,
with an element size of $0.6\,\mathrm{mm}$ in the magnets and the bore and ten times that in the far air (about 45 000 nodes, the DOFs of the P1 potential):

```python
def halbach(n):
    """The domain of an n-segment ring and the magnetisation angle of each segment."""
    phi = 2 * np.pi * (np.arange(n) + 0.5) / n  # segment centres; segment j is magnetised along 2 phi_j
    wedge = lambda a: jno.shape.polygon(
        [(0, 0)] + [(3 * RO * np.cos(a + s), 3 * RO * np.sin(a + s)) for s in (-np.pi / n, np.pi / n)]
    )
    ring = jno.shape.disk(0, 0, RO, size=H) - jno.shape.disk(0, 0, RI)
    segments = {f"m{j}": ring & wedge(a) for j, a in enumerate(phi)}
    air = {"bore": jno.shape.disk(0, 0, RI, size=H), "air": jno.shape.disk(0, 0, RFAR, size=10 * H)}
    return jno.shape.regions({**segments, **air}).domain(), phi
```

## The weak form, region by region

The Laplacian term is written once per region, and the source only on the magnets, each with its own direction
$\varphi_M=2\theta_j$:

```python
def solve(n, turn=0.0):
    """A_z of the n-segment ring, and B = (A_y, -A_x) as nodal averages (L2 projection, lumped mass).
    `turn` rotates every magnetisation by the same angle."""
    d, phi = halbach(n)
    A = d.unknown()
    v = A.test()
    terms = []
    for tag in [f"m{j}" for j in range(n)] + ["bore", "air"]:
        x, y, _ = d.variable(tag, split=True)
        a, w = A.bind(x=x, y=y), v.bind(x=x, y=y)
        terms.append(a.x * w.x + a.y * w.y)  # curl H = 0 in every region
    for j, p in enumerate(phi):  # the magnets' source: remanence BR along 2 phi_j + turn
        x, y, _ = d.variable(f"m{j}", split=True)
        w = v.bind(x=x, y=y)
        terms.append(-BR * (np.cos(2 * p + turn) * w.y - np.sin(2 * p + turn) * w.x))
    fem = jno.fem([*terms, A(*d.variable("boundary", split=True)) - 0.0])
    A_h = fem.solve(linear=jno.solve.cg(), precond=jno.precond.jacobi())
    x, y, _ = d.variable("interior", split=True)
    a, w = A.bind(x=x, y=y), v.bind(x=x, y=y)
    mass = fem.eval(w, A_h)
    Bx, By = fem.eval(a.y * w, A_h) / mass, -fem.eval(a.x * w, A_h) / mass
    return d, fem, A_h, Bx, By
```

The solve is in double precision: $A_z$ is tiny against its gradient and a float32 conjugate-gradient solve stalls
above jNO's convergence gate.

## The check: the ideal Halbach cylinder

For a continuous ring with $\mathbf M$ turning as $2\theta$ the bore field is uniform,
$B=B_r\ln(r_o/r_i)$. A ring of $N$ segments of *constant* magnetisation keeps only the part of this harmonic that a
piecewise-constant direction can carry, and the field drops by the factor $\sin(2\pi/N)/(2\pi/N)$. The tutorial solves
$N=8,16,32$ with the same mesh size (45 273, 45 475 and 46 437 DOFs) and reads the field well inside the bore, $r<0.8\,r_i$:

| segments $N$ | $B$ in the bore | $B_r\ln(r_o/r_i)\,\sin(2\pi/N)/(2\pi/N)$ | spread of $\lvert B\rvert$ in the bore |
|---|---|---|---|
| 8 | 0.9901 T | 0.9899 T | 1.0 % |
| 16 | 1.0716 T | 1.0715 T | 0.06 % |
| 32 | 1.0926 T | 1.0925 T | $7\times10^{-4}$ % |

with $B_r=1.2\ \mathrm{T}$, $r_i=20\ \mathrm{mm}$ and $r_o=50\ \mathrm{mm}$ the continuous ring would give
$B_r\ln(r_o/r_i)=1.0995\ \mathrm{T}$. The segment formula is met to better than $10^{-3}$ (the assert), which is the mesh's accuracy, not the
formula's. So the count of segments matters, and honestly: sixteen segments lose 2.5 % of the ideal field, eight
lose 10 %; and the field is only uniform to the extent that the ring is fine, the spread of $|B|$ in the bore falling from 1 % at eight
segments to 0.06 % at sixteen.

## What to notice

- The field is almost zero outside the ring (white in the figure): the flux that would leave the magnets is
  steered into the bore. The ideal cylinder has none outside; the finite ring leaks only the higher harmonics of its
  segments.
- The magnets are *sources*, not materials: with $\mu_r=1$ the same Laplacian holds in every region, and only a
  term over the segment tags differs. A soft-iron yoke would add a region with $\mu_r\gg1$ and a coefficient in the Laplacian
  term.
- $\mathbf B$ is not a field the solve returns: it is $\nabla\times A_z$, recovered by `fem.eval` of the weak forms
  $\int\partial_yA\,\varphi_i$ and $\int\partial_xA\,\varphi_i$ divided by the lumped mass $\int\varphi_i$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/halbach_magnets.py:code"
    ```
