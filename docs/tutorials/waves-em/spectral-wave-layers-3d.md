# A sound pulse in a two-layer room: spectral elements on hexahedra

<span class="tutorial-tag">spectral</span> [:material-download: `spectral_wave_layers_3d.py`](spectral_wave_layers_3d.py){ .tutorial-download download="spectral_wave_layers_3d.py" }

A short pulse of sound starts at a point in a closed room with rigid walls. The room has two layers: the sound is
twice as fast above the height $z=\tfrac12$ as below. The pressure obeys

$$
u_{tt}=\nabla\!\cdot\!\big(c^2\,\nabla u\big),\qquad \partial_n u=0\ \text{on the walls},\qquad
c^2=1+\tfrac32\big(1+\tanh\tfrac{z-1/2}{0.02}\big),
$$

so $c=1$ below and $c=2$ above, over a transition 0.04 thick. The pulse is a Mexican hat, $u_0=(1-s^2/\sigma^2)\,e^{-s^2/2\sigma^2}$
with $s$ the distance to the source and $\sigma=0.08$, released at rest.

![Animation of a pressure pulse in a closed box that is cut open along its middle plane. Orange surfaces enclose positive pressure, blue surfaces negative pressure. Nested spherical shells spread from a source low in the box, reach a pale horizontal plane that marks the interface between the layers, and continue above it as a wider, faster dome; reflections return downwards and all of it bounces between the walls.](spectral_wave_layers_3d.gif)

Each frame draws the surfaces $u=+0.04$ (orange) and $u=-0.04$ (blue) of the computed pressure, in the half of the
room behind the plane $y=\tfrac12$ (the cut shows the sections of the shells), and the pale plane is the interface.
The animation shows 45 of the 60 saved states. The pressure fades as the pulse spreads, so the two levels are
fixed for the whole animation: the large dome above the plane is the part of the pulse that crossed into the fast
layer, and the shells below it are the sphere that stayed behind together with its reflection. The fields are the
computed Q5 polynomials, resampled by cubic splines to a uniform grid and contoured there.

## Spectral elements on hexahedra

On a box, `.structured(n=8).quad()` makes $8^3$ hexahedral cells, and a field of degree $k>2$ on them uses the
Gauss-Lobatto-Legendre (GLL) points as nodes: Q5, $41^3=68\,921$ unknowns here. Two choices turn this into the
classical spectral-element method for waves:

- `quadrature="gll"` integrates with the rule that sits at the nodes themselves, so the **mass matrix is
  diagonal**. With a diagonal mass the semi-discrete system $\ddot u=-M^{-1}Ku$ costs one application of $K$,
  and an explicit time scheme (`jno.solve.erk("rk4")`) needs no linear solve.
- `matrix_free=True` never assembles $K$: the stiffness is applied cell by cell with sum factorisation, $O(k^4)$
  work per cell instead of $O(k^6)$.

```python
def march(n, order, T, steps, c2, u0, ts):
    """Explicit march of u_tt = div(c2 grad u) on n^3 Q_order hexahedra; the state [u, u_t] at the times ts."""
    d = jno.shape.box(0, 0, 0, 1, 1, 1).structured(n=n).quad().domain(time=(0.0, T, steps))
    x, y, z, t = d.variable("interior", split=True)
    ci = d.variable("initial", split=True)
    u = d.unknown(order=order)
    v = u.test()
    ui, vi = u.bind(x=x, y=y, z=z, t=t), v.bind(x=x, y=y, z=z, t=t)
    c2 = c2(z) if callable(c2) else c2
    fem = jno.fem(
        [
            ui.tt * vi + c2 * (ui.x * vi.x + ui.y * vi.y + ui.z * vi.z),  # int u_tt phi + c^2 grad u . grad phi = 0
            u(*ci) - u0(*ci[:3]),  # the pulse ...
            u.bind(x=ci[0], y=ci[1], z=ci[2], t=ci[3]).t - 0.0,  # ... at rest
        ],
        quadrature="gll",  # diagonal mass
        matrix_free=True,  # the stiffness is applied, never stored
    )
    Y = np.asarray(fem.solve(time=jno.solve.erk("rk4"), save_ts=ts).fn())
    return np.asarray(fem.points)[:, :3], Y[:, : fem.offsets[1]], Y[:, fem.offsets[1] :]
```

The rigid walls need no term at all (the natural condition), and the pulse is an initial condition on the
displacement and one on the velocity. The state of the march is $[u,\,u_t]$, returned at the times `ts`. The
explicit step is limited by the smallest node spacing and the fastest speed: 1 200 steps of $5\times10^{-4}$ for the
time $0.6$.

The layered medium is the coefficient `c2`, an expression of $z$:

```python
layers = lambda z: 1 + 1.5 * (1 + jno.np.tanh((z - 0.5) / 0.02))  # c^2: 1 below z = 1/2, 4 above, over ~0.04
```

## Check 1: a standing wave, error against the degree

In a uniform medium the rigid box has the exact standing wave
$\cos\pi x\cos\pi y\cos\pi z\,\cos(\sqrt3\,\pi t)$. Two cells per side and a growing degree show the spectral
convergence (the error at the nodes after $t=0.3$):

```python
mode = lambda x, y, z: jno.np.cos(np.pi * x) * jno.np.cos(np.pi * y) * jno.np.cos(np.pi * z)
for order in (4, 6, 8):
    P, U, _ = march(2, order, 0.3, 301, 1.0, mode, np.array([0.3]))
    exact = np.prod(np.cos(np.pi * P), axis=1) * np.cos(np.sqrt(3) * np.pi * 0.3)
    print(f"standing wave, 2^3 cells, Q{order}: max error {abs(U[-1] - exact).max():.1e}")
assert abs(U[-1] - exact).max() < 1e-9  # Q8
```

| degree | Q4 | Q6 | Q8 |
|---|---|---|---|
| max error, 8 cells in all | $2.3\times10^{-5}$ | $1.1\times10^{-7}$ | $4.3\times10^{-11}$ |

Each step in degree buys two to three digits on the same eight cells, and the time scheme's error is already below
$10^{-10}$.

## Check 2: the point-like pulse against the spherical wave

Before the pulse reaches a wall it is a free spherical wave. For a source at a point, $r\,u$ solves the one-dimensional
wave equation, which gives d'Alembert's formula
$u=\big[(r-ct)\,h(r-ct)+(r+ct)\,h(r+ct)\big]/2r$ with $h$ the Mexican hat. The run below puts the pulse in a uniform
medium, $0.35$ from the nearest wall, and compares at $t=0.08$ on the $8^3$-cell mesh (the same as the layered run) for
three degrees:

```python
T0, C0 = 0.08, (0.45, 0.5, 0.55)
for order in (4, 5, 6):
    P, U, _ = march(N, order, T0, 201, 1.0, pulse(C0), np.array([T0]))
    r, h = np.linalg.norm(P - C0, axis=1), lambda s: (1 - s**2 / SIGMA**2) * np.exp(-(s**2) / (2 * SIGMA**2))
    exact = ((r - T0) * h(r - T0) + (r + T0) * h(r + T0)) / (2 * r)  # d'Alembert for r u in three dimensions
    err = abs(U[-1] - exact).max() / abs(exact).max()
    print(f"spherical pulse at t = {T0}, {N}^3 cells, Q{order}: max error {err:.1e} of the peak {abs(exact).max():.2f}")
assert err < 1e-3  # Q6
```

| degree | Q4 | Q5 | Q6 |
|---|---|---|---|
| max error, relative to the peak (1.2) | $5.6\times10^{-3}$ | $6.5\times10^{-4}$ | $1.6\times10^{-4}$ |

The pulse is narrow (about three nodes per $\sigma$ at Q5), so this is a resolution test: each degree divides the
error by four to nine. The layered run uses Q5, which resolves it to $6.5\times10^{-4}$ of the peak.

## Check 3: the two layers conserve energy

The medium has no exact solution, but the scheme has an invariant. With the diagonal mass $M$ and the stiffness $K$,
the discrete energy $E=\tfrac12\,\dot u^{\!\top}M\dot u+\tfrac12\,u^{\top}K u$ is constant for the semi-discrete
system, so its drift measures the time stepping alone. The energy is read from the saved states, with $K$ and $M$ the
operators of two steady forms on the same mesh:

```python
T, STEPS = 0.6, 1201
ts = np.linspace(0, T, 61)
P, U, V = march(N, ORDER, T, STEPS, layers, pulse(SRC), ts)
d = jno.shape.box(0, 0, 0, 1, 1, 1).structured(n=N).quad().domain()
x, y, z = d.variable("interior", split=True)[:3]
u = d.unknown(order=ORDER)
ui, vi = u.bind(x=x, y=y, z=z), u.test().bind(x=x, y=y, z=z)
stiffness = jno.fem([layers(z) * (ui.x * vi.x + ui.y * vi.y + ui.z * vi.z)], quadrature="gll", matrix_free=True)
mass = jno.fem([ui * vi], quadrature="gll", matrix_free=True)
(K, _), (M, _) = stiffness.operator, mass.operator
w = np.asarray(M.diag())
E = np.array([0.5 * (w * V[i] ** 2).sum() + 0.5 * U[i] @ np.asarray(K @ U[i]) for i in range(len(ts))])
drift = abs(E / E[0] - 1).max()
```

Over 1 200 steps of the fourth-order scheme the energy drifts by $1.2\times10^{-8}$ (relative) and the assert allows
$10^{-6}$. The run takes about a minute on a GPU for the three checks and the layered march together (68 921 unknowns in the layered march).

## What to notice

- The layer is a smooth transition of 0.04 (a third of a cell at $h=0.125$), written as a coefficient that is a
  function of position at the nodes; the GLL nodes resolve it inside the cell.
- The shells in the fast layer are larger because the sound is twice as fast there; their amplitude is small
  because the pulse has already spread over a sphere of radius about 0.15 when it crosses.
- The degree is the one number that changes between 4 and 8, and the standing-wave table shows what it buys.
- Honest scope: with a coefficient that varies in space, the matrix-free path currently keeps a dense table
  per cell, which grows like $(k+1)^6$. That is why the layered run is Q5 on $8^3$ cells; Q6 on the same cells does
  not fit in 3 GB of GPU memory, while the uniform-medium checks (constant coefficient) run at Q8 with room to spare.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/spectral_wave_layers_3d.py:code"
    ```
