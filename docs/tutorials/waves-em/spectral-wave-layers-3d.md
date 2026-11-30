# A sound pulse in a two-layer room: spectral elements on hexahedra

<span class="tutorial-tag">spectral</span> [:material-download: `spectral_wave_layers_3d.py`](spectral_wave_layers_3d.py){ .tutorial-download download="spectral_wave_layers_3d.py" }

A short pulse of sound starts at a point in a closed room with rigid walls. Sound is twice as fast in the upper half
of the room. The sphere of sound reaches the interface, part of it crosses into the fast layer as a wider dome, part
is reflected, and all of it bounces between the walls.

![Animation of a pressure pulse in a closed box that is cut open along its middle plane. Orange surfaces enclose positive pressure, blue surfaces negative pressure. Nested spherical shells spread from a source low in the box, reach a pale horizontal plane that marks the interface between the layers, and continue above it as a wider, faster dome; reflections return downwards and all of it bounces between the walls.](spectral_wave_layers_3d.gif)

The surfaces $u=\pm0.04$ of the computed pressure (orange positive, blue negative) behind the plane $y=\tfrac12$; the
pale plane is the interface.

## The problem

$$u_{tt}=\nabla\!\cdot\!\big(c^2\,\nabla u\big),\qquad \partial_n u=0\ \text{on the walls},\qquad
c^2=1+\tfrac32\big(1+\tanh\tfrac{z-1/2}{0.02}\big),$$

so $c=1$ below and $c=2$ above. The pulse is a Mexican hat of width $\sigma=0.08$, released at rest. A point pulse in a
uniform medium is a free spherical wave: $r\,u$ solves the 1-D wave equation, so

$$u=\frac{(r-ct)\,h(r-ct)+(r+ct)\,h(r+ct)}{2r} .$$

## The jNO code

$8^3$ hexahedra with Q5 elements on the Gauss–Lobatto–Legendre points. `quadrature="gll"` integrates at the nodes, so
the mass matrix is diagonal and an explicit scheme needs no linear solve; `matrix_free=True` applies the stiffness
cell by cell with sum factorisation and never stores it. The rigid walls need no term:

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

The layered medium is the coefficient, an expression of $z$:

```python
layers = lambda z: 1 + 1.5 * (1 + jno.np.tanh((z - 0.5) / 0.02))  # c^2: 1 below z = 1/2, 4 above, over ~0.04
```

## Result

**A standing wave** $\cos\pi x\cos\pi y\cos\pi z\,\cos(\sqrt3\,\pi t)$ on $2^3$ cells, error at $t=0.3$:

| degree | Q4 | Q6 | Q8 |
|---|---|---|---|
| max error | $2.3\times10^{-5}$ | $1.1\times10^{-7}$ | $4.3\times10^{-11}$ |

**The point pulse** against d'Alembert at $t=0.08$, on the $8^3$ mesh of the layered run:

| degree | Q4 | Q5 | Q6 |
|---|---|---|---|
| max error relative to the peak | $5.6\times10^{-3}$ | $6.5\times10^{-4}$ | $1.6\times10^{-4}$ |

**The layered room** (68 921 unknowns, 1 200 steps): the discrete energy
$E=\tfrac12\,\dot u^{\!\top}M\dot u+\tfrac12\,u^{\top}K u$ drifts by $1.2\times10^{-8}$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/spectral_wave_layers_3d.py:code"
    ```
