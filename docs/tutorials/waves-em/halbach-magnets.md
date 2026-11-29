# A Halbach cylinder: the field of a ring of magnets

<span class="tutorial-tag">FEM</span> [:material-download: `halbach_magnets.py`](halbach_magnets.py){ .tutorial-download download="halbach_magnets.py" }

A ring of permanent magnets whose magnetisation turns twice as fast as the position around the ring pushes all its
flux into the bore: inside there is a strong, almost uniform field, outside almost none. Sixteen segments are solved
with a vector potential and checked against the closed form for an ideal Halbach cylinder.

![The field of a 16-segment Halbach ring on a dark-to-bright magma scale: the ring and the bore glow, the air outside is almost black. Thin white lines are the field lines, straight and parallel across the bore and closing inside the magnet ring; each of the sixteen outlined segments carries a white arrow along its magnetisation, which turns twice around the ring.](halbach_magnets.png)

$|B|$ in tesla, with field lines (contours of $A_z$) and the magnetisation of each segment.

![The same ring while every magnet's magnetisation turns by the same angle, one full turn: the uniform field in the bore turns with it, its parallel field lines sweeping round, while the air outside the ring stays dark.](halbach_magnets.gif)

Turn every magnetisation by the same angle and the bore field turns with it. The problem is linear, so two solves
(turned by $0$ and $90^\circ$) give every frame exactly.

## The problem

With remanence $\mathbf B_r$ in the magnets and $\mu_r=1$ everywhere, $\nabla\times\mathbf H=0$ with
$\mathbf H=(\mathbf B-\mathbf B_r)/\mu_0$ and $\mathbf B=(\partial_yA_z,-\partial_xA_z)$ gives the weak form

$$\int\nabla A_z\cdot\nabla v\,d\Omega-\int_{\text{magnets}}(B_{r,x}\,\partial_y v-B_{r,y}\,\partial_x v)\,d\Omega=0,$$

on a disk four times the magnet radius with $A_z=0$ on its rim. Segment $j$ at angle $\theta_j$ is magnetised along
$2\theta_j$. An ideal continuous ring has the bore field $B=B_r\ln(r_o/r_i)$; $N$ segments of constant magnetisation
keep the factor $\sin(2\pi/N)/(2\pi/N)$ of it.

## The jNO code

Each segment is a ring intersected with a wedge, its own named region; `jno.shape.regions` meshes them conforming
with the bore and the air:

```python
ring = jno.shape.disk(0, 0, RO, size=H) - jno.shape.disk(0, 0, RI)
segments = {f"m{j}": ring & wedge(a) for j, a in enumerate(phi)}
air = {"bore": jno.shape.disk(0, 0, RI, size=H), "air": jno.shape.disk(0, 0, RFAR, size=10 * H)}
return jno.shape.regions({**segments, **air}).domain(), phi
```

The Laplacian is written once per region and the source only on the magnets, each with its own direction:

```python
for tag in [f"m{j}" for j in range(n)] + ["bore", "air"]:
    x, y, _ = d.variable(tag, split=True)
    a, w = A.bind(x=x, y=y), v.bind(x=x, y=y)
    terms.append(a.x * w.x + a.y * w.y)  # curl H = 0 in every region
for j, p in enumerate(phi):  # the magnets' source: remanence BR along 2 phi_j + turn
    x, y, _ = d.variable(f"m{j}", split=True)
    w = v.bind(x=x, y=y)
    terms.append(-BR * (np.cos(2 * p + turn) * w.y - np.sin(2 * p + turn) * w.x))
fem = jno.fem([*terms, A(*d.variable("boundary", split=True)) - 0.0])
```

$\mathbf B$ is recovered with `fem.eval` of $\int\partial_yA\,\varphi_i$ and $\int\partial_xA\,\varphi_i$, divided by the lumped
mass.

## Result

$B_r=1.2$ T, $r_i=20$ mm, $r_o=50$ mm (ideal ring: 1.0995 T); the field read for $r<0.8\,r_i$:

| segments $N$ | $B$ in the bore | segment formula | spread of $\lvert B\rvert$ |
|---|---|---|---|
| 8 | 0.9901 T | 0.9899 T | 1.0 % |
| 16 | 1.0716 T | 1.0715 T | 0.06 % |
| 32 | 1.0926 T | 1.0925 T | $7\times10^{-4}$ % |

Sixteen segments lose 2.5 % of the ideal field, eight lose 10 %.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/halbach_magnets.py:code"
    ```
