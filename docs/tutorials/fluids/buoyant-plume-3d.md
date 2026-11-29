# A buoyant plume in 3-D: a smoke plume rolling up

<span class="tutorial-tag">spectral</span> [:material-download: `buoyant_plume_3d.py`](buoyant_plume_3d.py){ .tutorial-download download="buoyant_plume_3d.py" }

A heated patch warms the air above it; the warm air is lighter, rises, entrains cool air at its sides and forms a
narrow column topped by a rounded head, the mushroom shape of smoke over a fire. This tutorial computes that flow in
3-D with the Boussinesq model on a Fourier grid, switches the heater on in still, cool air, and checks that the heat
put in is the heat stored plus the heat carried out through the top.

![Iso-surfaces of the temperature of a buoyant plume in a box: a thin grey translucent outer surface, a
translucent orange one inside it and a darker core. A rounded head rises from a heated disc at the bottom, with a
ring-shaped vortex inside it, and trails a narrow stem; when the head reaches the top the stem remains as a
steady column.](buoyant_plume_3d.gif)

The three surfaces are the levels $\theta=0.02,\ 0.1,\ 0.3$ of the computed temperature (drawn with Blender from the
Fourier solution interpolated onto a twice finer grid), the lowest one translucent.

## The model

$$
\begin{aligned}
\partial_t u + (\nabla\times u)\times u + \nabla P &= \nu\,\Delta u + A g\,\theta\,\hat e_z - \sigma(z)\,u \\
\nabla\cdot u &= 0 \\
\partial_t \theta + u\cdot\nabla \theta &= \kappa\,\Delta \theta + Q(x,y,z) - \sigma(z)\,\theta
\end{aligned}
$$

$\theta$ is the temperature above the ambient, $A g=2$ the buoyancy per unit temperature, $\nu=\kappa=5\cdot10^{-4}$,
$P=p+|u|^2/2$ the Bernoulli pressure, so that the pressure equation is
$\Delta P = -\nabla\cdot(\omega\times u) + A g\,\partial_z\theta - \nabla\cdot(\sigma u)$ ($\omega=\nabla\times u$).
$Q$ is a Gaussian heater of radius $0.16$ and thickness $0.06$ at height $0.4$, switched on at $t=0$; the fluid
starts at rest and cool, with a trace of noise ($10^{-4}$) in $\theta$ to break the symmetry.

The Fourier method needs a periodic box, so the open top is modelled by an **absorbing layer** $\sigma(z)$, a smooth
step from $0$ to $4$ at $z=2.55$ (above it the fluid is cooled and slowed): the plume leaves through it and is not
fed back at the bottom. The box is $1.6\times1.6\times3.2$. A periodic box has no floor; the heater simply sits in
still air, and air is drawn in from below it.

```python
def march(q0, T, steps, nsaves):
    """(u, theta) at nsaves times in [0, T] from the nodal values q0 (nodes, 4)."""
    d = jno.shape.box(0, 0, 0, LXY, LXY, LZ).domain(time=(0.0, T, steps + 1))
    Q = [d.unknown(space="fourier", order=(NXY, NXY, NZ), name=n) for n in ("u1", "u2", "u3", "th")]
    Pr = d.unknown(space="fourier", order=(NXY, NXY, NZ), name="P")
    x, y, z, t = d.variable("interior", split=True)
    ci = d.variable("initial", split=True)
    pairs = [
        (d.variable(a, split=True), d.variable(b, split=True))
        for a, b in (("left", "right"), ("bottom", "top"), ("front", "back"))
    ]
    sp = jno.sp(dealias=3 / 2)
    u1, u2, u3, th = (F.bind(x=x, y=y, z=z, t=t, scheme=sp) for F in Q)
    P = Pr.bind(x=x, y=y, z=z, scheme=sp)
    lap = lambda f: f.xx + f.yy + f.zz
    w1, w2, w3 = u3.y - u2.z, u1.z - u3.x, u2.x - u1.y  # the vorticity curl(u)
    f1, f2, f3 = w2 * u3 - w3 * u2, w3 * u1 - w1 * u3, w1 * u2 - w2 * u1  # w x u
    sigma = SIG0 * (1 + jno.np.tanh((z - ZA) / WA)) / 2  # the absorbing layer: it also damps the velocity
    heat = Q0 * jno.np.exp(-((x - LXY / 2) ** 2 + (y - LXY / 2) ** 2) / RADIUS**2 - ((z - ZS) / THICK) ** 2)
    sol = jno.spectral(
        [
            u1.t + f1 + P.x - NU * lap(u1) + sigma * u1,
            u2.t + f2 + P.y - NU * lap(u2) + sigma * u2,
            u3.t + f3 + P.z - NU * lap(u3) - AG * th + sigma * u3,  # hot fluid (theta > 0) rises
            th.t + u1 * th.x + u2 * th.y + u3 * th.z - KAPPA * lap(th) - heat + sigma * th,
            lap(P)
            + f1.x
            + f2.y
            + f3.z
            - AG * th.z
            + (sigma * u1).x
            + (sigma * u2).y
            + (sigma * u3).z,  # Delta P = -div(w x u) + A g theta_z - div(sigma u)
            P.mean,
            *[F(*ci) - jax.numpy.asarray(q0[:, [i]]) for i, F in enumerate(Q)],
            *[F(*lo) - F(*hi) for F in (*Q, Pr) for lo, hi in pairs],  # periodic in x, y and z
        ]
    ).solve(time=jno.solve.etdrk4(), save_ts=np.linspace(0.0, T, nsaves))
    return Q[0].basis, np.stack([np.asarray(f) for f in sol[:4]], -1)
```

The same structure as the Taylor–Green and Rayleigh–Taylor tutorials: odd Fourier node counts, 3/2 dealiasing,
ETDRK4, the pressure row the divergence of the momentum rows (including the divergence of the damping term), and
the heater and the absorbing layer written as expressions of the coordinates.

The mean buoyancy of a periodic box has nothing to balance it and would lift the whole box; the damping $\sigma u$
in the absorbing layer holds that drift down (the box-mean vertical velocity stays below $2\cdot10^{-2}$, against
plume speeds near $0.7$). jNO has no way to subtract the box mean inside an equation, so that is the workaround; it is
filed as git-bug c738824.

## The run and its checks

The grid is $81\times81\times161$ nodes (five fields, 5.3 million unknowns), 1440 steps of $\Delta t=0.0097$ up to
$t=14$ in six segments, each restarting from the saved state; 97 states are saved.

```python
NODES = np.stack(np.meshgrid(*[np.arange(n) * L / n for n, L in ((NXY, LXY), (NXY, LXY), (NZ, LZ))], indexing="ij"), -1)
rng = np.random.default_rng(1)
q = np.zeros(NODES.shape[:-1] + (4,))
q[..., 3] = 1e-4 * rng.standard_normal(NODES.shape[:-1])  # a trace of noise to break the symmetry of the start
q = q.reshape(-1, 4)
theta, heat, out, div, Ek, front, uzs = [], [], [], [], [], [], []
for _ in range(SEGMENTS):
    B, fr = march(q, T / SEGMENTS, STEPS // SEGMENTS, SAVES + 1)
    for f in fr[(1 if theta else 0) :]:
        h, o, dv, e, zf, uz = diagnostics(B, f)
        (
            theta.append(f[:, 3].astype(np.float32)),
            heat.append(h),
            out.append(o),
            div.append(dv),
            Ek.append(e),
            front.append(zf),
            uzs.append(uz),
        )
    q = fr[-1]
ts = np.linspace(0.0, T, len(heat))
X, Y, Z = NODES[..., 0], NODES[..., 1], NODES[..., 2]
H = (
    Q0 * np.exp(-((X - LXY / 2) ** 2 + (Y - LXY / 2) ** 2) / RADIUS**2 - ((Z - ZS) / THICK) ** 2).mean() * LXY * LXY * LZ
)  # int Q
absorbed = CubicSpline(ts, out).antiderivative()(ts)  # the heat removed by the absorbing layer up to t
balance = abs(np.array(heat) - H * ts + absorbed).max() / (H * T)
print(
    f"plume {NXY}x{NXY}x{NZ}, {STEPS} steps: heat in {H * T:.4f}, stored {heat[-1]:.4f}, absorbed {absorbed[-1]:.4f}, ",
    end="",
)
print(
    f"balance {balance:.1e}, max |div u| {max(div):.1e}, mean w {max(map(abs, uzs)):.1e}, front at z = {front[-1]:.2f} (theta max {max(f.max() for f in theta):.2f})"
)
assert balance < 2e-3 and max(div) < 1e-9
```

- **Heat budget.** $\frac{\mathrm d}{\mathrm dt}\int\theta=\int Q-\int\sigma\theta$ holds at every saved time to
  $2\cdot10^{-5}$ of the total heat supplied (the assert allows $2\cdot10^{-3}$; the integral of the absorbed heat
  is a cubic-spline integral over the saved states). Over the run $0.2395$ is supplied, $0.0532$ is stored in the box
  and $0.1863$ has left through the absorbing layer.
- **Incompressible.** $\max|\nabla\cdot u|=3.3\cdot10^{-13}$.

## What to notice

- **The plume starts as a thermal.** The heated fluid rises as a compact blob that leaves a stem behind it, and the
  head rolls up into a rounded cap, the mushroom. The highest point where $\theta$ exceeds a tenth of its maximum
  climbs from $0.7$ at $t=1.2$ to $2.4$ at $t=3.5$ and leaves through the top of the box at $t\approx4.7$.
- **A neck.** The stem is narrower than the head: the stem carries the continuing supply of heat, the head carries the
  fluid that rose first and entrains the ambient air around it.
- **A laminar steady plume.** After the head has gone the stem is steady (kinetic energy constant to a few percent
  from $t=5$ on): at this Reynolds number the plume is laminar and does not puff. A larger heater, or smaller
  $\nu$ and $\kappa$ on a finer grid, would make the stem unstable; that is not shown here.
- **No similarity law is claimed.** The rise of the head is described only as observed above; no published scaling
  was read for this tutorial.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/buoyant_plume_3d.py:code"
    ```
