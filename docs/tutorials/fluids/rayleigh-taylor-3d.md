# Rayleigh–Taylor instability in 3-D: mushrooms of heavy fluid

<span class="tutorial-tag">spectral</span> [:material-download: `rayleigh_taylor_3d.py`](rayleigh_taylor_3d.py){ .tutorial-download download="rayleigh_taylor_3d.py" }

Put heavy fluid on top of light fluid and the interface cannot stay flat: every ripple lets heavy fluid sink and
light fluid rise, and the ripple grows. The tips of the falling heavy fluid roll up into **mushroom caps**, the
rising light fluid pushes through between them, and the plumes interpenetrate. This tutorial follows that in 3-D with
the Boussinesq model (density differences matter only in the buoyancy), on a Fourier grid in a periodic box,
and checks the first stage against the exact growth rate of the linearised problem.

![The mid-density surface of the Rayleigh-Taylor instability in a periodic box, seen from a low camera. It starts
as a gently rippled sheet; heavy fluid (surface seen from the heavy side: orange) falls in columns whose tips roll
into mushroom caps, while light fluid (seen from the light side: blue) rises between them; the caps and columns
interpenetrate.](rayleigh_taylor_3d.gif)

The picture is the level set $s = 0$ of the computed density (halfway between the two fluids), drawn with Blender
from the Fourier solution interpolated onto a twice finer grid; the side of the surface facing the heavy fluid is
orange, the side facing the light fluid blue.

## The Boussinesq model

$$
\begin{aligned}
\partial_t u + (\nabla\times u)\times u + \nabla P &= \nu\,\Delta u - A g\, s\,\hat e_z \\
\nabla\cdot u &= 0 \\
\partial_t s + u\cdot\nabla s &= \kappa\,\Delta s
\end{aligned}
$$

$s\in[-1,1]$ is the density (heavy: $s=+1$), $A$ the Atwood number and $g$ gravity; only the product $A g = 1$ enters,
which is the Boussinesq limit of a modest density ratio. $P = p + |u|^2/2$ is the Bernoulli pressure, which turns the
convective term into $\omega\times u$ with $\omega=\nabla\times u$. Taking the divergence of the momentum equation gives
the pressure its own equation, $\Delta P = -\nabla\cdot(\omega\times u) - A g\,\partial_z s$: velocity components,
density and pressure are five Fourier unknowns, and incompressibility is kept by that Poisson equation, not by a
projection step.

The box is $1\times1\times3$, periodic in all three directions, and holds a heavy slab of thickness $1.5$ in the
middle. It therefore has **two** interfaces: the lower face of the slab (heavy over light) is the unstable one; the
upper face (light over heavy) is stable and only carries gravity waves. The slab fills half the box so that the mean
density is zero (a non-zero mean would accelerate the whole periodic box). $\nu=\kappa=5\cdot10^{-4}$.

```python
def march(q0, box, T, steps, nsaves, kappa=KAPPA):
    """(u, s) at nsaves times in [0, T] from the nodal values q0 (nodes, 4) in a periodic box (lx, ly, lz, nx, ny, nz)."""
    lx, ly, lz, nx, ny, nz = box
    d = jno.shape.box(0, 0, 0, lx, ly, lz).domain(time=(0.0, T, steps + 1))
    Q = [d.unknown(space="fourier", order=(nx, ny, nz), name=n) for n in ("u1", "u2", "u3", "s")]
    Pr = d.unknown(space="fourier", order=(nx, ny, nz), name="P")
    x, y, z, t = d.variable("interior", split=True)
    ci = d.variable("initial", split=True)
    pairs = [
        (d.variable(a, split=True), d.variable(b, split=True))
        for a, b in (("left", "right"), ("bottom", "top"), ("front", "back"))
    ]
    sp = jno.sp(dealias=3 / 2)
    u1, u2, u3, s = (F.bind(x=x, y=y, z=z, t=t, scheme=sp) for F in Q)
    P = Pr.bind(x=x, y=y, z=z, scheme=sp)
    lap = lambda f: f.xx + f.yy + f.zz
    w1, w2, w3 = u3.y - u2.z, u1.z - u3.x, u2.x - u1.y  # the vorticity curl(u)
    f1, f2, f3 = w2 * u3 - w3 * u2, w3 * u1 - w1 * u3, w1 * u2 - w2 * u1  # w x u
    sol = jno.spectral(
        [
            u1.t + f1 + P.x - NU * lap(u1),
            u2.t + f2 + P.y - NU * lap(u2),
            u3.t + f3 + P.z - NU * lap(u3) + AG * s,  # buoyancy: heavy fluid (s > 0) is pulled down
            s.t + u1 * s.x + u2 * s.y + u3 * s.z - kappa * lap(s),
            lap(P) + f1.x + f2.y + f3.z + AG * s.z,  # Delta P = -div(w x u) - A g s_z
            P.mean,
            *[F(*ci) - jax.numpy.asarray(q0[:, [i]]) for i, F in enumerate(Q)],
            *[F(*lo) - F(*hi) for F in (*Q, Pr) for lo, hi in pairs],  # periodic in x, y and z
        ]
    ).solve(time=jno.solve.etdrk4(), save_ts=np.linspace(0.0, T, nsaves))
    return Q[0].basis, np.stack([np.asarray(f) for f in sol[:4]], -1)
```

The unknowns are Fourier on an odd number of nodes (no Nyquist plane), products are formed on a 3/2 padded grid
(`jno.sp(dealias=3 / 2)`), the linear part is integrated exactly by ETDRK4. The momentum equations carry the
buoyancy as a plain term, `+ AG * s`; the pressure row is the divergence of the momentum equations.

## Linear growth against the dispersion relation

A single cosine ripple of the unstable interface, displacement $a\cos(kx)$ with $a=2\cdot10^{-4}$ and wavelength
$0.5$ ($k=4\pi$), is small enough to stay linear for the whole check. For a sharp interface without viscosity the
rate is $\sigma=\sqrt{A g k}=3.545$. Viscosity and a finite interface thickness lower it; the exact answer for the
profile $s_0(z)$ comes from the linearised equations. With $\hat w(z)$ and $\hat s(z)$ the amplitudes of the mode
$e^{ikx+\sigma t}$, $L=\partial_z^2-k^2$ and the vorticity equation with the pressure eliminated,

$$
\sigma\,L\hat w = \nu L^2\hat w + A g k^2\hat s,\qquad
\sigma\,\hat s = -s_0'(z)\,\hat w + \kappa L\hat s ,
$$

which is an eigenvalue problem for $\sigma$ in $z$ (both interfaces are in $s_0$, so it includes the stable one). For
$\nu=\kappa=0$ and a sharp step it returns $\sqrt{A g k}$. The profile diffuses, $\delta^2=\delta_0^2+4\kappa t$,
and an eigenvalue problem assumes it frozen, so this check runs with a small diffusivity ($\kappa=2\cdot10^{-5}$,
the interface keeps its half-width $\approx0.03$), at the viscosity of the 3-D run. `growth_rate` assembles the
eigenvalue problem on a Fourier collocation grid and `rate` is the logarithmic derivative of the rms of $w$ in the
jNO run, a thin box with $43\times5$ nodes across.

```python
def growth_rate(k, delta, kappa=KAPPA):
    """Largest growth rate of a mode exp(i k x) on the frozen profile s0(z) of half-width delta (both interfaces),
    from the linearised equations  sigma (D^2-k^2) w = nu (D^2-k^2)^2 w + A g k^2 s',  sigma s' = -s0' w + kappa (D^2-k^2) s'
    on a Fourier collocation grid in z."""
    n = 512
    z = np.arange(n) * LZ / n
    kz = 2 * np.pi * np.fft.fftfreq(n, LZ / n)
    D2 = np.real(np.fft.ifft(-(kz[:, None] ** 2) * np.fft.fft(np.eye(n), axis=0), axis=0)) - k**2 * np.eye(n)  # D^2 - k^2
    ds0 = 2 / (delta * np.sqrt(np.pi)) * (np.exp(-(((z - Z1) / delta) ** 2)) - np.exp(-(((z - Z2) / delta) ** 2)))
    M = np.block([[NU * D2, AG * k**2 * np.linalg.inv(D2)], [-np.diag(ds0), kappa * D2]])
    return float(eigvals(M).real.max())

```

```python
# 1. One mode in a thin box. A small cosine ripple of the unstable interface grows at the rate of the eigenvalue
#    problem for the frozen profile; the density diffuses much more slowly here (kappa = 2e-5) so that the profile
#    stays frozen, which the eigenvalue problem assumes (with kappa = nu the interface widens as fast as the mode grows).
KAPPA1, LAM, A0, T1, N1 = 2.0e-5, 0.5, 2.0e-4, 1.8, 46
nx1, ny1, nz1 = 43, 5, NZ
nodes = np.stack(np.meshgrid(*[np.arange(n) * L / n for n, L in ((nx1, LAM), (ny1, LAM), (nz1, LZ))], indexing="ij"), -1)
q1 = np.zeros(nodes.shape[:-1] + (4,))
q1[..., 3] = profile(nodes[..., 2], A0 * np.cos(2 * np.pi * nodes[..., 0] / LAM))
B, fr = march(q1.reshape(-1, 4), (LAM, LAM, LZ, nx1, ny1, nz1), T1, 450, N1, KAPPA1)
ts1 = np.linspace(0.0, T1, N1)[1:]
rms = np.array([float(np.sqrt(B.mean(f[:, 2] ** 2))) for f in fr[1:]])  # amplitude of the mode: rms of w
rate = np.gradient(np.log(rms), ts1)  # d ln|w| / dt
k1 = 2 * np.pi / LAM
rate_th = np.array([growth_rate(k1, np.sqrt(DELTA**2 + 4 * KAPPA1 * t), KAPPA1) for t in ts1])
late = ts1 > 1.2  # after the start-up from rest (the rate settles on the eigenmode), while the ripple is still small
dev = abs(rate[late] / rate_th[late] - 1).max()
print(f"one mode, k = {k1:.2f}: inviscid sharp sqrt(A g k) = {np.sqrt(AG * k1):.3f}; ", end="")
print(f"measured {rate[late].mean():.3f}, dispersion relation {rate_th[late].mean():.3f} (largest deviation {dev:.1%})")
assert dev < 0.01
```

The ripple starts from rest, so the rate begins very high and settles onto the eigenmode: after $t=1.2$ the measured
rate is $2.980$ against the eigenvalue $2.973$ (largest difference $0.3\,\%$ over $1.2<t<1.8$), below the
inviscid sharp-interface $3.545$ by the effect of the interface width $\delta = 0.03$ ($k\delta=0.38$) and
the viscosity. The assert keeps it within $1\,\%$.

## The 3-D run: a few modes

The interface starts displaced by six cosine modes of wavelength about $0.3$ to $0.5$ (wavenumbers $(2,0)$, $(0,2)$,
$(2,\pm2)$, $(3,1)$, $(1,3)$) with random phases and amplitude $0.004$ each. The run marches in three
segments of 350 steps ($\Delta t = 0.002$) on $73\times73\times221$ nodes (five fields, 5.9 million unknowns);
each segment restarts from the saved state, and the 106 saved states feed the diagnostics and the picture.

```python
# 2. The 3-D run: the interface starts displaced by a few low modes of random phase; march in segments, keep the
#    diagnostics of every saved state.
NODES = np.stack(np.meshgrid(*[np.arange(n) * L / n for n, L in ((NXY, LXY), (NXY, LXY), (NZ, LZ))], indexing="ij"), -1)
rng = np.random.default_rng(3)
modes = [(2, 0), (0, 2), (2, 2), (2, -2), (3, 1), (1, 3)]
h = sum(
    0.004 * np.cos(2 * np.pi * (a * NODES[..., 0] + b * NODES[..., 1]) / LXY + rng.uniform(0, 2 * np.pi)) for a, b in modes
)
q = np.zeros(NODES.shape[:-1] + (4,))
q[..., 3] = profile(NODES[..., 2], h)
q = q.reshape(-1, 4)
sfield, Ek, Ep, Dis, mean_s, div, edge = [], [], [], [], [], [], []
for _ in range(SEGMENTS):
    B, fr = march(q, (LXY, LXY, LZ, NXY, NXY, NZ), T / SEGMENTS, STEPS // SEGMENTS, SAVES + 1)
    for f in fr[(1 if sfield else 0) :]:
        e, p, dd, m, dv, wm = diagnostics(B, f, LZ)
        (
            sfield.append(f[:, 3].astype(np.float32)),
            Ek.append(e),
            Ep.append(p),
            Dis.append(dd),
            mean_s.append(m),
            div.append(dv),
        )
        edge.append(abs(f[:, 3].reshape(NXY, NXY, NZ)[:, :, [0, -1]] + 1).max())
    q = fr[-1]
ts = np.linspace(0.0, T, len(Ek))
Ek, Ep, Dis = np.array(Ek), np.array(Ep), np.array(Dis)

drift = abs(np.array(mean_s) - mean_s[0]).max()
spline = CubicSpline(ts, Dis).antiderivative()(ts)  # the dissipated energy int_0^t nu |w|^2
budget = abs(Ek + Ep - (Ek[0] + Ep[0]) + spline).max() / abs(Ep[0] - Ep[-1])  # against the potential energy released
tail = float(
    np.abs(B.coeffs(q[:, 3])).reshape(NXY, NXY, NZ)[NXY // 3 + 1 : 2 * NXY // 3, :, :].max()
    / np.abs(B.coeffs(q[:, 3])).max()
)  # s spectrum across x beyond 2/3 of the highest mode
print(f"3-D run {NXY}x{NXY}x{NZ}, {STEPS} steps: E_k up to {Ek.max():.4f}, E_p {Ep[0]:.4f} -> {Ep[-1]:.4f}, ", end="")
print(
    f"budget {budget:.1e}, mean(s) drift {drift:.1e}, max |div u| {max(div):.1e}, far field {max(edge):.1e}, s tail {tail:.1e}"
)
assert budget < 2e-4 and tail < 1e-3 and drift < 1e-12 and max(edge) < 2e-2 and max(div) < 1e-9
```

- **Mass.** The mean density is conserved to round-off: $1.2\cdot10^{-17}$ over the run.
- **Energy.** The potential energy is $A g\int s\,z\,\mathrm d V$; the box is periodic in $z$ but the density is the
  constant $-1$ at the top and bottom planes, so this is well defined while the mixing layer stays away from them
  ($|s+1|<10^{-2}$ there). Kinetic energy plus potential energy loses exactly what the viscous dissipation
  $\nu\int|\omega|^2$ takes: the residual is $1.4\cdot10^{-5}$ of the potential energy released. $E_k$ grows to $0.117$
  while $E_p$ falls from $0.020$ to $-0.125$.
- **Incompressible.** $\max|\nabla\cdot u|=1.9\cdot10^{-13}$.
- **Resolved.** The density spectrum across $x$ beyond two thirds of the highest mode is $3\cdot10^{-4}$ of its peak.

## What to notice

- **From ripples to mushrooms.** Up to about $t=1$ the sheet only deepens (the linear stage of the check above); the
  falling columns then narrow into spikes whose tips roll up into caps by vortex sheets rolling at the edges, while
  broad light bubbles rise between them, until the caps of neighbouring columns meet.
- **Two interfaces.** The stable face of the slab sits far from the mixing layer and is not drawn; it is the price
  of a fully periodic box, which is what the Fourier method needs.
- **Nothing painted in.** The surface is the zero level of the computed density, nothing is smoothed.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/rayleigh_taylor_3d.py:code"
    ```
