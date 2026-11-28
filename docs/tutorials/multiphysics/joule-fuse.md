# A copper fuse melts at its neck: Joule heating

<span class="tutorial-tag">FEM</span> [:material-download: `joule_fuse.py`](joule_fuse.py){ .tutorial-download download="joule_fuse.py" }

A thin copper strip joins two terminals held half a volt apart, and its middle is narrowed to a neck by two
round notches. The current has to squeeze through the neck, where it is densest, so that is where the metal
heats fastest; the heat raises the resistance, which lowers the current, which slows the heating. Two fields
feed each other: the **electric potential** $\varphi$ and the **temperature** $T$, coupled through the
conductivity that falls as the metal warms and through the Joule heat that the current deposits,

$$\nabla\!\cdot\!\big(\sigma(T)\nabla\varphi\big)=0,\qquad
\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=\sigma(T)\,|\nabla\varphi|^2,\qquad
\sigma(T)=\frac{\sigma_0}{1+\alpha\,(T-T_0)}.$$

The terminals stay at room temperature $T_0$; the long edges are insulated, electrically and thermally. The run
ends when the neck reaches copper's melting point, 1358 K.

![A copper fuse strip heating until its neck melts, in millimetres: above, the computed temperature from 300 K to the melting point 1358 K, concentrating at the neck between the two round notches; below, the computed current density from the left terminal to the right, with the lines of the current. The current crowds into the neck at the start, then falls as the neck heats and its resistance rises.](joule_fuse.gif)

*The computed temperature (inferno) and current density $|J|=\sigma|\nabla\varphi|$ (viridis) with the lines of the
current, 80 of the 154 steps to melting. $|J|$ and the lines come from the potential's cell gradient and the
computed temperature; the colour range of $|J|$ is the same in every frame, so its fall as the neck heats shows.*

## The geometry and the two unknowns

The strip is a rectangle with two disks cut out, and the mesh is graded to be finest at the neck. $\varphi$
and $T$ are two P1 unknowns on the one mesh:

```python
notches = [jno.shape.disk(XC, YC + s * (NECK / 2 + R_NOTCH), R_NOTCH) for s in (1, -1)]
h_of = lambda x, y, z: min(0.15, 0.03 + 0.05 * np.hypot(x - XC, y - YC))  # fine at the neck
d = (jno.shape.rect(0, 0, L, WID) - notches[0] - notches[1]).sized(h_of).domain(time=(0.0, T_END, STEPS + 1))
phi, T = d.unknown.scalar(name="phi"), d.unknown.scalar(name="T")
```

## The coupling is the term list

$\sigma$ is an expression of the temperature unknown, written once and used twice: in the current equation and in
the Joule heat. The two equations and the terminal conditions are one `jno.fem`, so every step solves
both fields together, by Newton on a direct tangent that carries $\partial\sigma/\partial T$ in both couplings:

```python
sigma = SIG0 / (1 + ALPHA_R * (T - T0))  # copper conducts less as it heats
joule = sigma * dot(grad(phi), grad(phi))  # the heat per volume

fem = jno.fem(
    [
        sigma * dot(grad(phi), grad(psi)),  # div(sigma grad phi) = 0
        RHO_C * T.bind(x=x, y=y, t=t).t * s + K_TH * dot(grad(T), grad(s)) - joule * s,  # rho c T_t = div(k grad T) + joule
        phi(*left) - VOLT,  # the terminals: the voltage across, and room temperature
        phi(*right) - 0.0,
        T(*left) - T0,
        T(*right) - T0,
        T(*ci) - T0,
    ]
)
```

The potential has no time derivative (the current distributes itself instantly on the time scale of the
heating), so only the temperature carries an initial condition. Lengths are in millimetres, copper's
$\sigma_0=5.96\times10^4$ S/mm, $\alpha=3.9\times10^{-3}$ /K, $k=0.4$ W/(mm K), $\rho c=3.45\times10^{-3}$
J/(mm$^3$ K); the strip is 20 mm long, 6 mm wide and 0.1 mm thick, the neck 1.2 mm wide.

## The checks

Two checks, one on the electrical side and one on the thermal side. Every term with a test function has rows
that sum to its integral (the test functions sum to one), and the rows on a terminal are the reaction there;
that is how the script gets the total Joule power, the terminal current and the stored heat without leaving
the term list:

```python
row = lambda e, k: np.asarray(fem.eval(e, traj[k]))
power = lambda k: THICK * row(joule * s, k).sum()  # W, the Joule heat
current = lambda k: THICK * row(sigma * dot(grad(phi), grad(psi)), k)[fem.region_dofs("left", field=phi)].sum()  # A
```

**Power is voltage times current.** The Joule power integrated over the strip comes from the heat equation, the
current from the potential equation's reaction at the terminal, and $P=VI$ must hold at every instant. At the
melting step they agree to the printed digits, 91.87 W each.

**The start is adiabatic.** Before conduction has time to act, a point heats at $\mathrm{d}T/\mathrm{d}t=\sigma|E|^2/\rho c$. At the neck's
centre the first step (0.5 ms) heats it at $\rho c\,\Delta T/\Delta t=341.7$ W/mm$^3$ against $\sigma|\nabla\varphi|^2=353.6$
W/mm$^3$: a ratio of 0.966, the missing 3.4 % being what conduction already carried off in that half millisecond.

```python
assert all(abs(power(k) / (VOLT * current(k)) - 1) < 1e-3 for k in (1, k_melt))  # P = V I, at the start and at melting
assert 0.9 < rate / heating[neck] < 1.0  # adiabatic start: dT/dt = sigma |E|^2 / (rho c), less the little that conduction takes
```

## What it produces

13,732 DOFs on 6,866 nodes, 160 steps of 0.5 ms, **25 s** on a CPU. The neck reaches 1358 K at
**76.7 ms**; the march runs on to 80 ms and the figure stops at the melting step.

| | first step | at melting |
|---|---|---|
| current | 525 A | 184 A |
| Joule power | 262.57 W | 91.87 W |

The current falls to 35 % because the strip's resistance rises 2.86-fold as the neck heats, so the fuse
throttles itself, and it melts anyway: the neck is still gaining heat faster than conduction takes it away.
Until melting the strip gives out 9.10 J, of which 8.26 J is stored in the copper and 9.2 % has been conducted
into the terminals. The temperature is highest on the line across the neck. The picture of $|J|$ shows why:
at the start the current crowds at the notch tips, the narrowest places, and the heat first goes there.

## What this model is not

- **Melting is where it stops.** There is no latent heat and no liquid: past 1358 K the strip would take heat
  without rising, then break the circuit, and none of that is modelled.
- **Conduction only.** No radiation or convection from the faces, and the thin strip is two-dimensional, so the
  same temperature through its thickness; both are good for a fuse that blows in under a tenth of a second.
- **$\sigma(T)$ is the simple law.** $\sigma_0/(1+\alpha(T-T_0))$ with one temperature coefficient; the
  constants are textbook values for copper, not a calibrated fuse.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/joule_fuse.py:code"
    ```
