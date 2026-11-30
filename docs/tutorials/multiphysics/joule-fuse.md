# A copper fuse melts at its neck: Joule heating

<span class="tutorial-tag">FEM</span> [:material-download: `joule_fuse.py`](joule_fuse.py){ .tutorial-download download="joule_fuse.py" }

A thin copper strip joins two terminals, and its middle is narrowed to a neck by two round notches. The current
squeezes through the neck, so that is where the metal heats fastest; the heat raises the resistance, which lowers
the current, which slows the heating. The fuse throttles itself, and melts anyway.

![A copper fuse strip heating until its neck melts, in millimetres: above, the computed temperature from 300 K to the melting point 1358 K, concentrating at the neck between the two round notches; below, the computed current density from the left terminal to the right, with the lines of the current. The current crowds into the neck at the start, then falls as the neck heats and its resistance rises.](joule_fuse.gif)

Above: the temperature, up to copper's melting point. Below: the current density with the lines of the current, on
one scale for every frame.

## The problem

$$\nabla\!\cdot\!\big(\sigma(T)\nabla\varphi\big)=0,\qquad
\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=\sigma(T)\,|\nabla\varphi|^2,\qquad
\sigma(T)=\frac{\sigma_0}{1+\alpha\,(T-T_0)},$$

with 0.5 V across the terminals, held at room temperature, and insulated edges. Two exact statements check it: the
Joule power equals voltage times current at every instant, and at the very start, before conduction acts, a point
heats at $\mathrm dT/\mathrm dt=\sigma|E|^2/\rho c$.

## The jNO code

The strip is a rectangle with two disks cut out, meshed finest at the neck; $\varphi$ and $T$ are two P1 unknowns:

```python
notches = [jno.shape.disk(XC, YC + s * (NECK / 2 + R_NOTCH), R_NOTCH) for s in (1, -1)]
h_of = lambda x, y, z: min(0.15, 0.03 + 0.05 * np.hypot(x - XC, y - YC))  # fine at the neck
d = (jno.shape.rect(0, 0, L, WID) - notches[0] - notches[1]).sized(h_of).domain(time=(0.0, T_END, STEPS + 1))
phi, T = d.unknown.scalar(name="phi"), d.unknown.scalar(name="T")
```

$\sigma$ is an expression of the temperature unknown, written once and used in both equations:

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

The power is a row sum of a weak term, and the terminal current is the reaction there:

```python
row = lambda e, k: np.asarray(fem.eval(e, traj[k]))
power = lambda k: THICK * row(joule * s, k).sum()  # W, the Joule heat
current = lambda k: THICK * row(sigma * dot(grad(phi), grad(psi)), k)[fem.region_dofs("left", field=phi)].sum()  # A
```

## Result

13,732 unknowns, 160 steps of 0.5 ms. The neck melts at 76.7 ms.

| | first step | at melting |
|---|---|---|
| current | 525 A | 184 A |
| Joule power | 262.57 W | 91.87 W |
| $V\cdot I$ | 262.57 W | 91.87 W |

At the first step the neck's centre heats at $\rho c\,\Delta T/\Delta t=341.7$ W/mm³ against $\sigma|\nabla\varphi|^2=353.6$
W/mm³, a ratio of 0.966: the rest is what conduction carries off in that half millisecond.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/joule_fuse.py:code"
    ```
