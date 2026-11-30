# Induction heating of a steel billet: eddy currents and a conductivity that falls

<span class="tutorial-tag">FEM</span> [:material-download: `induction_heating_billet.py`](induction_heating_billet.py){ .tutorial-download download="induction_heating_billet.py" }

A coil of eight copper turns carries a 10 kHz current around a round steel billet. The alternating field drives eddy
currents in the billet, crowded into a skin of a few millimetres at the surface, and that skin is where the heat is
made. The heat flows inward; it also lowers the steel's conductivity, which changes the field, which changes the
heat.

![A steel billet in a coil, cut open along the axis (the axis is the dashed horizontal line), heating from the surface inward in 120 s. The billet is coloured by its computed temperature from 20 to 650 degrees Celsius in the inferno map; the air around it by the magnitude of the vector potential in a blue-purple map, strongest next to the eight green coil turns, whose cross-sections are drawn. Below, along the radius at mid-length: the temperature at every sixth step in grey and the present one in colour, and the Joule heat, which is concentrated in the outer few millimetres.](induction_heating_billet.gif)

The billet's temperature (inferno) and $|A|$ in the air (BuPu), mirrored about the axis. Below: the radial profiles
at mid-length.

## The problem

The azimuthal vector potential $A_\theta(r,z)$, a complex amplitude, and the temperature in the billet,
axisymmetric:

$$\nabla\times\Big(\tfrac1{\mu_0}\nabla\times A\Big)-i\omega\,\sigma(T)\,A=J_\text{coil},\qquad
\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=\tfrac12\,\sigma(T)\,\omega^2|A|^2,\qquad
\sigma(T)=\frac{\sigma_0}{1+\alpha\,(T-T_0)} .$$

The billet is a non-magnetic austenitic steel, so the skin depth $\delta=\sqrt{2/(\omega\mu_0\sigma)}$ is 4.25 mm cold.
A long cylinder of radius $a$ in a uniform axial field $H_0$ has the exact field

$$A_\theta=\frac{\mu_0H_0\,J_1(kr)}{k\,J_0(ka)},\qquad k=\frac{1+i}{\delta} .$$

## The jNO code

The billet, the coil and the air are regions of one mesh, each carrying its own properties:

```python
billet = jno.shape.rect(0, -ZB, RB, ZB, size=0.0015).name("billet").attach(chi=1.0, js=0.0)
...
coil = coil.sized(0.002).name("coil").attach(chi=0.0, js=J0)
```

$A=A_r+iA_i$ is two P2 unknowns on the whole domain; the temperature lives in the billet only:

```python
Ar, Ai = d.unknown.scalar(order=2, name="Ar"), d.unknown.scalar(order=2, name="Ai")  # A_theta = Ar + i Ai, everywhere
T = d.unknown.scalar(name="T", region="billet")  # the temperature, in the billet only
```

The field equation in a body of revolution, with $D(A)=\partial_rA+A/r=B_z$ and the ring measure $r$, written once for
the problem and the check:

```python
def eddy(Ar, Ai, vr, vi, r, z, sigma, js):
    """curl curl A - i W sigma A = J for A = (Ar + i Ai) e_theta(r, z): the real and imaginary weak forms, ring measure r."""
    (ar, ai, wr, wi) = (f.bind(x=r, y=z) for f in (Ar, Ai, vr, vi))
    D = lambda f: f.x + f / r  # (1/r) d(rA)/dr = B_z
    curl2 = lambda a, w: (a.y * w.y + D(a) * D(w)) * r / MU0
    return [curl2(ar, wr) + sigma * W * ai * wr * r - js * wr * r, curl2(ai, wi) - sigma * W * ar * wi * r]
```

The conductivity is an expression of the temperature unknown, used in the field equation and in the Joule heat.
Every step solves both together by Newton, so the field follows the warming billet:

```python
sigma = d.chi * SIG0 / (1 + ALPHA * (Tb - T0))  # conductivity: falls as the billet heats
Q = 0.5 * sigma * W**2 * (Arb**2 + Aib**2)  # Joule heat sigma |E|^2 / 2 with E = i W A, W/m^3

fem = jno.fem(
    [
        *eddy(Ar, Ai, vr, vi, r, z, sigma, d.js),
        Ar(*fixed) - 0.0,
        Ai(*fixed) - 0.0,
        d.chi * (RHO_C * Tb.t * sb * r + K_TH * dot(Tb, sb) * r) - Q * sb * r,  # rho c T_t = div(k grad T) + Q
        H_LOSS * (Tw - T0) * sw * wet[0],  # heat lost through the billet's surface
        T(*ci) - T0,
    ],
    quad_degree=4,
)
```

## Result

45,716 unknowns, 60 steps to 120 s:

| check | result |
|---|---|
| heat balance: absorbed = stored + lost, every step | $2.9\times10^{-9}$ |
| coil's power $\tfrac12\omega\int J\,\mathrm{Im}A$ against the Joule power | $2.4\times10^{-11}$ |
| rod in a uniform field against the Bessel solution | rel. $L^2$ $1.5\times10^{-5}$ |
| rod: Joule power against the Poynting flux | $9.0\times10^{-7}$ |

The coil delivers 5015 W at the start and 5760 W at the end: as the steel warms its conductivity falls, the skin
deepens and the surface resistance grows. The surface at mid-length reaches 640 °C and the axis 521 °C in 120 s.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/induction_heating_billet.py:code"
    ```
