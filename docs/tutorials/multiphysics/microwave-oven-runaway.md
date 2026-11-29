# A lossy load in a microwave oven: thermal runaway

<span class="tutorial-tag">FEM</span> [:material-download: `microwave_oven_runaway.py`](microwave_oven_runaway.py){ .tutorial-download download="microwave_oven_runaway.py" }

A waveguide feeds a 2.45 GHz field into a metal cavity, and a round lossy load (a disk of something wet) sits in
the middle. The field heats the load; the heat changes the load's dielectric properties; and the loss, which is what
turns field into heat, grows with temperature. A warm spot therefore absorbs more than its surroundings, warms
faster, and absorbs more: the textbook **thermal runaway** of microwave heating. Two fields feed each other, the
**electric field** $E_z$ (a wave problem, solved as a complex amplitude) and the **temperature** $T$ in the load
(a heat equation), coupled through the complex permittivity $\varepsilon=\varepsilon'+i\varepsilon''$ and the
absorbed power density $Q$,

$$\nabla^2E_z+k_0^2\,\varepsilon(T)\,E_z=0,\qquad
\rho c\,\partial_tT-\nabla\!\cdot(k\nabla T)=Q=\tfrac12\,\omega\varepsilon_0\,\varepsilon''(T)\,|E_z|^2,$$

with $\varepsilon'(T)=40-0.05\,\Delta T$ and $\varepsilon''(T)=0.3\,e^{\Delta T/60\,\mathrm{K}}$ in the load ($\varepsilon=1$ in
the air) and $\Delta T=T-T_0$. The metal walls force $E_z=0$; the guide's open end launches its single mode
and absorbs what comes back.

![A microwave oven heating a lossy disk, in metres: left, the computed magnitude of the electric field over the cavity and the feeding guide, the load outlined; right, the computed temperature of the load alone, from 20 degrees Celsius to above 500, enlarged. The field first crosses the load as a standing wave; a hot spot then forms on the load's guide-facing side, runs away in a few seconds, and the field around the load rearranges.](microwave_oven_runaway.gif)

*The computed $|E|$ (PuBuGn, amplitude of the complex field, one colour range for every frame) and the load's
temperature (OrRd, its own scale), 40 of the 80 steps. $|E|$ is the nodal magnitude of the quadratic field, drawn on the mesh cut
through its edge midpoints. The first frame shows the field of the first step, since the field is zero at the
instant the run starts.*

## Geometry, regions and unknowns

The cavity is a rectangle with the guide attached; the load is a disk cut out of it and named as its own region.
The load carries the coefficient $\chi=1$ and the air $\chi=0$, so one expression for the permittivity holds
everywhere. The mesh is finer in the load (3 mm) than in the air (6 mm):

```python
cavity = jno.shape.rect(0, 0, LC, HC) | jno.shape.rect(-L_G, (HC - A_G) / 2, 0, (HC + A_G) / 2)
load = jno.shape.disk(XL, YL, RL, size=SIZE_LOAD)
d = (load.name("load").attach(chi=1.0) + (cavity - load).sized(SIZE_AIR).name("air").attach(chi=0.0)).domain(
    time=(0.0, T_END, STEPS + 1)
)
```

The field is $E_z=E_r+iE_i$ with two real quadratic (P2) unknowns on the whole domain, and the temperature is a
linear (P1) unknown that lives **in the load only** (`region="load"`), so the air carries no temperature at all:

```python
Er, Ei = d.unknown.scalar(order=2, name="Er"), d.unknown.scalar(order=2, name="Ei")  # E_z = Er + i Ei, everywhere
T = d.unknown.scalar(name="T", region="load")  # the temperature, in the load only
```

The field is split into a real and an imaginary part because the products with the temperature-dependent
$\varepsilon$ then stay ordinary real expressions. Time dependence is $e^{-i\omega t}$, so a positive $\varepsilon''$ is loss.

## The coupling is the term list

The first two terms are the real and imaginary parts of the Helmholtz equation. The next two are the port on the guide's end,
matched to the guide's one mode: it lets the reflected wave out and puts the incident wave in. The metal is a
Dirichlet condition, and the heat equation lives in the load only through $\chi$. $Q$ is the single link from the field to the temperature,
and $\varepsilon'$, $\varepsilon''$ are the links back:

```python
dT = Tb - T0
eps_r = 1 + d.chi * (EPS_R0 - 1 - DEPS_R * dT)  # eps': 1 in the air
eps_i = d.chi * EPS_I0 * jno.np.exp(dT / DT_E)  # eps'': the loss, only in the load, growing with temperature
Q = 0.5 * W * EPS0 * eps_i * (Erb**2 + Eib**2)  # absorbed power density, W/m^3
E_in = E0 * mode(port[1], Y0)

fem = jno.fem(
    [
        dot(Erb, vrb) - K0**2 * (eps_r * Erb - eps_i * Eib) * vrb,  # div grad E + k0^2 (eps' + i eps'') E = 0,
        dot(Eib, vib) - K0**2 * (eps_r * Eib + eps_i * Erb) * vib,  # real and imaginary parts
        KX * Eip * vrp,  # the port, matched to the guide mode: dE/dn - i kx E = -2 i kx E_in
        -KX * (Erp - 2 * E_in) * vip,
        Er(*wall) - 0.0,  # metal: E_z = 0
        Ei(*wall) - 0.0,
        d.chi * (RHO_C * Tb.t * sb + K_TH * dot(Tb, sb)) - Q * sb,  # rho c T_t = div(k grad T) + Q, in the load
        H_LOSS * (Tw - T0) * sw,  # heat lost through the load's surface
        T(*ci) - T0,
    ],
    quad_degree=4,
)
traj = np.asarray(fem.solve(nonlinear=jno.solve.newton(direct=True), linear=jno.solve.lu(backend="host")).eval())
```

The field has no time derivative: at 2.45 GHz it settles in nanoseconds, while the load heats over minutes, so every
step finds the field belonging to the current temperature, and only the temperature carries an initial condition.
Each of the 80 steps is a backward-Euler step solved by Newton on a direct tangent that carries $\partial Q/\partial T$.

The numbers are plainly stated representative values, not a calibrated material: the load has $\rho c=3.5\times10^{6}$
J/(m$^3$ K), $k=0.5$ W/(m K) and loses heat to 20 °C air with $h=10$ W/(m$^2$ K); the guide is 86 mm wide
and carries a mode of amplitude $10^4$ V/m (4011 W per metre of height); $\omega$, $c$, $\varepsilon_0$, $\mu_0$ are the
physical constants. The problem is two-dimensional with $E$ along $z$: a guide mode that is a half sine across the
guide and constant in height, the cavity a slice of height that does not vary.

## The checks

The rows of a term tested with a function add up to its integral (the test functions sum to one), so every power can
be read off the term list without leaving it:

```python
row = lambda e, k: np.asarray(fem.eval(e, traj[k])).sum()
P_in = E0**2 * KX * A_G / (4 * W * MU0)  # W per metre of height: the guide mode's power
absorbed = lambda k: row(Q * sb, k)
stored = lambda k: row(d.chi * RHO_C * (Tb - T0) * sb, k)
lost = lambda k: row(H_LOSS * (Tw - T0) * sw, k)
```

**The heat balances.** At every step the absorbed power equals the change of the stored heat per time plus the heat lost at the
surface, to 9.0e-08 (relative). **The port balances.** The incident power equals the absorbed power plus the reflected power, which the port rows
give from the field's mismatch to the incident mode, to 3.9e-08. Both are bookkeeping of the same discrete solution, so
they test the coupling and the port but not the Helmholtz equation itself.

**The wave part against an exact solution.** The same terms in a straight guide that ends in a metal wall behind a lossy slab
have a closed form: a sine inside the slab (complex wavenumber $k_1$) and two travelling waves before it, with a
known reflection coefficient $R$. The computed field differs from it by 5.8e-04 (relative $L^2$ norm over 7518 DOFs), and the power
absorbed in the slab matches $P_\text{in}(1-|R|^2)$ to 6.8e-04.

```python
assert heat_err < 1e-6 and port_err < 5e-3
assert guide_err < 2e-3 and absorbed_err < 5e-3
```

## What it produces

43,693 DOFs, 80 steps of 6 s up to 480 s. The load absorbs 2507 W per metre of height at the first step, 63 % of the 4011 W/m
that the guide delivers. The absorption then **falls** to 1699 W/m (at 84 s): a warm, lossier load detunes the standing wave
around it. The hottest node warms slowly, 20 to 148 °C in 96 s, and then runs away: 501 °C only 16 s later (the step at 112 s) and a peak of
**569 °C at 132 s**, with the absorption at the same time rising to 3975 W/m, 99 % of what the guide delivers.
The spot forms on the guide-facing side of the load, about 9.5 mm from its centre, where the field is strongest.
After the peak the hot spot spreads and the field rearranges, the temperature settling toward 404 °C at 480 s while the absorbed
power swings between 2164 and 3329 W/m: the load keeps tuning and detuning itself.

The runaway needs a load that starts out as a poor absorber. With $\varepsilon''_0=2$ the load already takes 86 % of the incident power
and the same law only heats it to a peak of 236 °C, after which it cools as it detunes; with $\varepsilon''_0=0.5$ the exponential law has no
saturation at all and the temperature of the run overflows. The value 0.3 is where the spot runs away and then limits itself through the field.

## What this model is not

- **The exponential law is a stand-in.** $\varepsilon''=\varepsilon''_0\,e^{\Delta T/60}$ is the simplest runaway law; real
  materials saturate, and a load that reaches 569 °C would have boiled and dried first. Read the figure as the mechanism
  (a local positive feedback and the detuning that limits it), not as a prediction for a food.
- **Two dimensions, one polarisation.** $E$ points out of the plane and nothing depends on the height; a real oven has a
  three-dimensional cavity, a rotating plate and a mode-stirrer, so its fields and its hot spots are different.
- **No dried-out material.** There is no evaporation and no change of $\rho c$ or $k$ with temperature, and the load's
  surface loses heat only by a convective coefficient.
- **Quasi-static field.** The field is the steady wave of the current temperature, valid because the heating is ten
  orders of magnitude slower than a period.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/microwave_oven_runaway.py:code"
    ```
