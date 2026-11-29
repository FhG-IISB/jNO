# Induction heating of a steel billet: eddy currents and a conductivity that falls

<span class="tutorial-tag">FEM</span> [:material-download: `induction_heating_billet.py`](induction_heating_billet.py){ .tutorial-download download="induction_heating_billet.py" }

A coil of eight copper turns carries a 10 kHz current around a round steel billet. The alternating field of the coil
drives eddy currents in the billet, but they cannot flow deep: they crowd into a skin of a few millimetres at the
surface, and that skin is where the Joule heat is made. The heat then flows inward by conduction. It also lowers the
steel's electrical conductivity, which changes the field, which changes the heat: two fields feed each other,
the **azimuthal vector potential** $A_\theta(r,z)$ (a time-harmonic problem, solved as a complex amplitude) and the
**temperature** $T(r,z,t)$ in the billet,

$$\nabla\times\Big(\tfrac1{\mu_0}\nabla\times A\Big)-i\omega\,\sigma(T)\,A=J_\text{coil},\qquad
\rho c\,\partial_t T-\nabla\!\cdot(k\nabla T)=\tfrac12\,\sigma(T)\,\omega^2|A|^2,\qquad
\sigma(T)=\frac{\sigma_0}{1+\alpha\,(T-T_0)}.$$

The problem is axisymmetric, so everything lives in the meridian half-plane $(r,z)$; the electric field is
$E=i\omega A$ (time dependence $e^{-i\omega t}$) and $Q=\sigma|E|^2/2$ is the Joule heat. The coil carries a fixed current,
and the run lasts 120 s.

![A steel billet in a coil, cut open along the axis (the axis is the dashed horizontal line), heating from the surface inward in 120 s. The billet is coloured by its computed temperature from 20 to 650 degrees Celsius in the inferno map; the air around it by the magnitude of the vector potential in a blue-purple map, strongest next to the eight green coil turns, whose cross-sections are drawn. Below, along the radius at mid-length: the temperature at every sixth step in grey and the present one in colour, and the Joule heat, which is concentrated in the outer few millimetres.](induction_heating_billet.gif)

*The computed temperature in the billet (inferno) and $|A|$ in the air (BuPu), both on one scale for every frame; $|A|$
is the nodal magnitude of the quadratic field. The section is mirrored about the axis, so it reads as the billet cut
open along its length. Below, the radial profiles at the mid-length $z=0$.*

## The geometry and the three regions

The billet (radius 25 mm, length 150 mm), the coil and the air are three regions of one mesh, so each carries its own
properties: `chi` says where the conductivity lives, `js` is the current density of the coil. The coil is eight square
turns, 8 mm on a side, on a 20 mm pitch and 40 mm from the axis; each carries 1200 A (peak), so its current density is
`J0`. The air is split in two so that the mesh is fine around the coil and coarse far away, where the field is weak:

```python
billet = jno.shape.rect(0, -ZB, RB, ZB, size=0.0015).name("billet").attach(chi=1.0, js=0.0)
z_turns = (np.arange(N_TURNS) - (N_TURNS - 1) / 2) * PITCH
coil = jno.shape.rect(R_IN, z_turns[0] - SIDE / 2, R_IN + SIDE, z_turns[0] + SIDE / 2)
for zc in z_turns[1:]:
    coil = coil | jno.shape.rect(R_IN, zc - SIDE / 2, R_IN + SIDE, zc + SIDE / 2)
coil = coil.sized(0.002).name("coil").attach(chi=0.0, js=J0)
near = jno.shape.rect(0, -0.1, 0.06, 0.1)  # the neighbourhood of the coil, meshed finer than the far air
air = (near - billet - coil).sized(0.004).name("air").attach(chi=0.0, js=0.0)
far = (jno.shape.rect(0, -ZO, RO, ZO) - near).sized(0.02).name("far").attach(chi=0.0, js=0.0)
d = (billet + coil + air + far).domain(time=(0.0, T_END, STEPS + 1))
```

The vector potential is $A=A_r+iA_i$ with two real quadratic (P2) unknowns on the whole domain, and the temperature is
a linear (P1) unknown that lives **in the billet only** (`region="billet"`), so the air carries no temperature:

```python
Ar, Ai = d.unknown.scalar(order=2, name="Ar"), d.unknown.scalar(order=2, name="Ai")  # A_theta = Ar + i Ai, everywhere
T = d.unknown.scalar(name="T", region="billet")  # the temperature, in the billet only
```

## The field equation in a body of revolution

For a field $A_\theta(r,z)\,e_\theta$ the curl of the curl is $-(\partial_{zz}A+\partial_r[\tfrac1r\partial_r(rA)])$, and the weak
form multiplies by the ring measure $r$ (the $2\pi$ cancels everywhere and returns only in the power sums). With
$D(A)=\partial_rA+A/r$, which is $B_z$, the form is $\int\frac1{\mu_0}(\partial_zA\,\partial_zw+D(A)\,D(w))\,r\,dr\,dz$.
It is written once as a function, because it is used twice, here and in the check below. The real and imaginary
parts of $-i\omega\sigma A$ couple the two unknowns; the coil enters as the right-hand side of the real part:

```python
def eddy(Ar, Ai, vr, vi, r, z, sigma, js):
    """curl curl A - i W sigma A = J for A = (Ar + i Ai) e_theta(r, z): the real and imaginary weak forms, ring measure r."""
    (ar, ai, wr, wi) = (f.bind(x=r, y=z) for f in (Ar, Ai, vr, vi))
    D = lambda f: f.x + f / r  # (1/r) d(rA)/dr = B_z
    curl2 = lambda a, w: (a.y * w.y + D(a) * D(w)) * r / MU0
    return [curl2(ar, wr) + sigma * W * ai * wr * r - js * wr * r, curl2(ai, wi) - sigma * W * ar * wi * r]
```

## The coupling is the term list

The conductivity is an expression of the temperature unknown, written once and used twice: in the field equation and
in the Joule heat $Q$, which is the single link from the field to the temperature. The field has no time derivative
(at 10 kHz it follows the temperature instantly, while the billet heats over minutes), so only the temperature carries an
initial condition and every step finds the field belonging to the present temperature. The axis ($A=0$) and the far edge of
the air box ($A=0$) are the Dirichlet conditions, and the billet loses heat to the air through its surface:

```python
dot = lambda f, g: f.x * g.x + f.y * g.y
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
traj = np.asarray(fem.solve(nonlinear=jno.solve.newton(direct=True), linear=jno.solve.lu(backend="host")).eval())
```

Each of the 60 backward-Euler steps of 2 s is solved by Newton on a direct tangent that carries $\partial Q/\partial T$ and
$\partial\sigma/\partial T$ in the field equation, so the field is re-solved as the billet heats, not frozen at its
cold value. 45,716 degrees of freedom in all.

The numbers are plainly stated representative values, not a calibrated material: the billet is an **austenitic steel**
(non-magnetic, $\mu=\mu_0$) with $\sigma_0=1.4\times10^{6}$ S/m, a conductivity that falls by 0.07 % per kelvin,
$\rho c=3.95\times10^{6}$ J/(m$^3$ K), $k=20$ W/(m K), and it loses heat to 20 °C air with a lumped
$h=25$ W/(m$^2$ K). At 10 kHz the skin depth $\delta=\sqrt{2/(\omega\mu\sigma)}$ is 4.25 mm cold and about 5 mm at 500 °C.

## The checks

**The heat balances.** The rows of a term tested with a function add up to its integral (the test functions sum to one), so
every power can be read off the term list. At every step the absorbed power equals the change of the stored heat per time
plus the heat lost at the surface, to 2.9e-09 (relative); over the run the billet absorbs 650 kJ, stores 625 kJ and loses 25.0 kJ.
**The coil's power matches.** The coil delivers $\tfrac12\omega\int J\,\mathrm{Im}A\,dV$; it equals the Joule power in the billet, to 2.4e-11.
Both are bookkeeping of the same discrete solution, so they test the coupling but not the field equation itself.

```python
row = lambda e, k: 2 * np.pi * np.asarray(fem.eval(e, traj[k])).sum()
absorbed = lambda k: row(Q * sb * r, k)
stored = lambda k: row(d.chi * RHO_C * (Tb - T0) * sb * r, k)
lost = lambda k: row(H_LOSS * (Tw - T0) * sw * wet[0], k)
delivered = lambda k: row(0.5 * W * d.js * vi.bind(x=r, y=z) * Aib * r, k)  # the coil's power: (1/2) W int J Im(A) dV
```

**The field against an exact solution.** A long cylinder in a uniform axial field $H_0$ has the field
$A_\theta=\mu_0H_0\,J_1(kr)/(k\,J_0(ka))$ with $k=(1+i)/\delta$, the Bessel solution with a complex argument. The same `eddy`
terms on a slice of the rod, with the field entering as the surface condition $\frac1r\partial_r(rA)=\mu_0H_0$ (a boundary
term), reproduce it with a relative $L^2$ error of 1.5e-05 over the nodes ($a/\delta=5.9$, so the skin is well resolved). The
Joule power of the solution agrees with the Poynting flux through the surface, $\pi a\,\omega H_0\,\mathrm{Im}A(a)$ per
unit length, to 9.0e-07.

```python
assert heat_err < 1e-6 and coil_err < 1e-6
assert field_err < 1e-3 and abs(joule / poynting - 1) < 1e-2
```

## What it produces

The coil delivers 5015 W at the first step, **rising** to 5760 W at the end: as the steel warms, its conductivity
falls, the skin deepens and the surface resistance $\sqrt{\omega\mu/2\sigma}$ grows, so the same current heats faster.
The hottest node goes from 20 to 644 °C in 120 s. The heat is made in the outer 5 mm and conducted inward, so the surface leads
at first: at 30 s the surface at mid-length is at 209 °C and the axis at 96 °C, at 60 s 353 and 234 °C, and at 120 s 640 and 521 °C. The
ends lag: the hottest node is at the surface at mid-length, and the corner of the billet is at 559 °C and the axis of its end face at 457 °C, because
the coil's field weakens towards the ends and the end faces also lose heat. The air next to the coil carries the strongest $|A|$; inside the billet the field is screened out
within a few skin depths, so the picture draws the temperature there and $|A|$ only in the air.

## What this model is not

- **Non-magnetic steel.** A ferritic or carbon steel has $\mu_r$ of order 100 until its Curie point near 770 °C, with
  a skin depth ten times thinner, and $\mu$ depends on the field too. This tutorial uses an austenitic steel to keep $\mu=\mu_0$.
- **A fixed coil current.** A real inverter holds power or voltage, not current; the coil here is a prescribed current
  density with no resistance, no eddy currents or proximity effect in the copper and no cooling.
- **A closed air box.** $A=0$ on the edge of a box of 0.20 m by 0.25 m pins the field there; the box is large next to the
  coil (0.06 m by 0.2 m) but not infinite.
- **The surface loss is one lumped coefficient** for convection and radiation together, and the properties other than $\sigma$
  do not vary with temperature. The figures show the mechanism, not a furnace.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/induction_heating_billet.py:code"
    ```
