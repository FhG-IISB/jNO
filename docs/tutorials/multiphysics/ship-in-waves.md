# A ship in ocean waves

<span class="tutorial-tag">FEM</span> <span class="tutorial-tag">Coupling</span> [:material-download: `ship_in_waves.py`](ship_in_waves.py){ .tutorial-download download="ship_in_waves.py" }

A 60 m ship floats free in oblique waves of 36 m length that meet its bow 40° off the centre line. The hull reflects
the wave on its weather side and leaves a shadow in its lee; the ship, held by nothing but the water, surges, sways,
heaves, rolls, pitches and yaws, and the waves its own motion makes join the sea. Along the hull the pressure and the
inertia add up to the bending moment of the hull girder, and beam theory turns it into the stress in the deck.

![The sea surface in oblique waves as a lit three-dimensional surface, drawn over one wave period, with a 60 m ship floating in it. The waves travel towards the upper right and meet the ship's bow, at the left, 40 degrees off its centre line; the surface is coloured by elevation from -0.6 m (brown) to 0.6 m (teal). The ship rolls and pitches with the waves; around it the sea carries the wave the hull reflects on the weather side, the shadow behind it and the waves it radiates. The deck is coloured by its computed stress, red in tension and blue in compression, and the strip under the sea shows the same stress along the ship.](ship_in_waves.gif)

The computed sea surface around the ship over one wave period: the incident wave, the wave the held hull scatters
and the waves the moving hull radiates. Heave and the rotations are drawn four times larger than true. The deck is
coloured by its computed stress.

![Two plan views of the whole computed sea, 500 m by 500 m, over one wave period, on the same brown-teal colour map. Left: the sea surface, the incident wave with the ship's reflection (the checker pattern, where the reflected wave crosses the incident one) and its shadow. Right: only what the ship adds, the scattered and radiated elevation on its own colour range: a reflected wave on the weather side that leaves to the lower right and crosses the incident wave, a quiet shadow in the lee to the upper right, and rings spreading from the hull. The ship is the dark shape at the centre; the arrow gives the direction of the incident wave.](ship_in_waves_added.gif)

The whole sea, 500 m by 500 m. Left: the surface. Right: only what the ship adds, the scattered and radiated waves.

## The problem

**The water** is linear potential flow at the wave frequency. With $\psi=\phi_t=\mathrm{Re}(\hat\psi e^{i\omega t})$, the
elevation is $\eta=-\psi/g$ and the pressure $p=-\rho\psi$:

$$\Delta\hat\psi=0,\qquad \hat\psi_z=\frac{\omega^2-\nu^2-2i\omega\nu}{g}\,\hat\psi\ \text{on the free surface},\qquad \hat\psi_n=g\ \text{on the hull},\qquad \omega^2=gk\tanh kh,$$

with $\nu$ a damping zone that rises from 0 to $\omega$ over two wave lengths at the rim, a numerical beach. The solves
are for what the ship adds, so the beach only sees outgoing waves. With the hull held still, $g=-\partial_n\hat\psi_\text{inc}$
(diffraction); moving it with a unit motion in mode $j$, $g=-\omega^2\,(\mathbf m_j\cdot\mathbf n)$ (radiation).

**The ship** is a rigid body of the mass of the water it displaces, with hydrostatic stiffness $C$ and mass $M$. The
diffraction pressure gives the exciting force $\hat F$, the six radiation pressures the force matrix $Q$ (added mass and
damping), and the motion follows from

$$\left(C - \omega^2 M - Q\right)\hat X = \hat F .$$

**Two exact checks.** The Haskind relation gives the exciting force from the radiation fields alone,
$F_k = -\rho\!\int\hat\psi_\text{inc}\,(\mathbf m_k\!\cdot\!\mathbf n)\,dS + (\rho/\omega^2)\!\int\hat\psi_k\,\partial_n\hat\psi_\text{inc}\,dS$, and the
power the ship sends into the sea must leave through the damping zone:

$$\frac{\rho}{2\omega}\,\mathrm{Im}\oint\hat\psi_s^*\,\partial_n\hat\psi_s\,dS = \frac{\rho}{2\omega}\int\frac{2\omega\nu}{g}\,|\hat\psi_s|^2\,dS .$$

## The jNO code

**The hull** is the waterplane extruded down and cut by a rounded section (`&` is the intersection), and the sea is a
box of water minus the hull, graded towards it:

```python
hull = jno.shape.polygon(plan).extrude(T + 1).translate((0, 0, -T))
hull &= jno.shape.polygon(section).extrude(L + 4).rotate((0, 0, 0), (1, 1, 1), 2 * np.pi / 3).translate((-L / 2 - 2, 0, 0))
...
dom = (jno.shape.box(-xc - spw, -xc - spw, -H, xc + spw, xc + spw, 0) - hull).sized(size).domain()
```

**The tank** is one function: Laplace, the free surface with its complex damping coefficient, and the flux through the
hull. With a different flux it is the diffraction problem or one of the six radiation problems:

```python
def tank(r, flux, w=W, strength=1.0):
    """Laplace for psi in the tank, the free surface with a damping zone, and psi_n = flux on the wall (hull or wavemaker)."""
    psi = r.dom.unknown.scalar(order=2)  # quadratic elements: the phase error of a wave goes with (k h)^4
    v = psi.test()
    at = lambda f, c: f.bind(x=c[0], y=c[1], z=c[2])
    nu = (
        strength
        * w
        * jno.np.maximum(jno.np.maximum(jno.np.abs(r.surf[0]), jno.np.abs(r.surf[1])) - r.xc, 0) ** 2
        / r.spw**2
    )
    grad = lambda f: jno.np.jacobian(at(f, r.inside), list(r.inside))
    fem = jno.fem(
        [
            jno.np.inner(grad(psi), grad(v)),  # Laplace
            -(w**2 - nu**2 - 2j * w * nu) / G * at(psi, r.surf) * at(v, r.surf),  # psi_z = (w^2 - nu^2 - 2i w nu) psi / g
            -flux(*r.wall, r.n) * at(v, r.wall),
        ]
    )
    state = np.asarray(fem.solve(linear=lu))
    return SimpleNamespace(fem=fem, psi=psi, v=v, state=state, r=r)
```

**The forces** are read at the hull nodes with `fem.eval`, the pressure times the normal velocity of each mode:

```python
force = lambda sol, j, extra=lambda x, y, z: 0.0: (
    np.sum(  # the force in mode j on the ship from p = -rho psi, psi = extra + the solved field
        sol.fem.eval(
            -RHO
            * (extra(*sol.r.wall) + at(sol.psi, *sol.r.wall))
            * motion(j, *sol.r.wall, sol.r.n)
            * at(sol.v, *sol.r.wall),
            sol.state,
        )
    )
)
```

## Result

799 483 complex unknowns (P2 on 473 903 tetrahedra), seven solves. A wave of amplitude 0.6 m moves the ship by 0.04 m
in surge, 0.05 m in sway, 0.04 m in heave, 1.35° in roll, 1.17° in pitch and 0.24° in yaw.

| check | result |
|---|---|
| free wave in an empty strip: wavenumber against the dispersion relation | 0.174302 / 0.174533 |
| hull volume from the wetted surface / from the sections | 2164 / 2167 m³ |
| Haskind: exciting force from the radiation fields | $4.3\times10^{-15}$ |
| added mass and damping matrices symmetric | $7.9\times10^{-16}$ |
| power from the hull = power absorbed by the beach (held hull) | 337 kW = 337 kW |
| beach 1.5 times stronger: change in the exciting force | 0.037 % |
| roll resonance of a frequency scan / from hydrostatics and added inertia | 1.090 / 1.095 rad/s |
| hull girder loads at the stern, where they vanish | 1.0 % of their maxima |

The held hull scatters as much power as 49.7 m of the incident crest carries. The largest bending moment, 2411 kN m,
gives a deck stress of 1.4 MPa.

![The hull girder from the side at the two extreme instants of the cycle, sagging (a trough amidships) and hogging (a crest amidships), at true scale with the computed motion. The hull's side view is coloured by the axial stress in the box section from beam theory, from -1.4 MPa (blue, compression) to 1.4 MPa (red, tension): the deck is in compression and the bottom in tension when the ship sags, the other way round when it hogs. The line is the computed sea surface along the centre line.](ship_in_waves_girder.png)

The axial stress of the hull girder at the instants of largest sagging and hogging, with the computed sea surface
along the centre line.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/ship_in_waves.py:code"
    ```
