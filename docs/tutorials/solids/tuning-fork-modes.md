# A tuning fork: its modes from a 3-D eigenproblem

<span class="tutorial-tag">FEM</span> [:material-download: `tuning_fork_modes.py`](tuning_fork_modes.py){ .tutorial-download download="tuning_fork_modes.py" }

A steel tuning fork rings at one clean pitch because its lowest vibration mode is the prongs swinging towards and away
from each other, with the U-bend and the stem almost still. Here the fork is built in a few lines of `jno.shape`
(a U, extruded to its depth, and a round stem), and its modes are the 3-D eigenproblem of linear elasticity,

$$K\varphi=\omega^2M\varphi,\qquad K:\ \int\sigma(u):\varepsilon(v),\qquad M:\ \int\rho\,u\cdot v,\qquad \sigma(u)=\lambda(\nabla\!\cdot u)I+2\mu\,\varepsilon(u).$$

The dimensions are chosen so that this fundamental mode is at **440 Hz**, concert A: prongs 5 mm thick (in the plane of the
U) and 7 mm deep, a 5 mm gap, **88.8 mm** long, on a 45 mm stem of 6 mm diameter. The steel is $E=200$ GPa, $\nu=0.3$,
$\rho=7850$ kg/m³. The **stem is free**: a fork is struck and let ring, held lightly or rested on a table, and the
fundamental has a node near the stem, so a free body is the honest model; a clamped stem would add a constraint that
the real fork does not have. A free body has six rigid-body modes at zero frequency, which the check looks for.

![A steel tuning fork lying on a white ground, stem to the left, its two prongs opened apart in its 440 hertz mode and drawn in a viridis colour map of the computed displacement magnitude from 0 at the stem and bend to 5 millimetres at the prong tips. The animation shows one period of the mode, the prongs swinging towards and away from each other.](tuning_fork_modes.gif)

*One period of the 440 Hz mode, slowed down and rendered with Blender. The shape is normalised to a largest displacement of 1 and drawn with
an amplitude of **5 mm**, far larger than any real ring (the amplitude of a free vibration is arbitrary; only the shape
and the frequency are computed). The colour is the displacement magnitude on one scale, 0 to 5 mm.
The surface is the computed quadratic field: each boundary triangle is cut through the edge-midpoint nodes of the P2 element.*

## The fork, and the modes of a free body

The U is a disk and a rectangle, minus a slot of the same shape; extruded to the depth it is the fork, and the stem is a
cylinder fused under the bend. The same function builds the mesh at any size. The stiffness is written once as the equation,
the mass is the second form, and a free body needs no boundary condition, so the stiffness alone is the operator; the
modes nearest 200 Hz are found by shift-invert (`sigma`), which brings out the six zeros of the rigid-body motions too:

```python
def fork(h):
    """The fork: a U with two straight prongs, extruded to its depth, and a round stem under the bend."""
    outer = jno.shape.disk(0, 0, W / 2) | jno.shape.rect(-W / 2, 0, W / 2, L)
    slot = jno.shape.disk(0, 0, GAP / 2) | jno.shape.rect(-GAP / 2, 0, GAP / 2, L + 1)
    stem = jno.shape.cylinder(0, -W / 2 + 1, B / 2, 0, -(L_STEM + 1), 0, R_STEM)
    return ((outer - slot).extrude(B) | stem).sized(h).domain()
```

```python
    stiffness = lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))  # sigma(u) : eps(v)
    mass = rho * jno.np.inner(u.bind(x=x, y=y, z=z), v.bind(x=x, y=y, z=z))
    cx, cy, cz, _ = d.variable("clamp", where=clamped or (lambda x, y, z: x > 1e9), split=True)
    K = jno.fem([stiffness] + ([u(cx, cy, cz) - (0.0, 0.0, 0.0)] if clamped else []))  # a free body has no condition
    w2, X = K.eigs(mass=[mass], k=k, sigma=(2 * np.pi * f0) ** 2)  # K phi = omega^2 M phi, shift-invert about f0
```

(The `clamped` argument is for the reference below; for the fork it is empty.) The units are N, mm, tonne and s, so the
density is in t/mm³ and the stiffness in MPa, and frequencies come out in Hz after $\omega/2\pi$. Float64 is on, because
the soft modes are small differences of large numbers.

## The modes

![The first six vibration modes of the fork, each drawn at its extreme in Blender and coloured by the displacement magnitude in viridis from 0 to 5 millimetres: 440 hertz, prongs open and close; 817 hertz, prongs twist out of plane in opposite directions; 1384 hertz, both prongs sway the same way in the plane; 1760 hertz, both prongs flex out of the plane together; 2751 hertz, the overtone of the fundamental with a node along each prong; 3428 hertz, the second sway mode.](tuning_fork_modes.png)

The fundamental (440.0 Hz) is the only low mode in which the stem stays put. The next modes are 817 Hz (the prongs bending
out of the plane in opposite directions), 1384 Hz (both prongs swaying the same way, with the stem moving) and 1760 Hz (both
flexing out of the plane); the first **overtone** of the fundamental is at 2751 Hz, 6.25 times higher, as a beam's
second bending mode is: the beam ratio is $(4.694/1.875)^2=6.27$.

## The checks

**Mesh convergence.** On a 2 mm mesh (34,329 DOFs) the fundamental is 441.97 Hz, on a 1.25 mm mesh (118,032 DOFs) 439.99 Hz:
0.45 % apart, and the other modes shown move by under 0.6 %. The six rigid-body modes come out at zero.

**Beam theory, and where the fork differs.** A prong of length $L$ clamped at the start of the bend is a cantilever whose first
bending frequency is $f=\frac{1.875^2}{2\pi L^2}\sqrt{\frac{EI}{\rho A}}=\frac{1.875^2}{2\pi L^2}\frac{cT}{\sqrt{12}}$ for a rectangle of
thickness $T$ and speed of sound $c=\sqrt{E/\rho}$: 517.0 Hz. The same prong as a 3-D body clamped at one end gives
517.7 Hz (0.14 % higher, inside the 5 % asserted for Euler-Bernoulli beam theory). The **fork is not a clamped
cantilever**: its prongs are joined by a U-bend that itself flexes and carries the stem, so the "clamp" gives and the fork is lower. It rings at
440.0 Hz, 0.85 of the clamped value; the check asserts a ratio between 0.8 and 1.0, below the clamped frequency by
the compliance of the bend.

```python
prong = jno.shape.box(0, 0, 0, T, L, B, size=1.25).domain()
clamped = vibration(prong, 3, 0.9 * beam, clamped=lambda x, y, z: y < 1e-9)[1][0]  # the lowest of its modes
```

**Symmetry.** The fundamental has the prongs moving oppositely about the mid-plane of the fork, $x=0$:
$u(-x,y,z)=s\,(-u_x,u_y,u_z)(x,y,z)$ with $s=+1$ for a symmetric mode. Evaluating the computed field at the mirror image of every node
gives $s=+1.00$ for the fundamental and $s=+1,-1,-1,+1,+1,-1,-1,+1$ for the eight lowest modes, and the
mirrored field matches the mode to within the 5 % asserted (the mesh itself is not symmetric).

```python
assert f[:6].max() < 1e-2 * f[6], "six rigid-body modes (three translations, three rotations) have no frequency"
assert abs(runs[2.0][1][6] / f[6] - 1) < 0.01  # the coarser mesh changes the fundamental by under 1 %
assert abs(clamped / beam - 1) < 0.05  # the 3-D prong is a cantilever, to the accuracy of beam theory
assert 0.8 < f[6] / beam < 1.0  # the fork is lower: its bend gives and carries the stem
assert s[0] > 0.95 and defect[0] < 0.05  # the fundamental is symmetric: the prongs swing towards and away from each other
```

## What this model is not

- **Only the shape and the pitch.** The amplitude, the damping that sets how long it rings, the sound radiated and the
  support at the stem are not in a free-vibration eigenproblem; the figures draw the shape at an arbitrary, large amplitude.
- **Stress is not drawn.** jNO has no public nodal derived field for a vector solution yet, so the colour is the displacement
  (a known gap); the displacement shows the mode and its nodes equally well.
- **The dimensions are chosen**, not measured from a particular fork: real forks differ in section, in the shape of the
  bend and in the steel (an alloy, with a slightly different $E/\rho$), and are tuned by filing the prongs.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/tuning_fork_modes.py:code"
    ```
