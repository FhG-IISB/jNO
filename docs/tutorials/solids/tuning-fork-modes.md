# A tuning fork: its modes from a 3-D eigenproblem

<span class="tutorial-tag">FEM</span> [:material-download: `tuning_fork_modes.py`](tuning_fork_modes.py){ .tutorial-download download="tuning_fork_modes.py" }

A steel tuning fork rings at one clean pitch because its lowest mode is the prongs swinging towards and away from
each other, with the bend and the stem almost still. The fork is built in a few lines of `jno.shape` and sized so that
this mode is at 440 Hz, concert A.

![A steel tuning fork lying on a white ground, stem to the left, its two prongs opened apart in its 440 hertz mode and drawn in a viridis colour map of the computed displacement magnitude from 0 at the stem and bend to 5 millimetres at the prong tips. The animation shows one period of the mode, the prongs swinging towards and away from each other.](tuning_fork_modes.gif)

One period of the 440 Hz mode, drawn with an amplitude of 5 mm and coloured by the displacement magnitude.

## The problem

The free vibration of a linear elastic body:

$$K\varphi=\omega^2M\varphi,\qquad K:\ \int\sigma(u):\varepsilon(v),\qquad M:\ \int\rho\,u\cdot v,\qquad \sigma(u)=\lambda(\nabla\!\cdot u)I+2\mu\,\varepsilon(u),$$

steel with $E=200$ GPa, $\nu=0.3$, $\rho=7850$ kg/m³. The prongs are 5 mm thick, 7 mm deep and 88.8 mm long, on a stem of
6 mm diameter. The stem is free, as a fork is when struck. A prong clamped at its root would be a cantilever with

$$f=\frac{1.875^2}{2\pi L^2}\,\frac{cT}{\sqrt{12}},\qquad c=\sqrt{E/\rho} .$$

## The jNO code

The U is a disk and a rectangle minus a slot of the same shape, extruded to the depth, with a cylinder fused under the
bend:

```python
def fork(h):
    """The fork: a U with two straight prongs, extruded to its depth, and a round stem under the bend."""
    outer = jno.shape.disk(0, 0, W / 2) | jno.shape.rect(-W / 2, 0, W / 2, L)
    slot = jno.shape.disk(0, 0, GAP / 2) | jno.shape.rect(-GAP / 2, 0, GAP / 2, L + 1)
    stem = jno.shape.cylinder(0, -W / 2 + 1, B / 2, 0, -(L_STEM + 1), 0, R_STEM)
    return ((outer - slot).extrude(B) | stem).sized(h).domain()
```

A free body needs no boundary condition, so the stiffness alone is the operator, and shift-invert finds the modes
near the fundamental (`clamped` is only for the prong check below):

```python
stiffness = lam * tr(eps(u)) * tr(eps(v)) + 2 * mu * ddot(eps(u), eps(v))  # sigma(u) : eps(v)
mass = rho * jno.np.inner(u.bind(x=x, y=y, z=z), v.bind(x=x, y=y, z=z))
cx, cy, cz, _ = d.variable("clamp", where=clamped or (lambda x, y, z: x > 1e9), split=True)
K = jno.fem([stiffness] + ([u(cx, cy, cz) - (0.0, 0.0, 0.0)] if clamped else []))  # a free body has no condition
w2, X = K.eigs(mass=[mass], k=k, sigma=(2 * np.pi * f0) ** 2)  # K phi = omega^2 M phi, shift-invert about f0
```

## Result

![The first six vibration modes of the fork, each drawn at its extreme in Blender and coloured by the displacement magnitude in viridis from 0 to 5 millimetres: 440 hertz, prongs open and close; 817 hertz, prongs twist out of plane in opposite directions; 1384 hertz, both prongs sway the same way in the plane; 1760 hertz, both prongs flex out of the plane together; 2751 hertz, the overtone of the fundamental with a node along each prong; 3428 hertz, the second sway mode.](tuning_fork_modes.png)

The fundamental is at 440.0 Hz; its overtone at 2751 Hz is 6.25 times higher, close to the beam ratio
$(4.694/1.875)^2=6.27$.

| check | result |
|---|---|
| six rigid-body modes | at zero |
| fundamental, 2 mm against 1.25 mm mesh | 441.97 / 439.99 Hz (0.45 %) |
| one prong clamped at its root, 3-D against beam theory | 517.7 / 517.0 Hz |
| fork against the clamped prong | 0.85 (the bend gives and carries the stem) |
| symmetry of the fundamental about the mid-plane | $s=+1.00$ |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/solids/tuning_fork_modes.py:code"
    ```
