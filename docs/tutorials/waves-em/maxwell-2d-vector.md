# Time-harmonic Maxwell: an in-plane vector field

<span class="tutorial-tag">FEM</span> [:material-download: `maxwell_2d_vector.py`](maxwell_2d_vector.py){ .tutorial-download download="maxwell_2d_vector.py" }

An electric field oscillating in a lossy medium, in the plane: a complex vector unknown, written with ordinary
complex algebra and checked against a manufactured solution.

![Animation of the magnitude of the electric field over one period on a blue-to-yellow scale: dark nodes where the field vanishes drift across the square as the phase advances, and the bands between them swell and fade.](maxwell_2d_vector.gif)

The magnitude of the real field $|\mathrm{Re}(E\,e^{-i\omega t})|$ over one period, computed from the complex amplitude.

## The problem

Frequency-domain Maxwell for the in-plane field $E=(E_x,E_y)$ is the curl–curl equation

$$\nabla\times(\nabla\times E) - k^2\,E = J,\qquad k^2 = \omega^2\mu\varepsilon = 30+4i,$$

with a complex $k^2$ in a lossy medium. Nodal elements take a grad–div penalty $s\,(\nabla\cdot E)(\nabla\cdot v)$
against the spurious curl kernel; it is consistent here because the exact field is divergence-free.

## The jNO code

`complex=True` makes the unknown complex, and the weak form is written once with complex algebra (`1j`, `.real`,
`.imag`, `.conj`, `.dot`):

```python
E = d.unknown.vector(2, order=2, complex=True)
v = E.test()
Eb, vb = E.bind(x=x, y=y), v.bind(x=x, y=y)

curl = lambda F: F.x[1] - F.y[0]  # dFy/dx - dFx/dy (grad-then-index)
div = lambda F: F.x[0] + F.y[1]

weak = curl(Eb) * curl(vb) + KR * div(Eb) * div(vb) - k2 * Eb.dot(vb) - (J[0] * vb[0] + J[1] * vb[1])
```

A complex vector is carried as two coupled real vector fields, so it inherits the linear, nonlinear and transient
paths of the coupled multifield system.

## Result

With a manufactured divergence-free $E$ whose real and imaginary parts differ, on a mesh of size 0.025 (30 244
unknowns, P2): rel. $L^2$ error $2.1\times10^{-5}$ against the closed form.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/maxwell_2d_vector.py:code"
    ```
