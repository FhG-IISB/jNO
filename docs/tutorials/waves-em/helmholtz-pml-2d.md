# Helmholtz with a perfectly matched layer

<span class="tutorial-tag">FEM</span> [:material-download: `helmholtz_pml_2d.py`](helmholtz_pml_2d.py){ .tutorial-download download="helmholtz_pml_2d.py" }

A point source radiates waves outward. In a closed box they would bounce off the walls into a standing pattern; a
**perfectly matched layer** (PML) around the box absorbs them without reflection, so the truncated box behaves like
open space.

![Animation of the wave over one period on a brown-green scale. Left, with the PML: concentric rings run outward from the source and fade into the frame, inside the dashed interface and beyond it. Right, without the PML: the rings reflect off the walls and form a standing pattern.](helmholtz_pml_2d.gif)

$\mathrm{Re}(u\,e^{-i\omega t})$ over one period, with the PML (left; the dashed square is its interface) and without
it (right).

## The problem

The Helmholtz equation $-\Delta u - k^2u = f$ with a narrow Gaussian source. The PML is a complex coordinate stretch
$s_x=1+i\,\sigma_x(x)/k$, $s_y=1+i\,\sigma_y(y)/k$, with $\sigma$ ramping up in a frame and zero in the physical core,
which gives the weak form

$$\int \frac{s_y}{s_x}\,\partial_xu\,\partial_xv + \frac{s_x}{s_y}\,\partial_yu\,\partial_yv - k^2 s_xs_y\,u\,v - f\,v\;dA = 0,$$

with complex coefficients and a complex solution.

## The jNO code

A `1j` in a coefficient is the only signal that the problem is complex; the stretched operator reads as written:

```python
Sx, Sy = 1 + 1j * sx / k, 1 + 1j * sy / k  # the complex coordinate stretch
f = jno.np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.025**2))  # a narrow Gaussian source
weak = (Sy / Sx) * ub.x * vb.x + (Sx / Sy) * ub.y * vb.y - k**2 * Sx * Sy * ub * vb - f * vb
fem = jno.fem([weak, u(*b) - 0.0], quad_degree=3)
```

`fem.is_complex` is then `True` and `fem.solve()` returns a `complex128` field. `jno.fem` assembles the real and
imaginary parts and solves the real-equivalent block
$\begin{bmatrix}A_r&-A_i\\A_i&A_r\end{bmatrix}\begin{bmatrix}u_r\\u_i\end{bmatrix}=\begin{bmatrix}b_r\\b_i\end{bmatrix}$.

## Result

A converged PML leaves the field in the physical core independent of the absorber strength. On a mesh of size 0.01
(23 654 real unknowns), raising $\sigma_0$ from 40 to 60 changes the core field by $9.6\times10^{-4}$ (relative).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/helmholtz_pml_2d.py:code"
    ```
