# Helmholtz with a perfectly matched layer

<span class="tutorial-tag">FEM</span> [:material-download: `helmholtz_pml_2d.py`](helmholtz_pml_2d.py){ .tutorial-download download="helmholtz_pml_2d.py" }

A time-harmonic radiation problem: a point source radiates outward and a **Perfectly Matched Layer
(PML)** absorbs the outgoing wave with no reflection, so a truncated box behaves like open space. The PML
is a **complex coordinate stretch** $s = 1 + i\,\sigma(x)/k$ ($\sigma$ ramps up in a frame, $0$ in the
physical core), so the weak form has **complex** coefficients and the solution $u$ is complex.

![Animation of the wave over one period on a brown-green scale. Left, with the PML: concentric rings run outward from the source and fade into the frame, inside the dashed interface and beyond it. Right, without the PML: the rings reflect off the walls and form a standing pattern.](helmholtz_pml_2d.gif)

The animation shows $\mathrm{Re}(u\,e^{-i\omega t})$ over one period ($\omega=k$, $c=1$), computed from the complex
solution, so every phase is exact. Both panels share one symmetric colour range, clipped well below the
source's peak so the wavefronts show. The dashed square is the PML interface.

## Complex weak form via `1j`

A `1j` coefficient (Python's native imaginary unit) makes the weak form complex. `jno.fem` then solves the
problem with a **real-equivalent** method: it splits each term into real $\mathrm{Re}$/$\mathrm{Im}$
sub-forms, assembles both through the ordinary real FEM path, solves the block
$\begin{bmatrix}A_r&-A_i\\A_i&A_r\end{bmatrix}\begin{bmatrix}u_r\\u_i\end{bmatrix}=\begin{bmatrix}b_r\\b_i\end{bmatrix}$
and recombines to $u=u_r+i\,u_i$. The PML's anisotropic stretched operator reads directly:

```python
Sx, Sy = 1 + 1j * sx / k, 1 + 1j * sy / k  # the complex coordinate stretch
f = jno.np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.025**2))  # a narrow Gaussian source
weak = (Sy / Sx) * ub.x * vb.x + (Sx / Sy) * ub.y * vb.y - k**2 * Sx * Sy * ub * vb - f * vb
fem = jno.fem([weak, u(*b) - 0.0], quad_degree=3)
```

## What to notice

- A complex coefficient (a `1j`) is the only signal needed: `fem.is_complex` is `True` and
  `fem.solve()` returns a `complex128` field.
- The complex solve uses the **real-equivalent block**; the underlying real FEM backend is never asked to
  assemble a complex matrix.
- **PML quality, no analytic solution required:** a *converged* PML's physical-core field is independent of
  the absorber strength $\sigma_0$. On a mesh of size 0.01 (23 654 real DOFs) the relative change from
  $\sigma_0=40$ to $60$ is $9.6\times10^{-4}$, so the truncation is effectively reflection-free.
- Without the PML ($\sigma_0=0$, $u=0$ walls) the same source sets up a standing-wave cavity pattern, the
  right-hand panel.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/helmholtz_pml_2d.py:code"
    ```
