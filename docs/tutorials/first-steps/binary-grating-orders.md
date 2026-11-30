# A binary grating: where the diffraction orders go

<span class="tutorial-tag">RCWA</span> [:material-download: `binary_grating_orders.py`](binary_grating_orders.py){ .tutorial-download download="binary_grating_orders.py" }

A plane wave hits a periodic slab at normal incidence: a high-index ridge filling half of each unit cell. While
the period is shorter than the wavelength only the straight-through beam exists, and the slab acts as a uniform
layer; that is the regime metasurfaces work in. Once the period passes one wavelength the $\pm1$ orders open, and
the same slab sends most of the light it transmits sideways.

![Animation over the grating period from 0.55 to 2 wavelengths. Top: transmitted zeroth order, the sum of the two first orders and the reflectance against the period, with a marker moving along the curves; the first orders are flat at zero until the period reaches one wavelength and then switch on. Bottom: the field intensity in a vertical slice through the cell, repeated to fill the width, with the high-index ridges outlined in white and light entering from the top.](binary_grating_orders.gif)

Top: the efficiencies against the period. Bottom: $|E|^2$ on a vertical slice through the cell, in units of the
incident intensity.

## The problem

The scalar Helmholtz equation in a cell of period $\Lambda$, with Floquet periodicity in $x$ and $y$, a plane wave
coming in from below and radiation conditions top and bottom:

$$\nabla\!\cdot\nabla u + k_0^2\,\varepsilon(x)\,u = 0 .$$

The **grating equation** decides which orders escape as propagating waves:

$$\sin\theta_m = \sin\theta_i + m\,\frac{\lambda}{\Lambda}
\qquad\Longrightarrow\qquad
\text{order } m \text{ propagates} \iff \left|m\,\frac{\lambda}{\Lambda}\right| \le 1 .$$

So the $\pm1$ orders switch on at $\Lambda=\lambda$, the **Rayleigh anomaly**.

## The jNO code

The term list is the weak form you would hand `jno.fem`, with nothing RCWA-specific in it:

```python
rc = jno.rcwa(
    [
        jno.np.inner(grad(u), grad(v)) - K0**2 * eps * u * v,  # ∇u·∇v − k₀²ε u v = 0
        -1j * K0 * u(*top) * v(*top),  # radiation out through the top
        -(1j * K0 * u(*bottom) - 2j * K0) * v(*bottom),  # plane wave in, radiation out at the bottom
        u(*left) - u(*right),  # Floquet periodicity in x
        u(*front) - u(*back),  # and in y
    ],
    orders=orders,
    grid=grid,
)  # rc.spec holds what was inferred from the list
sol = rc.solve()
```

`jno.rcwa` reads everything else from the list: the period from the Floquet ties, the ambients from the two
radiation faces, the layers and $\varepsilon$ from the volume coefficient, the wavelength from $\varepsilon$ in the
superstrate, and the **polarization** from the equation (the ridges run along $y$, so the scalar field is $E_y$, TE).
Only the truncation is yours: `orders` Fourier terms and a `grid` to sample $\varepsilon$ on. Because `eps` is an
analytic `jno.fn`, it is sampled on that grid directly, and the mesh only carries the tags. `rc.spec` shows what
was inferred:

```text
RcwaSpec(period=(1.5, 0.3), layers=3, wavelength=1.0, k_in=(0.0, 0.0), source_face='bottom')
rc.spec.polarization       (0j, (1+0j))   # E along y
```

## Result

```text
Λ = 0.6: grating equation allows m ∈ [0]
  R = 0.00323   T = 0.99677   R + T = 1.000000
Λ = 1.5: grating equation allows m ∈ [-1, 0, 1]
  R = 0.84594   T = 0.15406   R + T = 1.000000
  T(-1) = 0.06879   T(+0) = 0.01648   T(+1) = 0.06879
```

At $\Lambda=1.5$ the reflectance is within $2\times10^{-3}$ of an independent RCWA with exact Fourier coefficients
(0.8441). The script asserts:

| check | holds to |
|---|---|
| energy conservation $R+T=1$ (lossless) | $10^{-15}$ |
| orders outside $\lvert m\lambda/\Lambda\rvert\le1$ carry no power | exactly `0.0` |
| mirror symmetry $T(+1)=T(-1)$ at normal incidence | $10^{-10}$ |
| the propagating orders sum to $T$ | $10^{-6}$ |

Every efficiency is a differentiable JAX scalar, so a `jno.np.parameter` in `eps` turns this into an inverse-design
problem; see [RCWA](../../methods/rcwa.md).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/binary_grating_orders.py:code"
    ```
