# Time-harmonic Maxwell: an in-plane vector field

<span class="tutorial-tag">FEM</span> [:material-download: `maxwell_2d_vector.py`](maxwell_2d_vector.py){ .tutorial-download download="maxwell_2d_vector.py" }

Frequency-domain Maxwell for the in-plane electric field $E = (E_x, E_y)$ (TE polarisation) is the
**curl–curl** equation

$$ \nabla\times(\nabla\times E) \;-\; k^2\,E \;=\; J, \qquad k^2 = \omega^2\mu\varepsilon, $$

with $E$ **complex-valued** ($k^2$ is complex in a lossy medium). This is the genuine *vector* complex
problem, not a scalar Helmholtz.

![Animation of the magnitude of the electric field over one period on a blue-to-yellow scale: dark nodes where the field vanishes drift across the square as the phase advances, and the bands between them swell and fade.](maxwell_2d_vector.gif)

The solve gives the complex amplitude $E$. The animation shows the magnitude of the real field at time $t$,
$|E(t)|=\sqrt{\mathrm{Re}(E_x e^{-i\omega t})^2+\mathrm{Re}(E_y e^{-i\omega t})^2}$, over one period, computed from
that amplitude (each frame is exact), on one colour range. The quadratic (P2) field is drawn on the mesh
cut once more through its edge-midpoint nodes, where it is exactly the piecewise-linear interpolant of its
nodal values.

## A complex field is one symbol: `complex=True`

`d.unknown.vector(2, order=2, complex=True)` is a **complex** vector unknown. You write the weak form once
with ordinary complex algebra (`*` is the complex product, `1j` is just the imaginary unit, `.real` /
`.imag` / `.conj` / `.dot`), and `jno.fem` lowers `weak.real` for you. Under the hood a complex vector is
carried as **two coupled real vector fields** $(E_r, E_i)$, 4 real DOFs per node, and the real-part lowering
lands on the **coupled multifield system** `jno.fem` already assembles for the two-temperature and Stokes
examples. There is no separate "complex solver": one notion of complex, `1j` everywhere, the tracer carries
the rest.

```python
E = d.unknown.vector(2, order=2, complex=True)
v = E.test()
Eb, vb = E.bind(x=x, y=y), v.bind(x=x, y=y)

curl = lambda F: F.x[1] - F.y[0]  # dFy/dx - dFx/dy (grad-then-index)
div = lambda F: F.x[0] + F.y[1]

weak = curl(Eb) * curl(vb) + KR * div(Eb) * div(vb) - k2 * Eb.dot(vb) - (J[0] * vb[0] + J[1] * vb[1])
```

`weak.real` is one expression whose real part mixes both test fields; `jno.fem` distributes it into the
per-field ($E_r$, $E_i$) blocks automatically. Two details for a **nodal** (Lagrange) discretisation of
curl–curl:

- the scalar curl is `F.x[1] - F.y[0]`, *grad-then-index*, because the backend differentiates the trial, not
  a component of it (`F[1].x` is not supported);
- nodal elements need a **grad–div penalty** $+\,s\,(\nabla\!\cdot E)(\nabla\!\cdot v)$ (the `KR * div(Eb) * div(vb)`
  term) to suppress the spurious curl kernel. It is **consistent** here because the exact field is
  divergence-free, so the penalty vanishes at the solution. With it, P1 converges $\sim\!\mathcal{O}(h^2)$
  and **P2 is essentially exact**.

## What to notice

- **Verified, not asserted:** a manufactured divergence-free $E$ with $\mathrm{Re}(E)\neq\mathrm{Im}(E)$ and a
  genuinely complex $k^2 = 30 + 4i$ (so the real and imaginary parts truly couple); the forcing $J$ is the
  closed form of $\nabla\times\nabla\times E-k^2E$. On a mesh of size 0.025 (30 244 DOFs) at P2 the recovered
  field matches the closed-form $E$ to a relative $L^2$ error of $2.1\times10^{-5}$.
- The Dirichlet data are written per component (four terms), the one spelling that reads a
  coordinate-dependent vector value correctly today.
- **Generality by reuse:** complex lowers onto the coupled-multifield path, so it inherits linear,
  nonlinear and transient for free.
- Honest scope: this uses nodal Lagrange elements with grad–div stabilisation (the right tool for a smooth
  field); general Maxwell with reentrant corners wants Nédélec edge elements.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/maxwell_2d_vector.py:code"
    ```
