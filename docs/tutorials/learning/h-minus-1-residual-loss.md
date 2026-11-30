# Residual norms: an H⁻¹ PINN loss

<span class="tutorial-tag">PINN</span> [:material-download: `h_minus_1_residual_loss.py`](h_minus_1_residual_loss.py){ .tutorial-download download="h_minus_1_residual_loss.py" }

A PINN trained on the mean square of the residual clears the fine wiggles of its error at once and then crawls
along the smooth error, which is most of what the solution error is. Measuring the same residual in a weaker norm,
$H^{-1}$, changes which errors the optimiser sees. One line changes.

![Three fields on the unit square in cividis colours, one scale from -3 to 3. Left, the exact solution: a strong positive lobe upper left and a strong negative lobe lower right with weaker oscillations around them. Middle, the network trained on r.mse at step 2000: a smooth tilted blob that misses the lobes. Right, the network trained on the H^-1 loss, which has grown both lobes as the step counter runs from 0 to 2000.](h_minus_1_residual_loss.gif)

The exact solution (left) and the two networks over 2000 Adam steps: trained on `r.mse` (middle) and on the
$H^{-1}$ loss (right).

## The problem

Poisson's equation on the unit square, $-\Delta u=f$, with the exact solution of the SV-PINN paper,
$u=\sin\pi x\sin\pi y\,[\sin(a(x+y))+\sin2\pi x+\cos3\pi y]$, $a=10$. For a second-order operator an error mode of
frequency $k$ enters `r.mse` with weight $\sim|k|^4$. The dual norm

$$\|r\|_{H^{-1}}^2 = \langle r, (1 - \Delta)^{-1} r \rangle = \sum_k \frac{|\hat r_k|^2}{1 + \lambda_k}$$

weights it by $1/(1+\lambda_k)$ (SV-PINNs, Marcondes 2026, arXiv:2605.03542; the Deep Fourier Residual method,
Taylor et al. 2022, arXiv:2210.14129).

## The jNO code

The same network, optimiser and step budget for both losses; the residual is $r=-\Delta u-f$:

```python
--8<-- "tutorials/learning/h_minus_1_residual_loss.py:train"
```

`loss` is `lambda r: r.mse` or `lambda r: r.norm("H-1") ** 2`. `.norm(space)` takes `"l2"`, `"L2"`, `"L1"`, `"Linf"`,
`"H1"`, `"H-1"` or `"H^s"`, with `bc="dirichlet"` or `"neumann"`, and picks its backend from the domain: sine or
cosine transforms on a structured lattice, P1 mass and stiffness on a simplex mesh, a Green's function on a point
cloud.

## Result

A 4 × 128 tanh MLP, 2000 Adam steps, on a $33\times33$ lattice:

| loss | rel. $L^2$ error |
|---|---|
| `r.mse` | 9.7e-1 |
| `r.norm("H-1") ** 2` | 1.1e-1 |

This is seed 0, the good case. Over three seeds and 3000 steps the median errors were 0.94 and 0.39: the plain loss
stayed on its plateau in every run, the $H^{-1}$ loss left it in one of three and partly in the others.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/h_minus_1_residual_loss.py:code"
    ```
