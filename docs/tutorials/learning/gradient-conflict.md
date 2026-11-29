# Gradient and sensitivity analysis of a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `gradient_conflict.py`](gradient_conflict.py){ .tutorial-download download="gradient_conflict.py" }

What is a PINN learning while it trains? Analysis callbacks watch two things: whether the loss terms pull the
parameters the same way or against each other, and the spectrum of the network's neural tangent kernel, which says
how evenly different patterns are learned. A units audit adds the scale conflict between terms of one residual.

![Three panels. Left: the cosine similarity between the left and right half's loss gradients during training, starting at 0.8, dropping to about -0.95 within 100 epochs, staying near -1 until about epoch 3200 and then jumping between -1 and 0.9. Middle: the eigenvalues of the neural tangent kernel on a log axis, one large value near 100 followed by a long tail between 1e-5 and 1e-8. Right: the trained network on top of the exact sin(pi x)/pi^2.](gradient_conflict.png)

Left: the cosine similarity of the two halves' loss gradients during training. Middle: the eigenvalues of the
neural tangent kernel after training. Right: the trained network on the exact solution.

## The problem

$$-u''(x) = \sin(\pi x),\qquad x\in[0,1],\qquad u(0)=u(1)=0,\qquad u^\*=\frac{\sin\pi x}{\pi^2},$$

with the residual split into two losses, one per half of the interval. Their gradients $\mathbf g_A$, $\mathbf g_B$
with respect to the parameters are compared by

$$\cos(\mathbf g_A,\mathbf g_B) = \frac{\mathbf g_A\cdot\mathbf g_B}{\lVert\mathbf g_A\rVert\,\lVert\mathbf g_B\rVert},$$

and the network's Jacobian $J_{ip}=\partial u(x_i)/\partial\theta_p$ gives the tangent kernel $K=JJ^\top$.

## The jNO code

Each callback comes from a `jno.callbacks` factory and is handed to `solve`; it computes its quantity every
`interval` epochs from the same compiled loss. `u.grad(u_net)` is the parameter Jacobian of the network output:

```python
--8<-- "tutorials/learning/gradient_conflict.py:callbacks"
```

`jno.units` audits a residual before training. On a thin domain, $L_x=1$ and $L_y=1/20$, the two terms of
$u_{xx}+u_{yy}$ differ by $(L_x/L_y)^2=400$; `jno.units.nondimensionalize` reports it and `jno.units.rescale` rewrites
the residual into its $O(1)$ form:

```python
--8<-- "tutorials/learning/gradient_conflict.py:scale"
```

## Result

| quantity | value |
|---|---|
| trained network against $u^\*$, 5000 epochs | rel. $L^2$ $3.8\times10^{-5}$ |
| cosine similarity: untrained / after 100 epochs | 0.8 / −0.94 |
| NTK at epoch 4500: $\lambda_{\max}$, effective rank | 111, 1.06 |
| scale ratio of $u_{xx}$ and $u_{yy}$ on the thin domain | 400 |

The two halves are parts of one loss, so near the minimum their gradients must cancel and the similarity tends to
$-1$. An effective rank near 1 means a single mode dominates learning while the rest are almost frozen.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/gradient_conflict.py:code"
    ```
