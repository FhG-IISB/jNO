# Gradient and sensitivity analysis of a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `gradient_conflict.py`](gradient_conflict.py){ .tutorial-download download="gradient_conflict.py" }

This tutorial uses jNO's analysis callbacks (`jno.callbacks.cos_similarity`, `gradient_alignment`, `ntk_spectrum`) to monitor what a PINN is learning *during* training: the **gradient conflict** between loss terms, and the **neural tangent kernel** of the network, so you can spot trouble before the solve finishes.

![Three panels. Left: the cosine similarity between the left and right half's loss gradients during training, starting at 0.8, dropping to about -0.95 within 100 epochs, staying near -1 until about epoch 3200 and then jumping between -1 and 0.9. Middle: the eigenvalues of the neural tangent kernel on a log axis, one large value near 100 followed by a long tail between 1e-5 and 1e-8. Right: the trained network on top of the exact sin(pi x)/pi^2.](gradient_conflict.png)

What the analysis computes: the cosine similarity of the left-half and right-half loss gradients during training (left), the eigenvalue spectrum of the neural tangent kernel after training (middle), and the trained network on the exact solution (right).

## Concepts

### Gradient conflict between loss terms

Split the residual into two loss terms, one on each half of the domain, $L_A$ and $L_B$. Their gradients with respect to the network parameters, $\mathbf{g}_A = \nabla_\theta L_A$ and $\mathbf{g}_B = \nabla_\theta L_B$, say how each half wants the parameters to move. Their cosine similarity

$$\text{cos\_sim}(\mathbf{g}_A, \mathbf{g}_B) = \frac{\mathbf{g}_A \cdot \mathbf{g}_B}{\|\mathbf{g}_A\|\,\|\mathbf{g}_B\|}$$

| Value | Meaning |
|-------|---------|
| $\approx +1$ | Aligned: learning from term $A$ also helps term $B$ |
| $\approx 0$ | Orthogonal: the two terms are independent |
| $\approx -1$ | Conflict: improving term $A$ hurts term $B$ |

For more than two terms `gradient_alignment` gives one number, $2\|\tfrac1N\sum_i \hat{\mathbf g}_i\|^2-1$ (equal to the cosine similarity for $N=2$).

### The neural tangent kernel

The parameter Jacobian $J_{i,p} = \partial u(x_i)/\partial\theta_p$ of the network output is `u.grad(net)`; the kernel $K = JJ^\top$ and its eigenvalues say how uniformly different spatial patterns are learned.

---

## Problem setup

We solve the familiar 1D Poisson equation:

$$-u''(x) = \sin(\pi x), \quad x \in [0, 1], \quad u(0) = u(1) = 0$$

Exact solution: $u(x) = \sin(\pi x) / \pi^2$. The two halves are named regions (`d.variable("left", where=...)`), and the residual is written once as a function of the points it is evaluated at.

```python
--8<-- "tutorials/learning/gradient_conflict.py:setup"
```

---

## Step 1: the callbacks and the solve

Each callback is created by a `jno.callbacks` factory and handed to `solve`; it computes its quantity every `interval` epochs from the same compiled loss, and keeps it in `.result`:

```python
--8<-- "tutorials/learning/gradient_conflict.py:callbacks"
```

`cos_similarity` differentiates every loss term (here the two halves) with respect to all parameters and returns the matrix of cosine similarities; `ntk_spectrum` takes a `NetworkGradient`, `u.grad(u_net)`, subsamples 512 collocation points and returns the eigenvalues of $K$. Read it with care: the two terms are the two halves of one loss, so as training approaches the minimum the total gradient $\mathbf g_A+\mathbf g_B$ goes to zero and the halves *must* point in opposite directions. A value near $-1$ late in training is that equilibrium, not a failure; the informative signal is early, and in the comparison between runs (a conflict that stays strong while the loss is still high).

---

## Step 2: read the results

```python
--8<-- "tutorials/learning/gradient_conflict.py:ntk"
```

The **effective rank** (participation ratio) tells you how many independent learning modes the network uses. The NTK condition number measures how uniformly different spatial patterns are learned: a high condition number means some patterns converge much slower than others.

---

## Step 3: scale analysis, units and non-dimensionalisation

Gradient conflict has a twin: **scale conflict**. When the additive terms of a *single* residual differ in magnitude by orders, the loss is ill-conditioned no matter how well the collocation points align. `jno.units` exposes that structure: annotate the coordinates and the field with `.unit(...)` / `.scale(...)`, and it audits dimensional consistency and reports (then rewrites away) the dimensionless group each term carries (the Fourier / Péclet-type numbers you would otherwise derive by hand).

Take a **thin, anisotropic** domain ($L_x = 1$, $L_y = \tfrac{1}{20}$). Geometry *alone* drives the two diffusion terms of the Laplacian $u_{xx} + u_{yy}$ to very different scales, no material coefficient required:

```python
--8<-- "tutorials/learning/gradient_conflict.py:scale"
```

**Audit and report.** `jno.units.check` confirms both terms share a unit ($\text{K}\cdot\text{m}^{-2}$); `jno.units.nondimensionalize` gives each term's dimensionless magnitude $\pi_i = S_i / S_\text{ref}$. The two terms differ by **400×**, exactly $(L_x/L_y)^2$. That is the "losses at different scales" that stalls plain gradient descent, surfaced *before* you ever train.

**The transform.** `jno.units.rescale` rewrites the residual into its $O(1)$ dimensionless form: the hidden 400× separation resurfaces as an *explicit* leading coefficient, and the returned `Rescaler` maps coordinates onto the unit domain (`rescaler.rescaled_domain(adom)`) and a solution back to physical units ($u_\text{physical} = U \cdot \hat u$, `rescaler.to_physical(u_hat)`). The transformed residual is an ordinary residual to hand to `jno.core` on the rescaled domain.

!!! note "What `jno.units` operates on"
    `nondimensionalize` / `rescale` act on the **additive terms within one residual** ($\pi_i = S_i / S_\text{ref}$): they extract the Fourier / Péclet numbers, not a ratio between two *separate* losses. Today only coordinates and the network output are annotatable through the public API; a bare material coefficient (e.g. a diffusivity $\alpha$) has no public `.unit` hook yet, so the demonstrated scale separation is purely geometric.

---

## Result

The trained network matches the analytic $\sin(\pi x)/\pi^2$ to rel-$L^2 = 3.8\times10^{-5}$ after 5000 epochs, in about 50 s on a CPU (right panel). The cosine similarity of the two halves' gradients (left panel) starts at $0.8$ for the untrained network, is $-0.94$ after 100 epochs and stays within a few percent of $-1$ until about epoch 3200; after that the gradients are at rounding level and the value jumps. The total alignment of the two terms equals the cosine similarity ($0.78$ at the last sample, epoch 4900), as it must for $N=2$. The **NTK eigenvalue spectrum** (middle) is the model's own $K=JJ^\top$ on 512 collocation points at epoch 4500: $\lambda_{\max}=111$, the smallest eigenvalue is zero to rounding (condition number $8\times10^{6}$), and the effective rank is $1.06$. A single mode dominates learning while the rest are almost frozen.

---

## What to notice

- The gradient similarity **during training** is cheap to record (one extra differentiation of each loss term every `interval` epochs); for two halves of one loss it tends to $-1$ at the minimum, so compare it across runs rather than reading one value.
- `u.grad(net.mask(...))` restricts the kernel to a parameter subset (for example the output layer) when the network is large.
- A low effective rank (close to 1) means the network is learning in a near-1D subspace: widen the network or increase collocation points.
- A strongly negative similarity between *different* physics (a PDE term and a boundary or data term) that persists while the loss is high is the real warning: reweight the terms or use adaptive weights.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/gradient_conflict.py:code"
    ```
