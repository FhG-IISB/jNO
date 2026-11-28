# Gradient and sensitivity analysis of a PINN

<span class="tutorial-tag">PINN</span> [:material-download: `gradient_conflict.py`](gradient_conflict.py){ .tutorial-download download="gradient_conflict.py" }

This tutorial shows how to use `u.grad(net)` — the **parameter Jacobian** — to monitor what a PINN is learning *during* training. The key technique is computing the **cosine similarity** between domain regions as a `.tracker()`, so you can spot gradient conflict before the solve finishes.

![Three panels. Left: the cosine similarity between the left and right half's sensitivities during training, starting near 1, dipping to about 0.85 and ending at 0.92. Middle: the eigenvalues of the neural tangent kernel on a log axis, falling from about 200 to 1e-10 over a handful of large modes and a long tail near 1e-5. Right: the trained network on top of the exact sin(pi x)/pi^2.](gradient_conflict.png)

What the analysis computes: the cosine similarity tracked during training (left), the eigenvalue spectrum of the neural tangent kernel after training (middle), and the trained network on the exact solution (right).

## Concepts

### The Parameter Jacobian

Every trained network defines a mapping $\mathbf{u}(\mathbf{x}; \theta)$ from spatial points to outputs.
The parameter Jacobian is:

$$J_{i,p} = \frac{\partial u(\mathbf{x}_i)}{\partial \theta_p}$$

`u.grad(net)` returns a symbolic `NetworkGradient` expression. It is traced just like any other `Placeholder` — you can pass it to `jnn.function`, include it in a tracker, or evaluate it with `crux.eval`.

### Gradient Cosine Similarity

To compare how two groups of collocation points interact during training, compress each group's Jacobian rows into a single **sensitivity direction**:

$$\mathbf{g}_A = \frac{1}{|A|}\sum_{i \in A} J_i, \qquad \mathbf{g}_B = \frac{1}{|B|}\sum_{i \in B} J_i$$

Then compute the cosine similarity between $\mathbf{g}_A$ and $\mathbf{g}_B$:

$$\text{cos\_sim}(\mathbf{g}_A, \mathbf{g}_B) = \frac{\mathbf{g}_A \cdot \mathbf{g}_B}{\|\mathbf{g}_A\|\,\|\mathbf{g}_B\|}$$

| Value | Meaning |
|-------|---------|
| $\approx +1$ | Aligned — learning from group $A$ also helps group $B$ |
| $\approx 0$ | Orthogonal — the two groups are independent |
| $\approx -1$ | Conflict — improving group $A$ hurts group $B$ |

### Why use a sparse mask?

Computing the full Jacobian over all $P$ parameters is expensive. For in-training monitoring you only need a signal, not the exact answer. Restricting to the **output-layer weights** gives the dominant gradient directions at a fraction of the cost.

`net.mask(bool_pytree)` stores the selection; the next call to `u.grad(net.mask(...))` reads it:

```python
--8<-- "tutorials/learning/gradient_conflict.py:jacobian"
```

---

## Problem setup

We solve the familiar 1D Poisson equation:

$$-u''(x) = \sin(\pi x), \quad x \in [0, 1], \quad u(0) = u(1) = 0$$

Exact solution: $u(x) = \sin(\pi x) / \pi^2$.

```python
--8<-- "tutorials/learning/gradient_conflict.py:setup"
```

---

## Step 1: build the sparse mask

The mask selects the output-layer weight and `J` is a symbolic `NetworkGradient` node: nothing is computed yet, it just records the network and the mask (the code is the block above, in *Concepts*). Its shape at evaluation is `(N, P_out_weight)`.

---

## Step 2: the cosine similarity as a tracker, and the solve

Wrap the cosine similarity in a plain JAX function, lift it into the symbolic graph with `jno.np.function`, and attach it as a non-loss tracker:

```python
--8<-- "tutorials/learning/gradient_conflict.py:tracker"
```

`.tracker(100)` means it is evaluated and logged every 100 epochs (`log=100` makes the solver log at that rate) without contributing to the gradient. For a smooth, symmetric solution like $\sin(\pi x)/\pi^2$ you expect the value to stay positive (ideally $>0.5$) throughout, meaning both halves of the domain reinforce the same parameter updates: here it dips to about 0.85 early and ends at 0.92.

A value that drops toward zero or turns negative during training is a warning: the network is beginning to represent the two halves in nearly-orthogonal (or conflicting) parts of parameter space.

!!! note "What J measures during training"
    `u.grad(net)` gives $\partial u / \partial \theta$, the Jacobian of the **network output** w.r.t. parameters.
    For PDE losses that penalize derivatives of $u$, the cosine similarity gives a correct picture of *output-level* sensitivity.  The true loss gradient involves additional terms from differentiating through spatial derivatives, so treat this as a diagnostic signal rather than an exact measure of gradient conflict.

---

## Step 3: after training, the cosine similarity and the neural tangent kernel

After solving, evaluate the Jacobian directly. When `crux.eval` receives a **single expression**, it returns the raw array without a batch dimension. The same `cos_halves` gives the final cosine similarity, and the **full** Jacobian (all parameters, `mask(None)`) gives the kernel $K = JJ^\top$:

```python
--8<-- "tutorials/learning/gradient_conflict.py:ntk"
```

The **effective rank** (participation ratio) tells you how many independent learning modes the network uses. The NTK condition number measures how uniformly different spatial patterns are learned: a high condition number means some patterns converge much slower than others.

---

## Step 4: scale analysis, units and non-dimensionalisation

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

The trained network matches the analytic $\sin(\pi x)/\pi^2$ to rel-$L^2 = 7.2\times10^{-5}$ after 5000 epochs, in about 15 s on a CPU (right panel). The **NTK eigenvalue spectrum** (middle) is the model's own $K=JJ^\top$ on the 1001 collocation points after training: $\lambda_{\max}=217$, the smallest eigenvalue is zero to rounding, so the condition number is $2\times10^{14}$, and the effective rank is $1.06$. A single mode dominates learning while the rest are almost frozen, the quantitative face of the gradient conflict. The cosine similarity between the left and right halves (left panel) ends at $0.92$.

---

## What to notice

- The cosine similarity **during training** lets you catch gradient conflict early — long before the loss plateaus.
- A sparse mask (output layer only) makes the tracker cheap enough to run every 100 epochs even on large networks.
- `crux.eval([single_expr])` returns the array without a batch dimension; you don't need to strip a leading `[0]`.
- A low effective rank (close to 1) means the network is learning in a near-1D subspace — widen the network or increase collocation points.
- Cosine similarity $< 0.3$ between two groups that should behave similarly is a warning: consider adding more collocation points or using adaptive resampling.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/gradient_conflict.py:code"
    ```
