# Variational PINN: a network trial against the FEM test space

<span class="tutorial-tag">PINN</span> <span class="tutorial-tag">FEM</span> [:material-download: `vpinn_poisson_2d.py`](vpinn_poisson_2d.py){ .tutorial-download download="vpinn_poisson_2d.py" }

A **variational PINN** keeps the FEM *test* space but replaces the *trial* with a **neural network**:
instead of solving a linear system for FE coefficients, you minimise the weak-form residual
**test-projected** onto the FE basis. In jNO it is authored exactly like any other `jno.fem` problem
— write the weak form with the network as the trial and hand it to `jno.fem`; no `init_fem`, no `weak.assemble`.

We solve Poisson $-\Delta u = f$ on the unit square with exact $u = x(1-x)y(1-y)$
(so $f = 2[x(1-x)+y(1-y)]$).

![The network's u(x, y) on the unit square in plasma colours during training: a faint, uneven field at the first epochs that becomes the single round bump x(1-x)y(1-y) with peak 0.0625, with the epoch counter running from 0 to 2500.](vpinn_poisson_2d.gif)

The network's $u(x, y)$ during training, evaluated on a fine mesh (size $0.0125$; the network is a continuous function) at epochs spaced logarithmically from 0 to 2500, on the colour range of the exact solution.

## A network trial in the weak form

`d.unknown()` and its test function `v = u.test()` are the FEM symbols. Build the trial from a
network with a **hard-BC ansatz** that vanishes on the boundary, write the standard weak form with the
network where the trial `u` would be, and `jno.fem` detects the network and returns a trainable
test-projected residual:

```python
--8<-- "tutorials/learning/vpinn_poisson_2d.py:setup"
```

```python
--8<-- "tutorials/learning/vpinn_poisson_2d.py:weak"
```

```python
--8<-- "tutorials/learning/vpinn_poisson_2d.py:solve"
```

## The Dirichlet condition is not optional

`u(boundary) - 0` looks redundant — the hard-BC ansatz already vanishes on the boundary — but it is
**required**. It tells `jno.fem` which FE test functions live on the boundary so their residual is
masked. A test function that does *not* vanish on the boundary carries the exact solution's
$\partial u/\partial n$ flux — an **irreducible** term that makes the loss minimum *not* the PDE
solution, so training would diverge from it. With the declaration the residual is tested on the
interior only and the network converges.

## Result

The trained network matches the analytic $x(1-x)y(1-y)$ to rel-$L^2 = 8.3\times10^{-4}$ on a test mesh of size $0.04$ after 2500 Adam steps (about 25 s on a CPU). The loss reaches $5\times10^{-8}$ by epoch 2000; the last steps of Adam at learning rate $10^{-2}$ still jump (the loss is $4\times10^{-7}$ at the end), which moves the final error between runs at the level of a few $10^{-4}$.

## What to notice

- **Same entry as FEM.** A network trial vs an FE trial is the only difference; `jno.fem` routes by
  detecting the network call, and the returned `.mse` is an ordinary jNO loss for `jno.core`.
- **Declare the Dirichlet boundary** (`u(boundary) - g`) so its test functions are masked.
- Single-field — scalar or vector — on 1-D, 2-D and 3-D meshes, steady only. Two separate
  `d.unknown()` raise a clear error; a coupled system whose fields share a test space can be written as
  one vector field instead.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/vpinn_poisson_2d.py:code"
    ```
