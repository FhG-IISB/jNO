# Recover a source through a finite-difference solve

<span class="tutorial-tag">FDM</span> [:material-download: `inverse_source_fdm.py`](inverse_source_fdm.py){ .tutorial-download download="inverse_source_fdm.py" }

When the constraint list carries a trainable `jno.np.parameter`, `jno.fdm([...]).solve()` returns a
differentiable **trace node** — exactly as `fem.solve()` does — so it composes straight into
`jno.core`. We recover the unknown amplitude $s$ of a source $s\,f$, with the shape
$f = 2\pi^2\sin\pi x\sin\pi y$ known, from an observed steady field of $-\Delta u = s f$,
$u = 0$ on the boundary, letting the parameter's own optimizer drive the fit.

![An animation of the first 30 gradient steps. Left: the true source, a single smooth bump peaking at 19.7. Right: the recovered source s f on the same colour scale, starting at 2.5 times the truth (peak near 49) and shrinking onto the true source within about twenty steps.](inverse_source_fdm.gif)

## The solve is a node inside a `jno.core` loss

The forward problem is written once as a function of the amplitude. Called with a plain number it
returns the solution array — the observation, a **twin experiment** at the true $s = 1$ — and called
with the parameter it returns a node that `jno.core` re-runs at every step:

```python
u = d.unknown()
ui = u.bind(x=x, y=y)
f = 2 * π**2 * jno.np.sin(π * x) * jno.np.sin(π * y)
forward = lambda s: jno.fdm([-ui.xx - ui.yy - s * f, u(xb, yb) - 0.0]).solve()

observed = np.asarray(forward(1.0)).reshape(-1)  # the data: the solve at the true amplitude
```

The parameter carries its optimizer, plain gradient descent from the deliberately wrong start $s = 2.5$:
for a single scalar over a quadratic misfit Adam's moment adaptation only gets in the way. The solve goes
straight into the misfit term, and running one iteration at a time between reads of $s$ gives the
animation:

```python
s = jno.np.parameter((1,), name="s").initialize(jax.nn.initializers.constant(2.5)).optimizer(optax.sgd(1.0))
crux = jno.core([(forward(s) - observed).mse])  # forward(s) is a trace node; the domain is inferred
path = [2.5]
for _ in range(150):
    crux.solve(1, log=False)
    path.append(float(np.ravel(crux.eval([s]))[0]))
```

## Result

The recovered quantity is a single scalar amplitude, so what the animation shows is the source
$s_k f$ at iteration $k$ against the true $f$, on one colour scale. From $s = 2.5$ the misfit gradient
drives $s \to 1$: $|s-1|$ is $0.78$ after one step, $2.2\times10^{-3}$ after ten, $8\times10^{-5}$ after
fifteen, and then settles at $10^{-12}$, the tolerance of the iterative forward solve. On the mesh used
here (size $0.025$, 1931 nodes; the run takes about ten seconds) the recovered amplitude is
$s = 1.0000$.

At the coarse mesh the page used before (size $0.08$, 232 nodes) the same code gave the same first
steps ($|s-1| = 1.5,\ 0.84,\ 0.47,\ 0.26,\ 0.15,\ 0.081$) and also $s = 1.0000$; the floor there was
$4\times10^{-5}$, set by the same solver tolerance on a coarser operator.

## What to notice

- No adjoint code and no manual gradient loop: `crux` drives the parameter, and the gradient flows
  through the solve's implicit `custom_root` — the same mechanism `fem.solve()` uses.
- `jno.fdm([...]).solve()` is still the one entry: **with** a trainable parameter it is a trace node
  the crux re-runs each step; **without** one it returns the solution array eagerly.
- It is a **twin experiment** — the observation is the forward solve at the true `s = 1`, so the
  minimizer is exactly the truth.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_source_fdm.py:code"
    ```
