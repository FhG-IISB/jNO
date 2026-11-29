# Choosing an optimizer: Adam, SOAP, SS-ESOAP and SSBroyden on one hard PINN

<span class="tutorial-tag">PINN</span> [:material-download: `optimizer_comparison_2d.py`](optimizer_comparison_2d.py){ .tutorial-download download="optimizer_comparison_2d.py" }

The same network, the same initialisation and the same budget of 4000 steps, trained with four optimizers from `jno.optimizers` and `optax`. The problem is a Poisson equation $-\Delta u = f$ on the unit square whose solution has a **thin layer** (a step across the circle $r = 0.3$, about $0.017$ wide) and a **fast ripple** ($0.05\,\sin 8\pi x\,\sin 8\pi y$) on top of a smooth bump: first-order methods stall on exactly this kind of ill-conditioned loss.

![Two rows of four panels during training, one column per optimizer (Adam, SOAP, SS-ESOAP, Adam then SSBroyden), all from one initialisation. Top: the network's u(x, y) on one green scale, with the dashed circle r = 0.3 where the exact solution has its layer. Bottom: the pointwise error |u - u*| on one orange-red scale set by the worst final error. All four fields soon look alike; the error row shows the difference: Adam ends with a ripple pattern of error spots, SOAP with one error patch, SS-ESOAP and SSBroyden almost clean.](optimizer_comparison_2d.gif)

*The four trained fields look nearly the same; the error row below them, $|u-u^\*|$ on one scale for all four, is where the optimizers differ.*

Each panel is the trained network on a fine $128\times128$ grid (the network is a continuous function), a snapshot every 80 steps.

## The exact solution and the forcing

The forcing is derived from the exact solution by jNO, so the check at the end is against a known field:

```python
--8<-- "tutorials/learning/optimizer_comparison_2d.py:setup"
```

## The four runs

Every run builds a fresh network from the same key, so the initial weights are identical, and trains in chunks of 80 steps; the snapshot after each chunk is what the animation shows. Optimizer state persists across `solve` calls, and `net.optimizer(...)` starts a new one, which is how the last run switches from Adam to the quasi-Newton SSBroyden after 3200 steps. Only the time inside `solve` is counted.

```python
--8<-- "tutorials/learning/optimizer_comparison_2d.py:runs"
```

## Result

| optimizer | relative $L^2$ error | time for 4000 steps |
|---|---|---|
| Adam | $1.0\times10^{-1}$ | 191 s |
| SOAP | $8.2\times10^{-2}$ | 227 s |
| SS-ESOAP | $3.9\times10^{-2}$ | 141 s |
| Adam, then SSBroyden | $3.6\times10^{-2}$ | 113 s |

Times are from one run on a shared CPU, so read them as rough (the queue was busy); the whole study took about 18 minutes. The two optimizers that use curvature information, SS-ESOAP and the Adam-to-SSBroyden hand-over, reach less than half of Adam's error, and the script asserts that. SOAP, the preconditioned Adam, helps only a little here with this learning-rate schedule.

## What to notice

- Adam's field is the smooth bump with the layer in place but the ripple missing: it fits the large scale first and has not reached the fast one at this budget.
- A short Adam phase followed by a quasi-Newton one is the cheapest route to the lower error: SSBroyden takes over where Adam's progress flattens.
- The ranking belongs to this problem and budget; a smooth problem would not separate them this clearly. Change `STEPS`, `WARM` or the layer width to see where the ordering changes.
- Other entries of `jno.optimizers` (`nncg`, `lm`, `engd`, `score`) plug into the same loop through `net.optimizer(...)`; see [the optimizer guide](../../ml/optimizer-lr.md).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/optimizer_comparison_2d.py:code"
    ```
