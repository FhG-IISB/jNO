# Choosing an optimizer: Adam, SOAP, SS-ESOAP and SSBroyden on one hard PINN

<span class="tutorial-tag">PINN</span> [:material-download: `optimizer_comparison_2d.py`](optimizer_comparison_2d.py){ .tutorial-download download="optimizer_comparison_2d.py" }

The same network, the same initialisation and the same budget of 4000 steps, trained with four optimizers. The
solution has a thin layer and a fast ripple on top of a smooth bump: the ill-conditioned kind of loss on which
first-order methods stall.

![Two rows of four panels during training, one column per optimizer (Adam, SOAP, SS-ESOAP, Adam then SSBroyden), all from one initialisation. Top: the network's u(x, y) on one green scale, with the dashed circle r = 0.3 where the exact solution has its layer. Bottom: the pointwise error |u - u*| on one orange-red scale set by the worst final error. All four fields soon look alike; the error row shows the difference: Adam ends with a ripple pattern of error spots, SOAP with one error patch, SS-ESOAP and SSBroyden almost clean.](optimizer_comparison_2d.gif)

Top: the trained fields, which soon look alike. Bottom: the error $|u-u^\*|$ on one scale, where the optimizers differ.

## The problem

Poisson's equation $-\Delta u=f$ on the unit square, $u=0$ on the boundary, with the manufactured solution

$$u^\* = \text{bump}(x,y) + \text{step across } r=0.3\ (\text{width}\approx0.017) + 0.05\,\sin8\pi x\,\sin8\pi y .$$

## The jNO code

The forcing is derived from the exact solution by jNO:

```python
--8<-- "tutorials/learning/optimizer_comparison_2d.py:setup"
```

Every run builds a fresh network from the same key and trains in chunks; optimizer state persists across `solve`
calls, and `net.optimizer(...)` starts a new one, which is how the last run switches from Adam to the quasi-Newton
SSBroyden after 3200 steps:

```python
--8<-- "tutorials/learning/optimizer_comparison_2d.py:runs"
```

## Result

| optimizer | rel. $L^2$ error |
|---|---|
| Adam | $1.0\times10^{-1}$ |
| SOAP | $8.2\times10^{-2}$ |
| SS-ESOAP | $3.9\times10^{-2}$ |
| Adam, then SSBroyden | $3.6\times10^{-2}$ |

The two optimizers that use curvature information reach less than half of Adam's error, and the script asserts
that. The digits vary between runs and devices (another run: Adam $9.8\times10^{-2}$, SOAP $1.4\times10^{-1}$,
SS-ESOAP $3.1\times10^{-2}$, SSBroyden $2.9\times10^{-3}$); that ordering is what holds. Adam fits the large scale
first and has not reached the ripple at this budget. Other entries of `jno.optimizers` (`nncg`, `lm`, `engd`, `score`)
plug into the same loop; see [the optimizer guide](../../ml/optimizer-lr.md).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/optimizer_comparison_2d.py:code"
    ```
