# Allen–Cahn: a thin front that moves

<span class="tutorial-tag">PINN</span> [:material-download: `allen_cahn_2d.py`](allen_cahn_2d.py){ .tutorial-download download="allen_cahn_2d.py" }

A disc of one phase sits in another, separated by a thin front, and surface tension makes the disc shrink. The
front is about 0.04 wide, so a network has to represent a sharp transition and move it.

![The trained network's field u(x, y, t) next to the exact one, both on the PiYG map from -1 (magenta) to 1 (green), for t from 0 to 1: a green disc on a magenta ground whose radius shrinks from 0.4 to 0.2, with a thin white ring where the field crosses zero. The two panels look the same.](allen_cahn_2d.gif)

The trained network (left) and the exact front (right), $t=0$ to $1$, on one colour scale.

## The problem

The Allen–Cahn equation with a cubic reaction term, $\varepsilon=0.03$, and a manufactured forcing $f$:

$$u_t = \varepsilon^2\Delta u + u - u^3 + f,\qquad u^\* = \tanh\!\left(\frac{R(t)-r}{\sqrt2\,\varepsilon}\right),\quad R(t)=0.4-0.2\,t,$$

with $r$ the distance from the centre. The exact $u^\*$ also gives the initial and boundary values.

## The jNO code

The forcing $f=u^\*_t-\varepsilon^2\Delta u^\*-u^\*+u^{\*3}$ is derived by differentiating the exact expression, so
there is no hand algebra:

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:setup"
```

A DeepONet reads the time in its branch and the position in its trunk:

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:net"
```

The reaction term `u - u**3` reads as on paper once the field is bound to its coordinates; the initial and boundary
values are loss terms next to the residual:

```python
--8<-- "tutorials/learning/allen_cahn_2d.py:residual"
```

## Result

After 12 000 epochs, on a space-time grid finer than the collocation points:

| region | rel. $L^2$ error |
|---|---|
| whole domain | $1.1\times10^{-2}$ |
| within 0.06 of the front | $2.6\times10^{-2}$ |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/allen_cahn_2d.py:code"
    ```
