# A Fredholm integral equation of the second kind

<span class="tutorial-tag">PINN</span> [:material-download: `fredholm_integral_equation.py`](fredholm_integral_equation.py){ .tutorial-download download="fredholm_integral_equation.py" }

An equation in which the unknown function appears both outside and inside an integral. There is nothing to
differentiate; the integral itself is part of the loss.

![The network's u(x) as an orange line during training, against the dashed exact sin(pi x) on [0, 1]: a nearly flat curve at the first epochs that bends into the sine within a few hundred epochs, with the epoch counter running from 0 to 50000.](fredholm_integral_equation.gif)

The network's $u(x)$ during training, epochs 0 to 50 000, against the exact $\sin\pi x$ (dashed).

## The problem

$$u(x) = f(x) + \int_0^1 x\,t\;u(t)\,dt,\qquad x\in[0,1],\qquad f(x)=\sin\pi x-\frac{x}{\pi},$$

with the exact solution $u^\*=\sin\pi x$, since $\int_0^1 t\sin\pi t\,dt=1/\pi$. The kernel $x\,t$ separates, so the
integral is $x$ times one number:

$$\int_0^1 x\,t\,u(t)\,dt = x\,C,\qquad C=\int_0^1 t\,u(t)\,dt .$$

## The jNO code

`(x * u).integrate()` evaluates $t\,u(t)$ at all mesh nodes and reduces it to the scalar $C$; multiplying by the outer
`x` broadcasts it back to the collocation points. Both uses of the network share its parameters, so the gradient
flows through both:

```python
--8<-- "tutorials/learning/fredholm_integral_equation.py:residual"
```

## Result

After 50 000 Adam steps the network matches $\sin\pi x$ to rel. $L^2=9.3\times10^{-5}$; the error falls below 1 % by
epoch 300.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/fredholm_integral_equation.py:code"
    ```
