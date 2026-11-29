# A struck drum: the wave equation on a disk

<span class="tutorial-tag">FEM</span> [:material-download: `wave_membrane_2d.py`](wave_membrane_2d.py){ .tutorial-download download="wave_membrane_2d.py" }

A round drum head, clamped on its rim, is struck off-centre and released. The bump splits into ring waves that run
to the rim, reflect, cross and interfere.

![Animation of a struck circular drum as a 3-D surface: the bump splits into two ring waves that run to the rim, reflect, cross and interfere, on one fixed colour and height range.](wave_membrane_2d.gif)

The computed displacement as a surface over the disk; the colour range is clipped so the ripples show.

## The problem

$$u_{tt}=c^2\Delta u,\qquad u=0\ \text{on the rim},\qquad u(\cdot,0)=e^{-|\mathbf x-\mathbf x_0|^2/2s^2},\qquad u_t(\cdot,0)=0 .$$

On the unit disk the modes are $J_m(k_{mn}r)\cos m\theta$ with $J_m(k_{mn})=0$, so

$$u(r,\theta,t)=\sum_{m,n}a_{mn}\,J_m(k_{mn}r)\cos m\theta\,\cos(c\,k_{mn}t),$$

with the coefficients the projection of the strike onto the modes (the strike lies on $\theta=0$).

## The jNO code

`ub.tt` makes the form second order in time, so it needs two initial conditions, the displacement and the velocity:

```python
fem = jno.fem(
    [
        ub.tt * vb + C**2 * jno.np.inner(grad(u), grad(v)),  # int u_tt phi + c^2 grad u . grad phi = 0
        u(*b) - 0.0,
        u(*ci) - jno.np.exp(-((ci[0] - R0) ** 2 + ci[1] ** 2) / (2 * S**2)),  # the strike
        u.bind(x=ci[0], y=ci[1], t=ci[2]).t - 0.0,  # released from rest
    ]
)
```

`jno.fem` reduces it to $y=[u,\,u_t]$ and marches with the energy-conserving trapezoidal rule (Newmark average
acceleration), which does not damp an undamped wave:

```python
N = fem.offsets[1]  # the state is [u; u_t]: displacement first
sol = fem.solve()
U = np.asarray(jno.core([sol.mse]).eval([sol]))[:, :N]  # (steps + 1, N)
```

## Result

Mesh size 0.015 (32 868 unknowns), 476 steps over two diameters of travel, against the Bessel series (cut at $k<80$,
which reproduces the strike to $10^{-7}$):

| time | rel. $L^2$ error |
|---|---|
| $t=0.5$ | $8\times10^{-3}$ |
| $t=1$ | $1.4\times10^{-2}$ |
| $t=2$ | $3.5\times10^{-2}$ |

The error grows with time as the phase error of the P1 space and the time scheme accumulates.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/waves-em/wave_membrane_2d.py:code"
    ```
