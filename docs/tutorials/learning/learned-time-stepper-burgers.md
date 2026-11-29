# A learned time-stepper: an FNO rolled out against the solver

<span class="tutorial-tag">operator</span> [:material-download: `learned_time_stepper_burgers.py`](learned_time_stepper_burgers.py){ .tutorial-download download="learned_time_stepper_burgers.py" }

A Fourier neural operator learns to advance a PDE by one time step. Then it is fed its own output, again and again,
for almost three times the horizon it was trained on, and compared with the solver. The PDE steepens smooth states
into shocks, and the shocks are where the learned stepper is tested.

![Three x-t diagrams of one held-out initial state, time to the right and x upward. Top: the jno.spectral solution, red and blue with a shock that forms near t = 1.3 and drifts downward. Middle: the FNO rollout, which looks the same. Bottom: the absolute error, pale everywhere except a thin dark line along the shock, strongest where the shock forms. A dashed vertical line at t = 3 marks the end of the training window.](learned_time_stepper_burgers.png)

One held-out state (the median rollout error of 32): the solver (top), the rollout (middle) and the error (bottom).
Training used only states with $t\le3$, left of the dashed line.

![The solver (dashed) and the FNO rollout (orange) as curves u(x), advancing in time from t = 0 to 8 for the same state. The two curves lie on each other except for a small offset at the shock.](learned_time_stepper_burgers.gif)

## The problem

The viscous Burgers equation on a periodic line:

$$u_t + u\,u_x = \nu\,u_{xx}, \qquad x \in [0, 2\pi) \text{ periodic}, \qquad \nu = 0.02 .$$

The stepper is $u\mapsto u+\mathcal N_\theta(u)$ for a step $\Delta t=0.05$, trained on consecutive solver states:

$$\min_\theta\ \sum_{n}\big\lVert u^{n+1} - \big(u^n+\mathcal N_\theta(u^n)\big)\big\rVert^2 .$$

## The jNO code

**The data** are one `jno.spectral` solve per random initial state, saved every $\Delta t$:

```python
def trajectory(u0):  # (len(ts), N)
    return np.asarray(
        jno.spectral([u.t + u * u.x - NU * u.xx, U(x0) - jnp.asarray(u0.reshape(-1, 1)), U(xl) - U(xr)]).solve(
            time=jno.solve.etdrk4(), save_ts=ts
        )
    )
```

**The stepper and its loss.** A batch of states is a domain with one row per state; the FNO predicts the increment:

```python
batch = rows(now)
batch.variable("u_next", nxt[:, None])
u_now, u_next = batch.variable("u"), batch.variable("u_next")
net = jno.nn(foundax.fno1d(in_features=1, hidden_channels=32, n_modes=24, n_layers=4, key=KEY))
net.optimizer(optax.adam(optax.cosine_decay_schedule(2e-3, EPOCHS, 0.01)))
crux = jno.core([(u_next - (u_now + net(u_now))).mse])
crux.solve(epochs=EPOCHS, batchsize=256)
```

**The rollout.** `step` is the stepper as an expression; evaluated on a domain of new rows it applies the network
once, and feeding each result back in is the rollout:

```python
step = u_now + net(u_now)  # the same expression, evaluated on whatever rows it is handed


def advance(a):
    return np.asarray(crux.eval([step], domain=rows(a)))[:, 0, :, 0]
```

## Result

On 32 held-out states:

| | |
|---|---|
| one step, rel. $L^2$ error | 8.2e-4 (median) |
| rollout, median over states | 0.024 at $t=1$, 0.031 at $t=3$, 0.044 at $t=8$ |
| conserved mean $\bar u$, largest drift | 1.5e-2 at $t=3$, 4.0e-2 at $t=8$ (solver: 1e-7) |

The error sits on the shock: the rollout's shock is a little off in position or width. Away from it the rollout
stays on the solver. Nothing in the loss asks the stepper to conserve the mean, and it drifts slowly.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/learned_time_stepper_burgers.py:code"
    ```
