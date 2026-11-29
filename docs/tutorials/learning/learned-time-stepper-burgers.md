# A learned time-stepper: an FNO rolled out against the solver

<span class="tutorial-tag">operator</span> [:material-download: `learned_time_stepper_burgers.py`](learned_time_stepper_burgers.py){ .tutorial-download download="learned_time_stepper_burgers.py" }

Train a Fourier neural operator to advance a PDE by **one time step**, then apply it to its own output again and again and compare with the solver. The PDE is the viscous Burgers equation on a periodic box,

$$u_t + u\,u_x = \nu\,u_{xx}, \qquad x \in [0, 2\pi) \text{ periodic}, \quad \nu = 0.02,$$

which steepens smooth states into shocks and then lets them decay. Its mean $\bar u = \frac1{2\pi}\int u\,dx$ is conserved exactly, and the shocks are where a learned stepper is tested.

![Three x-t diagrams of one held-out initial state, time to the right and x upward. Top: the jno.spectral solution, red and blue with a shock that forms near t = 1.3 and drifts downward. Middle: the FNO rollout, which looks the same. Bottom: the absolute error, pale everywhere except a thin dark line along the shock, strongest where the shock forms. A dashed vertical line at t = 3 marks the end of the training window.](learned_time_stepper_burgers.png)

The state is the one with the median rollout error of the 32 held-out initial states. The network was trained only on pairs of states with $t \le 3$ (left of the dashed line) and runs on to $t = 8$.

![The solver (dashed) and the FNO rollout (orange) as curves u(x), advancing in time from t = 0 to 8 for the same state. The two curves lie on each other except for a small offset at the shock.](learned_time_stepper_burgers.gif)

## The data: one solver run per initial state

Each trajectory is a `jno.spectral` solve (Fourier basis, 3/2 dealiasing, fourth-order ETDRK4, 1600 steps) from a random smooth state: a random mean plus four random modes. Snapshots are saved every $\Delta t = 0.05$, 161 states per trajectory. The periodic tie `U(xl) - U(xr)` makes the axis Fourier, as in the [2-D turbulence tutorial](../fluids/turbulence-2d-spectral.md). 256 trajectories train the network and 32 more are held out.

```python
# 1. Data: one jno.spectral solve per random initial state, snapshots every DT.
d = jno.domain.line((0.0, L), mesh_size=L / N, time=(0.0, T, STEPS + 1))
U = d.unknown(space=("fourier",), order=(N,), name="u")
x, t = d.variable("interior", split=True)
x0, _ = d.variable("initial", split=True)
(xl, _), (xr, _) = d.variable("left", split=True), d.variable("right", split=True)
u = U.bind(x=x, t=t, scheme=jno.sp(dealias=3 / 2))
grid = U.basis.nodes[:, 0]


def initial_state(seed):  # a random mean plus four random modes with amplitudes ~ k^(-1/2), peak value 1.5
    r = np.random.default_rng(seed)
    u0 = sum(r.normal() * np.sin(k * grid + r.uniform(0, 2 * np.pi)) / np.sqrt(k) for k in range(1, 5))
    return 1.5 * u0 / np.abs(u0).max() + 0.3 * r.normal()


def trajectory(u0):  # (len(ts), N)
    return np.asarray(
        jno.spectral([u.t + u * u.x - NU * u.xx, U(x0) - jnp.asarray(u0.reshape(-1, 1)), U(xl) - U(xr)]).solve(
            time=jno.solve.etdrk4(), save_ts=ts
        )
    )
```

The training pairs are consecutive states inside the window $t \le 3$: 256 trajectories times 60 steps, 15 360 pairs. Rolling out to $t = 8$ asks the network for 160 steps, almost three times the horizon it was trained on:

```python
traj = np.stack([trajectory(initial_state(s)) for s in range(N_TRAIN + N_TEST)]).astype(np.float32)
train, test = traj[:N_TRAIN], traj[N_TRAIN:]
pairs = train[:, : int(T_TRAIN / DT) + 1]  # (N_TRAIN, 61, N): consecutive states inside the training window
now, nxt = (pairs[:, :-1].reshape(-1, N, 1), pairs[:, 1:].reshape(-1, N, 1))
```

A batch of states enters jNO as a domain with one row per state; the same helper builds the training batch and, later, every rollout step:

```python
def rows(a):  # a batch of states as a jNO domain: one row per state
    dom = len(a) * jno.shape.rect(0.0, 0.0, 1.0, 1.0).structured(n=3).domain()
    dom.variable("interior")
    dom.variable("u", a[:, None])
    return dom
```

## The stepper and its loss

The FNO predicts the **increment**, so the stepper is $u \mapsto u + \mathrm{net}(u)$ and the loss is the mean squared difference to the next solver state:

```python
# 2. The stepper u -> u + net(u) and its one-step loss; the FNO predicts the increment.
batch = rows(now)
batch.variable("u_next", nxt[:, None])
u_now, u_next = batch.variable("u"), batch.variable("u_next")
net = jno.nn(foundax.fno1d(in_features=1, hidden_channels=32, n_modes=24, n_layers=4, key=KEY))
net.optimizer(optax.adam(optax.cosine_decay_schedule(2e-3, EPOCHS, 0.01)))
crux = jno.core([(u_next - (u_now + net(u_now))).mse])
crux.solve(epochs=EPOCHS, batchsize=256)
```

## Rollout and checks

`step` is the stepper as an expression. Evaluating it on a domain of new rows applies the network once; feeding each result back in is the rollout. The held-out states are checked for the one-step error, the relative $L^2$ error of the rollout against the solver at every time, and the drift of the conserved mean:

```python
# 3. One step on held-out states, then the rollout: feed the network its own output for 160 steps.
step = u_now + net(u_now)  # the same expression, evaluated on whatever rows it is handed


def advance(a):
    return np.asarray(crux.eval([step], domain=rows(a)))[:, 0, :, 0]


one = advance(test[:, :-1].reshape(-1, N, 1))  # every held-out state, one step
one_step = np.linalg.norm(one - test[:, 1:].reshape(-1, N), axis=1) / np.linalg.norm(test[:, 1:].reshape(-1, N), axis=1)

roll = [test[:, 0]]
for _ in range(len(ts) - 1):
    roll.append(advance(roll[-1][:, :, None]))
roll = np.stack(roll, 1)  # (N_TEST, len(ts), N)

err = np.linalg.norm(roll - test, axis=2) / np.linalg.norm(test, axis=2)  # relative L2 error per state and time
mean_drift = np.abs(roll.mean(2) - test.mean(2)).max(0)  # the conserved mean: |mean(rollout) - mean(solver)|
i3, i8 = int(T_TRAIN / DT), len(ts) - 1
print(f"one-step relative error {np.median(one_step):.2e} (median), {one_step.max():.2e} (max)")
print(
    f"rollout error, median over states: {np.median(err[:, 20]):.3f} at t=1, {np.median(err[:, i3]):.3f} at t={T_TRAIN}, {np.median(err[:, i8]):.3f} at t={T}"
)
print(
    f"mean drift: {mean_drift[i3]:.2e} at t={T_TRAIN}, {mean_drift[i8]:.2e} at t={T}  (solver: {np.abs(test.mean(2) - test[:, :1].mean(2)).max():.1e})"
)
```

## Result

On the 32 held-out states (training loss $8\times10^{-7}$ at the end):

| | |
|---|---|
| one step, relative $L^2$ error | **8.2e-4** (median), **1.0e-2** (worst of 5120 held-out steps) |
| rollout error, median over states | **0.025** at $t = 1$, **0.031** at $t = 3$, **0.045** at $t = 8$ |
| conserved mean, largest $\lvert\bar u_\mathrm{FNO} - \bar u\rvert$ over states | **1.5e-2** at $t = 3$, **4.0e-2** at $t = 8$ (the solver keeps it to 1e-7) |

The check is `np.median(one_step) < 2e-3 and np.median(err[:, i8]) < 0.1 and mean_drift[i8] < 0.1`.

**Where it drifts.** The error is not spread over the field: it sits on the shock. In the diagram the error line follows the shock's path, which means the rollout's shock is a little off in position or width; a shock moves at the average of the two states beside it, so such an offset is not corrected by the dynamics. Away from the shock the rollout stays on the solver. The error is largest where the shock forms (inside the training window) and then stays at the same level while the solution decays, so the relative error grows slowly rather than blowing up; this viscosity is high enough that the flow smooths out. A smaller $\nu$ or a chaotic equation would be harder, and this run does not test them.

**The mean is not conserved.** The solver keeps $\bar u$ constant to rounding. Nothing in the network's loss asks for that, and the rollout's mean drifts away by up to 0.04 (the states have a peak value of about 1.5), growing with the number of steps. A conserved quantity is only as good as the learned increment's mean; it would have to be built into the stepper (for instance by subtracting the mean of the increment) rather than hoped for.

## What to notice

- **One-step accuracy is not rollout accuracy.** A median one-step error of $8\times10^{-4}$ relative still gives a few per cent after 160 steps, because every step starts from the previous step's error.
- **The data are the solver.** Every trajectory is a jNO solve, and the stepper is evaluated through the same `crux.eval` as any other expression, so nothing leaves jNO between the data and the check.
- **A 1-D spectral domain.** `jno.spectral` needs `jno.domain.line` for a periodic line; the `jno.Path(...).curve(...)` form is refused (filed as a gap).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/learned_time_stepper_burgers.py:code"
    ```
