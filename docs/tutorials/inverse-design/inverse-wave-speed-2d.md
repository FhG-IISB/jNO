# Full-waveform inversion: recover a wave speed

<span class="tutorial-tag">FEM</span> [:material-download: `inverse_wave_speed_2d.py`](inverse_wave_speed_2d.py){ .tutorial-download download="inverse_wave_speed_2d.py" }

A wave rings through a medium whose wave speed is unknown, and a receiver records the displacement over time, a
seismogram. From that record alone, how fast is the medium? The gradient flows back through the whole time
integration of the wave equation; this is full-waveform inversion, the tool of seismic imaging and elastography,
in its smallest form.

![An animation over 220 Adam iterations. Left: the membrane at t = 0.5 as observed (true c² = 2) and as computed with the speed recovered so far, in PuOr, a single negative bump. Right: the receiver's displacement history, the observed one dashed and the recovered one in orange, which starts at a too slow oscillation and overshoots slightly before settling onto the data.](inverse_wave_speed_2d.gif)

Left: the wave at $t=0.5$, observed and computed with the current estimate. Right: the receiver's record, observed
(dashed) and computed.

## The problem

$$u_{tt} = c^2\,\Delta u,\qquad u = 0 \text{ on } \partial\Omega,\qquad u(0)=\sin(\pi x)\sin(\pi y),\quad u_t(0)=0,$$

$$\min_{c^2}\ \lVert u(c^2) - u^\text{obs}\rVert^2,$$

with the data computed at $c^2=2$ and the fit started at $c^2=1$.

## The jNO code

The speed enters the weak form as a parameter. With the true value passed in, the same problem produces the data:

```python
c2 = jno.np.parameter((1,), name="c2")
fem = jno.fem(
    [
        ub.tt * vb + c2 * jno.np.inner(grad(u), grad(v)),
        u(*b) - 0.0,
        u(x0, y0) - jno.np.sin(π * x0) * jno.np.sin(π * y0),
        u.bind(x=x0, y=y0, t=t0).t - 0.0,
    ]
)
u_obs = np.asarray(fem.solve(c2=jnp.array([c2_true])))  # the seismogram: the wave at the true speed
```

`fem.solve()` marches the second-order form with the energy-conserving trapezoidal rule. Its trajectory is a node of
the graph, so the misfit differentiates through every time step back to $c^2$:

```python
c2.initialize(jax.nn.initializers.constant(c2_guess)).optimizer(optax.adam(5e-2))
crux = jno.core([(fem.solve() - u_obs).mse])
for _ in range(110):
    crux.solve(2, log=False)
```

## Result

A wrong speed rings at the wrong frequency, so the misfit has a clean gradient. Adam runs through the truth to 2.14,
comes back to 1.95 and spirals in: after 220 iterations $c^2=2.0000$ against the true 2.0.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_wave_speed_2d.py:code"
    ```
