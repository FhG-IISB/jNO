# Full-waveform inversion: recover a wave speed

<span class="tutorial-tag">FEM</span> [:material-download: `inverse_wave_speed_2d.py`](inverse_wave_speed_2d.py){ .tutorial-download download="inverse_wave_speed_2d.py" }

The inverse sibling of the [vibrating membrane](../waves-em/wave-membrane-2d.md). A wave

$$u_{tt} = c^2\,\Delta u,\qquad u = 0 \text{ on } \partial\Omega,\qquad u(0)=\sin(\pi x)\sin(\pi y),\quad u_t(0)=0,$$

travels through a medium whose speed $c^2$ is **unknown**. Given the observed displacement history
$u_\text{obs}(t)$ — a "seismogram" — we recover $c^2$ by differentiating the **time integration
itself**.

![An animation over 220 Adam iterations. Left: the membrane at t = 0.5 as observed (true c² = 2) and as computed with the speed recovered so far, in PuOr, a single negative bump. Right: the receiver's displacement history, the observed one dashed and the recovered one in orange, which starts at a too slow oscillation and overshoots slightly before settling onto the data.](inverse_wave_speed_2d.gif)

## The parameter rides the weak form; `fem.solve()` differentiates the march

The speed enters the weak form as a `jno.np.parameter`; the data are the trajectory the same problem
gives at the true value, `fem.solve(c2=...)`:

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

For a second-order form `fem.solve()` returns the trajectory marched with the energy-conserving
trapezoidal (θ=½) rule, reducing $M_2\ddot u + K u = 0$ to the first-order augmented block in
$y=[u,\,v{=}u_t]$. When a coefficient is a `jno.np.parameter` the block is **re-formed from the
parameter each step**, and the gradient flows through the whole scan back to $c^2$ — no `custom_root`,
no hand-written adjoint. The same mechanism recovers a density on the `ub.tt` term or a shear modulus
in a vector (elastodynamic) form: the machinery behind full-waveform inversion and elastography.
(The unknown is declared with `d.fem_symbols()` here: a `u_tt` form is not yet read off a
`d.unknown()`.)

`crux.solve(2)` continues the optimiser from where the previous call stopped, so 110 calls are the 220
iterations, and the speed read after each is the path in the animation:

```python
c2.initialize(jax.nn.initializers.constant(c2_guess)).optimizer(optax.adam(5e-2))
crux = jno.core([(fem.solve() - u_obs).mse])
path = [c2_guess]
for _ in range(110):
    crux.solve(2, log=False)
    path.append(float(np.ravel(crux.eval([c2]))[0]))
```

## What to notice

- A wrong speed makes the wave oscillate at the wrong frequency, so the misfit is **sharply
  informative** — the optimizer has a clean gradient to follow.
- The recovered trajectory lands back on top of the data; $c^2$ is recovered to $0.00\,\%$ (the printed
  digits; the last of the path is $1.999999$).
- Second-order **soft modes need float64** (see the [ringing cantilever](../solids/elastodynamics-cantilever-2d.md));
  `jno.fem` warns if a `u_tt` form is assembled without `jax_enable_x64`.

## Result

The wave at the wrong starting speed $c^2=1$ oscillates too slowly. Adam at a rate of $0.05$ moves $c^2$
by $0.05$ per iteration, runs through the truth to $2.14$, comes back to $1.95$ and spirals in,
reaching $c^2 = 2.0000$ (truth $2.0$, relative error $0.00\%$) after 220 iterations. The animation draws
the wave at $t=0.5$ and the receiver at the antinode $(0.5, 0.5)$, both computed with the speed recovered
so far. Because the initial condition is the fundamental mode, the spatial pattern never changes and only
its amplitude and phase carry information, which is why the seismogram is the more telling panel.

The mesh has size $0.05$ (514 nodes) and the 60-point time grid is that of the original page; the run takes
about two and a half minutes on a CPU. At the coarse mesh the page used before (size $0.14$) the same code
gave the same $c^2 = 2.0000$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_wave_speed_2d.py:code"
    ```
