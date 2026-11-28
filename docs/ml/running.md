# Running Training

```python
stats = crux.solve(
    epochs=5000,
    batchsize=None,             # mini-batch over the SAMPLE axis (n * domain); None = all samples
    points=1024,                # mini-batch over the collocation POINTS; None = all points
    checkpoint_gradients=False, # True → gradient checkpointing (saves memory, ~30% slower)
    offload_data=False,         # True → keep dataset on CPU, stream mini-batches
)
stats.plot("history.png")
```

Returns a `statistics` object with `.plot()` and loss arrays.

`batchsize` and `points` cut different axes and compose freely: `batchsize` draws stacked samples (the
`B` of `n * domain`), `points` draws collocation points or dataset rows. A single domain or a dataset
from `jno.domain.from_array` has one sample, so `points=` is the one that mini-batches it. See
[Mini-batching](#mini-batching-batchsize-and-points-are-different-axes).

### How often it prints — `log=`

The training line (`Epoch  1000/5000 | L: … | C0: …`) is printed every tenth of the run by default (every
thousandth above 100 000 epochs). `log=N` prints it every `N` epochs and at the last one, `log=False` not at
all:

```python
crux.solve(50_000, log=1000)
```

A solve inside the loss (`expr.integrate(fem)`, a `fem.solve()` node) prints nothing of its own unless it
is given `log=` itself; its lines then come before the training line of the same epoch. See
[Watching a solve while it runs](../methods/solvers/diagnostics.md#watching-a-solve-while-it-runs-log).

### Memory Optimisations

| Option | Effect | Use When |
|--------|--------|----------|
| `points=N` | Mini-batch over the collocation points / dataset rows | Too many points or rows for one step |
| `batchsize=N` | Mini-batch over the stacked samples (`n * domain`) | Many realisations of a parametric problem |
| `checkpoint_gradients=True` | Rematerialise activations during backward pass | Very deep networks or long time sequences |
| `offload_data=True` | Keep dataset on CPU; stream each mini-batch | Very large datasets |
| `accumulation_steps=N` | Average gradients over `N` micro-batches before one optimizer update | You want a larger effective batch than fits in memory |

`offload_data` needs a mini-batch on either axis: `points=`, or `batchsize` below the number of samples.

### Gradient accumulation

```python
stats = crux.solve(5000, batchsize=8, accumulation_steps=4)
# INFO: Gradient accumulation enabled: 4 micro-batches per update (effective batch = 8 × 4 = 32)
```

Needs a mini-batch on either axis (`points=`, or `batchsize` below the number of samples). With
full-batch training it has nothing to accumulate, and jNO says so and falls back to `1` rather than
pretending. It is also rejected alongside `substeps`.

!!! warning "I could not measure a behavioural difference — treat this as unverified"
    On a small test (`64 *` batched domain, `batchsize=8`, Adam) `accumulation_steps=4` produced a
    **bit-identical** loss history to the default, and trained parameters differing by 5.96e-08 —
    float32 round-off. The log line above *did* appear, so the path is taken.

    That may be legitimate for a degenerate case where the micro-batches carry the same points, but
    it was not possible to observe the documented effect. The two tests covering it
    (`tests/test_integration.py`) assert only that it runs and the loss is finite, so a silent no-op
    would pass. Verify on your own problem before relying on the effective batch size.

### Fusing steps — `inner_steps`

`inner_steps=N` runs `N` gradient steps inside a single `jax.lax.fori_loop`, so Python dispatches
once per `N` steps instead of once per step. It must evenly divide `epochs`, and it is rejected
alongside `substeps=` (which needs a different step each time).

```python
stats = crux.solve(2000, inner_steps=10)     # 200 dispatches instead of 2000
```

!!! measured "Numerically identical — but I could not measure the speedup on CPU"
    Fusing is a dispatch change, not a numerical one, and it is: 200 epochs of a small 1-D PINN gave
    `6.292218e-06` fused against `6.292222e-06` unfused, float32 round-off apart.

    The wall time went the **wrong way** on that problem — 2000 epochs took 0.47 s at
    `inner_steps=1` against 0.58–0.60 s at 5/20/50, i.e. ~25% *slower*. A step this cheap is already
    hidden by JAX's async dispatch, and the fused program costs more to compile. The argument exists
    for the case where dispatch latency dominates a small kernel, which is far likelier on a GPU than
    in this test — measure on your own problem rather than assuming either direction.

### Alternating optimisation — `substeps`

`substeps=` trains different constraints on different steps, each entry either a list of constraint
indices or a `(indices, n_steps)` tuple:

```python
# 2 gradient steps on constraint 0 (the PDE residual), then 1 on constraint 1 (the BC)
stats = crux.solve(200, substeps=[([0], 2), ([1], 1)])
```

Only the models a substep's constraints actually reach are updated in it — resolved statically from
the trace, so a network that appears in no active constraint is left alone rather than being fed a
zero gradient.

---

## Multi-Phase Training

Call `solve()` multiple times with different optimisers or schedules. The solver resumes from where it left off:

```python
# Phase 1: Adam warm-up
u_net.optimizer(optax.adam).scale(lrs.warmup_cosine(3000, 300, 1e-3, 1e-5))
crux.solve(3000).plot("phase1.png")

# Phase 2: L-BFGS quasi-Newton refinement
u_net.optimizer(optax.lbfgs).scale(lrs(5e-5))
crux.solve(500).plot("phase2.png")

# Phase 3: SOAP second-order method
from soap_jax import soap
u_net.optimizer(soap(1)).scale(lrs(1e-5))
crux.solve(500).plot("phase3.png")
```

## Mini-batching — `batchsize` and `points` are different axes

A context tag is one `(B, [T,] N, D)` array. The two mini-batch arguments cut it along different
axes and compose freely:

| | draws along | built by | typical use |
|---|---|---|---|
| `batchsize` | the **sample** axis `B` | `n * domain` | many realisations of a parametric problem |
| `points` | the **point** axis `N` | the collocation points / a dataset's rows | a large point cloud or dataset |

```python
crux.solve(epochs=4000, points=1024)              # 1024 of the N points per step
crux.solve(epochs=4000, batchsize=8, points=1024) # both, independently
```

A dataset attached with `jno.domain.from_array` has exactly one sample, `B = 1`, so `batchsize`
has nothing to draw from there — that is what `points=` is for. Asking for `batchsize > B`
**raises** and names `points=` as the alternative; it used to sample with replacement and evaluate
duplicate copies of the same full point set, returning the full-batch loss at `batchsize` times the
cost with nothing said.

Two properties worth relying on:

- **Tags stay aligned.** Index sets are keyed on the point *count*, not the tag, so any two tags of
  equal length are sliced identically. An input field and its target cannot drift apart — a failure
  that would otherwise produce a wrong number while every shape still matched.
- **`points` is refused, loudly, when a constraint needs the whole point set** — a finite-difference
  derivative reads a node's neighbours and a FEM assembly integrates over cells. Dropping points
  there would return a plausible wrong answer rather than raise.

`jno.noise.*` follows the sub-sampled count automatically, and `offload_data` /
`accumulation_steps` count `points` as sub-sampling, so neither is silently disabled when it is the
point axis being split.
