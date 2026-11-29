# Flow matching: a spiral galaxy from noise

<span class="tutorial-tag">generative</span> [:material-download: `flow_matching_galaxy.py`](flow_matching_galaxy.py){ .tutorial-download download="flow_matching_galaxy.py" }

A cloud of random points flows into a two-arm spiral galaxy. A network learns the velocity field that carries
noise to the data, by conditional flow matching, and sampling marches that field as an ODE. The galaxy is a
demanding target: a model that loses the winding of the arms, or empties one of them, shows it at once.

![6000 samples, drawn from a Gaussian at t = 0, flowing along the trained velocity field into a two-arm spiral galaxy at t = 1; the faint grey dots are the training data.](flow_matching_galaxy.gif)

6000 samples marched from a Gaussian at $t=0$ to the galaxy at $t=1$; the grey dots are the training data.

## The problem

Learn a velocity field $v_\theta(x,t)$ whose flow carries the prior $p_0=\mathcal N(0,I)$ to the data $p_1$. For the
straight path between a prior draw $x_0$ and a data point $x_1$,

$$x_t = (1-t)\,x_0 + t\,x_1, \qquad \frac{dx_t}{dt} = x_1 - x_0,$$

so training is a regression onto a constant velocity (Lipman et al.,
["Flow Matching for Generative Modeling"](https://arxiv.org/abs/2210.02747), ICLR 2023, §3):

$$\min_\theta\ \mathbb E_{t,x_0,x_1}\big\lVert v_\theta(x_t,t) - (x_1-x_0)\big\rVert^2 .$$

The data are 16 384 points: two logarithmic arms $r=R_0e^{B\varphi}$ with a scatter that grows outward, and a
Gaussian core.

## The jNO code

The data enter as a point cloud, and the probability path is written as the formula it is. `like=` takes each draw's
shape from an expression, so it follows the point subsampling of `solve(points=...)`:

```python
domain = jno.domain.from_array({"data": data})
d0, d1, _ = domain.variable("data")
x1 = jno.np.concatenate([d0, d1])  # the data sample

x0 = jno.noise.gaussian(std=1.0, like=x1)  # prior draw
t = jno.noise.uniform(low=0.0, high=1.0, like=d0)  # path time, one per point
x_t = (1 - t) * x0 + t * x1  # the linear (optimal-transport) path
target = x1 - x0  # its velocity, constant along the path
```

The whole objective is one term; `points=` minibatches the point axis of the dataset:

```python
v = jno.nn(foundax.mlp(D + 1, output_dim=D, hidden_dims=256, num_layers=4, activation=jax.nn.swish, key=KEY))
v.optimizer(optax.adam(3e-3))
crux = jno.core([(v(x_t, t) - target).mse])  # the whole objective
stats = crux.solve(epochs=EPOCHS, points=POINTS)
```

Sampling marches $dx/dt=v(x,t)$ with Heun's method:

```python
z = jax.random.normal(jax.random.PRNGKey(1), (6000, D))
path = np.asarray(v.flow(z, time=(0.0, 1.0, 121), save=True))  # (121, 6000, D)
samples = path[-1]
```

A symbolic start point would instead return a node that composes into another `jno.core` term list.

## Result

| | |
|---|---|
| final flow-matching loss | 0.957 (irreducible: $x_t$ does not tell which pair produced it) |
| samples within 0.4 rad of an arm | 0.71 (data: 0.76; a uniform angle: 0.25) |
| largest gap between the radial densities of samples and data | 0.058 |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/learning/flow_matching_galaxy.py:code"
    ```
