# A finned heat sink in a stream of air: conjugate heat transfer

<span class="tutorial-tag">FEM</span> [:material-download: `conjugate_heat_sink.py`](conjugate_heat_sink.py){ .tutorial-download download="conjugate_heat_sink.py" }

Air flows past a heat sink, a metal base with four fins heated from below. The metal conducts the heat, the air
carries it away, and the two exchange it across every fin surface: one temperature field in two materials, with the
flow solved only in the air.

![A finned heat sink warming in a stream of air flowing left to right, in fin heights: the computed temperature of the metal (magma, 0 to 3) and of the air (YlGnBu, 0 to 3), each on its own colour bar, with the sink's outline in white and the streamlines of the air in ink. The base and fins heat up and the warm air collects in the gaps between the fins, where it circulates in an eddy, and streams out behind the sink.](conjugate_heat_sink.gif)

The temperature of the metal and of the air, each on its own colour scale, with the streamlines of the air. Each gap
between the fins holds a recirculating eddy.

## The problem

$$\rho c\,\partial_t T+\rho c_a\,\mathbf u\!\cdot\!\nabla T-\nabla\!\cdot(k\nabla T)=0,\qquad
(\mathbf u\!\cdot\!\nabla)\mathbf u-\nu\Delta\mathbf u+\nabla p=\mathbf 0,\quad\nabla\!\cdot\mathbf u=0\ \text{ in the air},$$

with $\mathbf u=0$ on the fins, $Re=50$, $Pr=0.71$, cold inflow and a heat flux $q=0.5$ into the base. The metal
conducts 300 times better than the air and holds 50 times more heat per volume. At every time the heat in must equal
the heat out through the outlet plus the heat stored:

$$q\,W\,t = \int_0^t\!\!\int_\text{outlet}\big(u_xT - \alpha\,\partial_xT\big)\,dy\,dt' + \int_\Omega \rho c\,T\,dA .$$

## The jNO code

The sink and the air are two named shapes with their properties attached; `d.k` and `d.rc` read the region's value
in each cell:

```python
sink = functools.reduce(lambda a, b: a | b, fins, base)
channel = jno.shape.rect(0, 0, L, HC) - sink
d = (
    (sink.name("sink").attach(k=K_RATIO * ALPHA, rc=RC_RATIO) + channel.name("air").attach(k=ALPHA, rc=1.0))
    .sized(SIZE)
    .domain(time=(0.0, T_END, STEPS + 1))
)
```

The velocity and pressure live in the air only (`region="air"`); the temperature lives everywhere:

```python
u = d.unknown.vector(2, order=2, region="air")  # velocity and pressure live in the air only
p = d.unknown.scalar(name="p", region="air")
T = d.unknown.scalar(name="T")  # the temperature in both
```

One heat equation holds over the whole mesh: its coefficients switch with the region, and $\mathbf u\cdot\nabla T$ is
zero in the metal because $\mathbf u$ is:

```python
fem = jno.fem(
    [
        dot(dot(gradf(u), u), v) + NU * ddot(gradf(u), gradf(v)) - p * jno.np.trace(gradf(v)),  # Navier-Stokes, steady
        -q * jno.np.trace(gradf(u)),
        d.rc * T.bind(x=x, y=y, t=t).t * s + dot(u, grad(T)) * s + d.k * dot(grad(T), grad(s)),  # heat, one equation
        -Q * s.bind(x=heated[0], y=heated[1]),  # heat flux in at the base
        u(*inlet)[0] - 6 * UM * inlet[1] * (HC - inlet[1]) / HC**2,  # parabolic inflow
        u(*inlet)[1] - 0.0,
        u(*top) - 0.0,
        u(*floor) - 0.0,
        u(*wet) - 0.0,  # no slip on the fins
        T(*inlet) - 0.0,  # cold air in
        T(*ci) - 0.0,
    ]
)
```

The stored heat and the outflow are row sums of weak terms, since the test functions sum to one:

```python
row = lambda e, k: np.asarray(fem.eval(e, traj[k]))
stored = lambda k: row(d.rc * T.bind(x=x, y=y) * s, k).sum()  # the heat content, in units of rho c_air
outflow = lambda k: row((uo[0] * To - ALPHA * To.x) * so, k).sum()  # advected and conducted through the outlet
```

## Result

114,302 unknowns, 100 steps:

| check | result |
|---|---|
| energy balance at every step | within 2.7 % of the heat put in |
| at the end: in / out / stored | 1200 / 901.2 / 267.2 |
| outlet share of the input at the end | 96.0 % (close to steady) |
| hottest point of the metal | 2.90 |

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/conjugate_heat_sink.py:code"
    ```
