# A finned heat sink in a stream of air: conjugate heat transfer

<span class="tutorial-tag">FEM</span> [:material-download: `conjugate_heat_sink.py`](conjugate_heat_sink.py){ .tutorial-download download="conjugate_heat_sink.py" }

Air flows through a channel past a heat sink: a metal base with four fins, heated from below. The air carries
the heat away and the metal conducts it; the two exchange it across every fin surface. This is *conjugate* heat
transfer, one temperature field that lives in two materials, with the flow solved only in the air,

$$\rho c\,\partial_t T+\rho c_a\,\mathbf u\!\cdot\!\nabla T-\nabla\!\cdot(k\nabla T)=0,\qquad
(\mathbf u\!\cdot\!\nabla)\mathbf u-\nu\Delta\mathbf u+\nabla p=\mathbf 0,\quad\nabla\!\cdot\mathbf u=0\ \text{ in the air},$$

with $\mathbf u=0$ on the fins. The metal conducts 300 times better than the air and holds 50 times more heat per
volume. Lengths are in fin heights, the inflow speed is 1, the Reynolds number $Re=U h_\mathrm{fin}/\nu=50$ and
the Prandtl number 0.71; the inflow is cold ($T=0$) and a heat flux $q=0.5$ enters the base from below. The sink
starts cold, and the run lasts until the metal is close to its steady temperature.

![A finned heat sink warming in a stream of air flowing left to right, in fin heights: the computed temperature of the metal (magma, 0 to 3) and of the air (YlGnBu, 0 to 3), each on its own colour bar, with the sink's outline in white and the streamlines of the air in ink. The base and fins heat up and the warm air collects in the gaps between the fins, where it circulates in an eddy, and streams out behind the sink.](conjugate_heat_sink.gif)

*The computed temperature of the metal and the air, one frame per step over the whole warm-up (the flow is steady,
so the streamlines do not move; each of the three gaps holds a recirculating eddy). Each material has its own
colour scale because the air in the gaps follows the metal closely while the free stream stays cold; the white
line is the fin surface, where the temperature is continuous.*

## One mesh, two regions

The sink and the air are two named shapes with their own properties attached; `+` meshes them as two bodies with
one conforming interface, and `d.k`, `d.rc` read the conductivity and heat capacity of the region a cell lies in:

```python
sink = functools.reduce(lambda a, b: a | b, fins, base)
channel = jno.shape.rect(0, 0, L, HC) - sink
d = (
    (sink.name("sink").attach(k=K_RATIO * ALPHA, rc=RC_RATIO) + channel.name("air").attach(k=ALPHA, rc=1.0))
    .sized(SIZE)
    .domain(time=(0.0, T_END, STEPS + 1))
)
```

## The flow lives in the air only

The velocity and the pressure are unknowns with `region="air"`: they carry no degrees of freedom in the metal, so
the Navier-Stokes terms are written on the air's cells and the no-slip condition on the interface
`"air|sink"`. The temperature is an unknown of the whole mesh.

```python
u = d.unknown.vector(2, order=2, region="air")  # velocity and pressure live in the air only
p = d.unknown.scalar(name="p", region="air")
T = d.unknown.scalar(name="T")  # the temperature in both
```

## The coupling is the term list

One heat equation holds over the whole mesh: the coefficients switch with the region, and the advection term
$\mathbf u\cdot\nabla T$ is zero in the metal because $\mathbf u$ is. The flow has no time derivative; every step
solves it again together with the temperature (it does not change, since the air does not feel the heat), and a
Newton iteration on a direct tangent handles the nonlinear convection.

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

The outlet has no condition: the flow leaves freely and the heat is carried out by advection. The walls and the
floor outside the sink are insulated, the natural condition.

## The check: an energy balance

At every step the heat that has entered the base, $q\,W\,t$, must equal the heat the air has carried out through
the outlet plus the heat now stored in the metal and the air. Every term is an integral written in the term list:
the rows of a weak term with a test function sum to its integral (the test functions sum to one), so the stored
heat is `row(d.rc * T * s)` and the outflow, advected and conducted, is the same row sum on the outlet:

```python
row = lambda e, k: np.asarray(fem.eval(e, traj[k]))
stored = lambda k: row(d.rc * T.bind(x=x, y=y) * s, k).sum()  # the heat content, in units of rho c_air
outflow = lambda k: row((uo[0] * To - ALPHA * To.x) * so, k).sum()  # advected and conducted through the outlet
```

```python
assert gap.max() < 0.03  # energy balance at every step: input = outflow + storage
```

## What it produces

114,302 DOFs (P2 velocity, P1 pressure and temperature) and 100 steps of 8 time units (the air crosses the
channel in 8), about **9 minutes** on a CPU. At the end the hottest point of the metal is 2.90 and the outlet
carries **96.0 %** of the heat input: the sink is close to steady. The energy balance closes at every step to
within **2.7 %** of the heat put in (1200 in, 901.2 out, 267.2 stored at the end). The imbalance is the
price of writing the advection as $\mathbf u\cdot\nabla T$ with a velocity that is divergence-free only weakly, and
of leaving the small heat conducted upstream out of the books; the script asserts 3 %.

The warm-up is the charging of a thermal mass: the air in the channel is renewed in the time it takes to
cross and follows the metal at once, while the metal stores heat until the outlet carries away the whole input.
The fin tips stay a little cooler than the base, which is what a fin of finite conductivity does, and the air in
the gaps, nearly at rest, is as warm as the fins that enclose it.

## What this model is not

- **Two-dimensional and laminar.** The channel is a slice, the flow steady at $Re=50$; a real sink is three-dimensional
  and its flow often turbulent.
- **Constant properties, no buoyancy.** The air's properties do not change with temperature, so the flow does not
  feel the heat; that is why the velocity is the same at every step.
- **Scaled heat capacity.** The conductivity ratio of 300 and the heat-capacity ratio of 50 are chosen so that the
  warm-up fits in a few hundred time units; aluminium against air has a conductivity ratio near 9000 and a
  heat-capacity ratio near 2000.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/multiphysics/conjugate_heat_sink.py:code"
    ```
