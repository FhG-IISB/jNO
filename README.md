<p align="center">
  <img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/logo.png" alt="jNO" width="420"/>
</p>

<p align="center">
  <strong>Differentiable numerical methods in JAX.</strong>
</p>

<p align="center">
  <a href="https://fhg-iisb.github.io/jNO/"><img src="https://img.shields.io/badge/docs-fhg--iisb.github.io%2FjNO-0D9488?style=flat-square" alt="Documentation"/></a>
  <a href="https://pypi.org/project/jax-numerical-operators/"><img src="https://img.shields.io/pypi/v/jax-numerical-operators?style=flat-square&color=0D9488" alt="PyPI"/></a>
  <a href="https://arxiv.org/abs/2605.10159"><img src="https://img.shields.io/badge/arXiv-2605.10159-b31b1b?style=flat-square" alt="arXiv"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-EPL--2.0-2ea44f?style=flat-square" alt="License: EPL-2.0"/></a>
</p>

<p align="center">
  <a href="https://fhg-iisb.github.io/jNO/getting-started/installation/">Install</a> ·
  <a href="https://fhg-iisb.github.io/jNO/getting-started/quickstart/">Quickstart</a> ·
  <a href="https://fhg-iisb.github.io/jNO/tutorials/">Tutorials</a> ·
  <a href="https://fhg-iisb.github.io/jNO/getting-started/showcase/">Showcase</a> ·
  <a href="https://fhg-iisb.github.io/jNO/reference/api/">API</a> ·
  <a href="#citation">Cite</a>
</p>

jNO puts finite elements, finite differences, finite volumes, RCWA and PEEC next to PINNs, neural
operators and Bayesian inference, on one substrate. You write the mathematics (a weak form, a stencil,
a residual, a loss) and it becomes one `jit`-compiled, GPU-ready graph that is differentiable end to
end. An inverse problem, a design optimisation or a neural coefficient is then one composition away
from a forward solve.

<table>
  <tr>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/multiphysics/ship-in-waves/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/ship_in_waves.gif" width="480" height="300" alt="A ship in ocean waves"/></a><br/><sub>A ship in ocean waves</sub></td>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/fluids/leapfrogging-vortex-rings-3d/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/leapfrogging_vortex_rings_3d.gif" width="480" height="300" alt="Leapfrogging vortex rings"/></a><br/><sub>Leapfrogging vortex rings</sub></td>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/multiphysics/microwave-oven-runaway/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/microwave_oven_runaway.gif" width="480" height="300" alt="Microwave heating runaway"/></a><br/><sub>Microwave heating runaway</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/multiphysics/thermal-shock-cracking/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/thermal_shock_cracking.gif" width="480" height="300" alt="Thermal shock cracking"/></a><br/><sub>Thermal shock cracking</sub></td>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/multiphysics/shaft-flange-thermal-stress/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/shaft_flange_thermal_stress.gif" width="480" height="300" alt="Thermal stress in a CAD part"/></a><br/><sub>Thermal stress in a CAD part</sub></td>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/inverse-design/topology-optimisation-bracket/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/topology_optimisation_bracket.gif" width="480" height="300" alt="Topology optimisation"/></a><br/><sub>Topology optimisation</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/fluids/taylor-green-vortex-3d/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/taylor_green_vortex_3d.gif" width="480" height="300" alt="3-D turbulence"/></a><br/><sub>3-D turbulence</sub></td>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/fluids/rayleigh-taylor-3d/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/rayleigh_taylor_3d.gif" width="480" height="300" alt="Rayleigh–Taylor mixing"/></a><br/><sub>Rayleigh–Taylor mixing</sub></td>
    <td align="center" width="33%"><a href="https://fhg-iisb.github.io/jNO/tutorials/learning/flow-matching-galaxy/"><img src="https://raw.githubusercontent.com/FhG-IISB/jNO/main/assets/readme/flow_matching_galaxy.gif" width="480" height="300" alt="Flow matching"/></a><br/><sub>Flow matching</sub></td>
  </tr>
</table>

## Install

```bash
pip install jax-numerical-operators              # CPU; FEM, FDM, FVM, solvers and SciML included
pip install "jax-numerical-operators[cuda,fem]"  # + NVIDIA GPU, remeshing, PARDISO/cuDSS, METIS
```

Other extras: `[rcwa]`, `[amg]` (GPU multigrid), `[iree]`. The newest features are on `main`:
`pip install git+https://github.com/FhG-IISB/jNO`. Pixi, Docker and CUDA pinning are in the
[installation guide](https://fhg-iisb.github.io/jNO/getting-started/installation/).

## A first look

Recover a whole conductivity field k(x) from one measurement of the solution of −∇·(k∇u) = f. The
forward problem is a finite-element solve; the gradient of the misfit comes back through it.

```python
import jax
import jax.numpy as jnp
import optax
import jno

d = jno.shape.rect(0, 0, 1, 1, size=0.1).domain()
x, y, _ = d.variable("interior", split=True)
xb, yb, _ = d.variable("boundary", split=True)
u = d.unknown(); v = u.test()
grad = lambda w: jno.np.jacobian(w, [x, y])
f = 30 * (x * (1 - x) + y * (1 - y))

def forward(k):                                          # −∇·(k∇u) = f,  u = 0 on ∂Ω
    return jno.fem([k * jno.np.inner(grad(u), grad(v)) - f * v, u(xb, yb) - 0.0], quad_degree=3).solve()

# Synthetic data from a hidden inclusion ...
k_true = lambda x, y: 1 + 0.8 * jnp.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.03)
u_obs = jnp.asarray(forward(jno.np.parameter(v).initialize(k_true).freeze()))

# ... and the whole nodal field k(x) recovered from it, through the solve.
k = jno.np.parameter(v, name="k").initialize(jax.nn.initializers.constant(1.0))
k.optimizer(optax.adam(2e-2))
crux = jno.core([(forward(k) - u_obs).mse,                 # data misfit
                 1e-3 * k.regularize("h1seminorm").mean])  # smoothness prior
crux.solve(500)                                            # k(x) to 6 % relative L2
```

Swap `k` for a scalar, the mesh coordinates, or a network `jno.nn(net)`; the structure stays the same.
Seven more programs like this one (topology optimisation, Rayleigh–Bénard convection, GenEO domain
decomposition, Maxwell cavity modes, an RCWA grating, a hard-constrained PINN, a physics-only FNO) are
on the [showcase page](https://fhg-iisb.github.io/jNO/getting-started/showcase/).

> [!NOTE]
> Research code under active development: the API may still change between minor versions.

## What is in jNO

| Area | What is there | Maturity |
|---|---|---|
| [FEM](https://fhg-iisb.github.io/jNO/methods/fem/) | Lagrange P1–Pk on triangles and tets (quads and hexes in beta); scalar, vector, matrix and constant unknowns; complex fields; steady, transient, 2nd order in time | stable |
| [Elements](https://fhg-iisb.github.io/jNO/methods/fem/elements/) | Nédélec (N1E, N2E) and Raviart–Thomas of any degree; Hermite, Argyris, Morley (C¹ plates); P0 | experimental |
| [Coupling & constraints](https://fhg-iisb.github.io/jNO/methods/fem/geometry/) | periodic and Bloch ties, mortar ties between non-matching meshes, contact, moving meshes (ALE) | beta |
| [Adaptivity](https://fhg-iisb.github.io/jNO/methods/fem/geometry/) | h (anisotropic remeshing), r and p adaptivity | beta |
| [FDM](https://fhg-iisb.github.io/jNO/methods/fdm/) | strong form on structured and unstructured grids, 2-D and 3-D, geometric multigrid | stable |
| [FVM](https://fhg-iisb.github.io/jNO/methods/fvm/) | the fdm constraint list by finite volumes, cell- or vertex-centred, 1-D to 3-D; Rusanov, HLL and Roe fluxes with limiters; systems of conservation laws; incompressible flow (Rhie-Chow, SIMPLE, PISO) | beta |
| [RCWA](https://fhg-iisb.github.io/jNO/methods/rcwa/) | vector Maxwell, anisotropic media, diffraction orders, Jones readout | stable |
| [PEEC](https://fhg-iisb.github.io/jNO/methods/peec/) | partial-element equivalent circuits: inductance and resistance of conductor layouts, DC to MHz | beta |
| [Solvers](https://fhg-iisb.github.io/jNO/methods/solvers/) | sparse LU (SuperLU, PARDISO, cuDSS), Krylov, AMG, AMS, Schwarz with coarse spaces (GenEO); Newton; eigenproblems (LOBPCG, shift-invert, Arnoldi) | stable |
| [Time integration](https://fhg-iisb.github.io/jNO/methods/solvers/) | θ-method, BDF2, SDIRK, Rosenbrock, exponential, explicit SSP Runge-Kutta, IMEX Runge-Kutta, adaptive steps | stable |
| [Inverse & design](https://fhg-iisb.github.io/jNO/methods/inverse-problems/) | gradients through any solve: coefficients, fields, geometry, topology optimisation (MMA) | stable |
| [Geometry](https://fhg-iisb.github.io/jNO/guide/domain-and-geometry/) | CSG via gmsh-OCC, multi-material regions, signed distance, mesh import | stable |
| [Domain decomposition](https://fhg-iisb.github.io/jNO/methods/domain-decomposition/) | FEM, FDM and PINN subdomains in one problem | beta |
| [Coupling](https://fhg-iisb.github.io/jNO/methods/coupling/) | FEM, FDM and FVM problems on their own meshes through interface conditions (values, fluxes, loads), steady or window by window, axisymmetric, differentiable (train parameters through it); IMEX for stiff local sources | beta |
| [PINNs](https://fhg-iisb.github.io/jNO/tutorials/first-steps/laplace-1d/) | forward, variational (VPINN, Deep Ritz), stochastic PDEs, adaptive resampling | stable |
| [Operator learning](https://fhg-iisb.github.io/jNO/tutorials/learning/operator-learning/) | FNO, DeepONet, U-Net, transformers via [foundax](https://github.com/FhG-IISB/foundax); physics or data losses | stable |
| [Bayesian](https://fhg-iisb.github.io/jNO/ml/bayesian/) | NUTS, HMC, MALA, SGLD, VI per parameter | stable |
| [Training tools](https://fhg-iisb.github.io/jNO/ml/lora/) | LoRA and PEFT, explainability, data and model parallelism, W&B, checkpointing, IREE export | stable |

More than 90 worked [tutorials](https://fhg-iisb.github.io/jNO/tutorials/) cover flow (up to vortex shedding and LES),
fracture, elastodynamics, melt pools, droplets, Maxwell, coupled problems, inverse and Bayesian problems
and operator learning.

## Citation

If you use jNO in academic work, please cite:

```bibtex
@article{armbruster2026jno,
  title   = {jNO: A JAX Library for Neural Operator and Foundation Model Training},
  author  = {Armbruster, Leon and Ramesh, Rathan and Kruse, Georg and Straub, Christopher},
  journal = {arXiv preprint arXiv:2605.10159},
  year    = {2026},
  doi     = {10.48550/arXiv.2605.10159},
  url     = {https://arxiv.org/abs/2605.10159}
}
```

## AI Disclosure

Parts of this codebase — including model ports, tests, and documentation — were developed with the assistance of AI coding tools. All contributions are reviewed and tested to the best of our ability, but mistakes may remain; please open an issue if you spot one.
