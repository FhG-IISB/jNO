import os
from pathlib import Path

import numpy as np

# --8<-- [start:code]
"""Gradient and sensitivity analysis of a PINN with u.grad(net): cosine similarity, neural tangent kernel, scale analysis."""

import equinox as eqx
import foundax
import jax
import jax.numpy as jnp
import optax

import jno

run = jno.setup(__file__)
π, sin = jno.np.pi, jno.np.sin

# --8<-- [start:setup]
d = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.001).domain()
x, _ = d.variable("interior")
u_exact = sin(π * x) / π**2  # for the check only, not used in training

u_net = jno.nn(foundax.mlp(in_features=1, hidden_dims=32, num_layers=3, key=jax.random.PRNGKey(0)))
u_net.optimizer(optax.adam(1e-3))
u = (u_net(x) * x * (1 - x)).scalar.bind(x=x)  # hard u(0) = u(1) = 0
pde = -u.xx - sin(π * x)
# --8<-- [end:setup]

# --8<-- [start:jacobian]
# The Jacobian ∂u/∂θ of the output-layer weights only (P_out ≪ P_total, so it is cheap to track).
none = jax.tree_util.tree_map(lambda _: False, u_net.module)
J = u.grad(u_net.mask(eqx.tree_at(lambda m: m.output_layer.weight, none, True)))  # (N, P_out) at eval
# --8<-- [end:jacobian]


# --8<-- [start:tracker]
def cos_halves(J):
    """Cosine similarity between the mean sensitivities of the left and the right half of the domain."""
    g_left, g_right = J[: J.shape[0] // 2].mean(0), J[J.shape[0] // 2 :].mean(0)
    return jnp.dot(g_left, g_right) / (jnp.linalg.norm(g_left) * jnp.linalg.norm(g_right) + 1e-12)


crux = jno.core([pde.mse, jno.np.function(cos_halves, [J]).tracker(100)])  # the tracker is logged, not minimised
crux.solve(5000, log=100)
# --8<-- [end:tracker]

u_h, u_ref = crux.eval([u, u_exact])
rel_l2 = float(jnp.linalg.norm(u_h - u_ref) / jnp.linalg.norm(u_ref))
print(f"Relative L² error: {rel_l2:.3e}")
assert rel_l2 < 1e-1, f"solution error too large: {rel_l2:.3e}"

# --8<-- [start:ntk]
[J_out] = crux.eval([J])
cos_sim = float(cos_halves(J_out))
print(f"cos_sim (left vs right halves) = {cos_sim:.4f}")
assert -1.0 <= cos_sim <= 1.0

# The neural tangent kernel K = J Jᵀ from the full Jacobian (all parameters).
[J_full] = crux.eval([u.grad(u_net.mask(None))])  # (N, P_total)
eigs = jnp.maximum(jnp.sort(jnp.linalg.eigvalsh(J_full @ J_full.T))[::-1], 0.0)  # clip rounding noise
eff_rank = float(jnp.sum(eigs) ** 2 / (jnp.sum(eigs**2) + 1e-12))  # participation ratio
cond = float(eigs[0] / (eigs[-1] + 1e-12))
print(
    f"NTK {J_full.shape[0]}×{J_full.shape[0]}: λ_max = {eigs[0]:.4f}, λ_min = {eigs[-1]:.4f}, eff. rank = {eff_rank:.2f}, cond = {cond:.1f}"
)

# --8<-- [end:ntk]

# --8<-- [start:scale]
# Scale conflict, the twin: the terms of ONE residual on a thin domain (Lx = 1, Ly = 1/20) differ by (Lx/Ly)².
Lx, Ly, U = 1.0, 0.05, 3.0
ad = jno.shape.rect(0.0, 0.0, Lx, Ly, size=0.1).domain()
ax, ay, _ = ad.variable("interior", split=True)
ax, ay = ax.unit("m").scale(Lx), ay.unit("m").scale(Ly)  # characteristic lengths
au = jno.nn(foundax.mlp(in_features=2, hidden_dims=8, num_layers=2, key=jax.random.PRNGKey(1)))(ax, ay)
au = au.unit("K").scale(U).scalar.bind(x=ax, y=ay)  # and a characteristic temperature
aniso = au.xx + au.yy

assert not jno.units.check(aniso).warnings  # both terms are K·m⁻²
terms = jno.units.nondimensionalize(aniso).residuals[0].terms
scale_sep = terms[1].pi / terms[0].pi
print(f"scale separation = {scale_sep:.0f}×   (= (Lx/Ly)² = {(Lx / Ly) ** 2:.0f})")
assert abs(scale_sep - (Lx / Ly) ** 2) < 1e-6

transformed, rescaler = jno.units.rescale(aniso)  # the residual in O(1) form, and the map back to physical units
assert rescaler.field_scale == U
assert float(rescaler.to_physical(1.0)) == U
# --8<-- [end:scale]
# --8<-- [end:code]

# ---- data for the figures (tools/tutorial_figures/gradient_conflict.py), only when asked ----
if out := os.environ.get("JNO_FIGURE_DATA"):
    log = crux.training_logs[-1]
    xs, us = (np.asarray(v).ravel() for v in crux.eval([x, u]))
    np.savez_compressed(
        Path(out) / "gradient_conflict.npz",
        x=xs,
        u=us,
        u_exact=np.asarray(u_ref).ravel(),
        eigs=np.asarray(eigs),
        cos_track=np.asarray(log["track_stats"]).ravel(),
        cos_epochs=np.asarray(log["epoch"]),
        cos_sim=cos_sim,
        eff_rank=eff_rank,
        cond=cond,
        rel_l2=rel_l2,
    )
