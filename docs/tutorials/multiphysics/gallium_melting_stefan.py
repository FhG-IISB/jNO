import os
from pathlib import Path

# --8<-- [start:code]
"""Melting of gallium by conduction: a slab heated from one side, the two-phase Stefan problem in enthalpy form."""

import jax
import numpy as np
from scipy.integrate import quad
from scipy.optimize import fsolve
from scipy.special import erf, erfc

import jno

jax.config.update("jax_enable_x64", True)
run = jno.setup(__file__)
# gallium (Hannoun, Alexiades and Mai 2003, Table 1): heat capacity, latent heat, melting point; the walls' temperatures
CP, L_FUS, T_F, T_HOT, T_COLD = 381.5, 8.016e4, 302.78, 311.0, 301.3
# lengths in a unit l, time in l^2 / alpha, temperature (T - T_cold) / (T_hot - T_cold): then only two numbers remain
STE, TH_F = CP * (T_HOT - T_COLD) / L_FUS, (T_F - T_COLD) / (T_HOT - T_COLD)  # Stefan number, melting point
# enthalpy h = T + f / Ste (sensible plus latent heat): the liquid fraction f rises linearly with T across a melting range D_TH
D_TH = 0.3
TH_S, DH = TH_F - D_TH / 2, D_TH + 1 / STE  # solidus; the width of the melting range in h
L, HEIGHT, T_END, STEPS = 2.5, 0.04, 0.3, 120  # a long thin strip, so that the problem is one-dimensional
liquid = lambda e: jno.np.minimum(jno.np.maximum((e - TH_S) / DH, 0.0), 1.0)  # f(h)

mesh_size = lambda x, y, z: min(0.1, 0.01 + 0.12 * max(0.0, x - 0.6))  # fine where the front travels
d = jno.shape.rect(0, 0, L, HEIGHT, size=mesh_size).domain(time=(0.0, T_END, STEPS + 1))
x, y, t = d.variable("interior", split=True)
left, right, ci = (d.variable(s, split=True) for s in ("left", "right", "initial"))
h = d.unknown.scalar(name="h")  # the enthalpy, P1
s = h.test()

grad = lambda w: jno.np.jacobian(w, [x, y])
dot = jno.np.inner
hq = h.bind(x=x, y=y)
dT = 1 - jno.np.where((hq > TH_S) * (hq < TH_S + DH), 1.0, 0.0) / (STE * DH)  # dT/dh: 1, or small inside the range

fem = jno.fem(
    [
        h.bind(x=x, y=y, t=t).t * s + jno.lag(dT) * dot(grad(hq), grad(s)),  # h_t = div grad T, with grad T = dT/dh grad h
        h(*left) - (1 + 1 / STE),  # the hot wall: T = 1 and liquid
        h(*right) - 0.0,  # the cold wall; top and bottom are insulated
        h(*ci) - 0.0,  # solid gallium at the cold temperature
    ],
    quad_degree=8,  # the law has a kink inside a cell: integrate it finely
)
traj = np.asarray(fem.solve(nonlinear=jno.solve.newton(direct=True), linear=jno.solve.lu(backend="host")).eval())
# the liquid area of the strip: the rows of f * s sum to its integral
area = lambda state: np.asarray(fem.eval(liquid(hq) * s, state)).sum()

# the reference: the exact solution of the same model, a similarity solution in eta = x / (2 sqrt(t)), liquid | melting range | solid
T_LIQ, T_SOL = TH_F + D_TH / 2, TH_F - D_TH / 2
A_M = 1 / (1 + 1 / (STE * D_TH))  # diffusivity in the range: the latent heat acts as extra heat capacity
slope = lambda a, e: 2 / np.sqrt(np.pi) * np.exp(-(e**2) / a) / np.sqrt(a)  # d erf(e / sqrt(a)) / de
amp = lambda e: (T_LIQ - T_SOL) / (erf(e[0] / np.sqrt(A_M)) - erf(e[1] / np.sqrt(A_M)))  # T = T_LIQ + amp (erf - erf)
# the gradient of T is continuous at the two edges of the range
edges = lambda e: [
    -(1 - T_LIQ) * slope(1, e[0]) / erf(e[0]) - amp(e) * slope(A_M, e[0]),
    amp(e) * slope(A_M, e[1]) + T_SOL * slope(1, e[1]) / erfc(e[1]),
]
e_l, e_s = fsolve(edges, [0.1, 0.3])
mush = lambda e: T_LIQ + amp((e_l, e_s)) * (erf(e / np.sqrt(A_M)) - erf(e_l / np.sqrt(A_M)))
exact_T = lambda eta: np.where(
    eta < e_l, 1 - (1 - T_LIQ) * erf(eta) / erf(e_l), np.where(eta < e_s, mush(eta), T_SOL * erfc(eta) / erfc(e_s))
)
ts = np.linspace(0.0, T_END, STEPS + 1)
front = np.array([area(c) for c in traj]) / HEIGHT  # the liquid length
front_exact = 2 * np.sqrt(ts) * (e_l + quad(lambda e: (mush(e) - T_SOL) / (T_LIQ - T_SOL), e_l, e_s)[0])
late = ts >= 0.1
front_err = np.abs(front / np.where(late, front_exact, 1) - 1)[late].max()
ib = fem.block_index(h)
pts = np.asarray(fem.field_points[ib])[:, :2]
temperature = lambda e: e - np.clip((e - TH_S) / DH, 0.0, 1.0) / STE  # the same law on the node values
T_end = temperature(traj[-1][fem.blocks[ib]])
T_err = np.abs(T_end - exact_T(pts[:, 0] / (2 * np.sqrt(T_END)))).max()
print(f"{fem.dofs} DOFs, {STEPS} steps to t={T_END}; the melting range is x/(2 sqrt t) = {e_l:.4f} .. {e_s:.4f}")
print(
    f"liquid length at t={T_END}: {front[-1]:.4f} vs exact {front_exact[-1]:.4f}; worst gap for t >= 0.1: {front_err:.1%}; temperature gap {T_err:.4f}"
)
assert front_err < 0.03 and T_err < 0.03  # the front within 3 % and the temperature within 0.03 of the hot-cold difference
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    keep = np.arange(0, STEPS + 1, 2)
    T_all = temperature(traj[keep][:, fem.blocks[ib]])
    eta = pts[None, :, 0] / (2 * np.sqrt(np.maximum(ts[keep], 1e-12)))[:, None]
    np.savez_compressed(
        Path(out) / "gallium_melting_stefan.npz",
        points=pts,
        triangles=np.asarray(d.mesh.cells_dict["triangle"]),
        T=T_all.astype(np.float32),
        T_exact=np.where(ts[keep, None] > 0, exact_T(eta), 0.0).astype(np.float32),
        t=ts[keep],
        front=front[keep],
        front_exact=front_exact[keep],
        params=np.array([L, HEIGHT, STE, TH_F, D_TH]),
    )
