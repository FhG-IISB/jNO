# --8<-- [start:code]
"""A notched bar pulled to large strain: finite-strain J2 viscoplasticity, plastic heating and gradient damage,
all in ONE term list.

The model, from the equations to the code; ``fem.solve()`` gets only solver settings (a line search and a sparse
LU, below):

* **force balance** (slow loading, no inertia), in the reference configuration: ``∫ P : ∇φ = 0``;
* **multiplicative split** ``F = Fe Fp``, stored as the inverse plastic metric ``Cp⁻¹ = Fp⁻¹ Fp⁻ᵀ`` (a state that
  starts at the identity, ``.initialize``); the elastic trial is ``be = F Cp⁻¹ Fᵀ``, its logarithmic strain
  ``εe = ½ logm(be) − α_th ϑ I`` (minus the thermal strain) and the Hencky stress ``τ = K tr εe I + 2μ dev εe``;
* **return map** in log strain (Simo, CMAME 99, 1992): Voce isotropic hardening ``σy(α) = σy0 + Q(1 − e^(−bα))``
  softened by temperature, an Armstrong–Frederick back stress ``X``, and Perzyna rate dependence; the plastic
  multiplier has no closed form, so it is ``jno.np.root`` of the Perzyna residual, solved at every quadrature
  point with its implicit derivative; the step it needs is ``τ − τ.i(−1)``;
* **heat** with plastic dissipation, backward Euler on the march: ``ρc (ϑ − ϑ.i(−1))/dτ + k∇ϑ·∇q = β τ:Ḋp``;
* **gradient damage** (Peerlings et al., IJNME 39, 1996): a smoothed plastic strain ``ᾱ − ℓ²Δᾱ = α`` drives an
  irreversible damage ``D = max(D_prev, 1 − exp(−⟨ᾱ − κ0⟩/κf))``, which degrades the stress.

Everything except ``jno.np.root``, ``τ.i(−1)`` and ``.initialize`` is algebra on the trace; those three are what
the library supplies. The return map's oracle (a homogeneous cube against an independent log-strain recurrence,
Voce, Armstrong–Frederick, Perzyna on a non-uniform schedule, heating, and the gradient to σy0) is
``tests/test_fem_finite_plasticity.py``. This script checks what a bar can: every step converges (the march
refuses one that does not), plastic flow keeps volume (``det Cp⁻¹ = 1``), and the heating and the damage sit at
the notch.

Scope: rate-dependent J2 with isotropic elasticity; P2 displacement against volumetric locking (no F-bar);
no contact, no inertia.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

import jno

run_dir = jno.setup(__file__)
print(jno.info())

# ---- notation, bound once ------------------------------------------------------------------
n = jno.np
jac, grad, inner, trace, sqrt, exp, maximum = n.jacobian, n.grad, n.inner, n.trace, n.sqrt, n.exp, n.maximum
inv, det, logm, expm, einsum, root = n.inv, n.det, n.logm, n.expm, n.einsum, n.root
I = n.identity(3)  # noqa: E741
mm = lambda A, B: einsum("...ij,...jk->...ik", A, B)  # noqa: E731  -- A B
tp = lambda A: einsum("...ij->...ji", A)  # noqa: E731  -- Aᵀ
dev = lambda A: A - trace(A) / 3 * I  # noqa: E731
nrm = lambda A: sqrt(maximum(inner(A, A, 2), 0) + 1e-30)  # noqa: E731
ddot = lambda A, B: inner(A, B, 2)  # noqa: E731  -- A : B
rt = (2.0 / 3.0) ** 0.5

# ---- material (nondimensional: stresses in units of the initial yield stress) ---------------------
E, nu = 200.0, 0.3
mu, K = E / (2 * (1 + nu)), E / (3 * (1 - 2 * nu))
sy0, Q, b = 1.0, 0.6, 15.0  # Voce
c_k, g_k = 15.0, 8.0  # Armstrong–Frederick
gdot0, m = 50.0, 4.0  # Perzyna (m -> infinity: rate-independent)
omega, a_th = 0.02, 1e-3  # thermal softening, thermal expansion
rho_c, k_th, beta = 30.0, 0.05, 0.9  # heat capacity, conductivity, Taylor-Quinney fraction
ell, kappa0, kappa_f = 0.25, 0.05, 0.3  # damage length, onset, growth
v_pull, t_end, nstep = 0.6, 1.0, 21  # the free end moves 0.6 (a 20 % elongation) over the path

# ---- geometry: a bar with a groove across the top --------------------------------------------------
L, W, H, h = 3.0, 1.0, 1.0, 0.3
R, Cyl = jno.shape.box, jno.shape.cylinder
d = ((R(0, 0, 0, L, W, H) - Cyl(L / 2, -0.1, H, 0, W + 0.2, 0, 0.3)).name("bar")).sized(h).domain(tau=(0.0, t_end, nstep))
d.tag("grip0", lambda x, y, z: x < 1e-9)
d.tag("grip1", lambda x, y, z: x > L - 1e-9)
print(jno.info(d))
co = d.variable("interior", split=True)
X, tau = [co[0], co[1], co[2]], co[-1]
g0, g1 = d.variable("grip0", split=True), d.variable("grip1", split=True)
dtau = tau - tau.i(-1)  # the step being taken

# ---- unknowns and states ---------------------------------------------------------------------------------
u, phi = d.fem_symbols(value_shape=(3,), names=("u", "phi"), order=2)  # displacement
th, q = d.fem_symbols(names=("theta", "q"))  # temperature rise
ab, eta = d.fem_symbols(names=("abar", "eta"))  # smoothed plastic strain
w, qw = d.fem_symbols(names=("w", "qw"))  # det Cp⁻¹, read back as a check
cpi, _ = d.fem_symbols(value_shape=(3, 3))  # Cp⁻¹
cpi.initialize(I)
al, _ = d.fem_symbols()  # accumulated plastic strain
Xb, _ = d.fem_symbols(value_shape=(3, 3))  # back stress
D, _ = d.fem_symbols()  # damage

# ---- kinematics and the elastic trial ----------------------------------------------------------------------
F = I + jac(u, X)
Fi = inv(F)
be = mm(mm(F, cpi.i(-1)), tp(F))
eps_tr = 0.5 * logm(be) - a_th * th * I
tau_tr = K * trace(eps_tr) * I + 2 * mu * dev(eps_tr)

# ---- return map: Voce + Armstrong–Frederick + Perzyna + thermal softening -----------------------------------------
sy = lambda a: (sy0 + Q * (1 - exp(-b * a))) * (1 - omega * th)  # noqa: E731
xi = lambda g: dev(tau_tr) - Xb.i(-1) / (1 + g_k * g)  # noqa: E731
f = lambda g: nrm(xi(g)) - (2 * mu + c_k / (1 + g_k * g)) * g - rt * sy(al.i(-1) + rt * g)  # noqa: E731
dg = root(lambda g: g - gdot0 * dtau * maximum(f(g) / sy0, 0.0) ** m, x0=0.0)  # = 0 where elastic
nd = xi(dg) / nrm(xi(dg))  # flow direction
tau_s = tau_tr - 2 * mu * dg * nd  # returned Kirchhoff stress
eps_e = eps_tr - dg * nd + a_th * th * I
al_n = al.i(-1) + rt * dg

# ---- damage, never healing ------------------------------------------------------------------------------------
D_n = maximum(D.i(-1), 0.95 * (1 - exp(-maximum(ab - kappa0, 0.0) / kappa_f)))
P = (1 - D_n) * mm(tau_s, tp(Fi))  # first Piola stress, degraded

# ---- the whole problem -------------------------------------------------------------------------------------------
fem = jno.fem(
    [
        ddot(P, jac(phi, X)),  # force balance
        rho_c * (th - th.i(-1)) / dtau * q
        + k_th * inner(grad(th, X), grad(q, X), 1)
        - beta * ddot(tau_s, dg * nd) / dtau * q,  # heat + plastic heating
        ell**2 * inner(grad(ab, X), grad(eta, X), 1) + (ab - al_n) * eta,  # damage smoothing
        (w - det(cpi.i(-1))) * qw,  # det Cp⁻¹ (a check)
        cpi.evolves(mm(mm(Fi, expm(2 * eps_e)), tp(Fi))),  # state updates
        al.evolves(al_n),
        Xb.evolves((Xb.i(-1) + c_k * dg * nd) / (1 + g_k * dg)),
        D.evolves(D_n),
        *[u(*g0[:3])[i] - 0.0 for i in range(3)],  # one end clamped
        u(*g1[:3])[0] - v_pull * tau,  # the other pulled
        u(*g1[:3])[1] - 0.0,
        u(*g1[:3])[2] - 0.0,
        th(*g0[:3]) - 0.0,  # the grips stay at the reference temperature
        th(*g1[:3]) - 0.0,
    ]
)
print(jno.info(fem))
# The whole load path. Each step starts from the linearised response to its grip increment; Newton then needs a
# line search, because a full step can let far more of the bar yield than the solution does. At this size a
# sparse LU solves each Newton step faster than the default iterative solve.
traj = np.asarray(fem.solve(nonlinear=jno.solve.newton(line_search=True, direct=True), linear=jno.solve.lu()))
print(jno.info(traj, context=fem))


def block(field):
    offs = list(fem.offsets)
    i = fem.block_index(field)
    return traj[:, offs[i] : offs[i + 1]]


theta, abar, wdet = block(th), block(ab), block(w)
print(f"det Cp^-1: within {np.abs(wdet - 1).max():.1e} of 1 at every step (plastic flow keeps volume)")
print(f"temperature rise: max {theta[-1].max():.3g}, smoothed plastic strain: max {abar[-1].max():.3g}")
# where it happens: the hottest and the most strained points are at the groove (x = L/2), not at the grips
x_th = np.asarray(fem.field_points[fem.block_index(th)])[np.argmax(theta[-1]), 0]
x_ab = np.asarray(fem.field_points[fem.block_index(ab)])[np.argmax(abar[-1]), 0]
print(f"hottest point at x = {x_th:.2f}, most strained at x = {x_ab:.2f} (groove at x = {L / 2:.2f})")
assert np.abs(wdet - 1).max() < 1e-10, "plastic flow must keep volume"
assert abs(x_th - L / 2) < 0.5 and abs(x_ab - L / 2) < 0.5, "the plastic zone should form at the groove"
# --8<-- [end:code]
