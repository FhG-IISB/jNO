import os
from pathlib import Path

# --8<-- [start:code]
"""Swift-Hohenberg defect labyrinths on a periodic box: 4th-order ETDRK4, cubic dealiasing, and disclination tracking.

    u_t = r u - (1 + Delta)^2 u - u^3 .

Tiny random noise amplifies modes on the critical ring |k| = 1 (wavelength 2 pi) and saturates into fingerprint-like
labyrinthine rolls populated by +-1/2 nematic disclinations that glide and annihilate in pairs. Checks: the Lyapunov
free energy F[u] decreases monotonically, net topological charge vanishes at every instant (Poincare-Hopf on T^2),
more than two-thirds of the initial defect pairs annihilate by t = 180, and the dealiased k >= 4.5 tail is < 1e-10.
"""

import jax
import numpy as np

import jno

jax.config.update("jax_enable_x64", True)
run = jno.setup(__file__)
N_WAVES = 22
L, N = N_WAVES * 2 * np.pi, 384
R_PARAM = 0.28
T, STEPS, FRAMES = 180.0, 900, 91

d = jno.shape.rect(0.0, 0.0, L, L).domain(time=(0.0, T, STEPS + 1))
U = d.unknown(space=("fourier", "fourier"), order=(N, N), name="u")
x, y, t = d.variable("interior", split=True)
x0, y0, _ = d.variable("initial", split=True)
(xl, yl, _), (xr, yr, _) = d.variable("left", split=True), d.variable("right", split=True)
(xb, yb, _), (xt, yt, _) = d.variable("bottom", split=True), d.variable("top", split=True)

# Small band-limited random seed (std = 0.02) exciting all orientations around the critical ring |k| = 1.
rng = np.random.default_rng(42)
kx = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
ky = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
KX, KY = np.meshgrid(kx, ky, indexing="ij")
K2 = KX**2 + KY**2
K = np.sqrt(K2)
seed_hat = np.where((K > 0) & (K < 2.5), np.exp(1j * rng.uniform(0, 2 * np.pi, K.shape)), 0.0)
u0 = np.fft.irfft2(seed_hat, s=(N, N))
u0 = 0.02 * u0 / np.std(u0)

# Explicit 4th-order partials fold -(1 + Delta)^2 into ETDRK4's exact linear propagator; dealias=2 pads u^3 to 768^2.
u = U.bind(x=x, y=y, t=t, scheme=jno.sp(dealias=2))
lap = u.xx + u.yy
biharm = u.xxxx + 2 * u.xxyy + u.yyyy
ts = np.linspace(0.0, T, FRAMES)
uf = np.asarray(
    jno.spectral(
        [
            u.t + (1.0 - R_PARAM) * u + 2 * lap + biharm + u**3,
            U(x0, y0) - jax.numpy.asarray(u0.reshape(-1, 1)),
            U(xl, yl) - U(xr, yr),
            U(xb, yb) - U(xt, yt),
        ]
    ).solve(time=jno.solve.etdrk4(), save_ts=ts)
).reshape(FRAMES, N, N)

# Lyapunov free energy F[u] = int [ 1/2 ((1 + Delta) u)^2 - (r/2) u^2 + (1/4) u^4 ] dA.
dA = (L / N) ** 2
u_hat = np.fft.rfft2(uf, axes=(1, 2))
one_plus_lap = np.fft.irfft2((1.0 - K2)[None, :, :] * u_hat, s=(N, N), axes=(1, 2))
F = np.sum(0.5 * one_plus_lap**2 - 0.5 * R_PARAM * uf**2 + 0.25 * uf**4, axis=(1, 2)) * dA
F_density = F / L**2

# Nematic stripe-orientation order parameter Psi_2 = <(u_x + i u_y)^2>_sigma (sigma = 2.0 damps the 2 k_c carrier).
# Plaquette phase winding of Psi_2 / (2 pi) in {-1, 0, +1} locates +-1/2 disclination cores on the periodic 2-torus.
KF = np.hypot(*np.meshgrid(kx, kx, indexing="ij"))
gauss_full = np.exp(-0.5 * (2.0 * KF) ** 2)
h_grid = L / N


def disclinations(frame_hat):
    ux = np.fft.irfft2(1j * KX * frame_hat, s=(N, N))
    uy = np.fft.irfft2(1j * KY * frame_hat, s=(N, N))
    psi2 = np.fft.ifft2(gauss_full * np.fft.fft2((ux + 1j * uy) ** 2))
    z10 = np.roll(psi2, -1, axis=0)
    z11 = np.roll(z10, -1, axis=1)
    z01 = np.roll(psi2, -1, axis=1)
    wind = (
        np.angle(z10 * np.conj(psi2))
        + np.angle(z11 * np.conj(z10))
        + np.angle(z01 * np.conj(z11))
        + np.angle(psi2 * np.conj(z01))
    ) / (2 * np.pi)
    q2 = np.rint(wind).astype(int)
    ip, jp = np.nonzero(q2 > 0)
    im, jm = np.nonzero(q2 < 0)
    return (ip + 0.5) * h_grid, (jp + 0.5) * h_grid, (im + 0.5) * h_grid, (jm + 0.5) * h_grid, int(q2.sum())


cores = [disclinations(u_hat[m]) for m in range(FRAMES)]
n_plus = np.array([len(c[0]) for c in cores])
n_minus = np.array([len(c[2]) for c in cores])
net_q2 = np.array([c[4] for c in cores])
n_defects = n_plus + n_minus
rms_hist = np.sqrt(np.mean(uf**2, axis=(1, 2)))
amp_rms = float(np.sqrt(2 * R_PARAM / 3))
i_sat = int(np.argmax(rms_hist > 0.70 * amp_rms))

# Azimuthally averaged power spectrum at saturation onset and final annealed labyrinth.
mult = np.where((KY > 0) & (KY < N // 2), 2.0, 1.0)
dk = 2 * np.pi / L
k_bin = np.rint(K / dk).astype(int)
k_vals = np.arange(N // 2 + 1) * dk
p2d_sat = (np.abs(u_hat[i_sat]) / N**2) ** 2 * mult
p2d_end = (np.abs(u_hat[-1]) / N**2) ** 2 * mult
p_rad_sat = np.bincount(k_bin.ravel(), weights=p2d_sat.ravel(), minlength=len(k_vals))
p_rad_end = np.bincount(k_bin.ravel(), weights=p2d_end.ravel(), minlength=len(k_vals))
k_peak = float(k_vals[int(np.argmax(p_rad_end))])
tail_frac = float(np.sum(np.where(K >= 4.5, p2d_end, 0.0)) / np.sum(p2d_end))
f_roll = -(R_PARAM**2) / 6

print(
    f"Swift-Hohenberg {N}^2 (dealias=2), r={R_PARAM}, {STEPS} steps to t={T}: "
    f"F/L^2 {F_density[0]:.3e}->{F_density[-1]:.4f} (1-D roll {f_roll:.4f}), "
    f"defects {n_defects[i_sat]} (t={ts[i_sat]:.1f}) -> {n_defects[-1]} (+1/2: {n_plus[-1]}, -1/2: {n_minus[-1]}), "
    f"k_peak={k_peak:.4f}, rms(u)={rms_hist[-1]:.3f} (roll {amp_rms:.3f}), tail(k>=4.5)={tail_frac:.2e}"
)
assert np.all(np.diff(F) <= 1e-10), f"Lyapunov energy increased: max dF={np.diff(F).max():.3e}"
assert np.all(net_q2 == 0) and np.all(n_plus[i_sat:] == n_minus[i_sat:]), "Topological charge neutrality violated"
assert n_defects[-1] < 0.40 * n_defects[i_sat], f"Insufficient defect coarsening: {n_defects[i_sat]} -> {n_defects[-1]}"
assert f_roll - 1e-3 < F_density[-1] < 0.75 * f_roll
assert abs(k_peak - 1.0) <= 1.5 * dk
assert abs(rms_hist[-1] - amp_rms) / amp_rms < 0.10
assert tail_frac < 1e-10
# --8<-- [end:code]

if out := os.environ.get("JNO_FIGURE_DATA"):
    xp_all = np.concatenate([c[0] for c in cores])
    yp_all = np.concatenate([c[1] for c in cores])
    xm_all = np.concatenate([c[2] for c in cores])
    ym_all = np.concatenate([c[3] for c in cores])
    offsets_p = np.cumsum([0] + [len(c[0]) for c in cores])
    offsets_m = np.cumsum([0] + [len(c[2]) for c in cores])
    np.savez_compressed(
        Path(out) / "swift_hohenberg_spectral.npz",
        u=uf.astype(np.float32),
        t=ts,
        F_density=F_density,
        k=k_vals,
        p_rad_sat=p_rad_sat,
        p_rad_end=p_rad_end,
        n_defects=n_defects,
        i_sat=np.array(i_sat),
        xp=xp_all.astype(np.float32),
        yp=yp_all.astype(np.float32),
        xm=xm_all.astype(np.float32),
        ym=ym_all.astype(np.float32),
        offsets_p=offsets_p,
        offsets_m=offsets_m,
        params=np.array([L, R_PARAM, float(N)]),
    )
