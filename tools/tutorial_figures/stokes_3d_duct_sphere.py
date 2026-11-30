"""Figure of the 3-D Stokes tutorial: the flow past the sphere in a square duct.

Top: speed on the mid-plane z = H/2 with in-plane streamlines (the sphere's section is blank). Bottom: 3-D
streamlines from a 5 x 5 grid of inlet points, coloured by speed, around the sphere. Speed and streamlines
come from the nodal P2 velocity interpolated linearly between nodes (a derived quantity).

    python stokes_3d_duct_sphere.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import style as fs
from matplotlib.collections import LineCollection
from scipy.interpolate import LinearNDInterpolator

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
pts, vel = data["points"].astype(float), data["velocity"].astype(float)
L, H, CX, CY, CZ, R = data["box"]
interp = LinearNDInterpolator(pts, vel, fill_value=0.0)
CMAP = "plasma"

# ---- mid-plane z = H/2 ----
gx, gy = np.meshgrid(np.linspace(0, L, 1440), np.linspace(0, H, 480))
V = interp(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, H / 2)], -1)).reshape(*gx.shape, 3)
S = np.linalg.norm(V, axis=-1)
inside = (gx - CX) ** 2 + (gy - CY) ** 2 < R**2
ticks, vmin, vmax = fs.value_range(S[~inside], 0.0, float(S[~inside].max()))


def streamlines(seeds, ds=0.004, steps=2000):
    """RK4 streamlines of the interpolated 3-D velocity from the seeds, until the outlet or a stall."""
    lines = []
    for s in seeds:
        x, line = np.array(s, float), []
        for _ in range(steps):
            line.append(x.copy())
            k1 = interp(x[None])[0]
            if np.linalg.norm(k1) < 1e-3 or x[0] >= L - 1e-3:
                break
            h = ds / np.linalg.norm(k1)
            k2 = interp((x + 0.5 * h * k1)[None])[0]
            k3 = interp((x + 0.5 * h * k2)[None])[0]
            k4 = interp((x + h * k3)[None])[0]
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        lines.append(np.array(line))
    return lines


fig = plt.figure(figsize=(6.4, 3.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.0)
ax = fig.add_subplot(gs[0])
im = ax.imshow(
    np.ma.array(S, mask=inside), extent=(0, L, 0, H), origin="lower", cmap=CMAP, vmin=vmin, vmax=vmax, rasterized=True
)
seeds2 = [(0.0, y, H / 2) for y in np.linspace(0.04, H - 0.04, 11)]
for ln in streamlines(seeds2):
    ax.plot(ln[:, 0], ln[:, 1], color="white", lw=0.5)
ax.set_aspect("equal")
ax.set_xlim(0, L)
ax.set_ylim(0, H)
ax.set_axis_off()
fs.scale_L(ax, 0.2)
fs.colorbar(ax, im, ticks)
fs.label(ax, "$|u|$ on $z = H/2$")

# ---- 3-D streamlines, drawn in an orthographic projection (sphere in front of the lines behind it) ----
AZ, EL = np.radians(22), np.radians(24)
ca, sa, ce, se = np.cos(AZ), np.sin(AZ), np.cos(EL), np.sin(EL)


def project(p):
    """Screen (horizontal, vertical) and depth (larger = farther) of points p (..., 3)."""
    x1 = ca * p[..., 0] + sa * p[..., 1]
    y1 = -sa * p[..., 0] + ca * p[..., 1]
    return np.stack([x1, se * y1 + ce * p[..., 2]], -1), ce * y1 - se * p[..., 2]


ys = np.linspace(0.06, H - 0.06, 5)
lines = streamlines([(0.0, y, z) for y in ys for z in ys])
segs, vals, depth = [], [], []
for ln in lines:
    sp = np.linalg.norm(interp(ln), axis=1)
    xy, dp = project(ln)
    segs += list(np.stack([xy[:-1], xy[1:]], 1))
    vals += list(0.5 * (sp[:-1] + sp[1:]))
    depth += list(0.5 * (dp[:-1] + dp[1:]))
segs, vals, depth = np.array(segs), np.array(vals), np.array(depth)
centre, c_depth = project(np.array([CX, CY, CZ]))
ax3 = fig.add_subplot(gs[1])
for part, z in ((depth > c_depth, 1), (depth <= c_depth, 3)):  # the lines behind the sphere, then those in front
    lc = LineCollection(segs[part], cmap=CMAP, linewidths=0.9, zorder=z, capstyle="round")
    lc.set_array(vals[part])
    lc.set_clim(vmin, vmax)
    ax3.add_collection(lc)
# the sphere: Lambert shading on its disc
m = 160
uu, vv = np.meshgrid(np.linspace(-1, 1, m), np.linspace(-1, 1, m))
rr = uu**2 + vv**2
ww = np.sqrt(np.clip(1 - rr, 0, None))
shade = np.clip(0.35 * uu + 0.55 * vv + 0.75 * ww, 0, 1)
rgba = np.zeros((m, m, 4))
rgba[..., :3] = (0.93 - 0.45 * (1 - shade))[..., None]
rgba[..., 3] = (rr <= 1).astype(float)
ax3.imshow(
    rgba,
    extent=(centre[0] - R, centre[0] + R, centre[1] - R, centre[1] + R),
    origin="lower",
    zorder=2,
    interpolation="bilinear",
)
corners = np.array([[x, y, z] for x in (0, L) for y in (0, H) for z in (0, H)], float)
for i, pa in enumerate(corners):  # the duct's twelve edges
    for pb in corners[i + 1 :]:
        if np.count_nonzero(pa != pb) == 1:
            xy, _ = project(np.stack([pa, pb]))
            ax3.plot(xy[:, 0], xy[:, 1], color=fs.MUTED, lw=0.5, zorder=0)
allxy, _ = project(corners)
ax3.set_xlim(allxy[:, 0].min() - 0.01, allxy[:, 0].max() + 0.01)
ax3.set_ylim(allxy[:, 1].min() - 0.01, allxy[:, 1].max() + 0.01)
ax3.set_aspect("equal")
ax3.set_axis_off()
fs.save(fig, out / "stokes_3d_duct_sphere.png")

# card: the mid-plane, edge to edge
fig, ax = fs.card_axes()
ax.imshow(
    np.ma.array(S, mask=inside),
    extent=(0, L, 0, H),
    origin="lower",
    cmap=CMAP,
    vmin=vmin,
    vmax=vmax,
    aspect="auto",
    rasterized=True,
)
for ln in streamlines(seeds2):
    ax.plot(ln[:, 0], ln[:, 1], color="white", lw=0.8)
ax.set_xlim(0.0, H * 16 / 9)  # a 16:9 crop around the sphere
ax.set_ylim(0, H)
fs.save_card(fig, out / "stokes_3d_duct_sphere_card.png")
