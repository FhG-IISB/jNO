"""Figure of the Poisson FDM tutorial: the grid solution as a surface over the unit square.

The nodal values are interpolated linearly on the mesh triangles onto a fine regular grid, which only
serves the surface plot's rendering; the heights are the computed values.

    python poisson_2d_fdm.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib import cm
from matplotlib.colors import LightSource, Normalize

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
p, u = data["points"], data["u"]
tri = mtri.Triangulation(p[:, 0], p[:, 1], data["triangles"])
g = np.linspace(0, 1, 181)
GX, GY = np.meshgrid(g, g)
Z = np.ma.filled(mtri.LinearTriInterpolator(tri, u)(GX, GY), 0.0)
ticks, vmin, vmax = fs.colorbar_ticks(0.0, float(u.max()))
norm = Normalize(vmin, vmax)
ls = LightSource(azdeg=300, altdeg=55)
colors = ls.shade(Z, cmap=cm.viridis, norm=norm, blend_mode="soft", vert_exag=0.5)


def surface(ax, zoom=1.0):
    ax.plot_surface(GX, GY, Z, facecolors=colors, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((1, 1, 0.55), zoom=zoom)
    ax.view_init(elev=28, azim=-58)
    ax.set_axis_off()
    ax.set_zlim(0, 1.15 * vmax)


fig = plt.figure(figsize=(3.8, 3.0), layout=None)
ax = fig.add_axes([0.0, -0.02, 0.88, 1.05], projection="3d")
surface(ax, 0.95)
ghost = fig.add_axes([0.1, 0.12, 0.8, 0.76])  # frames the colour bar next to the surface
ghost.set_axis_off()
fs.colorbar(ghost, cm.ScalarMappable(norm=norm, cmap="viridis"), ticks)
fs.label(ghost, "$u_h$")
fs.save(fig, out / "poisson_2d_fdm.png")

fig = plt.figure(figsize=fs.SIZE["card"], layout=None)
ax = fig.add_axes([0.0, -0.17, 1.0, 1.55], projection="3d")
surface(ax, 1.0)
fs.save_card(fig, out / "poisson_2d_fdm_card.png")
