"""Figure of the channel tutorial: the speed |u| of the computed velocity (at the mesh vertices), and the
computed profile u_x(y) at three stations, drawn as a curve whose horizontal extent is u_x.

    python channel_flow_rate.py DATA.npz OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from scipy.spatial import cKDTree

data, out = np.load(sys.argv[1]), Path(sys.argv[2])
fs.apply()
P, vel, V, cells = data["points"], data["velocity"], data["vertices"], data["cells"]
L, H, Q, _ = data["box"]
tri = mtri.Triangulation(V[:, 0], V[:, 1], cells)
speed = np.linalg.norm(vel[cKDTree(P).query(V)[1]], axis=1)
STATIONS = [P[np.argmin(np.abs(P[:, 0] - xs)), 0] for xs in (0.3, 0.9, 1.5)]  # columns of P2 nodes
SPAN = 0.45 / np.abs(vel[:, 0]).max()  # horizontal length of one unit of u_x


def draw(ax, *, bar=True, scale=0.5, profiles=True):
    fs.field(ax, tri, speed, vmin=0.0, vmax=fs.nice(speed.max()), cmap="YlGnBu", bar=bar, scale=scale)
    if profiles:
        for xs in STATIONS:
            col = np.abs(P[:, 0] - xs) < 1e-9
            order = np.argsort(P[col, 1])
            ax.plot([xs, xs], [0, H], color=fs.INK, lw=0.4, ls=(0, (2, 2)))
            ax.plot(xs + SPAN * vel[col, 0][order], P[col, 1][order], color=fs.INK, lw=0.9)
    ax.set_xlim(0, L)
    ax.set_ylim(0, H)


fig, ax = plt.subplots(figsize=(5.4, 2.9))
draw(ax)
fs.label(ax, "speed $|u|$ and the profiles $u_x(y)$")
fs.save(fig, out / "channel_flow_rate.png")

fig, ax = fs.card_axes()
draw(ax, bar=False, scale=False)
ax.set_xlim(L / 2 - H * 8 / 9, L / 2 + H * 8 / 9)  # the full height, a 16:9 crop of the length
ax.set_aspect("auto")
fs.save_card(fig, out / "channel_flow_rate_card.png")
