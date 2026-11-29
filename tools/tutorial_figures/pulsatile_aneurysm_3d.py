"""Figures of the pulsatile aneurysm tutorial, rendered with Blender: the artery wall translucent, the flow on the
mid-plane y = 0 (speed on the slice of the tetrahedral mesh, a square-root colour scale so the slow flow in the sac
shows, with in-plane streamlines traced through the P1 velocity), and the time-averaged wall shear stress on the
neck and dome as a second view. The animation is the vortex over one cardiac cycle.

The artery lies along the horizontal axis, the sac above it (Blender coordinates (z, -y, x) of the solve).

    python pulsatile_aneurysm_3d.py DATA.npz OUT_DIR [--gif]
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import style as fs
from matplotlib import cm
from mesh3d import BLENDER, _contour_tets, write_ply
from PIL import Image

STEM = "pulsatile_aneurysm_3d"
data, out, make_gif = np.load(sys.argv[1]), Path(sys.argv[2]), "--gif" in sys.argv
fs.apply()
P, TETS, FACES, VEL, WSS, T = (data[k] for k in ("points", "tets", "faces", "velocity", "wss", "t"))
TAWSS, DOME, FLOW = data["tawss"], data["dome"], data["flow"]
R, L_IN, L_OUT, R_NECK, R_SAC, X_SAC, UMEAN, PERIOD = data["geometry"]
SPEED_MAX = float(np.linalg.norm(VEL, axis=2).max())  # one scale for every frame
SPEED_TOP = float(np.ceil(SPEED_MAX / 500) * 500)  # the top of the logarithmic speed scale, mm/s
SPEED_CMAP = mpl.colors.LinearSegmentedColormap.from_list("speed", cm.GnBu(np.linspace(0.18, 1.0, 256)))
WSS_CMAP = mpl.colors.LinearSegmentedColormap.from_list("wss", cm.YlOrRd(np.linspace(0.05, 0.95, 256)))
WALL = (176, 190, 208, 34)  # translucent artery wall
INK = (26, 32, 44, 255)
SAC = np.linalg.norm(P - [X_SAC, 0, L_IN], axis=1) < R_SAC + 1e-6
blender = lambda p: np.stack([p[..., 2], -p[..., 1], p[..., 0]], -1)  # solve (x, y, z) -> render (z, -y, x)


def slice_plane():
    """The mid-plane y = 0 through the tetrahedra: vertices (on mesh edges), triangles and the edge weights."""
    s = np.where(P[:, 1] == 0, 1e-12, P[:, 1])
    keys, _ = _contour_tets(P, TETS, s)
    n = len(P)
    uniq, inv = np.unique(keys.ravel(), return_inverse=True)
    node = uniq < n
    i, j = np.divmod(uniq - n, n)
    i, j = np.where(node, uniq, i), np.where(node, uniq, j)
    w = np.where(node, 0.0, s[i] / np.where(node, 1.0, s[i] - s[j]))
    v, f = P[i] + w[:, None] * (P[j] - P[i]), inv.reshape(-1, 3)
    first, merged = np.unique(np.round(v, 9), axis=0, return_index=True, return_inverse=True)[1:]  # one vertex per position
    v, f = v[first], merged.ravel()[f]
    i, j, w = i[first], j[first], w[first]
    a, b, c = (v[f[:, m]][:, [2, 0]] for m in range(3))  # drop the degenerate and duplicate triangles of nodes on the plane
    ok = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) > 1e-12
    f = f[ok]
    f = f[np.unique(np.sort(f, 1), axis=0, return_index=True)[1]]
    return v, f, (i, j, w)


SLICE_V, SLICE_F, (SI, SJ, SW) = slice_plane()
on_slice = lambda f: f[SI] * (1 - SW)[(...,) + (None,) * (f.ndim - 1)] + f[SJ] * SW[(...,) + (None,) * (f.ndim - 1)]
SLICE_TRI = mtri.Triangulation(SLICE_V[:, 2], SLICE_V[:, 0], SLICE_F)  # plane coordinates (z, x)
# seeds of the streamlines in the mid-plane (z, x): across the artery upstream, and a grid in the neck and sac
SEEDS = np.array(
    [(1.5, x) for x in np.linspace(-1.5, 1.5, 3)]
    + [
        (z, x)
        for z in L_IN + np.linspace(-1.9, 1.9, 7)
        for x in X_SAC + np.linspace(-1.9, 1.9, 7)
        if (z - L_IN) ** 2 + (x - X_SAC) ** 2 < 2.0**2
    ]
    + [(z, x) for z in L_IN + np.linspace(-0.8, 0.8, 3) for x in np.linspace(R + 0.2, R + 0.9, 2)]
)


def streamlines(vel, length=3.0, ds=0.04):
    """In-plane (u_z, u_x) streamlines from the seeds, `length` mm each way, RK2 steps of ds mm along the flow."""
    uz, ux = (mtri.LinearTriInterpolator(SLICE_TRI, on_slice(vel)[:, c]) for c in (2, 0))

    def step(p, sign):
        v = np.stack([np.ma.filled(f(p[:, 0], p[:, 1]), np.nan) for f in (uz, ux)], 1)  # nan outside the slice
        return sign * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    lines = []
    for sign in (1, -1):
        p, line = SEEDS.copy(), [SEEDS.copy()]
        alive = np.ones(len(p), bool)
        for _ in range(int(length / ds)):
            k1 = step(p, sign)
            k2 = step(p + 0.5 * ds * k1, sign)
            q = p + ds * np.nan_to_num(k2, nan=0.0)
            ok = np.isfinite(k1).all(1) & np.isfinite(k2).all(1)
            alive &= ok
            p = np.where(alive[:, None], q, p)
            line.append(np.where(alive[:, None], p, np.nan))
        lines.append(np.stack(line, 1))
    first = lines[0]
    return [np.concatenate([b[::-1][:-1], a]) for a, b in zip(first, lines[1])]


def tube(path, r=0.03, k=6):
    """A thin closed tube along a polyline (N, 3): vertices and triangles."""
    path = path[np.isfinite(path).all(1)]
    if len(path) < 3:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    e1 = np.cross(t, [0.0, 1.0, 0.0])
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = np.cross(t, e1)
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    ring = np.cos(a)[None, :, None] * e1[:, None] + np.sin(a)[None, :, None] * e2[:, None]
    v = (path[:, None] + r * ring).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(path) - 1), np.arange(k), indexing="ij")
    i, j = i.ravel(), j.ravel()
    a0, a1, b0, b1 = i * k + j, i * k + (j + 1) % k, (i + 1) * k + j, (i + 1) * k + (j + 1) % k
    return v, np.concatenate([np.stack([a0, a1, b1], 1), np.stack([a0, b1, b0], 1)])


def merge(parts):
    """Concatenate (vertices, faces, colours) pieces."""
    v, f, c, base = [], [], [], 0
    for pv, pf, pc in parts:
        v.append(pv), f.append(pf + base), c.append(np.broadcast_to(pc, (len(pv), 4)))
        base += len(pv)
    return np.concatenate(v), np.concatenate(f), np.concatenate(c).astype(np.uint8)


def rgba(cmap, x):
    return (cmap(np.clip(x, 0, 1)) * 255).astype(np.uint8)


SIDE = (P[FACES][:, :, 2].min(1) > 1e-6) & (
    P[FACES][:, :, 2].max(1) < L_IN + L_OUT - 1e-6
)  # the faces that are not end discs
WALL_FACES = FACES[SIDE]


def flow_scene(k, folder):
    """PLYs of frame k: the flow on the mid-plane with streamlines (flat) and the translucent wall (lit)."""
    vel = VEL[k]
    colour = rgba(SPEED_CMAP, speed_norm(np.maximum(np.linalg.norm(on_slice(vel), axis=1), 1.0)))
    pieces = [(blender(SLICE_V), SLICE_F, colour)]
    lines = streamlines(vel)
    for line in lines:
        v, f = tube(blender(np.stack([line[:, 1], np.zeros(len(line)), line[:, 0]], 1) + [0.0, 0.05, 0.0]))
        if len(f):
            pieces.append((v, f, np.array(INK)))
    write_ply(folder / f"k{k:03d}__flat.ply", *merge(pieces))
    write_ply(folder / f"k{k:03d}__lit.ply", *merge([(blender(P), WALL_FACES[:, ::-1], np.array(WALL))]))


def wss_scene(folder, vmax):
    """PLY of the wall shear view: the neck and dome coloured by the time-averaged wall shear, the artery pale."""
    sac_wall = P[FACES][:, :, 0].mean(1) > R + 0.02  # the faces outside the parent cylinder: neck and dome
    colour = rgba(WSS_CMAP, TAWSS / vmax)
    pale = np.array((196, 204, 216, 255))
    parts = [(blender(P), FACES[SIDE & ~sac_wall][:, ::-1], pale), (blender(P), FACES[sac_wall][:, ::-1], colour)]
    write_ply(folder / "wss__lit.ply", *merge(parts))


def render(folder, scenes, size, cam, target, lens=55, samples=48):
    names = [str(p) for s in scenes for p in sorted(folder.glob(f"{s}__*.ply"))]
    cmd = [BLENDER, "-b", "-noaudio", "-P", str(Path(__file__).with_name(f"{STEM}_blender.py")), "--", str(folder)]
    cmd += [
        str(size[0]),
        str(size[1]),
        str(samples),
        f"cam={','.join(map(str, cam))}",
        f"target={','.join(map(str, target))}",
    ]
    cmd += [f"lens={lens}"] + names
    subprocess.run(cmd, check=True, capture_output=True)
    white = lambda p: Image.alpha_composite(Image.new("RGBA", size, "white"), Image.open(p).convert("RGBA")).convert("RGB")
    return [white(folder / f"{s}.png") for s in scenes]


# one camera for the card, the still and the animation: the sac and its neighbourhood, in render coordinates
LENS = 55
CENTRE = np.array([L_IN + 0.5, 0.0, 2.5])
CAM = CENTRE + np.array([2.0, -26.0, 1.5])
MM_PER_PX = lambda w: 36.0 / LENS * np.linalg.norm(CAM - CENTRE) / w  # the scale at the target depth
WSS_TICKS, _, VMAX_WSS = fs.colorbar_ticks(0, float(np.percentile(TAWSS[DOME], 98)))
speed_norm = mpl.colors.LogNorm(1.0, SPEED_TOP)
SPEED_TICKS = [10**e for e in range(int(np.log10(SPEED_TOP)) + 1)]
card_frame = int(np.argmax(FLOW))  # peak systole


def panel(ax, im, label, mappable, ticks, title):
    w, h = im.size
    k = MM_PER_PX(w)
    ax.imshow(im, extent=[0, w * k, 0, h * k], interpolation="lanczos")
    ax.set_xlim(0, w * k), ax.set_ylim(0, h * k)
    ax.set_axis_off()
    fs.scale_L(ax, 2, "mm")
    fs.label(ax, label)
    cb = fs.colorbar(ax, mappable, ticks)
    cb.ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.set_title(title, fontsize=mpl.rcParams["legend.fontsize"], pad=4)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    flow_scene(card_frame, tmp)
    wss_scene(tmp, VMAX_WSS)
    flow_im, wss_im = render(tmp, [f"k{card_frame:03d}", "wss"], (1600, 900), CAM, CENTRE, LENS, samples=96)
    card = Image.new("RGB", (640, 360), "white")
    card.paste(flow_im.resize((640, 360), Image.LANCZOS))
    card.quantize(colors=255).save(out / f"{STEM}_card.png", optimize=True)

    still_speed = mpl.cm.ScalarMappable(speed_norm, SPEED_CMAP)
    still_wss = mpl.cm.ScalarMappable(mpl.colors.Normalize(0, VMAX_WSS), WSS_CMAP)
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(6.4, 7.0), dpi=200, gridspec_kw=dict(hspace=0.16, left=0.03, right=0.86, top=0.99, bottom=0.04)
    )
    panel(
        a,
        flow_im,
        f"speed on the mid-plane, peak systole $t/T = {T[card_frame] / PERIOD:.2f}$",
        still_speed,
        SPEED_TICKS,
        "mm/s",
    )
    panel(b, wss_im, "wall shear stress, time-averaged over the cycle", still_wss, WSS_TICKS, "Pa")
    fig.canvas.draw()
    still = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    still.quantize(colors=255).save(out / f"{STEM}.png", optimize=True)
    print(f"[{STEM}] still and card written")

    if make_gif:
        ks = list(range(len(T)))
        for k in ks:
            flow_scene(k, tmp)
        size = (640, 360)
        ims = render(tmp, [f"k{k:03d}" for k in ks], size, CAM, CENTRE, LENS, samples=32)
        gif = fs.Gif(fps=20, dpi=100)
        fig = plt.figure(figsize=(6.4, 3.6))
        for k, im in zip(ks, ims):
            fig.clf()
            ax = fig.add_axes([0.03, 0.07, 0.85, 0.86])
            panel(ax, im, f"$t/T = {T[k] / PERIOD:.2f}$", still_speed, SPEED_TICKS, "mm/s")
            inset = fig.add_axes([0.62, 0.66, 0.2, 0.24])
            inset.plot(T / PERIOD, FLOW / 1e3, color=fs.MUTED, lw=1.0)
            inset.plot(T[k] / PERIOD, FLOW[k] / 1e3, "o", color=fs.VERMILLION, ms=4)
            inset.set_axis_off()
            inset.set_title("inflow", fontsize=7, pad=1, color=fs.INK)
            gif.add(fig)
        gif.save(out / f"{STEM}.gif", hold_last=1.0, colors=255)
        print(f"[{STEM}] gif written: {len(ks)} frames, {(out / f'{STEM}.gif').stat().st_size / 1e6:.2f} MB")
