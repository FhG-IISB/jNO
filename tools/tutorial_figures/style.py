"""One look for every tutorial figure on the docs site.

    import style as fs
    fs.apply()
    fig, ax = plt.subplots(figsize=fs.SIZE["full"])
    fs.field(ax, tri, u, unit="")           # a nodal field on a triangulation: no frame, L scale, thin colour bar
    fs.save(fig, out / "poisson_2d_fem.png")

Rules (the same as the authors' paper and slide figures, at web sizes):

- No title inside an image. Short identifiers that name a panel's data (``computed``, ``t = 0.5``)
  sit top-left in small type; the page's text says what the figure shows.
- Okabe-Ito colours in a fixed order, each series also with its own marker or line style, so a
  figure still reads in grey. At most four series. Reference curves thin, dashed, ink.
- Fields have no frame and no ticks: a small L at the bottom-left gives the length scale, a thin
  colour bar exactly as tall as the field gives the values on round ticks. Signed data get a
  symmetric range and ``RdBu_r``, everything else ``viridis`` (``cividis`` where colour-blind safety
  matters most). Never ``jet``.
- Line plots are boxed, ticks inward on all sides, a dotted grid, few natural ticks, log axes in
  whole decades.
- A white ground, so a figure reads the same in the site's light and dark themes.

Pure matplotlib (PIL for GIFs, scipy optional). The font is Noto Sans when installed, else DejaVu Sans.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import font_manager

ORANGE, SKY, GREEN, VERMILLION, BLUE, PURPLE = "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7"
INK, MUTED, FAINT = "#1A202C", "#94A3B8", "#EDF2F4"
CYCLE = [ORANGE, SKY, GREEN, VERMILLION, BLUE, PURPLE]
MARKERS = ["o", "s", "^", "D", "v", "P"]
DASHES = ["-", (0, (4, 1.5)), (0, (1, 1.2)), (0, (5, 1.5, 1, 1.5)), (0, (2, 1.5)), (0, (6, 2))]
REFERENCE = dict(color=INK, lw=0.7, ls=(0, (4, 2)), marker="")  # exact / analytic / reference
CONTEXT = dict(color=MUTED, lw=0.7, marker="")  # series shown behind a highlighted one
SEQUENTIAL, DIVERGING = "viridis", "RdBu_r"

# Inches. Pages show figures at about 740 px; at DPI 200 a "full" figure is 1280 px wide, so 9 pt text
# lands near 14 px on screen.
DPI = 200
SIZE = {"full": (6.4, 2.6), "full-tall": (6.4, 3.6), "half": (3.2, 2.6), "card": (6.4, 3.6)}
CARD_DPI = 100  # gallery cards: 640 x 360 px


def font() -> str:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return "Noto Sans" if "Noto Sans" in have else "DejaVu Sans"


def apply() -> str:
    """Set rcParams. Returns the font family in use."""
    fam = font()
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    text, small = 9.0, 8.0
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [fam, "DejaVu Sans"],
            "font.weight": 300 if fam == "Noto Sans" else 400,
            "font.size": text,
            "axes.labelsize": text,
            "axes.titlesize": text,
            "xtick.labelsize": small,
            "ytick.labelsize": small,
            "legend.fontsize": small,
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "mathtext.fontset": "custom",
            "mathtext.rm": fam,
            "mathtext.it": f"{fam}:italic",
            "mathtext.bf": f"{fam}:bold",
            "mathtext.sf": fam,
            "mathtext.fallback": "stixsans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.prop_cycle": mpl.cycler(color=CYCLE),
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.top": True,
            "ytick.right": True,
            "axes.linewidth": 0.5,
            "axes.axisbelow": True,
            "axes.xmargin": 0.0,
            "axes.ymargin": 0.0,
            "axes.grid": True,
            "grid.color": INK,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "grid.linestyle": ":",
            "lines.linewidth": 1.0,
            "lines.markersize": 4.0,
            "lines.markeredgewidth": 0.0,
            "lines.solid_capstyle": "round",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "figure.figsize": SIZE["full"],
            "figure.dpi": 100,
            "figure.facecolor": "white",
            "figure.constrained_layout.use": True,
            "savefig.facecolor": "white",
            "image.cmap": SEQUENTIAL,
        }
    )
    return fam


def save(fig, path, *, dpi: int = DPI) -> Path:
    """Write a PNG on white. Runs tidy() first, so ticks are natural and the limits sit on them."""
    tidy(fig)
    path = Path(path)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path


# ---- numbers -------------------------------------------------------------------------------------
_NICE = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0)


def nice(v: float, direction: str = "up") -> float:
    """|v| rounded to a nice number (up for a maximum, down for a positive minimum); sign kept."""
    if v == 0:
        return 0.0
    s, a = np.sign(v), abs(v)
    m = 10 ** np.floor(np.log10(a))
    steps = _NICE if direction == "up" else _NICE[::-1]
    for k in steps:
        if (a / m <= k) if direction == "up" else (a / m >= k):
            return float(s * k * m)
    return float(s * (10 if direction == "up" else 1) * m)


def colorbar_ticks(vmin: float, vmax: float):
    """Round ticks with both ends on the tick grid, 3 to 6 intervals, the step that wastes the least of the
    colour range: (ticks, vmin, vmax) snapped."""
    span = vmax - vmin
    e = np.floor(np.log10(span))
    best = None
    for k in (-1, 0):
        for m in (1.0, 2.0, 2.5, 5.0):
            step = m * 10.0 ** (e + k)
            lo, hi = np.floor(vmin / step + 1e-9) * step, np.ceil(vmax / step - 1e-9) * step
            n = int(round((hi - lo) / step))
            if 3 <= n <= 6 and (best is None or hi - lo < best[1] - best[0] - 1e-12):
                best = (lo, hi, step, n)
    lo, hi, step, n = best
    return [round(lo + i * step, 12) for i in range(n + 1)], float(lo), float(hi)


def value_range(z, vmin=None, vmax=None):
    """The range a field is drawn with: symmetric for signed data, from 0 for a wide non-negative range."""
    z = np.asarray(z, float)
    if vmin is None or vmax is None:
        lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
        if lo < 0 < hi:
            v = max(-lo, hi)
            vmin, vmax = -v, v
        else:
            vmin = 0.0 if (lo >= 0 and lo < 0.4 * hi) else lo
            vmax = hi
    return colorbar_ticks(vmin, vmax)


def _fmt(v, _):
    if v == 0:
        return "0"
    a = abs(v)
    if 1e-3 <= a < 1e4:
        return f"{v:g}"
    e = int(np.floor(np.log10(a)))
    m = v / 10**e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:g}\\times10^{{{e}}}$"


def _log_limits(lo: float, hi: float):
    """Limits for a log axis: whole decades when that widens it by at most 25 % (in log space), else the
    enclosing 1-2-5 values, with the tick values that go with them."""
    a, b = np.log10(lo), np.log10(hi)
    da, db = np.floor(a + 1e-9), np.ceil(b - 1e-9)
    if (db - da) - (b - a) <= 0.25 * max(db - da, 1e-9) or db - da >= 3:
        return 10**da, 10**db, [10.0**k for k in range(int(da), int(db) + 1)]
    grid = [m * 10.0**k for k in range(int(da) - 1, int(db) + 1) for m in (1, 2, 5)]
    lo2 = max(g for g in grid if g <= lo * (1 + 1e-9))
    hi2 = min(g for g in grid if g >= hi * (1 - 1e-9))
    return lo2, hi2, [g for g in grid if lo2 <= g <= hi2]


def tidy(target):
    """Line plots: few natural ticks with the limits on them; log axes in decades, or 1-2-5 within one.
    Fields (no frame) are left alone."""
    axes = target.get_axes() if hasattr(target, "get_axes") else [target]
    for ax in axes:
        if not ax.axison or not ax.spines["left"].get_visible() or ax.get_label() == "<colorbar>":
            continue
        for axis, scale, get, set_ in (
            (ax.xaxis, ax.get_xscale(), ax.get_xlim, ax.set_xlim),
            (ax.yaxis, ax.get_yscale(), ax.get_ylim, ax.set_ylim),
        ):
            lo, hi = sorted(get())
            if scale == "log":
                lo2, hi2, ticks = _log_limits(lo, hi)
                set_(lo2, hi2)
                axis.set_major_locator(mticker.FixedLocator(ticks))
                axis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
                axis.set_minor_formatter(mticker.NullFormatter())
                axis.set_major_formatter(mticker.FuncFormatter(_fmt))
            elif isinstance(axis.get_major_locator(), mticker.AutoLocator):
                loc = mticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
                ticks = loc.tick_values(lo, hi)
                step = ticks[1] - ticks[0]
                lo2, hi2 = ticks[0], ticks[-1]
                if (hi2 - lo2) <= 1.2 * (hi - lo) + 1e-12:  # snap the window onto the outer ticks
                    set_(lo2, hi2)
                axis.set_major_locator(mticker.MultipleLocator(step))
                axis.set_major_formatter(mticker.FuncFormatter(_fmt))


# ---- series --------------------------------------------------------------------------------------
def line(ax, x, y, i: int = 0, *, label=None, markers: bool = True, **kw):
    """Series i: its colour, and its marker (measured points) or its dash (dense lines)."""
    style = dict(color=CYCLE[i], label=label)
    if markers:
        style.update(marker=MARKERS[i], markeredgecolor="white", markeredgewidth=0.5)
    else:
        style.update(ls=DASHES[i])
    style.update(kw)
    return ax.plot(x, y, **style)[0]


def legend(ax, **kw):
    """A frameless row above the panel."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    n = min(len(handles), 4)
    return ax.legend(
        handles, labels, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=n, borderaxespad=0, columnspacing=1.4, **kw
    )


def label(ax, text, *, loc: str = "upper left"):
    """A short identifier naming a panel's data (``computed``, ``t = 0.5``), top-left, small, ink."""
    x, ha = (0.0, "left") if "left" in loc else (1.0, "right")
    return ax.text(
        x, 1.02, text, transform=ax.transAxes, ha=ha, va="bottom", fontsize=mpl.rcParams["legend.fontsize"], color=INK
    )


def slope_triangle(ax, x0: float, y0: float, slope: float, *, width: float = 0.25, below: bool = True):
    """A convergence-order triangle on a log-log axis: the hypotenuse from (x0, y0) with `slope` (signed)
    over `width` decades, the order |slope| written beside the vertical leg. Place it next to its curve."""
    x1, y1 = x0 * 10**width, y0 * 10 ** (slope * width)
    lo, hi = min(y0, y1), max(y0, y1)
    # the right angle sits below the hypotenuse (below=True) or above it
    cx, cy = (x1, lo) if (below == (slope > 0)) else (x0, lo) if below else (x0, hi) if slope > 0 else (x1, hi)
    ax.plot([x0, x1, cx, x0], [y0, y1, cy, y0], color=INK, lw=0.6, solid_joinstyle="miter")
    right = cx == x1
    tx = cx * 10 ** (0.025 if right else -0.025)
    ax.text(
        tx,
        np.sqrt(lo * hi),
        f"{abs(slope):g}",
        ha="left" if right else "right",
        va="center",
        fontsize=mpl.rcParams["legend.fontsize"],
    )


# ---- fields --------------------------------------------------------------------------------------
def scale_L(ax, length=None, unit: str = "", *, gap: float = 0.03, text=None):
    """The field's only coordinates: an L hugging the bottom-left corner from outside, both legs `length`
    long (default: a round 1, 2 or 5 x 10^n of at most a quarter of the width), labelled under the leg."""
    x0, x1 = sorted(ax.get_xlim())
    y0, y1 = sorted(ax.get_ylim())
    w, h = x1 - x0, y1 - y0
    if length is None:
        e = 10.0 ** np.floor(np.log10(0.25 * w))
        length = max(m * e for m in (1, 2, 5) if m * e <= 0.25 * w)
    cx, cy = x0 - gap * w, y0 - gap * h
    kw = dict(color=INK, lw=0.8, solid_capstyle="butt", clip_on=False)
    ax.plot([cx, cx + length], [cy, cy], **kw)
    ax.plot([cx, cx], [cy, cy + length], **kw)
    ax.text(
        cx + 0.5 * length,
        cy - 0.015 * h,
        text or f"{length:g} {unit}".strip(),
        ha="center",
        va="top",
        fontsize=mpl.rcParams["legend.fontsize"],
        color=INK,
        clip_on=False,
    )
    ax.set_xlim(x0, x1)  # the L sits outside the field: it must not widen the field's limits
    ax.set_ylim(y0, y1)
    return length


def colorbar(ax, mappable, ticks, *, title=None):
    """A thin colour bar exactly as tall as the field, no outline or tick marks, italic tick labels with the
    end labels flush with its ends."""
    cax = ax.inset_axes([1.03, 0.0, 0.035, 1.0])
    cb = ax.figure.colorbar(mappable, cax=cax)
    cax.grid(False)
    cb.outline.set_visible(False)
    cb.minorticks_off()
    cb.ax.tick_params(length=0, pad=2)
    cb.set_ticks(ticks)
    big = max(abs(t) for t in ticks) or 1.0
    e = int(np.floor(np.log10(big)))
    if e <= -3 or e >= 4:  # one exponent for the whole bar, written above it
        cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 10**e:g}"))
        title = (f"{title}  " if title else "") + f"$\\times 10^{{{e}}}$"
    else:
        cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    tls = cb.ax.get_yticklabels()
    for t in tls:
        t.set_fontstyle("italic")
        t.set_color(INK)
    if tls:
        tls[0].set_verticalalignment("bottom")
        tls[-1].set_verticalalignment("top")
    if title:
        cb.ax.set_title(title, fontsize=mpl.rcParams["legend.fontsize"], pad=4)
    return cb


def field(
    ax,
    tri,
    z,
    *,
    vmin=None,
    vmax=None,
    cmap=None,
    unit: str = "",
    scale=None,
    bar: bool = True,
    contours: int = 0,
    contour_color=INK,
    edges: bool = False,
    title=None,
):
    """A nodal field on a matplotlib Triangulation: Gouraud shading, no frame, an L scale, a thin colour bar.
    Pass vmin/vmax to give compared panels one scale. edges=True draws the mesh faintly (when the mesh is
    part of the message)."""
    z = np.asarray(z, float)
    ticks, vmin, vmax = value_range(z, vmin, vmax)
    cmap = cmap or (DIVERGING if vmin < 0 < vmax else SEQUENTIAL)
    im = ax.tripcolor(tri, z, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
    if contours:
        lv = np.linspace(vmin, vmax, contours + 2)[1:-1]
        ax.tricontour(
            tri,
            z,
            levels=lv,
            colors=contour_color,
            linewidths=0.45,
            alpha=0.8,
            linestyles=["--" if v < 0 else "-" for v in lv],
        )
    if edges:
        ax.triplot(tri, color="white", lw=0.25, alpha=0.6)
    ax.set_aspect("equal")
    ax.margins(0)
    ax.set_axis_off()
    if scale is not False:
        scale_L(ax, scale, unit)
    if bar:
        colorbar(ax, im, ticks, title=title)
    return im


def grid_field(
    ax,
    data,
    extent,
    *,
    vmin=None,
    vmax=None,
    cmap=None,
    unit: str = "",
    scale=None,
    bar: bool = True,
    mask=None,
    title=None,
    interpolation="bilinear",
):
    """A field sampled on a regular grid (rows = y), drawn like field(). `mask` (True = no data) is left blank."""
    d = np.ma.array(np.asarray(data, float), mask=mask)
    ticks, vmin, vmax = value_range(d.compressed() if mask is not None else d, vmin, vmax)
    cmap = cmap or (DIVERGING if vmin < 0 < vmax else SEQUENTIAL)
    im = ax.imshow(
        d, extent=extent, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation, rasterized=True
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    if scale is not False:
        scale_L(ax, scale, unit)
    if bar:
        colorbar(ax, im, ticks, title=title)
    return im


def field_size(ncols: int, aspect: float, *, width: float = SIZE["full"][0], extra: float = 0.45):
    """Figure size for `ncols` fields side by side, height fitted to fields of height/width `aspect`."""
    panel = width / ncols * 0.82
    return (width, panel * aspect + extra)


# ---- gallery cards and animations ----------------------------------------------------------------
def card_axes():
    """A 16:9 figure whose one axes fills it edge to edge: the gallery card (640 x 360 px)."""
    fig = plt.figure(figsize=SIZE["card"], layout=None)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def save_card(fig, path) -> Path:
    path = Path(path)
    fig.savefig(path, dpi=CARD_DPI, facecolor="white")
    plt.close(fig)
    return path


class Gif:
    """Collect matplotlib frames and write one optimised GIF (a shared adaptive palette, so the colours
    do not flicker between frames).

        gif = fs.Gif(fps=12)
        for k in frames: draw(k); gif.add(fig)
        gif.save(path)
    """

    def __init__(self, fps: float = 12, dpi: int = 100):
        self.fps, self.dpi, self.frames = fps, dpi, []

    def add(self, fig):
        fig.set_dpi(self.dpi)
        fig.canvas.draw()
        self.frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    def save(self, path, *, colors: int = 255, hold_last: float = 1.0) -> Path:
        from PIL import Image

        imgs = [Image.fromarray(f) for f in self.frames]
        step = max(1, len(self.frames) // 12)  # the palette sees up to 12 frames spread over the animation
        sample = Image.fromarray(np.concatenate(self.frames[::step] + [self.frames[-1]]))
        palette = sample.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in imgs]
        ms = int(round(1000 / self.fps))
        durations = [ms] * (len(q) - 1) + [int(1000 * hold_last)]
        path = Path(path)
        q[0].save(path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True, disposal=1)
        return path
