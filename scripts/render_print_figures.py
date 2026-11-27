"""Re-render the project's figures at their printed size with Times, without touching the data logic.

Loads scripts/generate_figures.py as a module, redirects its output folders, and scales every
figure canvas to TARGET_W inches wide (aspect kept) so that the font sizes set in the script are
the sizes that appear on the printed page.

usage: .venv/Scripts/python scripts/render_print_figures.py [out_dir=figures] [target_width_in=6.6]

The resulting figures/en/*.pdf are the figures used in the manuscript.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path(__file__).resolve().parents[1] / "figures")
TARGET_W = float(sys.argv[2]) if len(sys.argv) > 2 else 6.6

spec = importlib.util.spec_from_file_location("genfig", str(Path(__file__).resolve().parent / "generate_figures.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

for sub in ("en", "png_print"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
gen.FIG_EN_DIR, gen.FIG_PNG_DIR = OUT / "en", OUT / "png_print"

# same font family as the manuscript body (Times) incl. math
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,  # embed TrueType fonts (journal requirement: fonts embedded)
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "font.size": 8.5,
})

_orig_subplots = plt.subplots


def subplots(*args, **kw):
    w, h = kw.get("figsize", plt.rcParams["figure.figsize"])
    kw["figsize"] = (TARGET_W, h * TARGET_W / w * 1.08)  # a touch taller: labels need room at this scale
    kw.setdefault("layout", "constrained")
    return _orig_subplots(*args, **kw)


plt.subplots = subplots
gen.plt.subplots = subplots

# explicit small font sizes in the script (bar annotations etc.): keep them readable at print size
_orig_set_fontsize = matplotlib.text.Text.set_fontsize


def set_fontsize(self, fontsize=None):
    try:
        if fontsize is not None and float(fontsize) < 6.5:
            fontsize = 6.5
    except (TypeError, ValueError):
        pass
    return _orig_set_fontsize(self, fontsize)


matplotlib.text.Text.set_fontsize = set_fontsize
matplotlib.text.Text.set_size = set_fontsize

# tight_layout() calls in the script conflict with constrained layout; make them no-ops
matplotlib.figure.Figure.tight_layout = lambda self, *a, **k: None
plt.tight_layout = lambda *a, **k: None

# ------------------------------------------------------------------ collision clean-up before saving
import numpy as np  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402


def _data_boxes(ax, r):
    boxes = [p.get_window_extent(r) for p in ax.patches]
    segs = []
    for ln in ax.lines:
        xy = np.asarray(ln.get_xydata(), float)
        if len(xy) and np.isfinite(xy).all():
            segs.append(ax.transData.transform(xy))
    for c in ax.collections:
        if hasattr(c, "get_segments"):
            for s in c.get_segments():
                if len(s):
                    segs.append(c.get_transform().transform(np.asarray(s, float)))
        offs = c.get_offsets() if hasattr(c, "get_offsets") else []
        if len(offs):
            segs.extend([ax.transData.transform(np.asarray(offs, float))[[i]] for i in range(len(offs))])
    for pts in segs:
        if len(pts) == 1:
            dense = pts
        else:  # sample along each segment so a legend sitting on a line is caught
            dense = np.vstack([np.linspace(a, b, 25) for a, b in zip(pts[:-1], pts[1:])])
        boxes += [Bbox.from_extents(x - 2, y - 2, x + 2, y + 2) for x, y in dense]
    boxes += [t.get_window_extent(r) for t in ax.texts if t.get_visible() and t.get_text()]
    return boxes


def _overlaps(bb, boxes):
    return any(bb.overlaps(b) for b in boxes)


def _fix_bar_labels(ax, r):
    texts = [t for t in ax.texts if t.get_ha() == "center" and t.get_va() == "bottom"]
    ext = [t.get_window_extent(r) for t in texts]
    clash = any(ext[i].overlaps(ext[j]) for i in range(len(ext)) for j in range(i + 1, len(ext)))
    if clash:
        for t in texts:
            t.set_rotation(90)
            t.set_fontsize(6.5)
            t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))


def _fix_legend(ax, fig):
    leg = ax.get_legend()
    if leg is None or ax.images:
        return
    r = fig.canvas.get_renderer()
    if not _overlaps(leg.get_window_extent(r), _data_boxes(ax, r)):
        return
    handles, labels = ax.get_legend_handles_labels()
    kw = dict(frameon=True, framealpha=0.92, fontsize=7.0)
    axbox = ax.get_window_extent(r)

    def place(loc, ncol):
        nonlocal leg
        leg.remove()
        leg = ax.legend(handles, labels, loc=loc, ncol=ncol, **kw)
        leg.set_in_layout(False)  # never let a legend squeeze the axes
        fig.canvas.draw()
        return leg.get_window_extent(r)

    for loc in ("best", "upper right", "upper left", "lower right", "lower left", "center right", "upper center"):
        if not _overlaps(place(loc, 1), _data_boxes(ax, r)):
            return
    # nothing free inside the axes: open headroom at the top and park the legend there,
    # with as many columns as fit inside the axes width
    lo, hi = ax.get_ylim()
    ticks = [t for t in ax.get_yticks() if lo - 1e-9 <= t <= hi + 1e-9]
    for ncol in range(min(3, len(labels)), 0, -1):
        if place("upper center", ncol).width <= axbox.width * 0.98:
            break
    for _ in range(14):
        fig.canvas.draw()
        if not _overlaps(leg.get_window_extent(r), _data_boxes(ax, r)):
            break
        lo2, hi2 = ax.get_ylim()
        ax.set_ylim(lo2, hi2 + 0.08 * (hi - lo))
    ax.set_yticks(ticks)  # no tick labels above the meaningful range


def _fix_titles(fig):
    """Shrink panel titles that run into a neighbouring panel's title or axis labels."""
    for _ in range(12):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        items = []
        for ax in fig.axes:
            for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label):
                if t.get_text():
                    items.append((ax, t, t.get_window_extent(r)))
        changed = False
        for ax, t, bb in items:
            if t not in (ax.title, ax._left_title, ax._right_title):
                continue
            if any(ot is not t and bb.overlaps(obb) for _, ot, obb in items) and t.get_fontsize() > 7.0:
                t.set_fontsize(t.get_fontsize() - 0.3)
                changed = True
        if not changed:
            return


HATCHES = ["", "////", "....", "xxxx", "\\\\\\\\", "++"]
matplotlib.rcParams["hatch.linewidth"] = 0.6


def _grayscale_safe(ax):
    """IJPHM: do not rely on colour alone. Give each bar series its own hatch pattern and a dark edge,
    then rebuild the legend so it shows the patterns."""
    from matplotlib.container import BarContainer
    bars = [c for c in ax.containers if isinstance(c, BarContainer)]
    if len(bars) < 2:
        return
    for k, cont in enumerate(bars):
        for patch in cont.patches:
            patch.set_hatch(HATCHES[k % len(HATCHES)])
            patch.set_edgecolor("#222222")
            patch.set_linewidth(0.5)
    leg = ax.get_legend()
    if leg is not None:
        loc = leg._loc
        ncol = getattr(leg, "_ncols", 1)
        fs = leg.get_texts()[0].get_fontsize() if leg.get_texts() else 7.0
        h, l = ax.get_legend_handles_labels()
        leg.remove()
        ax.legend(h, l, loc=loc, ncol=ncol, frameon=True, framealpha=0.92, fontsize=fs)


_orig_save_both = gen.save_both


def save_both(fig, stem, lang):
    for ax in fig.axes:
        _grayscale_safe(ax)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        _fix_bar_labels(ax, r)
    fig.canvas.draw()
    for ax in fig.axes:
        _fix_legend(ax, fig)
    _fix_titles(fig)
    _orig_save_both(fig, stem, lang)


gen.save_both = save_both

gen.main()
