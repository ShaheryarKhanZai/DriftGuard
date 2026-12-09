"""Convert a finished matplotlib Figure into a compact JSON spec so the UI can draw interactive charts.

Generic: it reads the artists on each Axes (lines, bars/histograms, scatter, heatmaps, images, text) and does not
depend on which drift model created the figure. Called from `_drift_core.save_fig`. Any failure returns None.
"""
import base64
import io
import math
import re

import numpy as np

MAX_LINE_POINTS = 500
MAX_SCATTER_POINTS = 600
MAX_HEATMAP_ROWS = 80
MAX_HEATMAP_COLS = 160
THUMB_PX = 96
_NUM = re.compile(r"^[\s\u2212\-+]?[\d.,eE+\u2212\-]+\s*%?$")


def _f(v, nd=5):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else round(v, nd)


def _flist(a, nd=5):
    return [_f(v, nd) for v in np.asarray(a, dtype=float).ravel()]


def _stride(n, limit):
    return np.arange(n) if n <= limit else np.unique(np.linspace(0, n - 1, limit).astype(int))


def _color(artist):
    """Best-effort hex colour of an artist (None if it cannot be determined)."""
    try:
        from matplotlib.colors import to_hex
        if hasattr(artist, "get_color"):
            return to_hex(artist.get_color())
        if hasattr(artist, "get_facecolor"):
            fc = artist.get_facecolor()
            fc = fc[0] if len(np.shape(fc)) > 1 else fc
            return to_hex(fc)
    except Exception:
        pass
    return None


def _label(artist):
    lb = artist.get_label() if hasattr(artist, "get_label") else ""
    return "" if (not lb or str(lb).startswith("_")) else str(lb)


def _ticks(ax, axis):
    """Categorical tick labels (non-numeric text) -> {tickvals, ticktext}, else None."""
    try:
        a = ax.xaxis if axis == "x" else ax.yaxis
        locs = [float(v) for v in a.get_ticklocs()]
        labs = [t.get_text() for t in a.get_ticklabels()]
        vis = [(l, t) for l, t in zip(locs, labs) if t != ""]
        if len(vis) >= 1 and any(not _NUM.match(t) for _, t in vis):
            lo, hi = sorted(ax.get_xlim() if axis == "x" else ax.get_ylim())
            vis = [(l, t) for l, t in vis if lo - 1e-9 <= l <= hi + 1e-9]
            return {"tickvals": [_f(l) for l, _ in vis], "ticktext": [t for _, t in vis]}
    except Exception:
        pass
    return None


def _thumb(arr):
    from PIL import Image
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.dtype.kind == "f" else a.astype(np.uint8)
    im = Image.fromarray(a[..., :3])
    im.thumbnail((THUMB_PX, THUMB_PX))
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _centers(lo, hi, n):
    step = (hi - lo) / max(n, 1)
    return [lo + (i + .5) * step for i in range(n)]


def _heat(ax, z, xs, ys, panel, vmin=None, vmax=None):
    z = np.ma.filled(np.ma.masked_invalid(np.ma.asarray(z, dtype=float)), np.nan)
    ri, ci = _stride(z.shape[0], MAX_HEATMAP_ROWS), _stride(z.shape[1], MAX_HEATMAP_COLS)
    z = z[np.ix_(ri, ci)]
    panel["series"].append({"type": "heatmap", "z": [[_f(v, 4) for v in row] for row in z],
                            "x": [_f(xs[i]) for i in ci], "y": [_f(ys[i]) for i in ri],
                            "zmin": _f(vmin), "zmax": _f(vmax)})


def _panel(ax):
    p = {"title": ax.get_title() or "", "xlabel": ax.get_xlabel() or "", "ylabel": ax.get_ylabel() or "",
         "series": [], "notes": [], "xscale": ax.get_xscale(), "yscale": ax.get_yscale()}
    try:
        ss = ax.get_subplotspec()
        p["row"], p["col"] = int(ss.rowspan.start), int(ss.colspan.start)
    except Exception:
        pass
    p["xreversed"], p["yreversed"] = bool(ax.xaxis_inverted()), bool(ax.yaxis_inverted())
    p["xticks"], p["yticks"] = _ticks(ax, "x"), _ticks(ax, "y")

    # bars / histograms
    for c in ax.containers:
        patches = [q for q in getattr(c, "patches", []) if q.get_width() is not None]
        if not patches:
            continue
        horiz = getattr(c, "orientation", "vertical") == "horizontal"
        if horiz:
            pos = [q.get_y() + q.get_height() / 2 for q in patches]; size = [q.get_height() for q in patches]; val = [q.get_width() for q in patches]
        else:
            pos = [q.get_x() + q.get_width() / 2 for q in patches]; size = [q.get_width() for q in patches]; val = [q.get_height() for q in patches]
        idx = _stride(len(pos), 400)
        p["series"].append({"type": "bar", "name": _label(c) or _label(patches[0]), "orientation": "h" if horiz else "v", "pos": [_f(pos[i]) for i in idx],
                            "size": [_f(size[i]) for i in idx], "value": [_f(val[i]) for i in idx], "alpha": _f(patches[0].get_alpha() or 1, 2),
                            "color": _color(patches[0])})
    # lines
    for ln in ax.lines:
        x, y = np.asarray(ln.get_xdata(), dtype=float), np.asarray(ln.get_ydata(), dtype=float)
        if len(x) == 0:
            continue
        name = _label(ln)
        if len(x) == 2 and x[0] == x[1] and ln.get_linestyle() != "None":
            p["series"].append({"type": "vline", "name": name, "x": _f(x[0])}); continue
        if len(y) == 2 and y[0] == y[1] and ln.get_linestyle() != "None" and len(x) == 2:
            p["series"].append({"type": "hline", "name": name, "y": _f(y[0])}); continue
        if len(x) < 2 and ln.get_marker() in ("None", None, ""):
            continue
        idx = _stride(len(x), MAX_LINE_POINTS)
        mode = "markers" if ln.get_linestyle() in ("None", "none", "") else "lines"
        p["series"].append({"type": "line", "mode": mode, "name": name, "x": [_f(x[i]) for i in idx], "y": [_f(y[i]) for i in idx], "color": _color(ln)})
    # collections: scatter / meshes
    for col in ax.collections:
        cname = type(col).__name__
        try:
            if cname == "QuadMesh":
                arr = np.asarray(col.get_array(), dtype=float)
                h, w = getattr(col, "_meshHeight", None), getattr(col, "_meshWidth", None)
                coords = col.get_coordinates()
                h, w = coords.shape[0] - 1, coords.shape[1] - 1
                z = arr.reshape(h, w)
                xs = (coords[0, :-1, 0] + coords[0, 1:, 0]) / 2; ys = (coords[:-1, 0, 1] + coords[1:, 0, 1]) / 2
                _heat(ax, z, xs, ys, p, *col.get_clim())
            elif cname == "PathCollection":
                off = np.asarray(col.get_offsets(), dtype=float)
                if off.ndim == 2 and len(off) > 0:
                    idx = _stride(len(off), MAX_SCATTER_POINTS)
                    p["series"].append({"type": "scatter", "name": _label(col), "color": _color(col), "x": [_f(off[i, 0]) for i in idx], "y": [_f(off[i, 1]) for i in idx]})
        except Exception:
            continue
    # images
    for im in ax.images:
        a = np.asarray(im.get_array())
        if a.ndim == 3 and a.shape[2] in (3, 4):
            p["series"].append({"type": "image", "src": _thumb(a)})
        elif a.ndim == 2:
            l, r, b, t = im.get_extent()
            ys = _centers(t, b, a.shape[0]) if im.origin == "upper" else _centers(b, t, a.shape[0])
            xs = _centers(l, r, a.shape[1])
            vmin, vmax = im.get_clim()
            _heat(ax, a, xs, ys, p, vmin, vmax)
    for t in ax.texts:
        s = t.get_text().strip()
        if s and len(p["notes"]) < 6:
            p["notes"].append(s[:160])
    return p


def figure_to_spec(fig):
    """Return {title, panels:[...]} or None. Never raises."""
    try:
        panels = []
        for ax in fig.axes:
            if ax.get_label() == "<colorbar>":
                continue
            p = _panel(ax)
            if p["series"] or (p["notes"] and p["title"]):
                panels.append(p)
        if not panels:
            return None
        st = fig._suptitle.get_text() if getattr(fig, "_suptitle", None) is not None else ""
        return {"title": st, "panels": panels}
    except Exception:
        return None
