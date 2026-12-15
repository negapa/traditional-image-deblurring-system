"""Tiny Pillow-based plotting (lines, bands, bars, heatmaps, images) used because matplotlib could not
be installed offline. Output is a high-resolution PNG. Colour-blind-safe Okabe-Ito palette."""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {"inverse": "#D55E00", "wiener": "#0072B2", "tikhonov": "#009E73", "lr": "#CC79A7",
          "blurred": "#555555", "tikhonov_I": "#56B4E9", "extra": "#E69F00"}
CYCLE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
S = 3  # supersampling
_FONT = None


def _font(size):
    for p in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, int(size * S))
        except OSError:
            continue
    return ImageFont.load_default()


def _rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _ticks(lo, hi, n=5):
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    t = math.ceil(lo / step - 1e-9) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def _fmt(v):
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-2:
        return f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e")
    return f"{v:g}"


def _viridis(t):
    stops = [(0, (68, 1, 84)), (0.25, (59, 82, 139)), (0.5, (33, 145, 140)), (0.75, (94, 201, 98)), (1, (253, 231, 37))]
    t = float(np.clip(t, 0, 1))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            u = (t - a) / (b - a)
            return tuple(int(ca[i] + u * (cb[i] - ca[i])) for i in range(3))
    return stops[-1][1]


class Axes:
    def __init__(self, fig, box):
        self.fig, self.box = fig, box
        self.items, self.xscale, self.yscale = [], "linear", "linear"
        self.title = self.xlabel = self.ylabel = ""
        self.xlim = self.ylim = None
        self.legend_on = False
        self.kind = "xy"
        self.payload = None

    # --- data API ---
    def plot(self, x, y, label=None, color=None, ls="-", marker=None, lw=1.6):
        self.items.append(("line", np.asarray(x, float), np.asarray(y, float), label,
                           color or CYCLE[len([i for i in self.items if i[0] == "line"]) % len(CYCLE)], ls, marker, lw))

    def band(self, x, lo, hi, color="#999999"):
        self.items.append(("band", np.asarray(x, float), np.asarray(lo, float), np.asarray(hi, float), color))

    def point(self, x, y, label=None, color="#000000", marker="o"):
        self.items.append(("pt", float(x), float(y), label, color, marker))

    def vline(self, x, color="#888888"):
        self.items.append(("vline", float(x), color))

    def hline(self, y, color="#888888"):
        self.items.append(("hline", float(y), color))

    def set_xscale(self, s): self.xscale = s
    def set_yscale(self, s): self.yscale = s
    def set_title(self, t): self.title = t
    def set_xlabel(self, t): self.xlabel = t
    def set_ylabel(self, t): self.ylabel = t
    def set_xlim(self, a, b): self.xlim = (a, b)
    def set_ylim(self, a, b): self.ylim = (a, b)
    def legend(self): self.legend_on = True

    def imshow(self, arr, vmin=None, vmax=None, cmap="gray"):
        self.kind, self.payload = "img", (np.asarray(arr, float), vmin, vmax, cmap)

    def heatmap(self, mat, xlabels, ylabels, fmt="{:.1f}", cmap="viridis", vmin=None, vmax=None):
        self.kind, self.payload = "heat", (np.asarray(mat, float), xlabels, ylabels, fmt, cmap, vmin, vmax)

    # --- rendering ---
    def _tx(self, v, lo, hi, scale):
        if scale == "log":
            v, lo, hi = np.log10(np.maximum(v, 1e-300)), np.log10(lo), np.log10(hi)
        return (v - lo) / (hi - lo if hi > lo else 1)

    def render(self, d, img):
        x0, y0, x1, y1 = [v * S for v in self.box]
        f, fs = _font(9), _font(8)
        d.text(((x0 + x1) / 2, y0 - 6 * S), self.title, fill="black", font=f, anchor="ms")
        if self.kind == "img":
            a, vmin, vmax, _ = self.payload
            vmin = a.min() if vmin is None else vmin
            vmax = a.max() if vmax is None else vmax
            g = np.clip((a - vmin) / max(vmax - vmin, 1e-12), 0, 1)
            im = Image.fromarray((g * 255).astype(np.uint8)).resize((int(x1 - x0), int(y1 - y0)), Image.NEAREST)
            img.paste(im.convert("RGB"), (int(x0), int(y0)))
            return
        if self.kind == "heat":
            m, xl, yl, fmt, _, vmin, vmax = self.payload
            vmin = np.nanmin(m) if vmin is None else vmin
            vmax = np.nanmax(m) if vmax is None else vmax
            nr, nc = m.shape
            cw, ch = (x1 - x0) / nc, (y1 - y0) / nr
            for i in range(nr):
                for j in range(nc):
                    t = (m[i, j] - vmin) / max(vmax - vmin, 1e-12)
                    col = _viridis(t)
                    d.rectangle([x0 + j * cw, y0 + i * ch, x0 + (j + 1) * cw, y0 + (i + 1) * ch], fill=col)
                    d.text((x0 + (j + .5) * cw, y0 + (i + .5) * ch), fmt.format(m[i, j]),
                           fill="white" if t < .6 else "black", font=fs, anchor="mm")
            for j, s in enumerate(xl):
                d.text((x0 + (j + .5) * cw, y1 + 3 * S), str(s), fill="black", font=fs, anchor="mt")
            for i, s in enumerate(yl):
                d.text((x0 - 3 * S, y0 + (i + .5) * ch), str(s), fill="black", font=fs, anchor="rm")
            d.text(((x0 + x1) / 2, y1 + 16 * S), self.xlabel, fill="black", font=f, anchor="mt")
            d.text((x0 - 34 * S, (y0 + y1) / 2), self.ylabel, fill="black", font=f, anchor="mm")
            return
        xs = [i[1] for i in self.items if i[0] in ("line", "band")] + \
             [np.array([i[1]]) for i in self.items if i[0] in ("pt", "vline")]
        ys = [i[2] for i in self.items if i[0] == "line"] + [i[2] for i in self.items if i[0] == "band"] + \
             [i[3] for i in self.items if i[0] == "band"] + [np.array([i[2]]) for i in self.items if i[0] == "pt"] + \
             [np.array([i[1]]) for i in self.items if i[0] == "hline"]
        xa = np.concatenate([x[np.isfinite(x)] for x in xs]) if xs else np.array([0, 1.])
        ya = np.concatenate([y[np.isfinite(y)] for y in ys]) if ys else np.array([0, 1.])
        if self.xscale == "log":
            xa = xa[xa > 0]
        if self.yscale == "log":
            ya = ya[ya > 0]
        xlo, xhi = self.xlim or (xa.min(), xa.max())
        ylo, yhi = self.ylim or (ya.min(), ya.max())
        if self.ylim is None:
            pad = 0.05 * (yhi - ylo if yhi > ylo else 1) if self.yscale == "linear" else 0
            ylo, yhi = ylo - pad, yhi + pad
        d.rectangle([x0, y0, x1, y1], outline="#444444", width=S)
        # ticks
        def ticks(lo, hi, scale):
            if scale == "log":
                e0, e1 = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
                return [10.0 ** e for e in range(e0, e1 + 1) if lo * 0.999 <= 10.0 ** e <= hi * 1.001]
            return _ticks(lo, hi)
        for t in ticks(xlo, xhi, self.xscale):
            px = x0 + self._tx(t, xlo, xhi, self.xscale) * (x1 - x0)
            d.line([px, y1, px, y1 + 3 * S], fill="#444444", width=S)
            d.text((px, y1 + 4 * S), _fmt(t), fill="black", font=fs, anchor="mt")
            d.line([px, y0, px, y1], fill="#e6e6e6", width=1)
        for t in ticks(ylo, yhi, self.yscale):
            py = y1 - self._tx(t, ylo, yhi, self.yscale) * (y1 - y0)
            if y0 <= py <= y1:
                d.line([x0 - 3 * S, py, x0, py], fill="#444444", width=S)
                d.text((x0 - 4 * S, py), _fmt(t), fill="black", font=fs, anchor="rm")
                d.line([x0, py, x1, py], fill="#e6e6e6", width=1)
        d.text(((x0 + x1) / 2, y1 + 17 * S), self.xlabel, fill="black", font=f, anchor="mt")
        lab = Image.new("RGBA", (int(120 * S), int(14 * S)), (255, 255, 255, 0))
        ImageDraw.Draw(lab).text((60 * S, 7 * S), self.ylabel, fill="black", font=f, anchor="mm")
        lab = lab.rotate(90, expand=True)
        img.paste(lab, (int(x0 - 40 * S - 7 * S), int((y0 + y1) / 2 - 60 * S)), lab)

        def P(x, y):
            return (x0 + self._tx(x, xlo, xhi, self.xscale) * (x1 - x0),
                    y1 - self._tx(y, ylo, yhi, self.yscale) * (y1 - y0))
        legend = []
        for it in self.items:
            k = it[0]
            if k == "band":
                _, x, lo, hi, col = it
                poly = [P(a, b) for a, b in zip(x, hi)] + [P(a, b) for a, b in zip(x[::-1], lo[::-1])]
                ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
                ImageDraw.Draw(ov).polygon(poly, fill=_rgb(col) + (60,))
                img.alpha_composite(ov) if img.mode == "RGBA" else img.paste(ov, (0, 0), ov)
            elif k == "line":
                _, x, y, lab_, col, ls, mk, lw = it
                pts = [P(a, b) for a, b in zip(x, y) if np.isfinite(a) and np.isfinite(b)]
                if ls == "-":
                    d.line(pts, fill=col, width=int(lw * S), joint="curve")
                else:
                    for a, b in zip(pts[::2], pts[1::2]):
                        d.line([a, b], fill=col, width=int(lw * S))
                if mk:
                    for p in pts:
                        d.ellipse([p[0] - 2.5 * S, p[1] - 2.5 * S, p[0] + 2.5 * S, p[1] + 2.5 * S], fill=col)
                if lab_:
                    legend.append((lab_, col))
            elif k == "pt":
                _, x, y, lab_, col, mk = it
                p = P(x, y)
                d.ellipse([p[0] - 4 * S, p[1] - 4 * S, p[0] + 4 * S, p[1] + 4 * S], fill=col)
                if lab_:
                    legend.append((lab_, col))
            elif k == "vline":
                p = P(it[1], ylo)
                d.line([p[0], y0, p[0], y1], fill=it[2], width=S)
            elif k == "hline":
                p = P(xlo, it[1])
                d.line([x0, p[1], x1, p[1]], fill=it[2], width=S)
        if self.legend_on and legend:
            seen, lx, ly = set(), x0 + 6 * S, y0 + 5 * S
            for lab_, col in legend:
                if lab_ in seen:
                    continue
                seen.add(lab_)
                d.line([lx, ly + 5 * S, lx + 12 * S, ly + 5 * S], fill=col, width=int(2 * S))
                d.text((lx + 16 * S, ly + 5 * S), lab_, fill="black", font=fs, anchor="lm")
                ly += 11 * S


class Figure:
    def __init__(self, nrows=1, ncols=1, w=240, h=190, left=52, bottom=34, top=22, right=10, gap=(22, 16)):
        self.nr, self.nc = nrows, ncols
        self.cw, self.ch = w, h
        self.m = (left, top, right, bottom)
        self.gap = gap
        self.W = left + ncols * w + (ncols - 1) * (gap[0] + left - 22) + right
        self.H = top + nrows * h + (nrows - 1) * (gap[1] + bottom) + bottom
        self.axes = {}

    def ax(self, r=0, c=0):
        if (r, c) not in self.axes:
            left, top, right, bottom = self.m
            x0 = left + c * (self.cw + self.gap[0] + left - 22)
            y0 = top + r * (self.ch + self.gap[1] + bottom)
            self.axes[(r, c)] = Axes(self, (x0, y0, x0 + self.cw, y0 + self.ch))
        return self.axes[(r, c)]

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        img = Image.new("RGBA", (int(self.W * S), int(self.H * S)), "white")
        d = ImageDraw.Draw(img)
        for a in self.axes.values():
            a.render(d, img)
        img = img.convert("RGB").resize((int(self.W * 2), int(self.H * 2)), Image.LANCZOS)
        img.save(path, dpi=(300, 300))
