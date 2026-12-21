"""Minimal PNG writing and plotting — no PIL, matplotlib or ImageMagick needed.

PNG is a signature, an IHDR chunk, zlib-compressed scanlines (each prefixed
with a filter byte) and IEND. zlib is in the standard library, so the whole
format fits in a few dozen lines.
"""
import struct, zlib
import numpy as np


def save_png(path, arr, scale=1):
    """arr is HxW (greyscale) or HxWx3 (RGB), float in [0,1] or uint8."""
    a = arr if arr.dtype == np.uint8 else (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    if scale > 1:
        a = np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)
    colour = 2 if a.ndim == 3 else 0          # 2 = truecolour, 0 = greyscale
    h, w = a.shape[0], a.shape[1]
    ch = a.shape[2] if a.ndim == 3 else 1

    # Filter type 1 (Sub): store each pixel as a delta from its left neighbour.
    # Photographic rows are locally smooth, so the deltas cluster near zero and
    # zlib does much better on them — about 25% smaller than storing raw bytes.
    # Sub is chosen over Paeth because it vectorises: Paeth needs the serial
    # left-neighbour of the RECONSTRUCTED row, which would mean a Python loop.
    px = a.reshape(h, w, ch).astype(np.int16)
    d = np.empty_like(px)
    d[:, 0, :] = px[:, 0, :]
    d[:, 1:, :] = px[:, 1:, :] - px[:, :-1, :]
    filt = (d & 0xFF).astype(np.uint8).reshape(h, w * ch)
    raw = b"".join(b"\x01" + filt[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, colour, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def grid(tiles, cols, pad=2, bg=0.15):
    """Lay out equal-sized tiles in a grid with a gutter.

    Tiles are HxW (greyscale) or HxWx3 (RGB); the sheet matches.
    """
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0].shape[0], tiles[0].shape[1]
    shape = [rows * (th + pad) + pad, cols * (tw + pad) + pad]
    if tiles[0].ndim == 3:
        shape.append(3)
    sheet = np.full(shape, bg, np.float32)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        y, x = pad + r * (th + pad), pad + c * (tw + pad)
        sheet[y:y + th, x:x + tw] = t
    return sheet


def _line(img, x0, y0, x1, y1, rgb):
    """Dense-sampled line — simpler than Bresenham and good enough for a plot."""
    n = int(max(abs(x1 - x0), abs(y1 - y0), 1))
    for i in range(n + 1):
        x = int(round(x0 + (x1 - x0) * i / n))
        y = int(round(y0 + (y1 - y0) * i / n))
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
            img[y, x] = rgb



# A 3x5 bitmap font — just enough to label axes. Beats pulling in a font
# library to draw eleven glyphs.
_FONT = {
    "0": ("111", "101", "101", "101", "111"), "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"), "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"), "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"), "7": ("111", "001", "001", "001", "001"),
    "8": ("111", "101", "111", "101", "111"), "9": ("111", "101", "111", "001", "111"),
    ".": ("000", "000", "000", "000", "010"), "k": ("100", "101", "110", "101", "101"),
    "D": ("110", "101", "101", "101", "110"), "G": ("111", "100", "101", "101", "111"),
    "-": ("000", "000", "111", "000", "000"), " ": ("000", "000", "000", "000", "000"),
}


def _text(img, s, x, y, rgb, scale=2):
    """Top-left anchored. Silently skips glyphs the font does not have."""
    h, w = img.shape[:2]
    for ch in s:
        g = _FONT.get(ch)
        if g:
            for r, row in enumerate(g):
                for c, on in enumerate(row):
                    if on == "1":
                        yy, xx = y + r * scale, x + c * scale
                        if 0 <= yy < h - scale and 0 <= xx < w - scale:
                            img[yy:yy + scale, xx:xx + scale] = rgb
        x += 4 * scale


def _fmt(v):
    a = abs(v)
    return f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 10 else f"{v:.2f}"


def plot_losses(path, series, width=900, height=380, pad=46, xmax=None):
    """series: list of (label, values, rgb). Writes a labelled RGB line chart.

    xmax is the value the right edge represents (training steps); the x axis is
    labelled 0..xmax so a curve can be read against the run, not against an
    index into a smoothed array."""
    img = np.full((height, width, 3), 0.09, np.float32)
    x0, x1 = pad + 18, width - pad // 2
    y0, y1 = pad // 2, height - pad

    allv = [v for _, vals, _ in series for v in vals]
    lo, hi = min(allv), max(allv)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    span = hi - lo

    label = (0.62, 0.62, 0.68)
    for g in range(5):                                   # gridlines + y labels
        y = int(y0 + (y1 - y0) * g / 4)
        img[y, x0:x1] = (0.22, 0.22, 0.24)
        _text(img, _fmt(hi - span * g / 4), 6, y - 5, label)
    img[y0:y1, x0] = (0.4, 0.4, 0.45)                    # axes
    img[y1, x0:x1] = (0.4, 0.4, 0.45)

    for _, vals, rgb in series:
        n = len(vals)
        if n < 2:
            continue
        pts = [(x0 + (x1 - 1 - x0) * i / (n - 1),
                y1 - (y1 - y0) * (vals[i] - lo) / span) for i in range(n)]
        for i in range(n - 1):
            _line(img, *pts[i], *pts[i + 1], rgb)

    if xmax:                                             # x axis: 0 .. xmax
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            v = xmax * frac
            txt = f"{v/1000:.0f}k" if xmax >= 10000 else _fmt(v)
            _text(img, txt, int(x0 + (x1 - x0) * frac) - 4 * len(txt), y1 + 8, label)

    for k, (name, _, rgb) in enumerate(series):          # legend
        y = y0 + 8 + k * 16
        img[y:y + 7, x1 - 70:x1 - 50] = rgb
        _text(img, name, x1 - 44, y, label)

    save_png(path, img)
    return lo, hi


# Perceptually-uniform colormaps, as a handful of anchors with linear
# interpolation between them. Close enough to the real thing by eye, and it
# avoids a matplotlib dependency.
_CMAPS = {
    "viridis": [(0.267, 0.005, 0.329), (0.231, 0.322, 0.545),
                (0.129, 0.569, 0.549), (0.369, 0.788, 0.384),
                (0.992, 0.906, 0.145)],
    "magma":   [(0.001, 0.000, 0.016), (0.318, 0.071, 0.486),
                (0.718, 0.216, 0.475), (0.988, 0.537, 0.380),
                (0.988, 0.992, 0.749)],
    "inferno": [(0.001, 0.000, 0.016), (0.341, 0.063, 0.429),
                (0.735, 0.216, 0.330), (0.976, 0.553, 0.039),
                (0.988, 1.000, 0.645)],
}


def apply_cmap(a, name="viridis"):
    """HxW float in [0,1] -> HxWx3. Unknown name passes through as greyscale."""
    anchors = _CMAPS.get(name)
    if anchors is None:
        return a
    stops = np.array(anchors, np.float32)                 # [K,3]
    k = len(stops) - 1
    t = np.clip(a, 0.0, 1.0) * k
    lo = np.clip(np.floor(t).astype(np.int32), 0, k - 1)
    f = (t - lo)[..., None]
    return stops[lo] * (1.0 - f) + stops[lo + 1] * f
