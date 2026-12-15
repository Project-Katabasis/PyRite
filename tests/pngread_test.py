"""Unit tests for python/pngread.py.

Every PNG filter type is checked by building a PNG whose pixels we already know:
apply the forward filter by hand, encode, decode, and require an exact match.
Paeth and Average are the ones worth the effort — they are the filters
gdk-pixbuf actually emits, and the only ones with a serial dependency, so an
off-by-one in the left-neighbour lookup would corrupt pixels without crashing.
"""
import struct, sys, pathlib, zlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))

import numpy as np
from pngread import read_png, _paeth

TMP = pathlib.Path("/tmp/_pngread_test.png")
fails = 0


def encode(pix, ftype):
    """pix is HxWx3 uint8. Apply `ftype` to every row and write a real PNG."""
    h, w, bpp = pix.shape
    stride = w * bpp
    rows, prev = [], bytearray(stride)
    for y in range(h):
        raw = bytearray(pix[y].tobytes())
        enc = bytearray(stride)
        for i in range(stride):
            left = raw[i - bpp] if i >= bpp else 0
            ul = prev[i - bpp] if i >= bpp else 0
            if ftype == 0:   pred = 0
            elif ftype == 1: pred = left
            elif ftype == 2: pred = prev[i]
            elif ftype == 3: pred = (left + prev[i]) >> 1
            elif ftype == 4: pred = _paeth(left, prev[i], ul)
            enc[i] = (raw[i] - pred) & 0xFF
        rows.append(bytes([ftype]) + bytes(enc))
        prev = raw

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    TMP.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows), 6))
        + chunk(b"IEND", b""))


def check(name, ok, detail=""):
    global fails
    if not ok:
        fails += 1
    print(f"  {name:22s} {'OK' if ok else 'FAIL':6s} {detail}")


rng = np.random.default_rng(3)

print("per-filter exact round-trip:")
# Structured + random content: gradients exercise the predictors, noise stops a
# wrong predictor from accidentally agreeing with a smooth one.
H, W = 9, 11
pix = np.zeros((H, W, 3), np.uint8)
pix[:, :, 0] = np.linspace(0, 255, W)[None, :]
pix[:, :, 1] = np.linspace(0, 255, H)[:, None]
pix[:, :, 2] = rng.integers(0, 256, (H, W))

for ft, label in [(0, "None"), (1, "Sub"), (2, "Up"), (3, "Average"), (4, "Paeth")]:
    encode(pix, ft)
    got = read_png(TMP)
    check(f"filter {ft} ({label})", got.shape == pix.shape and np.array_equal(got, pix),
          "" if np.array_equal(got, pix) else f"{int(np.abs(got.astype(int)-pix).max())} max diff")

print("\nwraparound (filters are mod 256):")
# Values near 0 and 255 make any missing & 0xFF show up immediately.
edge = rng.choice(np.array([0, 1, 127, 128, 254, 255], np.uint8), (7, 7, 3))
allok = True
for ft in range(5):
    encode(edge, ft)
    allok &= np.array_equal(read_png(TMP), edge)
check("all filters, 0/255 edges", allok)

print("\ncolour types:")
g = rng.integers(0, 256, (5, 6, 1)).astype(np.uint8)
H2, W2 = g.shape[:2]
raw = b"".join(b"\x00" + g[y].tobytes() for y in range(H2))


def write_ct(ctype, data, w, h):
    def chunk(tag, d):
        return (struct.pack(">I", len(d)) + tag + d
                + struct.pack(">I", zlib.crc32(tag + d) & 0xFFFFFFFF))
    TMP.write_bytes(b"\x89PNG\r\n\x1a\n"
                    + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))


write_ct(0, raw, W2, H2)
out = read_png(TMP)
check("greyscale -> RGB", out.shape == (H2, W2, 3) and np.array_equal(out[:, :, 0], g[:, :, 0])
      and np.array_equal(out[:, :, 0], out[:, :, 2]), "channels replicated")

rgba = np.concatenate([pix, rng.integers(0, 256, (H, W, 1)).astype(np.uint8)], axis=2)
raw2 = b"".join(b"\x00" + rgba[y].tobytes() for y in range(H))
write_ct(6, raw2, W, H)
check("RGBA -> alpha dropped", np.array_equal(read_png(TMP), pix))

print("\nagainst our own writer:")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "python"))
from pyrite_viz import save_png
arr = rng.random((12, 15, 3)).astype(np.float32)
save_png(TMP, arr)
back = read_png(TMP).astype(np.float32) / 255.0
check("writer -> reader", float(np.abs(back - arr).max()) < 1.0 / 255 + 1e-6,
      f"max err {float(np.abs(back - arr).max()):.2e}")

print("\nreal gdk-pixbuf output:")
import subprocess
src = pathlib.Path("/home/agjr/PyRite/data/flowers102/jpg/image_00001.jpg")
if src.exists():
    subprocess.run(["gdk-pixbuf-thumbnailer", "-s", "96", str(src), str(TMP)],
                   check=True, capture_output=True)
    im = read_png(TMP)
    # A photo: all three channels must vary, and nothing may be uniform.
    ok = (im.ndim == 3 and im.shape[2] == 3 and im.std() > 10
          and all(im[:, :, c].std() > 3 for c in range(3)))
    check("decode a real photo", ok,
          f"{im.shape} mean={im.mean():.1f} std={im.std():.1f}")
else:
    check("decode a real photo", True, "SKIP (dataset not present)")

print(f"\n{fails} check(s) failed")
sys.exit(1 if fails else 0)
