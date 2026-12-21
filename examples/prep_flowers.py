"""Decode Oxford 102 Flowers into a cached uint8 array for the GAN.

There is no PIL/OpenCV on this box, so JPEGs go through gdk-pixbuf-thumbnailer
(which ships with the desktop stack) to produce a small PNG, and python/pngread.py
reads that back. Slow-ish per image, so the result is cached: run once.

    python3 examples/prep_flowers.py            # -> data/flowers102/flowers_64.npy

Output is (N, 3, RES, RES) uint8 — already [C, H, W], which is the layout
PyRite's Conv2D/ConvTranspose2D expect, so the GAN only has to transpose batch
to the last axis.
"""
import sys, pathlib, time
_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "python"))

import numpy as np
from pngread import read_jpeg

RES = 64
SRC = _ROOT / "data" / "flowers102" / "jpg"
DST = _ROOT / "data" / "flowers102" / f"flowers_{RES}.npy"
BOX = 96          # long side of the intermediate thumbnail


def square_center(img):
    """HxWx3 -> SxSx3, cropping the long axis around the centre."""
    h, w = img.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]


def resize_area(img, out):
    """Box-average downsample of a square image. Integer bin edges, so this is
    exact area averaging rather than point sampling — much less aliasing, which
    matters because the discriminator would otherwise learn the aliasing."""
    s = img.shape[0]
    edges = np.arange(out + 1) * s // out
    a = np.add.reduceat(img.astype(np.float32), edges[:-1], axis=0)
    a /= np.diff(edges)[:, None, None]
    a = np.add.reduceat(a, edges[:-1], axis=1)
    a /= np.diff(edges)[None, :, None]
    return a


def main():
    files = sorted(SRC.glob("*.jpg"))
    if not files:
        raise SystemExit(f"no JPEGs under {SRC}")
    print(f"=== prep Oxford 102 Flowers -> {RES}x{RES} ===")
    print(f"  {len(files)} images")

    out = np.zeros((len(files), 3, RES, RES), np.uint8)
    t0 = time.time()
    for k, f in enumerate(files):
        img = read_jpeg(f, box=BOX)
        # If the short side came back under RES the thumbnail was too small to
        # downsample from; redo it bigger rather than silently upscaling.
        if min(img.shape[:2]) < RES:
            img = read_jpeg(f, box=int(BOX * RES / min(img.shape[:2])) + 2)
        sq = resize_area(square_center(img), RES)
        out[k] = np.clip(sq, 0, 255).astype(np.uint8).transpose(2, 0, 1)   # -> [C,H,W]

        if (k + 1) % 500 == 0 or k + 1 == len(files):
            el = time.time() - t0
            print(f"  {k+1:5d}/{len(files)}  {el:6.1f}s  "
                  f"({1000*el/(k+1):.1f} ms/img, eta {el/(k+1)*(len(files)-k-1):.0f}s)",
                  flush=True)

    np.save(DST, out)
    mb = DST.stat().st_size / 1e6
    print(f"\nwrote {DST}  {out.shape} uint8  {mb:.0f} MB")
    print(f"  pixel mean {out.mean():.1f}  std {out.std():.1f}")


if __name__ == "__main__":
    main()
