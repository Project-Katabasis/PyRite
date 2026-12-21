"""Rebuild the showcase images this README uses, from a finished training run.

The images are committed (about 1.5 MB) because GitHub renders the README from
the repository — an image that is only generated after cloning shows up as a
broken link to everyone browsing the project. This script exists so they are
reproducible rather than mystery artifacts: run a DCGAN, then run this.

    python3 examples/flower_dcgan.py      # writes samples/flowers/
    python3 docs/make_images.py           # writes docs/images/

Everything is emitted at the generator's native 64px tile size — no upscaling,
since a browser can enlarge for free and stored upscaling is pure bytes.
"""
import sys, pathlib
_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "python"))

import numpy as np
from pngread import read_png
from pyrite_viz import save_png

SRC   = _ROOT / "samples" / "flowers"
DST   = _ROOT / "docs" / "images"
SCALE = 3                      # the upscale flower_dcgan.py wrote with
TILE  = (64 + 2) * SCALE       # one tile plus its gutter
PAD   = 2 * SCALE


def to_native(a):
    """Undo the run's upscale by area-averaging back to 1:1 pixels."""
    h, w = (a.shape[0] // SCALE) * SCALE, (a.shape[1] // SCALE) * SCALE
    return (a[:h, :w].astype(np.float32)
            .reshape(h // SCALE, SCALE, w // SCALE, SCALE, 3)
            .mean(axis=(1, 3)) / 255.0)


def tiles(a, rows, cols, r0=0, c0=0):
    return a[PAD + r0 * TILE: PAD + (r0 + rows) * TILE,
             PAD + c0 * TILE: PAD + (c0 + cols) * TILE]


def main():
    if not (SRC / "final" / "grid_1.png").exists():
        raise SystemExit(f"no finished run under {SRC} — run examples/flower_dcgan.py first")
    DST.mkdir(parents=True, exist_ok=True)

    grid = read_png(SRC / "final" / "grid_1.png")
    real = read_png(SRC / "0_real_data.png")
    prog = read_png(SRC / "1_progress.png")

    # 1. the 8x8 showcase
    save_png(DST / "flowers_generated.png", to_native(grid))

    # 2. real beside generated, 4x4 of each
    r, g = tiles(real, 4, 4), tiles(grid, 4, 4)
    gap = np.full((r.shape[0], 8 * SCALE, 3), 38, np.uint8)
    save_png(DST / "flowers_real_vs_generated.png",
             to_native(np.concatenate([r, gap, g], axis=1)))

    # 3. the progression, every 3rd snapshot so it fits on a screen
    n = (prog.shape[0] - PAD) // TILE
    pick = list(range(0, n, 3))[:7]
    save_png(DST / "flowers_progression.png",
             to_native(np.concatenate([tiles(prog, 1, 8, r0=i) for i in pick], axis=0)))

    total = sum(p.stat().st_size for p in DST.glob("*.png"))
    print(f"wrote {len(list(DST.glob('*.png')))} images to docs/images/  ({total/1024:.0f} KB)")
    print(f"  progression used snapshots {pick} of {n}")


if __name__ == "__main__":
    main()
