"""DCGAN on Fashion-MNIST, trained entirely with PyRite.

Every tensor operation — the strided convolutions, the transposed convolutions,
batch norm, Adam — runs in PyRite's own CUDA kernels. numpy is used only to read
the idx files and to write PNGs.

    make pyrite && python3 examples/fashion_dcgan.py

Outputs into samples/:
    progress.png       fixed latents sampled across training (the progression)
    final_01..06.png   independent 8x8 grids from the finished generator
    final_wide.png     a 16x2 banner strip
    final_single.png   one sample at 12x, for a hero crop
    real.png           real images, for comparison
    loss.png           D and G loss curves
"""
import struct, sys, pathlib, time
_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "builds"))
sys.path.insert(0, str(_ROOT / "python"))

import numpy as np
import pyrite
from pyrite_viz import save_png, grid, plot_losses, apply_cmap

# ── knobs ─────────────────────────────────────────────────────────────────────
LATENT   = 100
BATCH    = 64
STEPS    = 20000         # ~21 epoch-equivalents at batch 64 over 60k images
SNAP_EVERY = 1000        # -> 20 rows in progress.png
FINAL_SHEETS = 6         # independent final grids, to pick a cover from
FINAL_COLS   = 8         # each sheet is FINAL_COLS x FINAL_COLS
# Fashion-MNIST is greyscale, so there is no colour for the model to learn.
# These colormap the output for display — standard practice, just say so in the
# caption. Every sheet is written both grey and colormapped.
CMAPS = ("viridis", "magma")
D_LR, G_LR = 2e-4, 2e-4  # DCGAN paper values
BETA1    = 0.5           # low momentum: your opponent keeps moving
SEED     = 7

IMG, PIXELS = 28, 784
rng = np.random.default_rng(SEED)


def load_images(path, n=60000):
    with open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        dims = struct.unpack(">" + "I" * (magic & 0xFF), f.read(4 * (magic & 0xFF)))
        raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)
    # PyRite layout is [features, batch] — batch is the innermost axis.
    return np.ascontiguousarray(raw[:n].reshape(n, -1).T.astype(np.float32) / 255.0)


def build_generator():
    """z -> 28x28.  Dense lands directly in [128*7*7, N], which is already the
    layout ConvTranspose2D wants, so no reshape is needed between them."""
    g = pyrite.Network()
    g.add(pyrite.Dense(LATENT, 128 * 7 * 7))
    g.add(pyrite.BatchNorm2D(128, 7, 7))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(128, 7, 7, 64, 4, 4, 2, 1))     # 7 -> 14
    g.add(pyrite.BatchNorm2D(64, 14, 14))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(64, 14, 14, 1, 4, 4, 2, 1))     # 14 -> 28
    g.add(pyrite.Sigmoid())                                      # pixels in [0,1]
    g.set_optimizer(pyrite.Adam(G_LR, BETA1, 0.999, 1e-8))
    return g


def build_discriminator():
    """28x28 -> 2 logits (fake, real). Two outputs lets SoftmaxCrossEntropy serve
    as the adversarial loss, so no separate BCE is needed.

    No BatchNorm on the first layer — the DCGAN paper's guidance, since
    normalising the raw input throws away absolute intensity."""
    d = pyrite.Network()
    d.add(pyrite.Conv2D(1, 28, 28, 64, 4, 4, 2, 1))              # 28 -> 14
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Conv2D(64, 14, 14, 128, 4, 4, 2, 1))            # 14 -> 7
    d.add(pyrite.BatchNorm2D(128, 7, 7))
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Flatten())
    d.add(pyrite.Dense(128 * 7 * 7, 2))
    d.set_optimizer(pyrite.Adam(D_LR, BETA1, 0.999, 1e-8))
    return d


def tiles_from(flat, n):
    """[PIXELS, k] -> list of n 28x28 arrays."""
    return [flat[:, k].reshape(IMG, IMG) for k in range(n)]


def main():
    out = _ROOT / "samples" / "fashion"
    out.mkdir(parents=True, exist_ok=True)

    print("=== PyRite DCGAN — Fashion-MNIST ===")
    print("Loading...")
    data = load_images(_ROOT / "data" / "fashion-train-images-idx3-ubyte")
    print(f"  {data.shape[1]} images, {IMG}x{IMG}")

    save_png(out / "real.png", grid(tiles_from(data[:, :32], 32), cols=8), scale=4)

    pyrite.set_device(pyrite.Device.CUDA)
    G, D = build_generator(), build_discriminator()
    d_loss = pyrite.SoftmaxCrossEntropy()
    D.set_loss(d_loss)

    # one-hot [2, BATCH]: row 0 = fake, row 1 = real
    lab = np.zeros((2, BATCH), np.float32); lab[1] = 1.0
    label_real = pyrite.Tensor(lab).to(pyrite.Device.CUDA)
    lab = np.zeros((2, BATCH), np.float32); lab[0] = 1.0
    label_fake = pyrite.Tensor(lab).to(pyrite.Device.CUDA)

    # Fixed latents, reused at every snapshot, so each column of progress.png
    # is the SAME sample maturing rather than unrelated draws. That is what
    # makes the progression readable.
    z_fixed = pyrite.Tensor(
        rng.standard_normal((LATENT, 8)).astype(np.float32)).to(pyrite.Device.CUDA)

    d_hist, g_hist, snapshots = [], [], []
    print(f"\nTraining {STEPS} steps...")
    t0 = time.time()

    for step in range(1, STEPS + 1):
        idx = rng.integers(0, data.shape[1], BATCH)
        real = pyrite.Tensor(np.ascontiguousarray(data[:, idx])).to(pyrite.Device.CUDA)

        # ── D, as two separate updates ────────────────────────────────────
        # dW is overwritten by each backward rather than accumulated, so
        # backward-backward-step would silently discard the real gradient.
        dl = D.train(real, label_real).item()
        fake = G.forward(pyrite.Tensor.randn([LATENT, BATCH]))
        dl += D.train(fake, label_fake).item()

        # ── G: push D toward calling the fake "real" ─────────────────────
        # Same label_real tensor, opposite intent — that asymmetry IS the game.
        fake = G.forward(pyrite.Tensor.randn([LATENT, BATCH]))
        gl = d_loss.forward(D.forward(fake), label_real).item()
        G.backward_from(D.backward())    # D.backward() returns dL/d(fake)
        G.step()                         # only G steps; D's layers aren't listed

        d_hist.append(dl / 2); g_hist.append(gl)

        if step % SNAP_EVERY == 0 or step == 1:
            snapshots.append(tiles_from(G.forward(z_fixed).numpy(), 8))
            el = time.time() - t0
            print(f"  step {step:5d}/{STEPS}  D {np.mean(d_hist[-SNAP_EVERY:]):.4f}  "
                  f"G {np.mean(g_hist[-SNAP_EVERY:]):.4f}  "
                  f"{el:.1f}s  ({1000*el/step:.1f} ms/step)")

    # ── outputs ──────────────────────────────────────────────────────────
    prog = grid([t for row in snapshots for t in row], cols=8)
    save_png(out / "progress.png", prog, scale=4)
    for cm in CMAPS:
        save_png(out / f"progress_{cm}.png", apply_cmap(prog, cm), scale=4)
    # Several independent draws, so there is a real choice of cover image.
    # Each uses fresh latents, so the sheets differ genuinely rather than being
    # crops of one grid.
    def write_all(stem, sheet, scale):
        save_png(out / f"{stem}.png", sheet, scale=scale)
        for cm in CMAPS:
            save_png(out / f"{stem}_{cm}.png", apply_cmap(sheet, cm), scale=scale)

    n = FINAL_COLS * FINAL_COLS
    for k in range(1, FINAL_SHEETS + 1):
        flat = G.forward(pyrite.Tensor.randn([LATENT, n])).numpy()
        write_all(f"final_{k:02d}", grid(tiles_from(flat, n), cols=FINAL_COLS), 4)

    # one wide strip, which often frames better as a banner than a square grid
    wide = G.forward(pyrite.Tensor.randn([LATENT, 32])).numpy()
    write_all("final_wide", grid(tiles_from(wide, 32), cols=16), 5)

    # a large single sample, for a hero crop
    big = G.forward(pyrite.Tensor.randn([LATENT, 1])).numpy()
    write_all("final_single", big[:, 0].reshape(IMG, IMG), 12)

    def smooth(v, k=25):
        return list(np.convolve(v, np.ones(k) / k, mode="valid"))
    lo, hi = plot_losses(out / "loss.png",
                         [("D", smooth(d_hist), (0.95, 0.35, 0.35)),
                          ("G", smooth(g_hist), (0.35, 0.80, 0.95))])

    print(f"\nWrote samples/fashion/progress.png      ({len(snapshots)} rows x 8 — training progression)")
    print(f"      samples/fashion/final_01..{FINAL_SHEETS:02d}.png  ({FINAL_COLS}x{FINAL_COLS} each, independent draws)")
    print(f"      ... each also as _{'/_'.join(CMAPS)}")
    print(f"      samples/fashion/final_wide.png     (16x2 banner crop)")
    print(f"      samples/fashion/final_single.png   (one sample, 12x upscale)")
    print(f"      samples/fashion/real.png           (real images, for comparison)")
    print(f"      samples/fashion/loss.png           (loss {lo:.3f}..{hi:.3f})")


if __name__ == "__main__":
    main()
