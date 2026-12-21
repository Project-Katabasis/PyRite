"""DCGAN on Oxford 102 Flowers, trained entirely with PyRite — 64x64 RGB.

Colour is learned, not applied: the generator's last ConvTranspose2D emits three
channels and the discriminator's first Conv2D reads three. Every tensor
operation — strided convolutions, transposed convolutions, batch norm, Adam —
runs in PyRite's own CUDA kernels. numpy only shuffles batches and writes PNGs.

    python3 examples/prep_flowers.py     # once: decode the JPEGs into a cache
    make pyrite && python3 examples/flower_dcgan.py

8,189 photographs of flowers. A single object class with consistent radial
structure, which is why this trains where CIFAR-style multi-class data does not:
the generator learns one coherent thing instead of averaging ten.

Outputs into samples/:
    flowers_progress.png       fixed latents sampled across training
    flowers_sheet_*.png        8x8 sheets from mid-training (collapse insurance)
    flowers_final_01..06.png   independent 8x8 grids from the finished generator
    flowers_final_wide.png     a 16x2 banner strip
    flowers_final_single.png   one sample at 8x, for a hero crop
    flowers_real.png           real images, for comparison
    flowers_loss.png           D and G loss curves
"""
import sys, pathlib, time
_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "builds"))
sys.path.insert(0, str(_ROOT / "python"))

import numpy as np
import pyrite
from pyrite_viz import save_png, grid, plot_losses

# ── knobs ─────────────────────────────────────────────────────────────────────
RES      = 64
LATENT   = 128
BATCH    = 64
STEPS    = 60000         # ~5.4 h at 325 ms/step (~235 epochs)
SNAP_EVERY   = 3000      # -> STEPS/SNAP_EVERY rows in the progression
SHEET_EVERY  = 2500      # a full 8x8 sheet this often, so a late collapse
                         # cannot cost you every cover candidate
FINAL_SHEETS  = 6        # independent 8x8 grids
FINAL_COLS    = 8
FINAL_BANNERS = 3        # independent wide strips
FINAL_SINGLES = 12       # independent hero crops — one draw would be a lottery
FLIP     = True          # mirror every image: a flipped flower is still a flower
# D was winning the whole of the last run — its loss sat near zero while G's
# climbed from ~2 to ~3.5. A discriminator that is never wrong gives the
# generator almost no gradient to follow, so D is throttled to half G's rate.
D_LR, G_LR = 1e-4, 2e-4
BETA1    = 0.5           # low momentum: your opponent keeps moving
SEED     = 7

CH = 3
PIXELS = CH * RES * RES
CACHE = _ROOT / "data" / "flowers102" / f"flowers_{RES}.npy"
rng = np.random.default_rng(SEED)


def load():
    """-> [3*64*64, N] float32 in [0,1], laid out [C*H*W, N] as PyRite expects."""
    if not CACHE.exists():
        raise SystemExit(f"{CACHE} missing — run: python3 examples/prep_flowers.py")
    a = np.load(CACHE)                                  # (N, 3, 64, 64) uint8
    if FLIP:
        a = np.concatenate([a, a[:, :, :, ::-1]], axis=0)
    x = a.reshape(len(a), -1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x.T)


def build_generator():
    """z -> 3x64x64. Dense lands directly in [256*4*4, N], already the layout
    ConvTranspose2D wants, so no reshape is needed between them."""
    g = pyrite.Network()
    g.add(pyrite.Dense(LATENT, 256 * 4 * 4))
    g.add(pyrite.BatchNorm2D(256, 4, 4))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(256, 4, 4, 128, 4, 4, 2, 1))      # 4 -> 8
    g.add(pyrite.BatchNorm2D(128, 8, 8))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(128, 8, 8, 64, 4, 4, 2, 1))       # 8 -> 16
    g.add(pyrite.BatchNorm2D(64, 16, 16))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(64, 16, 16, 32, 4, 4, 2, 1))      # 16 -> 32
    g.add(pyrite.BatchNorm2D(32, 32, 32))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(32, 32, 32, CH, 4, 4, 2, 1))      # 32 -> 64, RGB
    g.add(pyrite.Sigmoid())
    g.set_optimizer(pyrite.Adam(G_LR, BETA1, 0.999, 1e-8))
    return g


def build_discriminator():
    """3x64x64 -> 2 logits (fake, real). No BatchNorm on the first layer, per the
    DCGAN paper: normalising the raw input throws away absolute intensity."""
    d = pyrite.Network()
    d.add(pyrite.Conv2D(CH, 64, 64, 32, 4, 4, 2, 1))               # 64 -> 32
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Conv2D(32, 32, 32, 64, 4, 4, 2, 1))               # 32 -> 16
    d.add(pyrite.BatchNorm2D(64, 16, 16))
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Conv2D(64, 16, 16, 128, 4, 4, 2, 1))              # 16 -> 8
    d.add(pyrite.BatchNorm2D(128, 8, 8))
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Conv2D(128, 8, 8, 256, 4, 4, 2, 1))               # 8 -> 4
    d.add(pyrite.BatchNorm2D(256, 4, 4))
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Flatten())
    d.add(pyrite.Dense(256 * 4 * 4, 2))
    d.set_optimizer(pyrite.Adam(D_LR, BETA1, 0.999, 1e-8))
    return d


def tiles_from(flat, n):
    """[PIXELS, k] -> list of n RESxRESx3 arrays. [C,H,W] -> [H,W,C] to display."""
    return [flat[:, k].reshape(CH, RES, RES).transpose(1, 2, 0) for k in range(n)]


def write_readme(out):
    """Written at the START of the run, so the folder explains itself even if
    you stop training early."""
    (out / "README.txt").write_text(f"""PyRite DCGAN — Oxford 102 Flowers, {RES}x{RES} RGB
================================================================

Generated by examples/flower_dcgan.py. Every image here was produced by
PyRite's own CUDA kernels — convolutions, transposed convolutions, batch
norm, Adam and the loss all run in C++/CUDA written from scratch. Python
only unpacks the dataset and writes these PNGs.

WHAT TO LOOK AT
---------------
0_real_data.png      Real flowers from the dataset. This is the target --
                     compare anything generated against this.

1_progress.png       The training story in one image. Each ROW is a later
                     point in training (top = untrained noise). Each COLUMN
                     is one fixed latent vector, so reading DOWN a column
                     shows the same sample sharpening over time.

2_loss.png           Red = discriminator, cyan = generator.
                     Healthy: both oscillate and neither flatlines.
                     Bad: D pinned near 0 while G climbs away -- D won.

final/               Samples from the finished generator.
  grid_1..{FINAL_SHEETS}.png        {FINAL_COLS}x{FINAL_COLS} samples, each an independent draw
  banner_1..{FINAL_BANNERS}.png      16x2 strips, good as a wide header image
  single_01..{FINAL_SINGLES}.png    single samples at 8x, for a hero crop

                     {FINAL_SHEETS*FINAL_COLS*FINAL_COLS + FINAL_BANNERS*32 + FINAL_SINGLES} generated samples in all, so there is a real
                     choice rather than one lucky draw.

during_training/     A full {FINAL_COLS}x{FINAL_COLS} sheet every {SHEET_EVERY} steps. GANs can
                     collapse late; if final/ looks like repeated mush,
                     a sheet from here will still be good.

SETTINGS USED
-------------
resolution   {RES}x{RES} RGB          latent dim   {LATENT}
batch        {BATCH}                  steps        {STEPS}
D lr         {D_LR}             G lr         {G_LR}
adam beta1   {BETA1}                mirrored     {FLIP}
""")


def main():
    out = _ROOT / "samples" / "flowers"
    (out / "during_training").mkdir(parents=True, exist_ok=True)
    (out / "final").mkdir(parents=True, exist_ok=True)
    write_readme(out)

    print(f"=== PyRite DCGAN — Oxford 102 Flowers, {RES}x{RES} RGB ===")
    data = load()
    print(f"  {data.shape[1]} images{' (flipped x2)' if FLIP else ''}, {RES}x{RES}x{CH}")

    save_png(out / "0_real_data.png",
             grid(tiles_from(data[:, rng.integers(0, data.shape[1], 32)], 32), cols=8),
             scale=3)

    pyrite.set_device(pyrite.Device.CUDA)
    G, D = build_generator(), build_discriminator()
    d_loss = pyrite.SoftmaxCrossEntropy()
    D.set_loss(d_loss)

    # one-hot [2, BATCH]: row 0 = fake, row 1 = real
    lab = np.zeros((2, BATCH), np.float32); lab[1] = 1.0
    label_real = pyrite.Tensor(lab).to(pyrite.Device.CUDA)
    lab = np.zeros((2, BATCH), np.float32); lab[0] = 1.0
    label_fake = pyrite.Tensor(lab).to(pyrite.Device.CUDA)

    # Fixed latents, reused at every snapshot, so each column of the progression
    # is the SAME sample maturing rather than unrelated draws.
    z_fixed = pyrite.Tensor.randn([LATENT, 8])

    d_hist, g_hist, snapshots = [], [], []
    print(f"\nTraining {STEPS} steps...")
    t0 = time.time()

    # Ctrl-C stops training but still writes every output below, so a run you
    # cut short at 40 minutes is still a usable set of images.
    try:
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

        if step % SHEET_EVERY == 0:
            # A cover candidate from mid-training. GANs can collapse late, and
            # when they do the final sheets are worthless — these are not.
            flat = G.forward(pyrite.Tensor.randn([LATENT, 64])).numpy()
            save_png(out / "during_training" / f"step_{step:05d}.png",
                     grid(tiles_from(flat, 64), cols=8), scale=3)

        if step % SNAP_EVERY == 0 or step == 1:
            snapshots.append(tiles_from(G.forward(z_fixed).numpy(), 8))
            el = time.time() - t0
            print(f"  step {step:5d}/{STEPS}  D {np.mean(d_hist[-SNAP_EVERY:]):.4f}  "
                  f"G {np.mean(g_hist[-SNAP_EVERY:]):.4f}  "
                  f"{el/60:.1f}min  ({1000*el/step:.0f} ms/step)", flush=True)

    except KeyboardInterrupt:
        print(f"\n  interrupted at step {step} — writing outputs anyway\n", flush=True)

    # ── outputs ──────────────────────────────────────────────────────────
    save_png(out / "1_progress.png",
             grid([t for row in snapshots for t in row], cols=8), scale=3)

    n = FINAL_COLS * FINAL_COLS
    for k in range(1, FINAL_SHEETS + 1):
        flat = G.forward(pyrite.Tensor.randn([LATENT, n])).numpy()
        save_png(out / "final" / f"grid_{k}.png",
                 grid(tiles_from(flat, n), cols=FINAL_COLS), scale=3)

    for k in range(1, FINAL_BANNERS + 1):
        wide = G.forward(pyrite.Tensor.randn([LATENT, 32])).numpy()
        save_png(out / "final" / f"banner_{k}.png",
                 grid(tiles_from(wide, 32), cols=16), scale=4)

    # Drawn in one batch so BatchNorm sees a normal-sized batch: with no running
    # statistics, a batch of 1 would normalise each image against itself.
    big = G.forward(pyrite.Tensor.randn([LATENT, FINAL_SINGLES])).numpy()
    for k, t in enumerate(tiles_from(big, FINAL_SINGLES), 1):
        save_png(out / "final" / f"single_{k:02d}.png", t, scale=8)

    def smooth(v, k=25):
        return list(np.convolve(v, np.ones(k) / k, mode="valid"))
    lo, hi = plot_losses(out / "2_loss.png",
                         [("D", smooth(d_hist), (0.95, 0.35, 0.35)),
                          ("G", smooth(g_hist), (0.35, 0.80, 0.95))],
                         xmax=len(d_hist))

    sheets = sorted((out / "during_training").glob("step_*.png"))
    print(f"""
Done. Everything is under samples/flowers/ :

  0_real_data.png          real flowers — what the model is trying to match
  1_progress.png           {len(snapshots)} rows, one per snapshot, top = start.
                           Columns are FIXED latents, so each column is the
                           same sample maturing down the page.
  2_loss.png               red = discriminator, cyan = generator ({lo:.2f}..{hi:.2f})

  final/grid_1..{FINAL_SHEETS}.png        {FINAL_COLS}x{FINAL_COLS} samples each, independent draws
  final/banner_1..{FINAL_BANNERS}.png      16x2 strips, for a wide header
  final/single_01..{FINAL_SINGLES}.png    single samples at 8x, for a hero crop
                           ({FINAL_SHEETS*FINAL_COLS*FINAL_COLS + FINAL_BANNERS*32 + FINAL_SINGLES} generated samples in total)

  during_training/         {len(sheets)} sheets saved as training went
                           — use these if the final ones collapsed

Pick a cover from final/ first; fall back to during_training/ if needed.""")

if __name__ == "__main__":
    main()
