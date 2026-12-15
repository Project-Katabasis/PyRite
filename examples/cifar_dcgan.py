"""DCGAN on CIFAR-100, trained entirely with PyRite — 32x32 RGB.

Colour is learned, not applied: the generator's last ConvTranspose2D emits three
channels, and the discriminator's first Conv2D reads three. Every tensor
operation runs in PyRite's own CUDA kernels; numpy only unpacks the dataset and
writes PNGs.

    make pyrite && python3 examples/cifar_dcgan.py

CIFAR-100 ships as pickled uint8 arrays, so no JPEG/PNG decoder is needed. The
default subset is the "flowers" superclass (orchid, poppy, rose, sunflower,
tulip) — saturated colour, roughly centred subjects, and a failure mode that
still reads as a flower rather than as a broken photo.

Outputs into samples/:
    cifar_progress.png       fixed latents sampled across training
    cifar_final_01..06.png   independent 8x8 grids from the finished generator
    cifar_final_wide.png     a 16x2 banner strip
    cifar_final_single.png   one sample at 12x, for a hero crop
    cifar_real.png           real images, for comparison
    cifar_loss.png           D and G loss curves
"""
import io, pickle, sys, tarfile, pathlib, time
_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "builds"))
sys.path.insert(0, str(_ROOT / "python"))

import numpy as np
import pyrite
from pyrite_viz import save_png, grid, plot_losses

# ── knobs ─────────────────────────────────────────────────────────────────────
# SUBSET picks what to train on:
#   a coarse superclass name  -> "flowers", "insects", "trees", "fruit_and_vegetables", ...
#   a list of fine label names -> ["sunflower", "tulip"]
#   None                       -> all 50,000 images of CIFAR-100
SUBSET   = "flowers"
FLIP     = True          # mirror every image; doubles the data, valid for flowers
LATENT   = 100
BATCH    = 64
# ~119 ms/step measured, so 12000 steps is about 24 minutes. The flowers subset
# is only ~2.5k images (5k flipped), so this is already ~150 passes over it —
# pushing much further mostly risks late mode collapse rather than helping.
STEPS    = 12000
SNAP_EVERY   = 600       # -> STEPS/SNAP_EVERY rows in the progression
SHEET_EVERY  = 2000      # a full 8x8 sheet this often, so a late collapse
                         # cannot cost you every cover candidate
FINAL_SHEETS = 6         # independent final grids, to pick a cover from
FINAL_COLS   = 8
D_LR, G_LR = 2e-4, 2e-4  # DCGAN paper values
BETA1    = 0.5           # low momentum: your opponent keeps moving
SEED     = 7

IMG, CHANNELS = 32, 3
PIXELS = CHANNELS * IMG * IMG            # 3072
rng = np.random.default_rng(SEED)

_DATA = _ROOT / "data" / "cifar100" / "cifar-100-python"


class _SafeUnpickler(pickle.Unpickler):
    """CIFAR's files are pickles, and pickle.load() can execute arbitrary code.
    These files hold nothing but numpy arrays and lists, so refuse everything
    else rather than trusting the download."""
    _OK = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
    }

    def find_class(self, module, name):
        if (module, name) in self._OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def _load(name):
    with open(_DATA / name, "rb") as f:
        return _SafeUnpickler(f, encoding="bytes").load()


def load_cifar(subset=SUBSET, flip=FLIP):
    """-> [3072, N] float32 in [0,1], laid out [C*H*W, N] as PyRite expects.

    CIFAR stores each image as 1024 red, then 1024 green, then 1024 blue, each
    row-major — which IS [C, H, W], so the bytes need no reordering at all.
    Transposing to put batch last is the only change.
    """
    meta = _load("meta")
    fine = [s.decode() for s in meta[b"fine_label_names"]]
    coarse = [s.decode() for s in meta[b"coarse_label_names"]]

    raw = _load("train")
    images = raw[b"data"]                                 # (50000, 3072) uint8
    fine_lab = np.array(raw[b"fine_labels"])
    coarse_lab = np.array(raw[b"coarse_labels"])

    if subset is None:
        keep = np.ones(len(images), bool)
        label = "all of CIFAR-100"
    elif isinstance(subset, str):
        if subset not in coarse:
            raise SystemExit(f"unknown superclass {subset!r}; options: {coarse}")
        keep = coarse_lab == coarse.index(subset)
        members = sorted({fine[i] for i in fine_lab[keep]})
        label = f"{subset} ({', '.join(members)})"
    else:
        want = [fine.index(c) for c in subset]
        keep = np.isin(fine_lab, want)
        label = ", ".join(subset)

    x = images[keep].astype(np.float32) / 255.0
    if flip:
        # Mirror across W. Reshape to [N,C,H,W] so the flip hits the right axis,
        # then flatten back — a flipped flower is still a flower, so this is a
        # free doubling of the data rather than a distortion of it.
        m = x.reshape(-1, CHANNELS, IMG, IMG)[:, :, :, ::-1]
        x = np.concatenate([x, m.reshape(-1, PIXELS)], axis=0)

    return np.ascontiguousarray(x.T), label


def build_generator():
    """z -> 3x32x32. Dense lands directly in [128*8*8, N], which is already the
    layout ConvTranspose2D wants, so no reshape is needed between them."""
    g = pyrite.Network()
    g.add(pyrite.Dense(LATENT, 128 * 8 * 8))
    g.add(pyrite.BatchNorm2D(128, 8, 8))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(128, 8, 8, 64, 4, 4, 2, 1))        # 8 -> 16
    g.add(pyrite.BatchNorm2D(64, 16, 16))
    g.add(pyrite.ReLU())
    g.add(pyrite.ConvTranspose2D(64, 16, 16, CHANNELS, 4, 4, 2, 1))  # 16 -> 32, RGB
    g.add(pyrite.Sigmoid())
    g.set_optimizer(pyrite.Adam(G_LR, BETA1, 0.999, 1e-8))
    return g


def build_discriminator():
    """3x32x32 -> 2 logits (fake, real). No BatchNorm on the first layer, per the
    DCGAN paper: normalising the raw input throws away absolute intensity."""
    d = pyrite.Network()
    d.add(pyrite.Conv2D(CHANNELS, 32, 32, 64, 4, 4, 2, 1))          # 32 -> 16
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Conv2D(64, 16, 16, 128, 4, 4, 2, 1))               # 16 -> 8
    d.add(pyrite.BatchNorm2D(128, 8, 8))
    d.add(pyrite.LeakyReLU(0.2))
    d.add(pyrite.Flatten())
    d.add(pyrite.Dense(128 * 8 * 8, 2))
    d.set_optimizer(pyrite.Adam(D_LR, BETA1, 0.999, 1e-8))
    return d


def tiles_from(flat, n):
    """[3072, k] -> list of n 32x32x3 arrays. [C,H,W] -> [H,W,C] for display."""
    return [flat[:, k].reshape(CHANNELS, IMG, IMG).transpose(1, 2, 0)
            for k in range(n)]


def main():
    out = _ROOT / "samples" / "cifar"
    out.mkdir(parents=True, exist_ok=True)

    print("=== PyRite DCGAN — CIFAR-100, 32x32 RGB ===")
    data, label = load_cifar()
    print(f"  subset: {label}")
    print(f"  {data.shape[1]} images ({'flipped x2, ' if FLIP else ''}{IMG}x{IMG}x{CHANNELS})")

    save_png(out / "cifar_real.png",
             grid(tiles_from(data[:, rng.integers(0, data.shape[1], 32)], 32), cols=8),
             scale=4)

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

        if step % SHEET_EVERY == 0:
            # A cover candidate from mid-training. GANs can collapse late, and
            # when they do the final sheets are worthless — these are not.
            flat = G.forward(pyrite.Tensor.randn([LATENT, 64])).numpy()
            save_png(out / f"cifar_sheet_{step:05d}.png",
                     grid(tiles_from(flat, 64), cols=8), scale=4)

        if step % SNAP_EVERY == 0 or step == 1:
            snapshots.append(tiles_from(G.forward(z_fixed).numpy(), 8))
            el = time.time() - t0
            print(f"  step {step:5d}/{STEPS}  D {np.mean(d_hist[-SNAP_EVERY:]):.4f}  "
                  f"G {np.mean(g_hist[-SNAP_EVERY:]):.4f}  "
                  f"{el:.1f}s  ({1000*el/step:.1f} ms/step)")

    # ── outputs ──────────────────────────────────────────────────────────
    save_png(out / "cifar_progress.png",
             grid([t for row in snapshots for t in row], cols=8), scale=4)

    n = FINAL_COLS * FINAL_COLS
    for k in range(1, FINAL_SHEETS + 1):
        flat = G.forward(pyrite.Tensor.randn([LATENT, n])).numpy()
        save_png(out / f"cifar_final_{k:02d}.png",
                 grid(tiles_from(flat, n), cols=FINAL_COLS), scale=4)

    wide = G.forward(pyrite.Tensor.randn([LATENT, 32])).numpy()
    save_png(out / "cifar_final_wide.png", grid(tiles_from(wide, 32), cols=16), scale=5)

    big = G.forward(pyrite.Tensor.randn([LATENT, 1])).numpy()
    save_png(out / "cifar_final_single.png", tiles_from(big, 1)[0], scale=12)

    def smooth(v, k=25):
        return list(np.convolve(v, np.ones(k) / k, mode="valid"))
    lo, hi = plot_losses(out / "cifar_loss.png",
                         [("D", smooth(d_hist), (0.95, 0.35, 0.35)),
                          ("G", smooth(g_hist), (0.35, 0.80, 0.95))])

    print(f"\nWrote samples/cifar_progress.png      ({len(snapshots)} rows x 8)")
    print(f"      samples/cifar_final_01..{FINAL_SHEETS:02d}.png  ({FINAL_COLS}x{FINAL_COLS}, independent draws)")
    print(f"      samples/cifar_final_wide.png     (16x2 banner crop)")
    print(f"      samples/cifar_final_single.png   (one sample, 12x)")
    print(f"      samples/cifar_real.png           (real images, for comparison)")
    print(f"      samples/cifar_sheet_*.png        (8x8 sheets from mid-training)")
    print(f"      samples/cifar_loss.png           (loss {lo:.3f}..{hi:.3f})")


if __name__ == "__main__":
    main()
