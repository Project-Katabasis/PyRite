"""A deliberately tiny GAN, trained with PyRite.

There is no butterfly dataset in the repo, so the "real" images are generated
procedurally: bilaterally symmetric wing blobs on a 28x28 grid. Symmetry is the
point — it is something you can check by eye in the samples.

Everything is small on purpose. One epoch should produce recognisable noise;
a few dozen should start showing structure.

    make pyrite && python3 examples/butterfly_gan.py
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "builds"))

import numpy as np
import pyrite

# ── knobs ─────────────────────────────────────────────────────────────────────
IMG       = 28              # 28x28 -> 784 pixels
LATENT    = 16              # size of the noise vector z
HIDDEN    = 64              # hidden width for both networks
BATCH     = 64
EPOCHS    = 5
BATCHES   = 60              # batches per epoch
D_LR      = 0.0002          # D learns slower; it is the easier job
G_LR      = 0.0008
SEED      = 0

PIXELS = IMG * IMG
rng = np.random.default_rng(SEED)


# ── the "real" data ───────────────────────────────────────────────────────────
def make_butterfly():
    """One symmetric wing pair plus a body stripe."""
    yy, xx = np.mgrid[0:IMG, 0:IMG].astype(np.float32)
    img = np.zeros((IMG, IMG), np.float32)
    mid = (IMG - 1) / 2.0

    # upper (large) and lower (small) wing on the RIGHT side only
    for dy, ry, rx, amp in ((-4.0, 5.5, 6.0, 1.0), (4.5, 4.0, 4.5, 0.75)):
        cy = mid + dy + rng.uniform(-1.0, 1.0)
        cx = mid + rx * 0.7
        a = rx * rng.uniform(0.85, 1.15)
        b = ry * rng.uniform(0.85, 1.15)
        d = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2
        img = np.maximum(img, amp * np.exp(-2.0 * d))

    img = np.maximum(img, img[:, ::-1])        # mirror -> bilateral symmetry
    img[:, 13:15] = np.maximum(img[:, 13:15], 0.85)   # body
    return np.clip(img, 0.0, 1.0)


def real_batch(n):
    """[PIXELS, n] — PyRite's convention is features-first, batch innermost."""
    out = np.empty((PIXELS, n), np.float32)
    for j in range(n):
        out[:, j] = make_butterfly().reshape(-1)
    return np.ascontiguousarray(out)


# ── output ────────────────────────────────────────────────────────────────────
RAMP = " .:-=+*#%@"

def ascii_art(img):
    return "\n".join("".join(RAMP[min(int(v * len(RAMP)), len(RAMP) - 1)] for v in row)
                     for row in img)


def save_png(path, tiles, cols=4, scale=4):
    """Write a grid of samples as a greyscale PNG.

    Hand-rolled because this box has no PIL/matplotlib/ImageMagick. PNG is just
    a signature, an IHDR chunk, zlib-compressed scanlines (each prefixed with a
    filter byte), and IEND — and zlib is in the standard library.
    """
    import struct, zlib

    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * IMG, cols * IMG), np.float32)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r*IMG:(r+1)*IMG, c*IMG:(c+1)*IMG] = t

    # nearest-neighbour upscale — 28px tiles are too small to judge by eye
    sheet = np.repeat(np.repeat(sheet, scale, axis=0), scale, axis=1)
    buf = (np.clip(sheet, 0, 1) * 255).astype(np.uint8)
    h, w = buf.shape

    raw = b"".join(b"\x00" + buf[y].tobytes() for y in range(h))   # filter 0 per row

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)))  # 8-bit grey
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def main():
    print("=== PyRite butterfly GAN ===")
    print(f"latent={LATENT}  hidden={HIDDEN}  batch={BATCH}  {IMG}x{IMG}\n")

    print("A real sample (what G is trying to imitate):")
    print(ascii_art(make_butterfly()))

    pyrite.set_device(pyrite.Device.CUDA)

    # G: noise -> image.  Sigmoid puts the output in [0,1], matching the pixels.
    G = pyrite.Network()
    G.add(pyrite.Dense(LATENT, HIDDEN)); G.add(pyrite.ReLU())
    G.add(pyrite.Dense(HIDDEN, PIXELS)); G.add(pyrite.Sigmoid())
    G.set_optimizer(pyrite.Adam(G_LR, 0.5, 0.999, 1e-8))   # b1=0.5 is the GAN default

    # D: image -> 2 logits (fake, real). Two outputs lets us reuse SoftmaxCE.
    D = pyrite.Network()
    D.add(pyrite.Dense(PIXELS, HIDDEN)); D.add(pyrite.ReLU())
    D.add(pyrite.Dense(HIDDEN, 2))
    d_loss = pyrite.SoftmaxCrossEntropy()
    D.set_loss(d_loss)
    D.set_optimizer(pyrite.Adam(D_LR, 0.5, 0.999, 1e-8))

    # one-hot labels, [2, BATCH]: row 0 = "fake", row 1 = "real"
    lbl = np.zeros((2, BATCH), np.float32); lbl[1, :] = 1.0
    label_real = pyrite.Tensor(lbl).to(pyrite.Device.CUDA)
    lbl = np.zeros((2, BATCH), np.float32); lbl[0, :] = 1.0
    label_fake = pyrite.Tensor(lbl).to(pyrite.Device.CUDA)

    pathlib.Path("samples/butterfly").mkdir(parents=True, exist_ok=True)

    print("\nTraining...")
    for epoch in range(EPOCHS):
        t0 = time.time()
        dl = gl = 0.0

        for _ in range(BATCHES):
            real = pyrite.Tensor(real_batch(BATCH)).to(pyrite.Device.CUDA)

            # ── D, in two separate steps ──────────────────────────────────
            # dW is overwritten by each backward rather than accumulated, so
            # two backwards then one step would discard the first gradient.
            dl += D.train(real, label_real).item()

            fake = G.forward(pyrite.Tensor.randn([LATENT, BATCH]))
            dl += D.train(fake, label_fake).item()

            # ── G: make D call the fake "real" ───────────────────────────
            # Same label_real tensor as above, opposite intent: for D it meant
            # "this IS real", here it means "D should have been fooled".
            fake = G.forward(pyrite.Tensor.randn([LATENT, BATCH]))
            out = D.forward(fake)
            gl += d_loss.forward(out, label_real).item()
            G.backward_from(D.backward())    # D.backward() returns dL/d(fake)
            G.step()                         # only G steps — D is untouched

        print(f"Epoch {epoch+1}/{EPOCHS}  D loss {dl/(2*BATCHES):.4f}  "
              f"G loss {gl/BATCHES:.4f}  {time.time()-t0:.2f}s")

        samples = G.forward(pyrite.Tensor.randn([LATENT, 8])).numpy()
        tiles = [samples[:, k].reshape(IMG, IMG) for k in range(8)]
        save_png(f"samples/butterfly/gan_epoch{epoch+1}.png", tiles)

    print("\nLast sample:")
    print(ascii_art(tiles[0]))
    print(f"\nWrote samples/gan_epoch1..{EPOCHS}.png")


if __name__ == "__main__":
    main()
