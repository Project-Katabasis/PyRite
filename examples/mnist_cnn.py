"""MNIST CNN trained through the PyRite Python bindings.

Everything numeric runs in PyRite's own CUDA kernels — numpy is used only to
load the idx files and to pull results back for reporting.

    make pyrite && python3 examples/mnist_cnn.py
"""
import struct, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "builds"))

import numpy as np
import pyrite


def load_idx(path):
    with open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_mnist(img_path, lbl_path, n):
    # PyRite's convention is [features, batch] — batch is the innermost axis.
    images = load_idx(img_path)[:n].reshape(n, -1).T.astype(np.float32) / 255.0
    labels = load_idx(lbl_path)[:n]
    onehot = np.zeros((10, n), dtype=np.float32)
    onehot[labels, np.arange(n)] = 1.0
    return np.ascontiguousarray(images), onehot, labels


def main():
    print("=== PyRite MNIST CNN [Python] ===")

    print("Loading MNIST...")
    train_x, train_y, _ = load_mnist("data/train-images-idx3-ubyte",
                                     "data/train-labels-idx1-ubyte", 60000)
    test_x, _, test_lbl = load_mnist("data/t10k-images-idx3-ubyte",
                                     "data/t10k-labels-idx1-ubyte", 10000)
    print("Loaded.")

    # Build host tensors first, then switch the default device so the network's
    # weights allocate on the GPU — same ordering requirement as the C++ example.
    train_xt = pyrite.Tensor(train_x)
    train_yt = pyrite.Tensor(train_y)
    test_xt = pyrite.Tensor(test_x)

    pyrite.set_device(pyrite.Device.CUDA)
    train_xt = train_xt.to(pyrite.Device.CUDA)
    train_yt = train_yt.to(pyrite.Device.CUDA)
    test_xt = test_xt.to(pyrite.Device.CUDA)

    net = pyrite.Network()
    net.add(pyrite.Conv2D(1, 28, 28, 16, 3, 3))
    net.add(pyrite.ReLU())
    net.add(pyrite.MaxPool2D(16, 26, 26, 2, 2))
    net.add(pyrite.Flatten())
    net.add(pyrite.Dense(16 * 13 * 13, 64))
    net.add(pyrite.ReLU())
    net.add(pyrite.Dense(64, 10))
    net.set_loss(pyrite.SoftmaxCrossEntropy())
    net.set_optimizer(pyrite.Adam())

    loader = pyrite.DataLoader(train_xt, train_yt, 32, True)

    print("\nTraining...")
    for epoch in range(5):
        t0 = time.time()
        total, batches = 0.0, 0
        while loader.has_next():
            xb, yb = loader.next()
            total += net.train(xb, yb).item()
            batches += 1
        loader.reset()

        # evaluate on 2000 samples, batched so it isn't 2000 tiny launches
        logits = net.forward(test_xt).numpy()[:, :2000]
        acc = (logits.argmax(axis=0) == test_lbl[:2000]).mean() * 100
        print(f"Epoch {epoch+1}/5  loss: {total/batches:.5f}  "
              f"test acc: {acc:.2f}%  time: {time.time()-t0:.2f}s")

    print("\nDone.")


if __name__ == "__main__":
    main()
