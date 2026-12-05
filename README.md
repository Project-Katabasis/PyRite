# PyRite

A neural network library written from scratch in C++17 with hand-written CUDA kernels. It uses no cuBLAS, no cuDNN and no third-party tensor library. Every op has a CPU implementation and a CUDA implementation, and the backend is chosen at runtime from the device the data lives on.

**End goal:** train a tiny LLM in PyRite, then serve inference from the same engine through Python bindings, so training and serving share one stack.

**Where it is today:** the library trains an MLP and a small CNN on MNIST on either backend. The CPU and CUDA paths agree within a relative error of 1e-4 on every op the differential test covers. Python bindings, autograd and anything transformer-shaped do not exist yet (see [Roadmap](#roadmap)).

---

## Contents

- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Tensor layout conventions](#tensor-layout-conventions)
- [Adding a new op](#adding-a-new-op)
- [What is implemented](#what-is-implemented)
- [Measured results](#measured-results)
- [Testing](#testing)
- [Build reference](#build-reference)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Repository layout](#repository-layout)

---

## Quick start

**Requirements:** the CUDA toolkit (`nvcc`) and a C++17 host compiler. The makefile sets `CXX = nvcc`, and every target links the `.cu` sources. So even the "CPU" executables need the toolkit to build. They need no GPU to run.

**Data:** put the four uncompressed MNIST idx files in `data/` (this directory is git-ignored):

```
data/train-images-idx3-ubyte
data/train-labels-idx1-ubyte
data/t10k-images-idx3-ubyte
data/t10k-labels-idx1-ubyte
```

**Build and run:**

```bash
make ops_test && ./builds/tests/ops_test     # CPU-vs-CUDA differential test; exit code 0 = all agree
make mnist_train_cuda && ./builds/mnist_train_cuda
make mnist_cnn_cuda   && ./builds/mnist_cnn_cuda
make e2e                                 # ops_test, then the MLP on CPU and on CUDA
```

---

## Architecture

The architecture has four layers and one strict rule: each layer talks only to the layer directly below it.

```
  Layers / losses / optimizers      speak Tensor only; never include ops.h
              |
              v
  Tensor                            shape + DType + shared_ptr<Storage>
                                    the ONLY layer that touches storage_
              |
              v
  ops::                             device-dispatch seam: raw pointers + Device
                                    branches to cpu_ops:: or cuda_ops::
              |
       +------+-------+
       v              v
  cpu_ops::       cuda_ops::        leaf implementations; depend on nothing above
                      |             (cuda_ops:: computes launch geometry)
                      v
              kernels                src/cuda/*.cu, declared in
                                     include/pyrite/cuda/kernels.cuh
```

### Supporting types

| Type | Location | Responsibility |
|---|---|---|
| `Storage` | [include/pyrite/memory/storage.h](include/pyrite/memory/storage.h) | Owns `void*` + `nbytes` + `Device` + `Allocator*`. Type-agnostic: it is just bytes. Not copyable. |
| `Allocator` | [include/pyrite/memory/allocator.h](include/pyrite/memory/allocator.h) | `allocate` / `deallocate`, nothing else. Implemented by `CPUAllocator` (`malloc`) and `CUDAAllocator` (`cudaMalloc`). |
| `allocatorFor(Device)` | [src/memory/deviceAllocators.cpp](src/memory/deviceAllocators.cpp) | The single Device-to-Allocator mapping. This is the intended seam for a future caching or pooling allocator. |
| `DType` | [include/pyrite/memory/dtype.h](include/pyrite/memory/dtype.h) | `Float32` and `Int32` are implemented. `Float16`, `BFloat16` and `Int64` exist in the enum, but no op supports them. |
| `Device` | [include/pyrite/memory/device.h](include/pyrite/memory/device.h) | `CPU` or `CUDA`. |

`Tensor::data_ptr<T>()` is a template with a runtime dtype check. If the dtype doesn't match, it throws instead of reinterpreting the bytes. Asking for a type that has no `DTypeOf<T>` specialization (for example `data_ptr<double>()`) fails at compile time.

### Layering rules

These rules are deliberate. They are what make adding an op mechanical.

1. **Layers, losses and optimizers never include `ops.h`.** Only `Tensor` unwraps a tensor into a `(pointer, Device)` pair. `storage_` is private, so the compiler enforces this rule rather than code review.
2. **`ops::` signatures carry semantic dimensions** such as `rows, cols, inner` or `in_C, in_H, in_W, kH, kW, stride, pad`, not flat element counts. The CUDA wrapper derives its launch geometry (`col_len`, `out_size`, grid and block) locally. The CPU side never needs those values.
3. **All host-device copies go through `ops::copy`.** There is no raw `cudaMemcpy` outside `cuda_ops`. As a result, [src/tensor.cpp](src/tensor.cpp) contains no CUDA at all, which is why it is a `.cpp` file and not a `.cu` file.
4. **`Tensor::empty()` returns uninitialized storage.** Use it for op outputs that the op fully overwrites. Use `Tensor::zeros()` only for buffers that really need zeros: optimizer state, biases, and accumulation targets such as `col2im` and `scatterAdd`.
5. **Op outputs are allocated on the operand's device**, not on a global default. That way the allocation device and the dispatch device can't disagree. (Three older ops break this rule; see [Known limitations](#known-limitations).)
6. **Device selection is one flag.** `Tensor::setDevice(Device)` sets the default device for new allocations. After that, each tensor remembers its own device and ops follow the data. `.to(Device)` is the only operation that moves bytes between devices.

In practice, rule 6 means the program calls `setDevice` before building the network, so the weights are allocated on that device, and moves the dataset with `.to()`:

```cpp
Tensor::setDevice(Device::CUDA);              // weights built after this land on the GPU
train_images = train_images.to(Device::CUDA);
Network net;
net.add(new Dense(784, 128));
// ...
```

---

## Tensor layout conventions

- **Row-major, contiguous, no strides.** `shape` is a `std::vector<int>`, and every tensor is implicitly dense.
- **The batch is the last dimension, and each sample is a column.** Activations are `[features, N]`. A dense layer computes `W @ x + b`, with `W` of shape `[out, in]`.
- Conv and pool layers keep a flattened `[C*H*W, N]` layout between layers. Inside `Conv2D`, `im2col` produces `[C*kH*kW, outH*outW*N]`, and `permuteConvOut` converts between the matmul output `[out_C, outH*outW*N]` and the inter-layer layout `[out_C*outH*outW, N]`.
- `softmax` and `softmaxCEColumns` work per column, that is, per sample.
- `colSum` sums across the columns of each row (the batch dimension) and produces `[rows, 1]`. The bias gradient uses it.

---

## Adding a new op

This walkthrough adds a hypothetical elementwise `gelu`. It follows the existing `relu` path exactly, one layer at a time, bottom-up.

**1. Kernel.** Write the kernel in [src/cuda/elementwise.cu](src/cuda/elementwise.cu) and declare it in [include/pyrite/cuda/kernels.cuh](include/pyrite/cuda/kernels.cuh):

```cuda
__global__ void geluKernel(float* out, const float* in, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) { float x = in[i]; out[i] = 0.5f * x * (1.0f + erff(x * 0.70710678f)); }
}
```

**2. `cuda_ops::`.** Declare it in [include/pyrite/ops/cudaOps.h](include/pyrite/ops/cudaOps.h) and implement it in [src/ops/cudaOps.cu](src/ops/cudaOps.cu). The launch geometry is decided here and nowhere else:

```cpp
void gelu(float* out, const float* in, int size) {
    geluKernel<<<blocks(size), 256>>>(out, in, size);
    cudaDeviceSynchronize();          // current convention; see Known limitations
}
```

**3. `cpu_ops::`.** Declare it in [include/pyrite/ops/cpuOps.h](include/pyrite/ops/cpuOps.h) and implement it in [src/ops/cpuOps.cpp](src/ops/cpuOps.cpp). This version is the reference implementation:

```cpp
void gelu(float* out, const float* in, int size) {
    for (int i = 0; i < size; i++) out[i] = 0.5f * in[i] * (1.0f + std::erf(in[i] * 0.70710678f));
}
```

**4. `ops::` dispatch.** Declare it in [include/pyrite/ops/ops.h](include/pyrite/ops/ops.h) and implement it in [src/ops/ops.cpp](src/ops/ops.cpp). The signature takes raw pointers, semantic dimensions and a `Device`, and the body only branches:

```cpp
void gelu(float* out, const float* in, int size, Device device) {
    if (device == Device::CPU) cpu_ops::gelu(out, in, size);
    else cuda_ops::gelu(out, in, size);
}
```

**5. `Tensor`.** Declare it in [include/pyrite/tensor.h](include/pyrite/tensor.h) and implement it in [src/tensor.cpp](src/tensor.cpp). This is the only place that unwraps storage. The output comes from `empty()` on the operand's device:

```cpp
Tensor Tensor::gelu(Tensor t) {
    Tensor result = Tensor::empty(t.shape, t.storage_->device());
    ops::gelu(result.data_ptr<float>(), t.data_ptr<float>(), t.size(), t.storage_->device());
    return result;
}
```

**6. Differential test.** Add one line to [tests/ops_test.cu](tests/ops_test.cu). If the backends disagree, the build fails:

```cpp
PAIR("gelu", N, cpu_ops::gelu(cpu.data(), A.data(), N), cuda_ops::gelu(dO, dA, N))
```

**7. Layer.** Subclass `ActivationFunction` (as [src/activations/relu.cpp](src/activations/relu.cpp) does), call only `Tensor::gelu` and a hand-written `geluBackward`, and add the new `.cpp` to `COMMON_SRC` in the makefile.

Each step touches one layer, and no step needs to know about the layers more than one level away.

---

## What is implemented

### Model components

| Kind | Components | Notes |
|---|---|---|
| Layers | `Dense`, `Conv2D`, `MaxPool2D`, `Flatten` | `Conv2D` is im2col + matmul, with `stride` and `pad` parameters. `MaxPool2D` uses non-overlapping windows and records argmax indices as an `Int32` tensor. `Flatten` is a zero-copy `reshape` that shares storage. |
| Activations | `ReLU` | `Sigmoid` exists in `src/activations/sigmoid.cpp` but is in no build target. |
| Losses | `SoftmaxCrossEntropy`, `MSE` | `SoftmaxCrossEntropy` is fused and numerically stable (see below). `MSE` is in no build target. |
| Optimizers | `Adam`, `SGD`, `SGDMomentum` | `Adam` uses the fused `adamStep` kernel. `SGD` and `SGDMomentum` are built from unfused tensor ops and are in no build target. |
| Training | `Network`, `DataLoader` | `Network` is a linear chain of `Layer*`. `DataLoader` shuffles and batches with `colSelect`. |

"In no build target" means the source exists but no makefile target compiles or links it, so it has not been exercised against the current `Tensor` API.

### Ops

[include/pyrite/ops/ops.h](include/pyrite/ops/ops.h) defines **29 ops**. 27 of them have both a CPU and a CUDA implementation, and 2 are CPU-only. The last column shows whether [tests/ops_test.cu](tests/ops_test.cu) compares the two backends for that op.

| Group | Op | CPU | CUDA | Differential test |
|---|---|:-:|:-:|:-:|
| Copy | `copy` (H2D, D2H, D2D, H2H) | yes | yes | yes |
| Matrix | `matMul` (2D) | yes | yes | yes |
| | `matAdd`, `matSub` | yes | yes | yes |
| Elementwise | `scalarMul`, `scalarAdd` | yes | yes | yes |
| | `elementMul`, `elementDiv` | yes | yes | yes |
| | `sqrtElm`, `logElm` | yes | yes | yes |
| | `subScaled`, `addScaled` (`(a ∓ b) * s`) | yes | yes | yes |
| Shape | `transpose` (copies), `broadcast` | yes | yes | yes |
| Reductions | `colSum`, `sum`, `softmax` (column-wise) | yes | yes | yes |
| Activations | `relu`, `reluBackward` | yes | yes | yes |
| Convolution | `im2col`, `col2im` | yes | yes | **no** |
| | `permuteConvOut` (forward and inverse) | yes | yes | yes |
| | `maxPool` | yes | yes | yes |
| Gather / scatter | `colSelect` | yes | yes | yes |
| | `scatterAdd` | yes | yes | CPU only (GPU half commented out) |
| | `argmax` | yes | **no** | no |
| | `reorder` | yes | **no** | no |
| Fused | `adamStep` | yes | yes | yes |
| | `softmaxCEColumns` | yes | yes | yes |

### Fused kernels

**`adamStep`** ([src/cuda/optimizers.cu](src/cuda/optimizers.cu)). One kernel updates momentum and velocity, applies bias correction and updates the weights, all in a single pass. The bias-correction factors `1/(1-β^t)` are computed once on the host per step and passed in, so no thread calls `pow`. The kernel replaced 14 separate tensor ops per parameter. For the 3-layer MLP (6 parameter tensors), that cut a batch from 119 op launches to 41.

**`softmaxCEColumns`** ([src/cuda/reductions.cu](src/cuda/reductions.cu)). One kernel computes a fused column-wise softmax and cross-entropy. It returns per-column loss partials and also writes the softmax matrix, which `backward()` reuses for `(softmax - target) / N`. It computes the log-softmax directly as `x - max - log(sum(exp(x - max)))` rather than as `log(softmax(x))`. The older two-step path underflowed `softmax` to 0 for very negative logits, so `log(0) = -inf` and then `0 * -inf = nan`. That nan appeared after about 10 epochs. A regression test covers it.

---

## Measured results

All runs used an RTX 5070 under WSL2, batch size 32, the Adam defaults (lr 1e-3, β₁ 0.9, β₂ 0.999) and float32. Both examples report test accuracy on the **first 2,000 of the 10,000 MNIST test images**, not the full test set.

| Model | Backend | Time | Test accuracy |
|---|---|---|---|
| MLP 784-128-64-10, 15 epochs | CPU | about 117 s | |
| | CUDA | 32.3 s | 97.5% |
| CNN, 10 epochs (architecture below) | CPU | about 29.8 s per epoch, training only | |
| | CUDA | 84.8 s total, including per-epoch evaluation | 98.2% |

CNN: `Conv2D(1→16, 28x28, 3x3)` → `ReLU` → `MaxPool2D(2x2)` → `Flatten` → `Dense(2704, 64)` → `ReLU` → `Dense(64, 10)`.

Caveats:

- The two CNN figures are **not directly comparable**. The CPU figure excludes evaluation. The CUDA total includes 10 rounds of evaluation, each of which is 2,000 forward passes at batch size 1. At batch size 1 that work is almost pure launch overhead (see Known limitations).
- The MLP times are `Network::trainEpochs` wall time and exclude data loading and evaluation.

### Where the time goes

The workload is **launch-bound, not compute-bound**. Per-op overhead measures about 25–35 µs on WSL2. Every `cuda_ops::` wrapper also calls `cudaDeviceSynchronize()` after its launch, so ops never overlap and each op pays a full launch-plus-sync round trip. At these matrix sizes the kernels themselves are cheap. That is why the optimization work so far has gone into reducing the op count through fusion rather than into making individual kernels faster. `matMul` still uses `naiveMatMul`: a `tiledMatMul` kernel exists in [src/cuda/matmul.cu](src/cuda/matmul.cu) but isn't wired in.

---

## Testing

### `tests/ops_test.cu`: CPU vs CUDA differential test

This is the main test suite. It runs `cpu_ops::` and `cuda_ops::` on identical inputs, treats the CPU result as the reference, and compares the two with a maximum relative error tolerance of 1e-4. It reports 35 checks across 24 ops, and it **exits non-zero if any check disagrees**, so CI can use it directly. It works on raw pointers only, with no `Tensor`, `Storage` or `Allocator`, which keeps the ops layer testable in isolation.

```bash
make ops_test && ./builds/tests/ops_test
```

Some deliberate choices in the test:

- **Non-square shapes throughout** (5x3, inner dimension 4). With square shapes the row and column strides coincide, which hides swapped dimensions. A real `matMul` launch bug stayed hidden that way.
- **A permutation round trip.** `permuteConvOut` forward followed by its inverse must give back the input, which checks the index math without hand-computing the target layout.
- **Multi-step, in-place optimizer checks.** `adamStep` runs over several steps, so the bias corrections actually vary, and the test compares all three buffers (`w`, `m`, `v`).
- **An explicit nan regression test.** A logit of -120 must produce finite outputs from `softmaxCEColumns`.
- **Duplicate indices in `scatterAdd`.** The index set `{0, 3, 3, 5, 0}` is what would catch a non-atomic add. **The GPU half of this check is currently commented out**, even though `cuda_ops::scatterAdd` now exists and uses `atomicAdd`. Only the CPU path is checked, against a hand-computed expectation.

`ops_test` does not cover `im2col`, `col2im`, `argmax` or `reorder`.

### Other targets

| Target | Status |
|---|---|
| `dense_test`, `relu_test`, `softmaxCE_test`, `dataloader_test` | Build and run. They print values for inspection but **contain no assertions**, so they cannot fail. |
| `tensor_test` | **Does not compile.** It uses a `Tensor` constructor that no longer exists. |
| `kernel_test` | **Does not compile.** It uses `Tensor::data`, which was removed when storage moved behind `Storage`. |
| `tests/mse_test.cpp`, `tests/xor_network_test.cpp` | Have no makefile target. |

`run_tests.sh` predates the current makefile. It calls `mse_test` and `xor_test`, which are no longer targets. Use `make ops_test` instead.

---

## Build reference

All targets compile with `nvcc -std=c++17 -O3 -Iinclude` and write their executables under `builds/` (`BUILD_DIR`), which is git-ignored. Run them from the repo root, because the examples read MNIST from the relative path `data/`. The makefile groups sources so that adding a file in one place can't silently break a subset of targets:

| Variable | Contents |
|---|---|
| `CUDA_SRC` | `src/cuda/*.cu`, `src/ops/cudaOps.cu`, `src/memory/allocators/cudaAllocator.cu` |
| `CORE_SRC` | Storage, allocators, `ops.cpp`, `cpuOps.cpp`, plus `CUDA_SRC`. Every target needs this. |
| `COMMON_SRC` | Dense, Conv2D, MaxPool2D, Flatten, ReLU, SoftmaxCrossEntropy, Adam, Network, DataLoader, MNIST loader, plus `CORE_SRC` |
| `SRC` | `src/tensor.cpp` |

| Target | Output | What it is |
|---|---|---|
| `ops_test` | `builds/tests/ops_test` | Differential test; links only `CORE_SRC` (no Tensor). |
| `mnist_train` / `mnist_train_cuda` | `builds/mnist_train` / `builds/mnist_train_cuda` | MLP example. |
| `mnist_cnn` / `mnist_cnn_cuda` | `builds/mnist_cnn` / `builds/mnist_cnn_cuda` | CNN example. |
| `e2e` | | Builds and runs `ops_test`, then the MLP on CPU and on CUDA. |
| `dense_test`, `relu_test`, `softmaxCE_test`, `dataloader_test` | `builds/tests/*` | See [Testing](#testing). |
| `clean` | | Deletes `builds/`. |

**About `-DUSE_CUDA`:** the CPU and CUDA targets compile exactly the same sources. The library always contains both backends and dispatches at runtime. `USE_CUDA` is read only by the example `main()` functions, which use it to call `Tensor::setDevice(Device::CUDA)` and move the dataset to the GPU. Nothing in `src/` or `include/` checks the flag.

No `-arch` flag is set, so `nvcc` uses its default target and the driver JIT-compiles for newer GPUs.

---

## Known limitations

**Op coverage**

- `ops::reorder` and `ops::argmax` are CPU-only and throw on CUDA. `argmax` is never reached on a device tensor, because `Tensor::argmax()` copies to the host first. `reorder` has no callers.
- `cpu_ops::im2col` does not zero padded positions, but the CUDA kernel does. The two diverge only when `pad > 0`, which no current example uses. `ops_test` doesn't test `im2col` at all, so nothing would catch the divergence.
- `Tensor::funcApply` is CPU-only by design, because it takes a host `std::function`. It throws on a device tensor. Use named ops such as `relu`, `logElm` and `sqrtElm` on the GPU path.
- `matMul` is 2D only, and the kernel in use is the naive one.

**Structure**

- **No strides.** Everything is implicitly contiguous, so `transpose` copies rather than returning a view, and there is no slicing.
- **No autograd.** Every layer hand-writes its backward pass.
- **The network is a linear chain.** `Layer::forward` takes one tensor, and `Network::backward` walks the layers in strict reverse order. Residual connections, where gradients must sum at a junction, can't be expressed.

**Device handling**

- Three `Tensor` ops ignore rule 5 and allocate their output with `Tensor::zeros(shape)` on the default device instead of the operand's device: `im2col`, `col2im` and `reorder`. The results of `Tensor::sum` and `Tensor::random` also land on the default device. This is harmless when `setDevice` matches where the data lives, which is how the examples run. It is wrong for mixed-device use.
- `SGDMomentum` allocates its state on the default device rather than on each weight's device. `Adam` gets this right.
- `Tensor::colSelect` takes host-side indices. On CUDA, the wrapper `cudaMalloc`s a buffer and copies the indices to the GPU on every call. `scatterAdd`, by contrast, requires its indices to already be on the target's device.
- `cuda_ops::sum` runs a single-thread `<<<1,1>>>` reduction and allocates and frees a one-float device buffer on every call. The loss uses it once per batch.
- **No CUDA error checking.** Return codes from `cudaMalloc`, `cudaMemcpy` and kernel launches are never checked, so a failure shows up later as bad data rather than at the call site.

**Performance and measurement**

- Every CUDA op calls `cudaDeviceSynchronize()` after its launch, so nothing is asynchronous.
- `mnist_cnn` evaluates 2,000 single-sample forward passes every epoch. At batch size 1 that is almost pure launch overhead, and it distorts the timing.

---

## Roadmap

### Before transformers

These items are structural changes, not optimizations.

1. **Strides on `Tensor`.** Strides make `transpose` free, enable views and slicing (a KV cache needs them), and allow zero-copy numpy interop for the Python bindings. This should happen early, because it touches the index math of every kernel.
2. **A DAG-capable `Network` and multi-input `Layer`.** These are needed for residual connections, where gradients accumulate at a junction.
3. **Batched matmul**, for multi-head attention.

### Additive once the above lands

The DType work already laid the groundwork for these:

- fp16 / bf16 kernels
- Integer embedding gather
- LayerNorm, GELU, batched softmax

### Performance work, done when measured rather than speculatively

- A caching allocator, behind the existing `allocatorFor` seam
- CUDA graphs, for inference latency
- Split-K (or cuBLAS) for matmuls with skinny outputs
- Bias-epilogue and transpose-flag fusions into matmul

### Then

Python bindings, and a tiny LLM trained and served on this stack.

*Further out:* targeting PTX directly through a compiler, rather than hand-writing every kernel in CUDA C++.

---

## Repository layout

```
include/pyrite/
  tensor.h                  Tensor: the only owner of storage_
  memory/                   Storage, Allocator, Device, DType, allocatorFor
  ops/ops.h                 ops:: dispatch seam
  ops/cpuOps.h, cudaOps.h   leaf implementations
  cuda/kernels.cuh          __global__ declarations
  layers/ activations/ loss/ optimizers/
  network.h, dataLoader.h
src/
  tensor.cpp                pure C++, no CUDA
  memory/                   allocators, storage
  ops/                      ops.cpp, cpuOps.cpp, cudaOps.cu
  cuda/                     elementwise, matmul, conv_ops, reductions, optimizers kernels
  layers/ activations/ loss/ optimizers/ network.cpp dataLoader.cpp
examples/                   mnist_train.cpp (MLP), mnist_cnn.cpp (CNN), mnist.cpp (idx loader)
tests/                      ops_test.cu and per-component tests
cuda_Learning/              standalone CUDA exercises, not part of the library
data/                       MNIST idx files (git-ignored)
builds/                     all executables, created by make (git-ignored)
```
