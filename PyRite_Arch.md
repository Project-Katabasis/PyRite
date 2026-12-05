# PyRite — Project Bible

A neural network library written from scratch in C++17 with hand-written CUDA kernels. No cuBLAS, no cuDNN, no third-party tensor library. Every op has a CPU and a CUDA implementation, selected at runtime by the device the data lives on.
GitHub: https://github.com/Rig09/PyRite

**Paper title:** "Deep Learning From First Principles: Design, Mathematical Analysis, and C++ Implementation of PyRite"
**Paper target:** Student workshop at a venue like NeurIPS, once GPU benchmarks are complete.

The public-facing description (architecture diagram, op table, benchmarks, limitations) lives in [README.md](README.md). This file is the working state: decisions, conventions, what's next and the gotchas.

---

## Collaboration Rules

- **Adrian writes all implementation code** (.h and .cpp files in the project)
- **Claude owns:** test files, PYRITE_ARCH.md, paper LaTeX files
- Claude helps with: architecture guidance, debugging, concept explanations, parallelization
- Adrian's goal: understand every single line he writes — this is a deep learning project

---

## Project Vision

**End goal:** train a tiny LLM in PyRite, then serve inference from the same engine through Python bindings, so training and serving share one stack. Further out: target PTX directly through a compiler.

The arc so far, and what's left:

| Phase | Scope | Status |
|---|---|---|
| 1 | Core FC network: Tensor, Dense, ReLU, MSE, Network, SGD; XOR | Done |
| 2 | Batching, Adam, MNIST MLP | Done (97.5% test accuracy) |
| 3 | Conv2D, MaxPool2D, Flatten; MNIST CNN | Done (98.2%). BatchNorm not started. |
| 4 | GPU: Storage/Allocator/Device, ops:: dispatch, CUDA kernels for every op, fusion | Done for float32. OpenMP and PyTorch benchmarks not started. |
| 5 | Pre-transformer structure: strides, DAG network, batched matmul | Next |
| 6 | Transformer ops: fp16/bf16, embedding gather, LayerNorm, GELU, batched softmax | After 5 |
| 7 | Python bindings (pybind11), tiny LLM trained and served on PyRite | After 6 |

---

## Architecture

Four layers. Each talks only to the one directly below it.

```
  Layers / losses / optimizers      speak Tensor only; never include ops.h
              |
  Tensor                            shape + DType + shared_ptr<Storage>; ONLY layer touching storage_
              |
  ops::                             raw pointers + semantic dims + Device; branches only
              |
  cpu_ops::  /  cuda_ops::          leaf implementations; cuda_ops derives launch geometry
                     |
              kernels               src/cuda/*.cu, declared in include/pyrite/cuda/kernels.cuh
```

Supporting types:

- **Storage**: `void*` + `nbytes` + `Device` + `Allocator*`. Type-agnostic bytes, non-copyable, freed through its allocator.
- **Allocator**: `allocate` / `deallocate` only. `CPUAllocator` (`malloc`), `CUDAAllocator` (`cudaMalloc`).
- **`allocatorFor(Device)`**: the single Device→Allocator mapping. The seam for a future caching allocator.
- **DType**: `Float32` and `Int32` work. `Float16`, `BFloat16` and `Int64` are in the enum only. `data_ptr<T>()` checks dtype at runtime and throws on mismatch; an unmapped `T` fails to compile.

### Rules (deliberate, keep them)

1. Layers, losses and optimizers never include `ops.h`. `storage_` is private, so the compiler enforces it.
2. `ops::` signatures carry semantic dimensions. Flat counts and grid/block shapes are computed inside `cuda_ops::`.
3. All host↔device copies go through `ops::copy`. No raw `cudaMemcpy` outside `cuda_ops`. Hence `tensor.cpp` is plain C++.
4. `Tensor::empty()` for outputs the op fully overwrites. `Tensor::zeros()` only for real zero needs: optimizer state, biases, accumulation targets (`col2im`, `scatterAdd`).
5. Op outputs allocate on the operand's device, not the default.
6. `Tensor::setDevice(Device)` sets the default for new allocations. Tensors remember their own device; ops follow the data. `.to(Device)` is the only thing that moves bytes.

### Adding an op

Bottom-up, one layer per step: kernel (`src/cuda/*.cu` + `kernels.cuh`) → `cuda_ops::` (launch geometry) → `cpu_ops::` (reference) → `ops::` (dispatch only) → `Tensor::` (`empty()` on the operand's device, unwrap with `data_ptr<T>()`) → a `PAIR` line in `tests/ops_test.cu` → the layer, plus the new `.cpp` in the makefile's `COMMON_SRC`. The README walks through it with code.

---

## Conventions

- Row-major, contiguous, **no strides**. `shape` is a `std::vector<int>`; element `[i][j]` of `{rows, cols}` is at `i * cols + j`.
- **Batch is the last dimension; each sample is a column.** Activations are `{features, N}`; Dense computes `W @ x + b`.
- Conv/pool layers pass `{C*H*W, N}` between them. Inside Conv2D, `im2col` gives `{C*kH*kW, outH*outW*N}` and `permuteConvOut` converts the matmul output `{out_C, outH*outW*N}` to `{out_C*outH*outW, N}` (and back with `inverse = true`).
- `softmax` / `softmaxCEColumns` are per column (per sample). `colSum` sums each row across the batch → `{rows, 1}`.
- `ActivationFunction` extends `Layer`, so activations plug into `Network` as layers with empty `parameters()`.
- Optimizers reach weights through `Layer::parameters()` → `vector<pair<Tensor* weight, Tensor* grad>>`. No friend classes.
- Shape mismatches throw `std::invalid_argument`.
- `new Dense(...)` pattern: `Network` holds `Layer*`.

---

## Component Notes

**Tensor** ([include/pyrite/tensor.h](include/pyrite/tensor.h)). Public: `shape`, `requires_grad` (unused; there is no autograd), `device()`, `dtype()`, `to()`, `data_ptr<T>()`, `reshape()` (shares storage), `at(i)`, `argmax()` (copies to host first), `print()`, `size()`. Factories: `empty`, `zeros` (Float32 only), `random` (on the default device). All ops are static: `Tensor::matMul(a, b)` and so on.

**Dense.** `W` is `{out, in}`, Xavier uniform `±sqrt(6 / (in + out))`; `b` is `{out, 1}`, zeros. Forward: `matAdd(matMul(W, x), broadcast(b, N))`. Backward: `dW = grad @ xᵀ`, `db = colSum(grad)`, returns `Wᵀ @ grad`. **No averaging in the layer:** the 1/N is already in the loss gradient.

**Conv2D.** im2col → `W @ cols + broadcast(b)` → `permuteConvOut`. Backward: inverse permute → `dW = g @ colsᵀ`, `db = colSum(g)`, `col2im(Wᵀ @ g)`. `stride` and `pad` default to 1 and 0.

**MaxPool2D.** Non-overlapping windows. Forward writes the winning flat input index per output into an `Int32` tensor; backward `scatterAdd`s the gradient into a zeroed input-shaped buffer (atomicAdd on CUDA).

**Flatten.** Zero-copy `reshape` to `{features, N}`; backward reshapes back.

**ReLU.** `Tensor::relu` forward; `Tensor::reluBackward(cached_input, grad)`.

**SoftmaxCrossEntropy.** Forward calls the fused `softmaxCEColumns` with scale `-1/N`, then `sum`s the per-column partials. It caches the softmax output. Backward is `subScaled(softmax, target, 1/N)`.
The kernel computes log-softmax as `x - max - log(sumexp)`, not `log(softmax(x))`. The old path gave `log(0) = -inf`, then `0 * -inf = nan` after about 10 epochs.

**MSE.** `sum((y - ŷ)²) / n` and `2(ŷ - y) / n`, with `n = prediction.size()`. Not in any build target.

**Adam.** Defaults lr 1e-3, β₁ 0.9, β₂ 0.999, ε 1e-8. `m` and `v` are lazily zero-initialized on each weight's device. Bias corrections `1/(1-βᵗ)` are computed once per step on the host. The single fused `adamStep` kernel replaced 14 tensor ops per parameter (MLP: 119 → 41 launches per batch).

**SGD / SGDMomentum.** Unfused tensor ops. Not in any build target. SGDMomentum's state goes on the default device, not the weight's.

**Network.** A linear chain. `forward` runs the layers in order. `backward` starts from `loss->backward()` and walks the layers in reverse. `step` calls `optimizer->step(layers)`. `trainEpochs` drives a `DataLoader` and records per-epoch loss.

**DataLoader.** Holds the full dataset `{features, n_samples}`, shuffles indices per epoch, and batches with `colSelect`.

---

## Performance State

Measured on an RTX 5070 under WSL2, batch 32. Accuracy is on the first 2,000 test images.

- MLP 784-128-64-10, 15 epochs: CPU about 117 s, CUDA 32.3 s, 97.5%.
- CNN, 10 epochs: CPU about 29.8 s per epoch (training only); CUDA 84.8 s total including per-epoch evaluation; 98.2%.

The workload is **launch-bound**: about 25–35 µs per op on WSL2. Every `cuda_ops::` wrapper calls `cudaDeviceSynchronize()` after its launch, so each op pays launch plus sync. Strategy so far: cut op count (fusion), not kernel speed. `matMul` uses `naiveMatMul`; `tiledMatMul` exists but isn't wired in.

Performance work to do when measured, not speculatively: caching allocator, CUDA graphs for inference, split-K or cuBLAS for skinny matmuls, bias-epilogue and transpose-flag fusions.

---

## Next Up (structural, before transformers)

1. **Strides on Tensor.** Free transpose, views and slicing (a KV cache needs them), zero-copy numpy for the bindings. Do it early, because it touches every kernel's index math.
2. **DAG Network + multi-input Layer.** Residual connections need gradients to sum at a junction. Today `forward` takes one tensor and `backward` is a strict reverse chain.
3. **Batched matmul**, for multi-head attention.

Then additive: fp16/bf16 kernels, integer embedding gather, LayerNorm, GELU, batched softmax.

---

## Testing State

- **`tests/ops_test.cu`** is the real suite. It compares `cpu_ops` against `cuda_ops` on raw pointers, with relative tolerance 1e-4: 35 checks across 24 ops. It exits non-zero on disagreement. It uses non-square shapes, a permute round trip, multi-step Adam, and a nan regression test (a logit of -120).
- **Gaps to close:**
  - The GPU half of the `scatterAdd` duplicate-index check is commented out. Uncomment it now that the kernel exists.
  - `im2col` and `col2im` are untested. A `pad > 0` case would expose the CPU padding divergence.
- `dense_test`, `relu_test`, `softmaxCE_test` and `dataloader_test` build but only print. They have no assertions.
- `tensor_test` and `kernel_test` don't compile against the current Tensor API. `mse_test.cpp` and `xor_network_test.cpp` have no make targets. `run_tests.sh` is stale.

---

## Known Limitations (short form; full list in README)

- `ops::argmax` and `ops::reorder` are CPU-only (throw on CUDA).
- `cpu_ops::im2col` doesn't zero padded positions; CUDA does.
- `funcApply` is CPU-only by design.
- `Tensor::im2col`, `col2im` and `reorder` allocate on the default device, not the operand's (rule 5 exceptions).
- No CUDA error checking anywhere.
- No autograd; matMul is 2D only; transpose copies.

---

## Paper Outline

Sections planned:
1. Introduction ✅ (written)
2. Background ✅ (partially written — backprop, chain rule derivation started)
3. Implementation — Tensor, Dense, ReLU, MSE, Network (to write)
4. Experiments — XOR, MNIST, GPU benchmarks (to write)
5. Results (to write)
6. Discussion (to write)
7. Conclusion (to write)

Since this outline was written, the implementation section has grown to include the four-layer architecture, Storage/Allocator, and fusion (Adam, softmax-CE). Experiments now have MLP and CNN results on both backends.

---

## Known Gotchas

- `int i` in reverse loops — **never use `size_t`** for reverse iteration (unsigned wraps to huge number, infinite loop + segfault)
- Dense W shape is `{output_size, input_size}` — rows=outputs, cols=inputs (opposite of intuition)
- `broadcast(b, batch_size)` required in Dense forward — bias is `{output, 1}`, output is `{output, batch_size}`
- `Network network()` is a function declaration in C++ (most vexing parse) — use `Network network;`
- `new Dense(2, 4)` not `Dense::Dense(2,4)*` — `new` allocates, calls constructor, returns pointer
- Makefile recipe lines must use tabs not spaces
- WSL git push requires PAT or re-authenticating via VS Code command palette
- **Call `Tensor::setDevice(CUDA)` before building the Network.** Weights allocate on the default device at construction time.
- `Tensor::zeros()` is Float32 only. Integer tensors come from `empty(..., DType::Int32)` and get filled by a kernel.
- `data_ptr<float>()` on an Int32 tensor throws. That's the dtype check working, not a bug.
- Square test shapes hide swapped row/column strides. Always test non-square.
- Never compute `log(softmax(x))`. Use the fused log-sum-exp form.
- Every target builds with `nvcc` (`CXX = nvcc`), so even the CPU binaries need the CUDA toolkit. `-DUSE_CUDA` only flips the examples' device; the library always has both backends.
