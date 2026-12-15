CXX       = nvcc
CXXFLAGS  = -std=c++17 -O3 -Iinclude

NVCC      = nvcc
NVCCFLAGS = -std=c++17 -O3 -Iinclude

SRC = src/tensor.cpp

# Every executable goes here (git-ignored). Tests land in $(BUILD_DIR)/tests/.
BUILD_DIR = builds

.PHONY: ops_test tensor_test dense_test relu_test softmaxCE_test dataloader_test \
        kernel_test mnist_train mnist_train_cuda mnist_cnn mnist_cnn_cuda e2e clean

CUDA_SRC = src/cuda/elementwise.cu src/cuda/matmul.cu src/cuda/conv_ops.cu \
           src/cuda/reductions.cu src/cuda/optimizers.cu src/ops/cudaOps.cu \
           src/memory/allocators/cudaAllocator.cu

# memory + ops layers — every target needs these. Listed once so adding a
# file here can't silently break a subset of targets.
CORE_SRC = src/memory/storage.cpp src/memory/allocators/cpuAllocator.cpp \
           src/memory/deviceAllocators.cpp \
           src/ops/ops.cpp src/ops/cpuOps.cpp $(CUDA_SRC)

COMMON_SRC = src/layers/dense.cpp src/layers/conv2d.cpp src/layers/convTranspose2d.cpp src/layers/batchNorm2d.cpp src/layers/maxpool2d.cpp \
             src/layers/flatten.cpp src/activations/relu.cpp src/activations/sigmoid.cpp src/activations/leakyRelu.cpp \
             src/loss/softmaxCrossEntropy.cpp src/optimizers/adam.cpp \
             src/network.cpp src/dataLoader.cpp examples/mnist.cpp \
             $(CORE_SRC)

# Order-only prerequisite (after the |): the directory must exist, but its
# timestamp changing never forces a rebuild.
$(BUILD_DIR)/tests:
	mkdir -p $@

# ── Tests ─────────────────────────────────────────────────────────────────────
# ops_test needs no Tensor/Storage — it drives ops:: on raw pointers.
ops_test: tests/ops_test.cu $(CORE_SRC) | $(BUILD_DIR)/tests
	$(NVCC) $(NVCCFLAGS) -o $(BUILD_DIR)/tests/ops_test tests/ops_test.cu $(CORE_SRC)

batchnorm_test: $(SRC) tests/batchnorm_test.cpp src/layers/batchNorm2d.cpp $(CORE_SRC)
	$(CXX) $(CXXFLAGS) -o builds/tests/batchnorm_test $(SRC) tests/batchnorm_test.cpp src/layers/batchNorm2d.cpp $(CORE_SRC)

convtranspose_test: $(SRC) tests/convtranspose_test.cpp src/layers/convTranspose2d.cpp src/layers/conv2d.cpp $(CORE_SRC)
	$(CXX) $(CXXFLAGS) -o builds/tests/convtranspose_test $(SRC) tests/convtranspose_test.cpp src/layers/convTranspose2d.cpp src/layers/conv2d.cpp $(CORE_SRC)

tensor_test: $(SRC) tests/tensor_test.cpp $(CORE_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/tests/tensor_test $(SRC) tests/tensor_test.cpp $(CORE_SRC)

dense_test: $(SRC) src/layers/dense.cpp tests/dense_test.cpp $(CORE_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/tests/dense_test $(SRC) src/layers/dense.cpp tests/dense_test.cpp $(CORE_SRC)

relu_test: $(SRC) src/activations/relu.cpp tests/relu_test.cpp $(CORE_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/tests/relu_test $(SRC) src/activations/relu.cpp tests/relu_test.cpp $(CORE_SRC)

softmaxCE_test: $(SRC) src/loss/softmaxCrossEntropy.cpp tests/softmaxEntropy_test.cpp $(CORE_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/tests/softmaxCE_test $(SRC) src/loss/softmaxCrossEntropy.cpp tests/softmaxEntropy_test.cpp $(CORE_SRC)

dataloader_test: $(SRC) src/dataLoader.cpp tests/dataloader_test.cpp $(CORE_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/tests/dataloader_test $(SRC) src/dataLoader.cpp tests/dataloader_test.cpp $(CORE_SRC)

kernel_test: tests/kernel_test.cu $(SRC) $(CORE_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/tests/kernel_test tests/kernel_test.cu $(SRC) $(CORE_SRC)

# ── Examples ──────────────────────────────────────────────────────────────────
mnist_train: examples/mnist_train.cpp $(SRC) $(COMMON_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/mnist_train examples/mnist_train.cpp $(SRC) $(COMMON_SRC)

mnist_train_cuda: examples/mnist_train.cpp $(SRC) $(COMMON_SRC) | $(BUILD_DIR)/tests
	$(NVCC) $(NVCCFLAGS) -DUSE_CUDA -o $(BUILD_DIR)/mnist_train_cuda examples/mnist_train.cpp $(SRC) $(COMMON_SRC)

mnist_cnn: examples/mnist_cnn.cpp $(SRC) $(COMMON_SRC) | $(BUILD_DIR)/tests
	$(CXX) $(CXXFLAGS) -o $(BUILD_DIR)/mnist_cnn examples/mnist_cnn.cpp $(SRC) $(COMMON_SRC)

mnist_cnn_cuda: examples/mnist_cnn.cpp $(SRC) $(COMMON_SRC) | $(BUILD_DIR)/tests
	$(NVCC) $(NVCCFLAGS) -DUSE_CUDA -o $(BUILD_DIR)/mnist_cnn_cuda examples/mnist_cnn.cpp $(SRC) $(COMMON_SRC)

# ── Convenience ───────────────────────────────────────────────────────────────
# End-to-end: prove the ops agree, then train on both backends and compare.
e2e: ops_test mnist_train mnist_train_cuda
	./$(BUILD_DIR)/tests/ops_test
	@echo "\n=== CPU ===" && ./$(BUILD_DIR)/mnist_train
	@echo "\n=== CUDA ===" && ./$(BUILD_DIR)/mnist_train_cuda

# ── Python bindings ───────────────────────────────────────────────────────────
# bindings.cpp only touches CUDA-free headers, but links the .cu objects, so the
# whole thing goes through nvcc with -Xcompiler -fPIC.
PYINC = $(shell python3 -m pybind11 --includes)
PYSUF = $(shell python3-config --extension-suffix)

pyrite: python/bindings.cpp $(SRC) $(COMMON_SRC)
	$(NVCC) $(NVCCFLAGS) $(PYINC) -Xcompiler -fPIC -shared \
	  -o builds/pyrite$(PYSUF) python/bindings.cpp $(SRC) $(COMMON_SRC) \
	  src/loss/mse.cpp src/optimizers/sgd.cpp   # sigmoid.cpp is already in COMMON_SRC

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	rm -rf $(BUILD_DIR)
