#include "pyrite/tensor.h"
#include <random>
#include <numeric>
#include <functional>
#include <stdexcept>
#include <stdio.h>
#include "pyrite/memory/deviceAllocators.h"
#include <cstring>
#include "pyrite/ops/ops.h"
#include "pyrite/ops/cpuOps.h"          // funcApply only — not in ops:: dispatch
#include "pyrite/memory/dtype.h"

Device Tensor::default_device_ = Device::CPU;

void Tensor::setDevice(Device device) {
    default_device_ = device;
}

void Tensor::checkDType(DType want) const {
    if (dtype_ != want)
        throw std::invalid_argument("Tensor: dtype mismatch in data_ptr<T>()");
}

void Tensor::setContiguousStrides() {
    strides_.resize(shape_.size());
    int running = 1;
    for (int d = (int)shape_.size() - 1; d >= 0; d--) {
        strides_[d] = running;
        running *= shape_[d];
    }
}

bool Tensor::isContiguous() const {
    int running = 1;
    for (int d = (int)shape_.size() - 1; d >= 0; d--) {
        if (strides_[d] != running) return false;
        running *= shape_[d];
    }
    return true;
}




Tensor::Tensor(const std::vector<float>& data, std::vector<int> shape,
               bool requires_grad, Device device)
    : shape_(shape), requires_grad(requires_grad) {
    setContiguousStrides();
    size_t bytes = data.size() * sizeof(float);
    storage_ = std::make_shared<Storage>(bytes, device, allocatorFor(device));
    // src is a std::vector — always host memory, by type
    ops::copy(storage_->data(), device, data.data(), Device::CPU, bytes);
}

Tensor::Tensor() : shape_({0}), requires_grad(false) {
    setContiguousStrides();
    storage_ = std::make_shared<Storage>(0, default_device_, allocatorFor(default_device_));
}

Device Tensor::device() const { return storage_->device(); }

// uninitialized storage — callers must fully overwrite it
Tensor::Tensor(std::vector<int> shape, Device device, DType dtype, Uninit)
    : shape_(shape), requires_grad(false), dtype_(dtype) {
    setContiguousStrides();
    storage_ = std::make_shared<Storage>((size_t)size() * elemSize(dtype), device, allocatorFor(device));
}

Tensor Tensor::empty(std::vector<int> shape, Device device, DType dtype) {
    return Tensor(shape, device, dtype, Uninit{});
}



Tensor Tensor::to(Device device) const {
    if (!isContiguous())
        throw std::invalid_argument("Tensor::to: requires a contiguous tensor; call contiguous() first");
    if (storage_->device() == device) return *this;
    Tensor result = Tensor::empty(shape_, device, dtype_);
    result.requires_grad = requires_grad;
    ops::copy(result.bytePtr(), device, bytePtr(), storage_->device(), (size_t)size() * elemSize(dtype_));
    return result;
}

Tensor Tensor::randn(std::vector<int> shape, float mean, float stddev) {
    int total = 1;
    for (int d : shape) total *= d;

    std::mt19937 rng(std::random_device{}());
    std::normal_distribution<float> dist(mean, stddev);

    std::vector<float> data(total);
    for (auto& val : data) val = dist(rng);

    return Tensor(data, shape);
}

Tensor Tensor::random(std::vector<int> shape, float min, float max) {
    int total = 1;
    for (int d : shape) total *= d;

    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(min, max);

    std::vector<float> data(total);
    for (auto& val : data) val = dist(rng);

    return Tensor(data, shape);
}

Tensor Tensor::zeros(std::vector<int> shape, Device device, DType dtype) {
    // Goes through the vector<float> constructor, so it can only make Float32.
    // Integer tensors get their contents from a kernel or an upload, so they
    // use empty() instead.
    if (dtype != DType::Float32)
        throw std::invalid_argument("Tensor::zeros: Float32 only — use empty() for integer tensors");
    int total = 1;
    for (int d : shape) total *= d;
    std::vector<float> data(total, 0.0f);  // vector of `total` zeros
    return Tensor(data, shape, false, device);
}

void Tensor::print() const {
    // print() is a debugging aid, so it packs rather than refusing: a view is
    // exactly what you most want to inspect. contiguous() is free when the
    // tensor already is. Order matters — to() copies a contiguous byte run,
    // so the pack has to happen first.
    Tensor src = contiguous();
    if (src.device() != Device::CPU) { src.to(Device::CPU).print(); return; }
    const float* ptr = src.data_ptr<float>();
    int total = src.size();
    std::cout << "Tensor(shape=[";
    for (size_t i = 0; i < shape_.size(); i++) {
        std::cout << shape_[i];
        if (i < shape_.size() - 1) std::cout << ", ";
    }
    std::cout << "], data=[";
    for (size_t i = 0; i < total; i++) {
        std::cout << ptr[i];
        if (i < total - 1) std::cout << ", ";
    }
    std::cout << "])" << std::endl;
}

int Tensor::size() const {
    int s = 1;
    for (int d : shape_) s *= d;
    return s;
}

Tensor Tensor::matAdd(Tensor a, Tensor b) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("Shape mismatch in matAdd: incompatible dimensions");
    }
    Tensor result = Tensor::empty(a.shape(), a.storage_->device()); // construct empty result Tensor
    ops::matAdd(result.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), a.size(), a.storage_->device());

    return result;
}

Tensor Tensor::matSub(Tensor a, Tensor b) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("Shape mismatch in matSub: incompatible dimensions");
    }

    Tensor result = Tensor::empty(a.shape(), a.storage_->device());   // construct empty result Tensor

    ops::matSub(result.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), a.size(), a.storage_->device());
    
    return result;
}


Tensor Tensor::matMul(Tensor a, Tensor b) {
    
    if (a.shape().size() < 2 || b.shape().size() < 2 || a.shape()[1] != b.shape()[0]) {
        throw std::invalid_argument("Shape mismatch in matMul: incompatible dimensions");
    }


    // result shape is [a.rows, b.cols]
    int rows  = a.shape()[0];
    int inner = a.shape()[1]; // must equal b.shape[0]
    int cols  = b.shape()[1];

    Tensor result = Tensor::empty({rows, cols}, a.device());
    ops::matMul(result.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), rows, cols, inner, a.strides()[0], a.strides()[1],b.strides()[0], b.strides()[1], a.device());
    return result;
}

Tensor Tensor::permute(const std::vector<int>& order) const {
    if (order.size() != shape_.size()) 
        throw std::invalid_argument("Tensor::permute: order size must match tensor rank");
    
    std::vector<bool> seen(shape_.size(), false);
    for (int d : order) {
        if (d < 0 || d >= (int)shape_.size() || seen[d])
            throw std::invalid_argument("Tensor::permute: order must be a permutation of 0..rank-1");
        seen[d] = true;
    }
    
    Tensor result = *this;
    for (size_t d = 0; d < order.size(); d++) {
        result.shape_[d]   = shape_[order[d]];
        result.strides_[d] = strides_[order[d]];
    }
    return result;
}

Tensor Tensor::transpose(int d0, int d1) const {
    if (d0 < 0 || d1 < 0 || d0 >= (int)shape_.size() || d1 >= (int)shape_.size())
        throw std::invalid_argument("Tensor::transpose: axis out of range");
    std::vector<int> order(shape_.size());
    std::iota(order.begin(), order.end(), 0);
    std::swap(order[d0], order[d1]);
    return permute(order);
}

Tensor Tensor::scalarMul(Tensor tensor, float num){

    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());

    ops::scalarMul(result.data_ptr<float>(), tensor.data_ptr<float>(), num, tensor.size(), tensor.storage_->device());

    return result;
}


Tensor Tensor::scalarAdd(Tensor tensor, float num){

    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());

    ops::scalarAdd(result.data_ptr<float>(), tensor.data_ptr<float>(), num, tensor.size(), tensor.storage_->device());

    return result;
}

Tensor Tensor::subScaled(Tensor a, Tensor b, float scale){
    if (a.shape() != b.shape())
        throw std::invalid_argument("Shape mismatch in subScaled");

    Tensor result = Tensor::empty(a.shape(), a.storage_->device());

    ops::subScaled(result.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), scale, a.size(), a.storage_->device());

    return result;
}

Tensor Tensor::addScaled(Tensor a, Tensor b, float scale){
    if (a.shape() != b.shape())
        throw std::invalid_argument("Shape mismatch in addScaled");

    Tensor result = Tensor::empty(a.shape(), a.storage_->device());

    ops::addScaled(result.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), scale, a.size(), a.storage_->device());

    return result;
}



Tensor Tensor::elementMul(Tensor a, Tensor b){
    if(a.shape() != b.shape()){
        throw std::invalid_argument("Shape mismatch in elementMul: Element multiplication must occur between two matrices of equivalent shape");
    }
    
    Tensor result = Tensor::empty(a.shape(), a.storage_->device());

    ops::elementMul(result.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), a.size(), a.storage_->device());

    return result;
}

Tensor Tensor::elementDiv(Tensor a, Tensor b){
    if(a.shape() != b.shape()){
        throw std::invalid_argument("Shape mismatch in elementDiv: Element division must occur between two matrices of equivalent shape");
    }
    Tensor result = Tensor::empty(a.shape(), a.storage_->device());

    ops::elementDiv(result.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), a.size(), a.storage_->device());

    return result;
}

Tensor Tensor::sum(Tensor tensor){
    float s = ops::sum(tensor.data_ptr<float>(), tensor.size(), tensor.storage_->device());
    return Tensor({s}, {1});
}

Tensor Tensor::funcApply(Tensor tensor, std::function<float(float)> functionApplied){
    // Host std::function cannot run on device memory. Guard both the input and the
    // allocation device, since empty() takes its device from default_device_.
    if (tensor.storage_->device() != Device::CPU || default_device_ != Device::CPU)
        throw std::invalid_argument(
            "Tensor::funcApply is CPU-only; use a named op (relu/logElm/sqrtElm) "
            "or move the tensor with .to(Device::CPU)");
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    cpu_ops::funcApply(result.data_ptr<float>(), tensor.data_ptr<float>(), tensor.size(), functionApplied);
    return result;
}

Tensor Tensor::relu(Tensor tensor){
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::relu(result.data_ptr<float>(), tensor.data_ptr<float>(), tensor.size(), tensor.storage_->device());
    return result; 
}

Tensor Tensor::reluBackward(Tensor tensor, Tensor grad){
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::reluBackward(result.data_ptr<float>(), grad.data_ptr<float>(), tensor.data_ptr<float>(), tensor.size(), tensor.storage_->device());
    return result; 
}

Tensor Tensor::leakyRelu(Tensor tensor, float slope){
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::leakyRelu(result.data_ptr<float>(), tensor.data_ptr<float>(), slope, tensor.size(), tensor.storage_->device());
    return result; 
}

Tensor Tensor::leakyReluBackward(Tensor tensor, Tensor grad, float slope){
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::leakyReluBackward(result.data_ptr<float>(), grad.data_ptr<float>(), tensor.data_ptr<float>(), slope, tensor.size(), tensor.storage_->device());
    return result; 
}

Tensor Tensor::sigmoid(Tensor tensor){
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::sigmoid(result.data_ptr<float>(), tensor.data_ptr<float>(), tensor.size(), tensor.storage_->device());
    return result; 
}

Tensor Tensor::sigmoidBackward(Tensor tensor, Tensor grad){
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::sigmoidBackward(result.data_ptr<float>(), grad.data_ptr<float>(), tensor.data_ptr<float>(), tensor.size(), tensor.storage_->device());
    return result; 
}

Tensor Tensor::logElm(Tensor tensor){
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::logElm(result.data_ptr<float>(), tensor.data_ptr<float>(), tensor.size(), tensor.storage_->device());
    return result; 
}

Tensor Tensor::sqrtElm(Tensor tensor) {
    Tensor result = Tensor::empty(tensor.shape(), tensor.storage_->device());
    ops::sqrtElm(result.data_ptr<float>(), tensor.data_ptr<float>(), tensor.size(), tensor.storage_->device());
    return result;
}


Tensor Tensor::colSum(Tensor tensor){
    Tensor result = Tensor::empty({tensor.shape()[0], 1}, tensor.storage_->device());

    ops::colSum(result.data_ptr<float>(), tensor.data_ptr<float>(), tensor.shape()[0], tensor.shape()[1], tensor.storage_->device());

    return result;
}

Tensor Tensor::broadcast(Tensor tensor, int cols) {
    Tensor result = Tensor::empty({tensor.shape()[0], cols}, tensor.storage_->device());

    ops::broadcast(result.data_ptr<float>(), tensor.data_ptr<float>(), tensor.shape()[0], cols, tensor.storage_->device());
    
    return result;
}

Tensor Tensor::colSelect(Tensor tensor, std::vector<int> indices){
    int rows = tensor.shape()[0];
    int n_cols = indices.size();

    Tensor result = Tensor::empty({rows, n_cols}, tensor.storage_->device());

    ops::colSelect(result.data_ptr<float>(), tensor.data_ptr<float>(), rows, tensor.shape()[1], indices.data(), n_cols, tensor.storage_->device());
    return result;
}

Tensor Tensor::im2col(Tensor input, int in_C, int in_H, int in_W, int kH, int kW, int stride, int pad){
    int N = input.shape()[1];  // not tensor
    int outH = (in_H + 2*pad - kH) / stride + 1;
    int outW = (in_W + 2*pad - kW) / stride + 1;
    int col_len = in_C * kH * kW;
    int n_cols = outH * outW * N;
    
    Tensor result = Tensor::empty({col_len, n_cols}, input.storage_->device());
    
    ops::im2col(result.data_ptr<float>(), input.data_ptr<float>(), in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, n_cols, input.storage_->device());

    return result;
}



Tensor Tensor::col2im(Tensor cols, int in_C, int in_H, int in_W, int kH, int kW, int stride, int pad, int N){
    int outH = (in_H + 2*pad - kH) / stride + 1;
    int outW = (in_W + 2*pad - kW) / stride + 1;
    //int col_len = in_C * kH * kW;
    int n_cols = outH * outW * N;

    Tensor result = Tensor::empty({in_C*in_H*in_W, N}, cols.storage_->device());
    
    ops::col2im(result.data_ptr<float>(), cols.data_ptr<float>(), in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, n_cols, cols.storage_->device());
    
    return result;
}


float Tensor::at(int i) const {
    if (!isContiguous())
        throw std::invalid_argument("Tensor::at: requires a contiguous tensor; call contiguous() first");
    if (storage_->device() == Device::CPU) return data_ptr<float>()[i];
    float host_val = 0.0f;
    ops::copy(&host_val, Device::CPU, data_ptr<float>() + i, storage_->device(), sizeof(float));
    return host_val;
}



// scatter Add
void Tensor::scatterAdd(Tensor& target, const Tensor& indices, const Tensor& source) {
    if (indices.dtype() != DType::Int32)
        throw std::invalid_argument("Tensor::scatterAdd: indices must be an Int32 tensor");
    Device d = target.storage_->device();
    if (indices.storage_->device() != d || source.storage_->device() != d)
        throw std::invalid_argument("Tensor::scatterAdd: tensors on different devices");

    ops::scatterAdd(target.data_ptr<float>(), indices.data_ptr<int>(),
                    source.data_ptr<float>(), indices.size(), d);
}

int Tensor::argmax() const {
    if (storage_->device() != Device::CPU) return to(Device::CPU).argmax();
    return ops::argmax(data_ptr<float>(), size(), Device::CPU);
}

Tensor Tensor::reshape(std::vector<int> newShape) const {
    if (!isContiguous())
        throw std::invalid_argument("Tensor::reshape: requires a contiguous tensor; call contiguous() first");
    int n = 1;
    for (int d : newShape) n *= d;
    if (n != size())
        throw std::invalid_argument("Tensor::reshape: element count must match");
    Tensor result;
    result.shape_ = newShape;
    result.setContiguousStrides();
    result.requires_grad = requires_grad;
    result.dtype_ = dtype_;
    result.storage_ = storage_;
    return result;
}

Tensor Tensor::contiguous() const {
    if (isContiguous()) return *this;
    Tensor result = Tensor::empty(shape_, device(), dtype_);
    ops::contiguous(result.data_ptr<float>(), data_ptr<float>(), shape_, strides_, size(), device());
    return result;
}


Tensor Tensor::reorder(const Tensor& input, const std::vector<int>& dst_to_src, std::vector<int> shape) {
    size_t total = 1;
    for (int d : shape) total *= (size_t)d;
    if (dst_to_src.size() != total)
        throw std::invalid_argument("Tensor::reorder: dst_to_src must have one entry per element of shape");

    Tensor result = Tensor::empty(shape, input.storage_->device());
    ops::reorder(result.data_ptr<float>(), input.data_ptr<float>(), dst_to_src.data(), dst_to_src.size(), input.storage_->device());
    return result;
}

Tensor Tensor::softmax(const Tensor& input) {
    Tensor result = Tensor::empty(input.shape(), input.storage_->device());
    ops::softmax(result.data_ptr<float>(), input.data_ptr<float>(), input.shape()[0], input.shape()[1], input.storage_->device());
    return result;
}


void Tensor::adamStep(Tensor& weight, Tensor& momentum, Tensor& velocity, const Tensor& grad, float lr, float b1, float b2, float eps, float mCorr, float vCorr) {
    Device d = weight.storage_->device();
    if (momentum.shape() != weight.shape() || velocity.shape() != weight.shape() || grad.shape() != weight.shape())
        throw std::invalid_argument("Tensor::adamStep: shape mismatch");
    if (momentum.storage_->device() != d || velocity.storage_->device() != d
                                         || grad.storage_->device() != d)
        throw std::invalid_argument("Tensor::adamStep: tensors on different devices");

    ops::adamStep(weight.data_ptr<float>(), momentum.data_ptr<float>(), velocity.data_ptr<float>(), grad.data_ptr<float>(), lr, b1, b2, eps, mCorr, vCorr, weight.size(), d);
}
Tensor Tensor::softmaxCEColumns(const Tensor& pred, const Tensor& target, Tensor& softmaxOut, float scale){
    if (pred.shape() != target.shape())
        throw std::invalid_argument("Shape mismatch in softmaxCEColumns");

    Device d = pred.storage_->device();
    if (target.storage_->device() != d)
        throw std::invalid_argument("softmaxCEColumns: tensors on different devices");

    int rows = pred.shape()[0];
    int cols = pred.shape()[1];

    // Two outputs: the per-column partials we return, and the softmax matrix
    // the caller keeps for backward(). Both allocated here.
    softmaxOut    = Tensor::empty(pred.shape(), d);
    Tensor result = Tensor::empty({1, cols}, d);

    ops::softmaxCEColumns(result.data_ptr<float>(), softmaxOut.data_ptr<float>(),pred.data_ptr<float>(), target.data_ptr<float>(), rows, cols, scale, d);
    return result;
}

Tensor Tensor::permuteConvOut(const Tensor& in, int out_C, int outH, int outW, int N, bool inverse){

    Device d = in.storage_->device();

    // the two layouts hold the same elements in a different order
    Tensor result = inverse ? Tensor::empty({out_C, outH * outW * N}, d) : Tensor::empty({out_C * outH * outW, N}, d);

    ops::permuteConvOut(result.data_ptr<float>(), in.data_ptr<float>(), out_C, outH, outW, N, inverse, d);
    return result;
}

Tensor Tensor::maxPool(const Tensor& in, int in_C, int in_H, int in_W,
                       int kH, int kW, int poolH, int poolW, Tensor& argmaxOut){
    if (in_C * in_H * in_W != in.shape_[0])
        throw std::invalid_argument("Tensor::maxPool: dimensions don't match input");

    Device d = in.storage_->device();
    int N = in.shape_[1];

    // two outputs: pooled values (returned) and the winning indices (out-param)
    argmaxOut     = Tensor::empty({in_C * poolH * poolW, N}, d, DType::Int32);
    Tensor result = Tensor::empty({in_C * poolH * poolW, N}, d);

    ops::maxPool(result.data_ptr<float>(), argmaxOut.data_ptr<int>(), in.data_ptr<float>(),
                 in_C, in_H, in_W, kH, kW, poolH, poolW, N, d);
    return result;
}