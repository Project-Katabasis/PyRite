#include "pyrite/ops/ops.h"
#include "pyrite/ops/cpuOps.h"
#include "pyrite/ops/cudaOps.h"
#include <stdexcept>
#include <vector>

namespace ops {

    void copy(void* dst, Device dstDevice, const void* src, Device srcDevice, size_t bytes) {
        if (dstDevice == Device::CPU && srcDevice == Device::CPU)
            cpu_ops::copy(dst, src, bytes);
        else if (dstDevice == Device::CUDA && srcDevice == Device::CPU)
            cuda_ops::copyHostToDevice(dst, src, bytes);
        else if (dstDevice == Device::CPU && srcDevice == Device::CUDA)
            cuda_ops::copyDeviceToHost(dst, src, bytes);
        else
            cuda_ops::copyDeviceToDevice(dst, src, bytes);
    }

    void matMul(float* C, const float* A, const float* B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride, Device device) {
        if (device == Device::CPU) cpu_ops::matMul(C, A, B, rows, cols, inner, aRowStride, aColStride, bRowStride, bColStride);
        else cuda_ops::matMul(C, A, B, rows, cols, inner, aRowStride, aColStride, bRowStride, bColStride);
    }

    void matAdd(float* C, const float* A, const float* B, int size, Device device) {
        if (device == Device::CPU) cpu_ops::matAdd(C, A, B, size);
        else cuda_ops::matAdd(C, A, B, size);
    }

    void matSub(float* C, const float* A, const float* B, int size, Device device) {
        if (device == Device::CPU) cpu_ops::matSub(C, A, B, size);
        else cuda_ops::matSub(C, A, B, size);
    }

    void scalarMul(float* out, const float* in, float scalar, int size, Device device) {
        if (device == Device::CPU) cpu_ops::scalarMul(out, in, scalar, size);
        else cuda_ops::scalarMul(out, in, scalar, size);
    }

    void scalarAdd(float* out, const float* in, float scalar, int size, Device device) {
        if (device == Device::CPU) cpu_ops::scalarAdd(out, in, scalar, size);
        else cuda_ops::scalarAdd(out, in, scalar, size);
    }

    void subScaled(float* out, const float* a, const float* b, float scale, int size, Device device){
        if (device == Device::CPU) cpu_ops::subScaled(out, a, b, scale, size);
        else cuda_ops::subScaled(out, a, b, scale, size);
    }

    void addScaled(float* out, const float* a, const float* b, float scale, int size, Device device){
        if (device == Device::CPU) cpu_ops::addScaled(out, a, b, scale, size);
        else cuda_ops::addScaled(out, a, b, scale, size);
    }

    void elementMul(float* C, const float* A, const float* B, int size, Device device) {
        if (device == Device::CPU) cpu_ops::elementMul(C, A, B, size);
        else cuda_ops::elementMul(C, A, B, size);
    }

    void elementDiv(float* C, const float* A, const float* B, int size, Device device) {
        if (device == Device::CPU) cpu_ops::elementDiv(C, A, B, size);
        else cuda_ops::elementDiv(C, A, B, size);
    }

    void sqrtElm(float* out, const float* in, int size, Device device) {
        if (device == Device::CPU) cpu_ops::sqrtElm(out, in, size);
        else cuda_ops::sqrtElm(out, in, size);
    }

    void logElm(float* out, const float* in, int size, Device device) {
        if (device == Device::CPU) cpu_ops::logElm(out, in, size);
        else cuda_ops::logElm(out, in, size);
    }

    void transpose(float* out, const float* in, int rows, int cols, Device device) {
        if (device == Device::CPU) cpu_ops::transpose(out, in, rows, cols);
        else cuda_ops::transpose(out, in, rows, cols);
    }

    void broadcast(float* out, const float* in, int rows, int out_cols, Device device) {
        if (device == Device::CPU) cpu_ops::broadcast(out, in, rows, out_cols);
        else cuda_ops::broadcast(out, in, rows, out_cols);
    }

    void contiguous(float* out, const float* in, const std::vector<int>& shape, const std::vector<int>& strides, int size, Device device){
        if (device == Device::CPU) cpu_ops::contiguous(out, in, shape, strides, size);
        else cuda_ops::contiguous(out, in, shape, strides, size);
    }

    void colSum(float* out, const float* in, int rows, int cols, Device device) {
        if (device == Device::CPU) cpu_ops::colSum(out, in, rows, cols);
        else cuda_ops::colSum(out, in, rows, cols);
    }

    float sum(const float* in, int size, Device device) {
        if (device == Device::CPU) return cpu_ops::sum(in, size);
        else return cuda_ops::sum(in, size);
    }

    void softmax(float* out, const float* in, int rows, int cols, Device device) {
        if (device == Device::CPU) cpu_ops::softmax(out, in, rows, cols);
        else cuda_ops::softmax(out, in, rows, cols);
    }

    //activation functions
    void relu(float* out, const float* in, int size, Device device) {
        if (device == Device::CPU) cpu_ops::relu(out, in, size);
        else cuda_ops::relu(out, in, size);
    }

    void reluBackward(float* out, const float* grad, const float* in, int size, Device device) {
        if (device == Device::CPU) cpu_ops::reluBackward(out, grad, in, size);
        else cuda_ops::reluBackward(out, grad, in, size);
    }

    void leakyRelu(float* out, const float* in, float slope, int size, Device device) {
        if (device == Device::CPU) cpu_ops::leakyRelu(out, in, slope, size);
        else cuda_ops::leakyRelu(out, in, slope, size);
    }

    void leakyReluBackward(float* out, const float* grad, const float* in, float slope, int size, Device device) {
        if (device == Device::CPU) cpu_ops::leakyReluBackward(out, grad, in, slope, size);
        else cuda_ops::leakyReluBackward(out, grad, in, slope, size);
    }

    void sigmoid(float* out, const float* in, int size, Device device) {
        if (device == Device::CPU) cpu_ops::sigmoid(out, in, size);
        else cuda_ops::sigmoid(out, in, size);
    }

    void sigmoidBackward(float* out, const float* grad, const float* s, int size, Device device) {
        if (device == Device::CPU) cpu_ops::sigmoidBackward(out, grad, s, size);
        else cuda_ops::sigmoidBackward(out, grad, s, size);
    }

    //convolution
    void im2col(float* out, const float* input, int in_C, int in_H, int in_W,
                int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols, Device device) {
        if (device == Device::CPU) cpu_ops::im2col(out, input, in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, n_cols);
        else cuda_ops::im2col(out, input, in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, n_cols);
    }

    void col2im(float* grad_input, const float* cols, int in_C, int in_H, int in_W,
                int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols, Device device) {
        if (device == Device::CPU) cpu_ops::col2im(grad_input, cols, in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, n_cols);
        else cuda_ops::col2im(grad_input, cols, in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, n_cols);
    }

    // scatterAdd, argmax, colSelect, reorder — no CUDA kernels yet, CPU only
    // `indices` must live on the same device as `target`/`source`.
    void scatterAdd(float* target, const int* indices, const float* source, int size, Device device) {
        if (device == Device::CPU) cpu_ops::scatterAdd(target, indices, source, size);
        else cuda_ops::scatterAdd(target, indices, source, size);
        
    }

    // CPU-only by design; Tensor::argmax() stages to host first.
    int argmax(const float* in, int size, Device device) {
        if (device != Device::CPU)
            throw std::invalid_argument("ops::argmax: CPU-only; move the tensor to host first");
        return cpu_ops::argmax(in, size);
    }

    void colSelect(float* out, const float* in, int rows, int in_cols, const int* indices, int n_cols, Device device) {
        if (device == Device::CPU) cpu_ops::colSelect(out, in, rows, in_cols, indices, n_cols);
        else cuda_ops::colSelect(out, in, rows, in_cols, indices, n_cols);
    }

    // `dst_to_src` must live on the same device as `out`/`in`.
    void reorder(float* out, const float* in, const int* dst_to_src, int size, Device device) {
        if (device != Device::CPU)
            throw std::invalid_argument("ops::reorder: no CUDA kernel yet");
        cpu_ops::reorder(out, in, dst_to_src, size);
    }

    void adamStep(float* w, float* m, float* v, const float* grad, float lr, float b1, float b2, float eps, float mCorr, float vCorr, int size, Device device) {
        if (device == Device::CPU)
            cpu_ops::adamStep(w, m, v, grad, lr, b1, b2, eps, mCorr, vCorr, size);
        else
            cuda_ops::adamStep(w, m, v, grad, lr, b1, b2, eps, mCorr, vCorr, size);
    }

    void softmaxCEColumns(float* partials, float* softmaxOut, const float* pred, const float* target, int rows, int cols, float scale, Device device){
        if (device == Device::CPU)
            cpu_ops::softmaxCEColumns(partials, softmaxOut, pred, target, rows, cols, scale);
        else
            cuda_ops::softmaxCEColumns(partials, softmaxOut, pred, target, rows, cols, scale);
    }
    
    void maxPool(float* out, int* argmaxOut, const float* in, int in_C, int in_H, int in_W,
                 int kH, int kW, int poolH, int poolW, int N, Device device){
        if (device == Device::CPU)
            cpu_ops::maxPool(out, argmaxOut, in, in_C, in_H, in_W, kH, kW, poolH, poolW, N);
        else
            cuda_ops::maxPool(out, argmaxOut, in, in_C, in_H, in_W, kH, kW, poolH, poolW, N);
    }

    void permuteConvOut(float* out, const float* in, int out_C, int outH, int outW, int N, bool inverse, Device device){
        if (device == Device::CPU)
            cpu_ops::permuteConvOut(out, in, out_C, outH, outW, N, inverse);
        else
            cuda_ops::permuteConvOut(out, in, out_C, outH, outW, N, inverse);
    }

}