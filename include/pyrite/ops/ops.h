#pragma once
#include <cstddef>
#include <functional>
#include "pyrite/memory/device.h"
#include <vector>
namespace ops {

    // ── Copy ops ────────────────────────────────────────────────────────────
    void copy(void* dst, Device dstDevice, const void* src, Device srcDevice, size_t bytes);

    // ── Matrix operations ─────────────────────────────────────────────────────
    void matMul(float* C, const float* A, const float* B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride, Device device);
    void matAdd(float* C, const float* A, const float* B, int size, Device device);
    void matSub(float* C, const float* A, const float* B, int size, Device device);

    // ── Elementwise operations ────────────────────────────────────────────────
    void scalarMul(float* out, const float* in, float scalar, int size, Device device);
    void scalarAdd(float* out, const float* in, float scalar, int size, Device device);
    void subScaled(float* out, const float* a, const float* b, float scale, int size, Device device);
    void addScaled(float* out, const float* a, const float* b, float scale, int size, Device device);
    void elementMul(float* C, const float* A, const float* B, int size, Device device);
    void elementDiv(float* C, const float* A, const float* B, int size, Device device);
    void sqrtElm(float* out, const float* in, int size, Device device);
    void logElm(float* out, const float* in, int size, Device device);

    // ── Shape operations ──────────────────────────────────────────────────────
    void transpose(float* out, const float* in, int rows, int cols, Device device);
    void broadcast(float* out, const float* in, int rows, int out_cols, Device device);
    void contiguous(float* out, const float* in, const std::vector<int>& shape, const std::vector<int>& strides, int size, Device device);

    // ── Reductions ────────────────────────────────────────────────────────────
    void colSum(float* out, const float* in, int rows, int cols, Device device);
    float sum(const float* in, int size, Device device);
    void softmax(float* out, const float* in, int rows, int cols, Device device);

    // ── Activations ───────────────────────────────────────────────────────────
    void relu(float* out, const float* in, int size, Device device);
    void reluBackward(float* out, const float* grad, const float* in, int size, Device device);
    void leakyRelu(float* out, const float* in, float slope, int size, Device device);
    void leakyReluBackward(float* out, const float* grad, const float* in, float slope, int size, Device device);

    void sigmoid(float* out, const float* in, int size, Device device);
    void sigmoidBackward(float* out, const float* grad, const float* s, int size, Device device);
    // ── Convolution ───────────────────────────────────────────────────────────
    void im2col(float* out, const float* input, int in_C, int in_H, int in_W, int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols, Device device);

    void col2im(float* grad_input, const float* cols, int in_C, int in_H, int in_W, int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols, Device device);

    // ── Misc ──────────────────────────────────────────────────────────────────
    void scatterAdd(float* target, const int* indices, const float* source, int size, Device device);
    
    int argmax(const float* in, int size, Device device);
    
    void colSelect(float* out, const float* in, int rows, int in_cols, const int* indices, int n_cols, Device device);
    
    void reorder(float* out, const float* in, const int* dst_to_src, int size, Device device);

    // ── Optimizer ──────────────────────────────────────────────────────────────────
    void adamStep(float* w, float* m, float* v, const float* grad, float lr, float b1, float b2, float eps, float mCorr, float vCorr, int size, Device device);
    void softmaxCEColumns(float* partials, float* softmaxOut, const float* pred, const float* target, int rows, int cols, float scale, Device device);
    void permuteConvOut(float* out, const float* in, int out_C, int outH, int outW, int N, bool inverse, Device device);

    void maxPool(float* out, int* argmaxOut, const float* in, int in_C, int in_H, int in_W, int kH, int kW, int poolH, int poolW, int N, Device device);
}   