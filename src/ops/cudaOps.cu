#include "pyrite/ops/cudaOps.h"
#include "pyrite/cuda/kernels.cuh"
#include <cuda_runtime.h>
#include <stdexcept>

static inline int blocks(int n, int tpb = 256) { return (n + tpb - 1) / tpb; }

namespace cuda_ops {

    // ── Copy ops ────────────────────────────────────────────────────────────
    void copyHostToDevice(void* dst, const void* src, size_t bytes){
        cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    }
    void copyDeviceToHost(void* dst, const void* src, size_t bytes){
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    }
    void copyDeviceToDevice(void* dst, const void* src, size_t bytes){
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
    }

    // ── Matrix ops ────────────────────────────────────────────────────────────
    void matMul(float* C, const float* A, const float* B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride) {
        dim3 block(16, 16);
        dim3 grid((cols + 15) / 16, (rows + 15) / 16);   // x -> output cols, y -> output rows
        tiledMatMul<<<grid, block>>>(C, A, B, rows, cols, inner, aRowStride, aColStride, bRowStride, bColStride);
        cudaDeviceSynchronize();
    }

    void matAdd(float* C, const float* A, const float* B, int size) {
        elementwiseAdd<<<blocks(size), 256>>>(C, A, B, size);
        cudaDeviceSynchronize();
    } //

    // ── Elementwise ops ───────────────────────────────────────────────────────
    void elementMul(float* C, const float* A, const float* B, int size) {
        elementwiseMulKernel<<<blocks(size), 256>>>(C, (float*)A, (float*)B, size);
        cudaDeviceSynchronize();
    }

    void broadcast(float* out, const float* in, int rows, int out_cols) {
        broadcastKernel<<<blocks(rows * out_cols), 256>>>(out, (float*)in, out_cols, rows * out_cols);
        cudaDeviceSynchronize();
    }

    void transpose(float* out, const float* in, int rows, int cols) {
        transposeKernel<<<blocks(rows * cols), 256>>>(out, (float*)in, rows, cols, rows * cols);
        cudaDeviceSynchronize();
    }

    void contiguous(float* out, const float* in, const std::vector<int>& shape, const std::vector<int>& strides, int size) {
        if ((int)shape.size() > PYRITE_MAX_RANK) throw std::invalid_argument("rank > 8");
        StridedDims d{};
        d.rank = (int)shape.size();
        for (int k = 0; k < d.rank; k++) { d.shape[k] = shape[k]; d.strides[k] = strides[k]; }
        contiguousKernel<<<blocks(size), 256>>>(out, in, d, size);
        cudaDeviceSynchronize();
    }

    void sqrtElm(float* out, const float* in, int size) {
        sqrtKernel<<<blocks(size), 256>>>(out, in, size);
        cudaDeviceSynchronize();
    }

    void logElm(float* out, const float *in, int size){
        logKernel<<<blocks(size), 256>>>(out, in, size);
        cudaDeviceSynchronize();
    }

    // ── Activations ───────────────────────────────────────────────────────────
    void relu(float* out, const float* in, int size) {
        elementwiseRelu<<<blocks(size), 256>>>(out, (float*)in, size);
        cudaDeviceSynchronize();
    }

    void reluBackward(float* out, const float* grad, const float* in, int size) {
        reluBackwardKernel<<<blocks(size), 256>>>(out, (float*)grad, (float*)in, size);
        cudaDeviceSynchronize();
    }

    void leakyRelu(float* out, const float* in, float slope, int size) {
        elementwiseLeakyRelu<<<blocks(size), 256>>>(out, (float*)in, slope, size);
        cudaDeviceSynchronize();
    }

    void leakyReluBackward(float* out, const float* grad, const float* in, float slope, int size) {
        leakyReluBackwardKernel<<<blocks(size), 256>>>(out, (float*)grad, (float*)in, slope, size);
        cudaDeviceSynchronize();
    }

    void sigmoid(float* out, const float* in, int size) {
        elementwiseSigmoid<<<blocks(size), 256>>>(out, (float*)in, size);
        cudaDeviceSynchronize();
    }

    void sigmoidBackward(float* out, const float* grad, const float* s, int size) {
        sigmoidBackwardKernel<<<blocks(size), 256>>>(out, (float*)grad, (float*)s, size);
        cudaDeviceSynchronize();
    }

    // ── Reductions ────────────────────────────────────────────────────────────
    void colSum(float* out, const float* in, int rows, int cols) {
        naiveColSum<<<blocks(rows), 256>>>(out, in, rows, cols);
        cudaDeviceSynchronize();
    }

    float sum(const float* in, int size) {
        // reuse naiveColSum treating entire array as 1 row
        float* d_out;
        cudaMalloc(&d_out, sizeof(float));
        naiveColSum<<<1, 1>>>(d_out, in, 1, size);
        cudaDeviceSynchronize();
        float result;
        cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_out);
        return result;
    }

    void softmax(float* out, const float* in, int rows, int cols) {
        naiveSoftmax<<<blocks(cols), 256>>>(out, in, rows, cols);
        cudaDeviceSynchronize();
    }

    // ── Convolution ───────────────────────────────────────────────────────────
    void im2col(float* out, const float* input, int in_C, int in_H, int in_W,
                int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols) {
        int col_len  = in_C * kH * kW;
        int out_size = col_len * n_cols;
        im2colKernel<<<blocks(out_size), 256>>>(out, input, in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, col_len, n_cols, out_size);
        cudaDeviceSynchronize();
    }

    void col2im(float* grad_input, const float* cols, int in_C, int in_H, int in_W,
                int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols) {
        int col_len  = in_C * kH * kW;
        int out_size = col_len * n_cols;
        cudaMemset(grad_input, 0, (size_t)in_C * in_H * in_W * N * sizeof(float));
        col2imKernel<<<blocks(out_size), 256>>>(grad_input, cols, in_C, in_H, in_W, kH, kW, stride, pad, outH, outW, N, col_len, n_cols, out_size);
        cudaDeviceSynchronize();
    }

    void matSub(float* C, const float* A, const float* B, int size) {
        elementwiseSub<<<blocks(size), 256>>>(C, A, B, size);
        cudaDeviceSynchronize();
    }

    void scalarMul(float* out, const float* in, float scalar, int size) {
        scalarMulKernel<<<blocks(size), 256>>>(out, in, scalar, size);
        cudaDeviceSynchronize();
    }

    void scalarAdd(float* out, const float* in, float scalar, int size) {
        scalarAddKernel<<<blocks(size), 256>>>(out, in, scalar, size);
        cudaDeviceSynchronize();
    }

    void subScaled(float* out, const float* a, const float* b, float scale, int size){
        subScaledKernel<<<blocks(size), 256>>>(out, a, b, scale, size);
        cudaDeviceSynchronize();
    }

    void addScaled(float* out, const float* a, const float* b, float scale, int size){
        addScaledKernel<<<blocks(size), 256>>>(out, a, b, scale, size);
        cudaDeviceSynchronize();
    }

    void elementDiv(float* C, const float* A, const float* B, int size) {
        elementwiseDiv<<<blocks(size), 256>>>(C, A, B, size);
        cudaDeviceSynchronize();
    }

    void scatterAdd(float* target, const int* indices, const float* source, int size){
        scatterAddKernel<<<blocks(size), 256>>>(target, indices, source, size);
        cudaDeviceSynchronize();
    }

    void colSelect(float* out, const float* in, int rows, int in_cols, const int* indices, int n_cols) {
        int* d_indices;
        cudaMalloc(&d_indices, n_cols * sizeof(int));
        cudaMemcpy(d_indices, indices, n_cols * sizeof(int), cudaMemcpyHostToDevice);

        dim3 block(16, 16);
        dim3 grid((n_cols + 15) / 16, (rows + 15) / 16);
        naiveColSelect<<<grid, block>>>(out, in, d_indices, rows, in_cols, n_cols);
        cudaDeviceSynchronize();
        cudaFree(d_indices);
    }

    void softmaxCEColumns(float* partials, float* softmaxOut, const float* pred,
                          const float* target, int rows, int cols, float scale){
        softmaxCEColumnsKernel<<<blocks(cols), 256>>>(partials, softmaxOut, pred, target,
                                                      rows, cols, scale);
        cudaDeviceSynchronize();
    }

    void adamStep(float* w, float* m, float* v, const float* grad, float lr, float b1, float b2, float eps, float mCorr, float vCorr, int size){
        adamStepKernel<<<blocks(size), 256>>>(w, m, v, grad, lr, b1, b2, eps, mCorr, vCorr, size);
        cudaDeviceSynchronize();
    }
    void maxPool(float* out, int* argmaxOut, const float* in, int in_C, int in_H, int in_W, int kH, int kW, int poolH, int poolW, int N){
        int size = in_C * poolH * poolW * N;
        maxPoolKernel<<<blocks(size), 256>>>(out, argmaxOut, in, in_C, in_H, in_W, kH, kW, poolH, poolW, N, size);
        cudaDeviceSynchronize();
    }

    void permuteConvOut(float* out, const float* in, int out_C, int outH, int outW, int N, bool inverse){
        int size = out_C * outH * outW * N;
        permuteConvOutKernel<<<blocks(size), 256>>>(out, in, out_C, outH, outW, N, inverse, size);
        cudaDeviceSynchronize();
    }

}