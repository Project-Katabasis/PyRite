#pragma once
#define PYRITE_MAX_RANK 8

struct StridedDims { int shape[PYRITE_MAX_RANK]; int strides[PYRITE_MAX_RANK]; int rank; };



//elementwise
__global__ void elementwiseAdd(float *c, const float *a, const float *b, int size);

__global__ void elementwiseSub(float *c, const float *a, const float *b, int size);
__global__ void scalarMulKernel(float *c, const float *a, float scalar, int size);
__global__ void scalarAddKernel(float *c, const float *a, float scalar, int size);
__global__ void elementwiseMulKernel(float *c, float *a, float *b, int size);
__global__ void elementwiseDiv(float *c, const float *a, const float *b, int size);
__global__ void elementwiseRelu(float *c, float *a, int size);
__global__ void reluBackwardKernel(float *c, float *grad, float *a, int size);
__global__ void elementwiseLeakyRelu(float *c, float *a, float slope, int size);
__global__ void leakyReluBackwardKernel(float *c, float *grad, float *a, float slope, int size);
__global__ void elementwiseSigmoid(float *c, float *a, int size);
__global__ void sigmoidBackwardKernel(float *c, float *grad, float *a, int size);
__global__ void transposeKernel(float *c, float *a, int rows, int cols, int size);
__global__ void contiguousKernel(float* out, const float* in, StridedDims d, int size);
__global__ void broadcastKernel(float *c, float *a, int outCols, int size);
__global__ void sqrtKernel(float *c, const float *a, int size);
__global__ void logKernel(float *c, const float *a, int size);
__global__ void subScaledKernel(float *c, const float *a, const float *b, float scale, int size);
__global__ void addScaledKernel(float *c, const float *a, const float *b, float scale, int size);

__global__ void scatterAddKernel(float *c, const int* indices, const float* source, int size);

//matMul
__global__ void naiveMatMul(float *C, const float *A, const float *B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride);
__global__ void tiledMatMul(float *C, const float *A, const float *B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride);

//convolutional operations
__global__ void im2colKernel(
    float* out,          // output: [col_len, n_cols] row-major
    const float* input,  // input: [in_C*in_H*in_W, N] row-major
    int in_C, int in_H, int in_W,
    int kH, int kW,
    int stride, int pad,
    int outH, int outW,
    int N,
    int col_len, int n_cols,
    int out_size
);

__global__ void col2imKernel(
    float* grad_input,   // output: [in_C*in_H*in_W, N]
    const float* cols,   // input: [col_len, n_cols]
    int in_C, int in_H, int in_W,
    int kH, int kW,
    int stride, int pad,
    int outH, int outW,
    int N,
    int col_len, int n_cols,
    int out_size
);

__global__ void maxPoolKernel(float* out, int* argmaxOut, const float* in, int in_C, int in_H, int in_W, int kH, int kW, int poolH, int poolW, int N, int size);
__global__ void permuteConvOutKernel(float* out, const float* in, int out_C, int outH, int outW, int N, bool inverse, int size);

__global__ void naiveColSum(float* out, const float* in, int rows, int cols);

__global__ void naiveSoftmax(float* out, const float* in, int rows, int cols);

__global__ void softmaxCEColumnsKernel(float* partials, float* softmaxOut, const float* pred,
                                       const float* target, int rows, int cols, float scale);

__global__ void naiveColSelect(float* out, const float* in, const int* indices, int n_rows, int n_cols_in, int batch_size);

//Reductions 


// Optimizers
// Fused Adam. Updates w, m and v in place; grad is read-only.
__global__ void adamStepKernel(float* w, float* m, float* v, const float* grad,float lr, float b1, float b2, float eps, float mCorr, float vCorr, int size);