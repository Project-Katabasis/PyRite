#include <stdio.h>
#include <cuda_runtime.h>

__global__ void adamStepKernel(float* w, float* m, float* v, const float* grad, float lr, float b1, float b2, float eps, float mCorr, float vCorr, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){ //almost exact replacement of CPU implementation in parallel
        float g = grad[i];
        m[i] = b1 * m[i] + (1.0f - b1) * g;          // momentum: EMA of grad
        v[i] = b2 * v[i] + (1.0f - b2) * g * g;      // velocity: EMA of grad^2
        float mHat = m[i] * mCorr;                   // bias-corrected, reads NEW m
        float vHat = v[i] * vCorr;                   // bias-corrected, reads NEW v
        w[i] -= lr * (mHat / (sqrtf(vHat) + eps));   // eps OUTSIDE the sqrt
    }
}