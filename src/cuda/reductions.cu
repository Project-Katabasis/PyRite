#include <stdio.h>
#include <cuda_runtime.h>

__global__ void naiveColSum(float* out, const float* in, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++)
            sum += in[i * cols + j];
        out[i] = sum;
    }
}

__global__ void naiveSoftmax(float* out, const float* in, int rows, int cols) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < cols) {
        float maxv = in[j];                          // in[0 * cols + j]
        for (int i = 1; i < rows; i++)
            maxv = fmaxf(maxv, in[i * cols + j]);
        float denom = 0.0f;
        for (int i = 0; i < rows; i++)
            denom += expf(in[i * cols + j] - maxv);
        for (int i = 0; i < rows; i++)
            out[i * cols + j] = expf(in[i * cols + j] - maxv) / denom;
    }
}

__global__ void naiveColSelect(float* out, const float* in, const int* indices, int n_rows, int n_cols_in, int batch_size) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < batch_size && row < n_rows)
        out[row * batch_size + col] = in[row * n_cols_in + indices[col]];
}