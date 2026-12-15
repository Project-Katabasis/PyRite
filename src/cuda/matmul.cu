#include <stdio.h>
#include <cuda_runtime.h>


__global__ void naiveMatMul(float *C, const float *A, const float *B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride){
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if(row < rows && col < cols){
        float sum = 0.0f;
        for(int l = 0; l < inner; l++){
            sum += A[row*aRowStride + l*aColStride] * B[l*bRowStride + col*bColStride];
        }
        C[row*cols + col] = sum;
    }
}

#define TILE_SIZE 16

__global__ void tiledMatMul(float *C, const float *A, const float *B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride){
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    for(int t = 0; t < (inner + TILE_SIZE - 1) / TILE_SIZE; t++){

        if(row < rows && t * TILE_SIZE + threadIdx.x < inner)
            tileA[threadIdx.y][threadIdx.x] = A[row * aRowStride + (t * TILE_SIZE + threadIdx.x) * aColStride];
        else
            tileA[threadIdx.y][threadIdx.x] = 0.0f;

        if(t * TILE_SIZE + threadIdx.y < inner && col < cols)
            tileB[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * bRowStride + col * bColStride];
        else
            tileB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for(int i = 0; i < TILE_SIZE; i++)
            sum += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];

        __syncthreads();
    }

    if(row < rows && col < cols)
        C[row * cols + col] = sum;
}