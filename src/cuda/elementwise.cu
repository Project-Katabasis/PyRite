#include <stdio.h>
#include <cuda_runtime.h>
#include <cmath>
#include "pyrite/cuda/kernels.cuh"   // StridedDims

__global__ void elementwiseAdd(float *c, const float *a, const float *b, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = a[i] + b[i];
    }
}
__global__ void elementwiseDiv(float *c, const float *a, const float *b, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = a[i]/b[i];
    }
}

__global__ void elementwiseSub(float *c, const float *a, const float *b, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = a[i] - b[i];
    }
}

__global__ void scalarMulKernel(float *c, const float *a, float scalar, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = a[i] * scalar;
    }
}

__global__ void scalarAddKernel(float *c, const float *a, float scalar, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = a[i] + scalar;
    }
}

__global__ void subScaledKernel(float *c, const float *a, const float *b, float scale, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = (a[i] - b[i]) * scale;
    }
}

__global__ void addScaledKernel(float *c, const float *a, const float *b, float scale, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = (a[i] + b[i]) * scale;
    }
}


__global__ void elementwiseMulKernel(float *c, float *a, float *b, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i<size){
        c[i] = a[i] * b[i];
    }
}


__global__ void elementwiseRelu(float *c, float *a, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i < size){
        c[i] = fmaxf(a[i], 0.0f);
    }
}

__global__ void reluBackwardKernel(float *c, float *grad, float *a, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < size){
        c[i] = a[i] > 0 ? grad[i] : 0.0f;
    }
}

__global__ void elementwiseLeakyRelu(float *c, float *a, float slope, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < size){
        c[i] = a[i] > 0.0f ? a[i] : slope * a[i];
    }
}

__global__ void leakyReluBackwardKernel(float *c, float *grad, float *a, float slope, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < size){
        c[i] = grad[i] * (a[i] > 0.0f ? 1.0f : slope); 
    }
}


__global__ void elementwiseSigmoid(float *c, float *a, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i < size){
        c[i] = 1.0f / (1.0f + expf(-a[i]));
    }
}

__global__ void sigmoidBackwardKernel(float *c, float *grad, float *a, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < size){
        c[i] = grad[i] * a[i] * (1.0 - a[i]);
    }
}

__global__ void transposeKernel(float *c, float *a, int rows, int cols, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i < size){
        int row = i / cols;
        int col = i % cols;
        c[col * rows + row] = a[i];
    }
}

__global__ void broadcastKernel(float *c, float *a, int outCols, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i < size){
        int input = i / outCols;
        c[i] = a[input];
    }
}

__global__ void sqrtKernel(float *c, const float *a, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = sqrtf(a[i]);
    }
}

__global__ void logKernel(float *c, const float *a, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        c[i] = log(a[i]);
    }
}

__global__ void scatterAddKernel(float *c, const int* indices, const float* source, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size){
        atomicAdd(&c[indices[i]], source[i]);
    }
}

__global__ void contiguousKernel(float* out, const float* in, StridedDims d, int size){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= size) return;

    int rem = i, src = 0;
    for(int k = d.rank - 1; k >=0; k--){
        src += (rem % d.shape[k]) * d.strides[k];
        rem /= d.shape[k];
    }
    out[i] = in[src];
}