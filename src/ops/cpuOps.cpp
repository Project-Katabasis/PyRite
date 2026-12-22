#include "pyrite/memory/device.h"
#include "pyrite/ops/cpuOps.h"
#include <cmath>        // expf
#include <functional>   // std::function
#include <limits>       // std::numeric_limits
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cpu_ops{

    void copy(void* dst, const void* src, size_t bytes){
        std::memcpy(dst, src, bytes);
    }

    void matMul(float* C, const float* A, const float* B, int rows, int cols, int inner, int aRowStride, int aColStride, int bRowStride, int bColStride){
        

        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                float s = 0.0f;
                for (int k = 0; k < inner; k++) {
                     s+= A[i*aRowStride + k*aColStride] * B[k*bRowStride + j*bColStride];
                }
                C[i * cols + j] = s;
            }
        }

    }

    void matAdd(float* C, const float* A, const float* B, int size){
        for (int i = 0; i < size; i++) {
            C[i] = A[i] + B[i];
        }
    }
    void matSub(float* C, const float* A, const float* B, int size){
        for (int i = 0; i < size; i++) {
            C[i] = A[i] - B[i];
        }
    }

    // ── Elementwise operations ────────────────────────────────────────────────
    void scalarMul(float* out, const float* in, float scalar, int size){
        for(int i = 0; i < size; i++){
            out[i] = in[i] * scalar;
        }
    }
    void scalarAdd(float* out, const float* in, float scalar, int size){
        for(int i = 0; i < size; i++){
            out[i] = in[i] + scalar;
        }
    }

    void subScaled(float* out, const float* a, const float* b, float scale, int size){
        for(int i = 0; i < size; i++){
            out[i] = (a[i] - b[i]) * scale;
        }
    }

    void addScaled(float* out, const float* a, const float* b, float scale, int size){
        for(int i = 0; i < size; i++){
            out[i] = (a[i] + b[i]) * scale;
        }
    }

    void elementMul(float* C, const float* A, const float* B, int size){
        for(int i = 0; i < size; i++){
            C[i] = A[i] * B[i];
        }
    }
    void elementDiv(float* C, const float* A, const float* B, int size){
        for(int i = 0; i < size; i++){
            C[i] = A[i] / B[i];
        }
    }

    void sqrtElm(float* out, const float* in, int size) {
        for (int i = 0; i < size; i++){
            out[i] = sqrtf(in[i]);
        }
    }

    void logElm(float* out, const float* in, int size) {
        for (int i = 0; i < size; i++){
            out[i] = log(in[i]);
        }
    }

    // ── Shape operations ──────────────────────────────────────────────────────
    void transpose(float* out, const float* in, int rows, int cols){
        for(int i = 0; i < rows; i ++){
            for(int j = 0; j < cols; j ++){
                out[j * rows+ i] = in[j + cols * i];
            }
        }
    }
    
    void broadcast(float* out, const float* in, int rows, int out_cols){
        for(int i = 0; i < rows; i++){
            for(int j = 0; j < out_cols; j++){
                out[i * out_cols + j] = in[i];
            }
        }
    }

    void contiguous(float* out, const float* in, const std::vector<int>& shape, const std::vector<int>& strides, int size){
        for (int i = 0; i < size; i++) {
            int rem = i, src = 0;
            for (int k = (int)shape.size() - 1; k >= 0; k--) {
                src += (rem % shape[k]) * strides[k];
                rem /= shape[k];
            }
            out[i] = in[src];
        }
    }


    // ── Reductions ────────────────────────────────────────────────────────────
    void colSum(float* out, const float* in, int rows, int cols){
        for(int i = 0; i < rows; i ++){
            out[i] = 0.0f;
            for(int j = 0; j < cols; j++){
                out[i] += in[i * cols + j];
            }
        }
    }
    float sum(const float* in, int size){
        float result = 0;
        for(int i = 0; i < size; i++){
            result += in[i];
        }
        return result;
    }

    void softmax(float* out, const float* in, int rows, int cols){
        for (int j = 0; j < cols; j++) {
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


    // ── Convolution ───────────────────────────────────────────────────────────
    void im2col(float* out, const float* input, int in_C, int in_H, int in_W, int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols){
        for(int n = 0; n < N; n++){
            for(int out_row = 0; out_row < outH; out_row++){

                for(int out_col = 0; out_col < outW; out_col++){

                    int result_col = n * outH * outW + out_row * outW + out_col;

                    for(int out_c = 0; out_c < in_C; out_c++){
                        
                        for(int kernel_row = 0; kernel_row < kH; kernel_row++){

                            int ih = out_row * stride - pad + kernel_row;

                            for(int kernel_col = 0; kernel_col < kW; kernel_col++){

                                int iw = out_col * stride - pad + kernel_col;

                                int result_row = out_c * kH * kW + kernel_row * kW + kernel_col;

                                if(ih >= 0 && ih < in_H && iw >= 0 && iw < in_W){
                                    out[result_row * n_cols + result_col] = input[(out_c * in_H * in_W + ih * in_W + iw) * N + n];
                                }
                                else {
                                    out[result_row * n_cols + result_col] = 0.0f;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    void col2im(float* grad_input, const float* cols, int in_C, int in_H, int in_W, int kH, int kW, int stride, int pad, int outH, int outW, int N, int n_cols){
        std::memset(grad_input, 0, (size_t)in_C * in_H * in_W * N * sizeof(float));
        for(int n = 0; n < N; n++){
            for(int out_row = 0; out_row < outH; out_row++){

                for(int out_col = 0; out_col < outW; out_col++){

                    int result_col = n * outH * outW + out_row * outW + out_col;

                    for(int out_c = 0; out_c < in_C; out_c++){

                        for(int kernel_row = 0; kernel_row < kH; kernel_row++){

                            int ih = out_row * stride - pad + kernel_row;

                            for(int kernel_col = 0; kernel_col < kW; kernel_col++){

                                int iw = out_col * stride - pad + kernel_col;

                                int result_row = out_c * kH * kW + kernel_row * kW + kernel_col;

                                if(ih >= 0 && ih < in_H && iw >= 0 && iw < in_W){
                                    grad_input[(out_c * in_H * in_W + ih * in_W + iw) * N + n] += cols[result_row * n_cols + result_col];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ── Misc ──────────────────────────────────────────────────────────────────
    void funcApply(float* out, const float* in, int size, const std::function<float(float)>& fn){
        for(int i = 0; i < size; i++){
            out[i] = fn(in[i]);
        }
    }

    void scatterAdd(float* target, const int* indices, const float* source, int size){
        for (int i = 0; i < size; i++) {
            target[indices[i]] += source[i];
        }
    }

    void relu(float* out, const float* in, int size){
    for (int i = 0; i < size; i++) out[i] = in[i] > 0.0f ? in[i] : 0.0f;
    }

    void reluBackward(float* out, const float* grad, const float* in, int size){
        for (int i = 0; i < size; i++) out[i] = in[i] > 0.0f ? grad[i] : 0.0f;
    }

    void leakyRelu(float* out, const float* in, float slope, int size){
        for (int i = 0; i < size; i++) out[i] = in[i] > 0.0f ? in[i] : slope * in[i];
    }

    void leakyReluBackward(float* out, const float* grad, const float* in, float slope, int size){
        for (int i = 0; i < size; i++) out[i] = grad[i] * ( in[i] > 0.0f ? 1.0f : slope);
    }

    void sigmoid(float* out, const float* in, int size){
        for (int i = 0; i < size; i++) out[i] = 1.0f / (1.0f + expf(-in[i]));
    }

    void sigmoidBackward(float* out, const float* grad, const float* s, int size){
        for (int i = 0; i < size; i++) out[i] = grad[i] * s[i] * (1.0f - s[i]);
    }

    int argmax(const float* in, int size){
        float max_val = std::numeric_limits<float>::lowest();  // need these
        int max_idx = 0;
        for (int i = 0; i < size; i++) {
            if (in[i] > max_val) {
                max_val = in[i];
                max_idx = i;
            }
        }
        return max_idx;
    }

    void colSelect(float* out, const float* in, int rows, int in_cols, const int* indices, int n_cols){
        for(int j = 0; j < n_cols; j++){
            int col = indices[j];
            for(int i = 0; i < rows; i++){
                out[i * n_cols + j] = in[i * in_cols + col];
            }
        }
    }

    void reorder(float* out, const float* in, const int* dst_to_src, int size){
        for (int dst = 0; dst < size; dst++) {
            out[dst] = in[dst_to_src[dst]];
        }    
    }

    // Column-wise softmax + cross-entropy in one pass.
    // Writes the full softmax matrix (backward() needs it) and one scaled
    // loss contribution per column. log-softmax is computed as
    // (x - max - log(sumexp)) rather than log(softmax(x)): sumexp always
    // contains exp(0)=1 from the max element, so log(sumexp) is finite and
    // we never take the log of a probability that underflowed to zero.
    void softmaxCEColumns(float* partials, float* softmaxOut, const float* pred,
                          const float* target, int rows, int cols, float scale){
        for (int j = 0; j < cols; j++) {
            float m = pred[j];                                  // pred[0 * cols + j]
            for (int i = 1; i < rows; i++)
                m = fmaxf(m, pred[i * cols + j]);

            float denom = 0.0f;
            for (int i = 0; i < rows; i++)
                denom += expf(pred[i * cols + j] - m);

            float logDenom = logf(denom);
            float acc = 0.0f;
            for (int i = 0; i < rows; i++) {
                int k = i * cols + j;
                softmaxOut[k] = expf(pred[k] - m) / denom;
                acc += target[k] * (pred[k] - m - logDenom);    // target * log-softmax
            }
            partials[j] = acc * scale;
        }
    }

    void adamStep(float* w, float* m, float* v, const float* grad, float lr, float b1, float b2, float eps, float mCorr, float vCorr, int size){
        for (int i = 0; i < size; i++) {
            float g = grad[i];
            m[i] = b1 * m[i] + (1.0f - b1) * g;          // adam.cpp:29
            v[i] = b2 * v[i] + (1.0f - b2) * g * g;      // adam.cpp:30
            float mHat = m[i] * mCorr;                   // adam.cpp:32
            float vHat = v[i] * vCorr;                   // adam.cpp:33
            w[i] -= lr * (mHat / (sqrtf(vHat) + eps));   // adam.cpp:35-37
        }
    }
    
    // Rearranges the conv matmul result between two layouts of the same data:
    //   layout A = [out_C, outH*outW*N]   (what W @ im2col produces)
    //   layout B = [out_C*outH*outW, N]   (what the next layer expects)
    // inverse == false : A -> B (forward)
    // inverse == true  : B -> A (backward)
    // Non-overlapping max pooling. Two outputs: the pooled values, and the
    // flat input index that won each window (backward routes the gradient there).
    void maxPool(float* out, int* argmaxOut, const float* in, int in_C, int in_H, int in_W,
                 int kH, int kW, int poolH, int poolW, int N){
        for(int batch = 0; batch < N; batch++){
            for(int c = 0; c < in_C; c++){
                for(int ph = 0; ph < poolH; ph++){
                    for(int pw = 0; pw < poolW; pw++){
                        float max_val = std::numeric_limits<float>::lowest();
                        int max_idx = -1;
                        for(int kh = 0; kh < kH; kh++){
                            for(int kw = 0; kw < kW; kw++){
                                int in_idx = (c * in_H * in_W + (ph * kH + kh) * in_W + (pw * kW + kw)) * N + batch;
                                if(in[in_idx] > max_val){
                                    max_val = in[in_idx];
                                    max_idx = in_idx;
                                }
                            }
                        }
                        int out_idx = (c * poolH * poolW + ph * poolW + pw) * N + batch;
                        out[out_idx] = max_val;
                        argmaxOut[out_idx] = max_idx;
                    }
                }
            }
        }
    }

    void permuteConvOut(float* out, const float* in, int out_C, int outH, int outW, int N, bool inverse){
        for(int c = 0; c < out_C; c++){
            for(int n = 0; n < N; n++){
                for(int ph = 0; ph < outH; ph++){
                    for(int pw = 0; pw < outW; pw++){
                        int a = c * (outH*outW*N) + n * outH*outW + ph * outW + pw;
                        int b = (c * outH*outW + ph*outW + pw) * N + n;
                        if (inverse) out[a] = in[b];
                        else         out[b] = in[a];
                    }
                }
            }
        }
    }
}