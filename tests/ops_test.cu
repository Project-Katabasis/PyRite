// CPU-vs-CUDA differential test for the ops:: layer.
//
// Every op is run on both backends over identical inputs and the results
// compared. cpu_ops is the reference. Uses non-square shapes throughout —
// a square case makes row/column strides coincide and hides swapped
// dimensions (which is exactly how the matMul launch bug stayed hidden).
//
// Operates on raw pointers only: no Tensor, no Storage, no Allocator.
//
//   make ops_test && ./tests/ops_test
//
// Exits non-zero if any op disagrees.
#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include "pyrite/ops/cpuOps.h"
#include "pyrite/ops/cudaOps.h"

static const int R = 5, C = 3, N = R * C, INNER = 4;
static int fails = 0;

static void cmp(const char* tag, const std::vector<float>& cpu, const std::vector<float>& gpu) {
    double worst = 0; int wi = -1;
    for (size_t i = 0; i < cpu.size(); i++) {
        double d = fabs(cpu[i] - gpu[i]);
        double s = fmax(1.0, fabs(cpu[i]));
        if (d / s > worst) { worst = d / s; wi = (int)i; }
    }
    bool ok = worst < 1e-4;
    if (!ok) fails++;
    printf("  %-14s %-6s max rel err %.3e", tag, ok ? "OK" : "FAIL", worst);
    if (!ok) printf("   [%d] cpu=%g cuda=%g", wi, cpu[wi], gpu[wi]);
    printf("\n");
}

int main() {
    std::vector<float> A(N), B(N), G(N), P(N), col(R), cpu, gpu;
    for (int i = 0; i < N; i++) {
        A[i] = (i % 7) - 3.0f + 0.25f * i;
        B[i] = 1.0f + (i % 5);
        G[i] = 0.5f * i - 2.0f;
        P[i] = 0.1f + 0.3f * (i % 6);      // strictly positive: sqrt/log domain
    }
    for (int i = 0; i < R; i++) col[i] = 1.0f + i;

    float *dA, *dB, *dO, *dG; int* dI;
    cudaMalloc(&dA, 4 * N * 4); cudaMalloc(&dB, 4 * N * 4);
    cudaMalloc(&dO, 4 * N * 4); cudaMalloc(&dG, 4 * N * 4); cudaMalloc(&dI, 64);
    auto up   = [&](float* d, const std::vector<float>& h) {
        cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice); };
    auto down = [&](std::vector<float>& h, float* d, int n) {
        h.assign(n, 0); cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost); };
    up(dA, A); up(dB, B); up(dG, G);

#define PAIR(tag, n, cpucall, cudacall) {                 \
        cpu.assign(n, 0); cpucall;                        \
        cudaMemset(dO, 0, (n) * 4); cudacall;             \
        down(gpu, dO, n); cpu.resize(n);                  \
        cmp(tag, cpu, gpu); }

    printf("copy:\n");
    {   std::vector<float> rt(N, 0);
        cuda_ops::copyHostToDevice(dO, A.data(), N * 4);
        cuda_ops::copyDeviceToHost(rt.data(), dO, N * 4);
        cmp("H2D->D2H", A, rt);
        cuda_ops::copyDeviceToDevice(dB, dO, N * 4);
        down(gpu, dB, N); cpu = A; cmp("D2D", cpu, gpu);
        up(dB, B); }

    printf("elementwise / scalar:\n");
    PAIR("matAdd",     N, cpu_ops::matAdd(cpu.data(), A.data(), B.data(), N),       cuda_ops::matAdd(dO, dA, dB, N))
    PAIR("matSub",     N, cpu_ops::matSub(cpu.data(), A.data(), B.data(), N),       cuda_ops::matSub(dO, dA, dB, N))
    PAIR("elementMul", N, cpu_ops::elementMul(cpu.data(), A.data(), B.data(), N),   cuda_ops::elementMul(dO, dA, dB, N))
    PAIR("elementDiv", N, cpu_ops::elementDiv(cpu.data(), A.data(), B.data(), N),   cuda_ops::elementDiv(dO, dA, dB, N))
    PAIR("scalarMul",  N, cpu_ops::scalarMul(cpu.data(), A.data(), 2.5f, N),        cuda_ops::scalarMul(dO, dA, 2.5f, N))
    PAIR("scalarAdd",  N, cpu_ops::scalarAdd(cpu.data(), A.data(), 1.25f, N),       cuda_ops::scalarAdd(dO, dA, 1.25f, N))
    up(dA, P);
    PAIR("sqrtElm",    N, cpu_ops::sqrtElm(cpu.data(), P.data(), N),                cuda_ops::sqrtElm(dO, dA, N))
    PAIR("logElm",     N, cpu_ops::logElm(cpu.data(), P.data(), N),                 cuda_ops::logElm(dO, dA, N))
    up(dA, A);

    printf("activations:\n");
    PAIR("relu",         N, cpu_ops::relu(cpu.data(), A.data(), N),                        cuda_ops::relu(dO, dA, N))
    PAIR("reluBackward", N, cpu_ops::reluBackward(cpu.data(), G.data(), A.data(), N),      cuda_ops::reluBackward(dO, dG, dA, N))

    printf("shape:\n");
    PAIR("transpose", N, cpu_ops::transpose(cpu.data(), A.data(), R, C), cuda_ops::transpose(dO, dA, R, C))
    up(dB, col);
    PAIR("broadcast", R*C, cpu_ops::broadcast(cpu.data(), col.data(), R, C), cuda_ops::broadcast(dO, dB, R, C))
    up(dB, B);

    printf("reductions:\n");
    PAIR("colSum",  R, cpu_ops::colSum(cpu.data(), A.data(), R, C),  cuda_ops::colSum(dO, dA, R, C))
    PAIR("softmax", N, cpu_ops::softmax(cpu.data(), A.data(), R, C), cuda_ops::softmax(dO, dA, R, C))
    {   std::vector<float> x{cpu_ops::sum(A.data(), N)}, y{cuda_ops::sum(dA, N)};
        cmp("sum", x, y); }

    printf("gather / matmul:\n");
    {   int idx[2] = {2, 0};
        cpu.assign(R * 2, 0);
        cpu_ops::colSelect(cpu.data(), A.data(), R, C, idx, 2);
        cudaMemset(dO, 0, R * 2 * 4);
        cuda_ops::colSelect(dO, dA, R, C, idx, 2);
        down(gpu, dO, R * 2); cmp("colSelect", cpu, gpu); }
    {   // non-square: [R,INNER] @ [INNER,C] -> [R,C]
        std::vector<float> M(R * INNER), K(INNER * C);
        for (int i = 0; i < R * INNER; i++) M[i] = 0.5f * i - 1.0f;
        for (int i = 0; i < INNER * C; i++) K[i] = 1.0f + 0.25f * i;
        up(dA, M); up(dB, K);
        cpu.assign(R * C, 0);
        cpu_ops::matMul(cpu.data(), M.data(), K.data(), R, C, INNER);
        cudaMemset(dO, 0, R * C * 4);
        cuda_ops::matMul(dO, dA, dB, R, C, INNER);
        down(gpu, dO, R * C); cmp("matMul", cpu, gpu); }


    printf("scaled two-tensor:\n");
    up(dA, A); up(dB, B);
    PAIR("subScaled", N, cpu_ops::subScaled(cpu.data(), A.data(), B.data(), 0.25f, N),
                         cuda_ops::subScaled(dO, dA, dB, 0.25f, N))
    PAIR("addScaled", N, cpu_ops::addScaled(cpu.data(), A.data(), B.data(), 0.25f, N),
                         cuda_ops::addScaled(dO, dA, dB, 0.25f, N))

    printf("optimizer (in-place, multi-step):\n");
    {   // adamStep mutates w, m and v. Run several steps so the bias
        // corrections actually vary, and check all three buffers — an error
        // confined to v looks correct for the first step or two.
        std::vector<float> wc(N), mc(N, 0.0f), vc(N, 0.0f), gr(N);
        for (int i = 0; i < N; i++) { wc[i] = 0.1f * i - 0.5f; gr[i] = 0.3f * ((i % 5) - 2); }
        float *dW, *dM, *dV, *dGr;
        cudaMalloc(&dW, N * 4); cudaMalloc(&dM, N * 4);
        cudaMalloc(&dV, N * 4); cudaMalloc(&dGr, N * 4);
        up(dW, wc); up(dM, mc); up(dV, vc); up(dGr, gr);
        const float lr = 0.001f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        for (int t = 1; t <= 6; t++) {
            float mC = 1.0f / (1.0f - std::pow(b1, t));
            float vC = 1.0f / (1.0f - std::pow(b2, t));
            cpu_ops::adamStep(wc.data(), mc.data(), vc.data(), gr.data(),
                              lr, b1, b2, eps, mC, vC, N);
            cuda_ops::adamStep(dW, dM, dV, dGr, lr, b1, b2, eps, mC, vC, N);
        }
        down(gpu, dW, N); cmp("adamStep w", wc, gpu);
        down(gpu, dM, N); cmp("adamStep m", mc, gpu);
        down(gpu, dV, N); cmp("adamStep v", vc, gpu);
        cudaFree(dW); cudaFree(dM); cudaFree(dV); cudaFree(dGr); }

    printf("fused loss (two outputs):\n");
    {   // One-hot target, as the loss actually receives. One logit is pushed
        // to -120 on purpose: the old softmax()->logElm() path underflowed
        // there, giving log(0) = -inf and then 0 * -inf = nan.
        std::vector<float> tgt(N, 0.0f), logits = A;
        for (int j = 0; j < C; j++) tgt[(j % R) * C + j] = 1.0f;
        logits[2 * C + 1] = -120.0f;
        const float scale = -1.0f / C;
        std::vector<float> pc(C, 0.0f), sc(N, 0.0f);
        cpu_ops::softmaxCEColumns(pc.data(), sc.data(), logits.data(), tgt.data(),
                                  R, C, scale);
        float *dPart, *dSm, *dTgt, *dLog;
        cudaMalloc(&dPart, C * 4); cudaMalloc(&dSm, N * 4);
        cudaMalloc(&dTgt, N * 4);  cudaMalloc(&dLog, N * 4);
        up(dTgt, tgt); up(dLog, logits);
        cuda_ops::softmaxCEColumns(dPart, dSm, dLog, dTgt, R, C, scale);
        down(gpu, dPart, C); cmp("softmaxCE part", pc, gpu);
        down(gpu, dSm, N);   cmp("softmaxCE smax", sc, gpu);
        bool finite = true;
        for (int j = 0; j < C; j++) if (!std::isfinite(pc[j])) finite = false;
        for (int i = 0; i < N; i++) if (!std::isfinite(sc[i])) finite = false;
        if (!finite) fails++;
        printf("  %-14s %-6s logit of -120 stays finite (nan regression)\n",
               "no-nan", finite ? "OK" : "FAIL");
        cudaFree(dPart); cudaFree(dSm); cudaFree(dTgt); cudaFree(dLog); }

    printf("\n%d op(s) disagree between CPU and CUDA\n", fails);
    return fails == 0 ? 0 : 1;
}
