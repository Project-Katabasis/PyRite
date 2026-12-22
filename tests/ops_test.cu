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


// Runs a CUDA op that may not have a kernel yet. Returns false (and reports
// SKIP) if it throws, so these cases activate on their own as kernels land.
template <class F>
static bool tryCuda(const char* tag, F f) {
    try { f(); }
    catch (const std::exception&) {
        printf("  %-14s %-6s no CUDA kernel yet\n", tag, "SKIP");
        return false;
    }
    return true;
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
        // contiguous [R,INNER] has strides (INNER,1); [INNER,C] has (C,1)
        cpu.assign(R * C, 0);
        cpu_ops::matMul(cpu.data(), M.data(), K.data(), R, C, INNER, INNER, 1, C, 1);
        cudaMemset(dO, 0, R * C * 4);
        cuda_ops::matMul(dO, dA, dB, R, C, INNER, INNER, 1, C, 1);
        down(gpu, dO, R * C); cmp("matMul", cpu, gpu); }

    printf("matmul with a transposed operand:\n");
    {   // Mt is stored [INNER,R] contiguous. Viewed as [R,INNER] transposed its
        // strides are (1,INNER_storage_row) = (1,R) — which is exactly what
        // Tensor::transpose(0,1) produces. The product must equal the one above.
        std::vector<float> M(R * INNER), Mt(INNER * R), K(INNER * C);
        for (int i = 0; i < R * INNER; i++) M[i] = 0.5f * i - 1.0f;
        for (int r = 0; r < R; r++)                       // Mt = transpose(M)
            for (int c = 0; c < INNER; c++) Mt[c * R + r] = M[r * INNER + c];
        for (int i = 0; i < INNER * C; i++) K[i] = 1.0f + 0.25f * i;

        // reference: contiguous M, computed independently
        std::vector<float> want(R * C, 0.0f);
        cpu_ops::matMul(want.data(), M.data(), K.data(), R, C, INNER, INNER, 1, C, 1);

        // same product, but reading Mt through transposed strides
        std::vector<float> viaT(R * C, 0.0f);
        cpu_ops::matMul(viaT.data(), Mt.data(), K.data(), R, C, INNER, 1, R, C, 1);
        cmp("matMul A^T cpu", want, viaT);

        float *dMt, *dK2;
        cudaMalloc(&dMt, INNER * R * 4); cudaMalloc(&dK2, INNER * C * 4);
        up(dMt, Mt); up(dK2, K);
        cudaMemset(dO, 0, R * C * 4);
        cuda_ops::matMul(dO, dMt, dK2, R, C, INNER, 1, R, C, 1);
        down(gpu, dO, R * C); cmp("matMul A^T gpu", want, gpu);
        cudaFree(dMt); cudaFree(dK2); }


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


    printf("conv layout permute:\n");
    {   // [out_C, outH*outW*N] <-> [out_C*outH*outW, N], same elements reordered
        const int oc = 3, oh = 2, ow = 2, n = 4;
        const int total = oc * oh * ow * n;
        std::vector<float> src(total);
        for (int i = 0; i < total; i++) src[i] = 1.0f + i;

        // A permutation is a bijection, so forward-then-inverse is the identity.
        // That checks the index math without hand-computing the target layout.
        std::vector<float> fwd(total, 0.0f), back(total, 0.0f);
        cpu_ops::permuteConvOut(fwd.data(),  src.data(), oc, oh, ow, n, false);
        cpu_ops::permuteConvOut(back.data(), fwd.data(), oc, oh, ow, n, true);
        cmp("permute roundtrip", src, back);

        float *dIn, *dOut;
        cudaMalloc(&dIn, total * 4); cudaMalloc(&dOut, total * 4);
        up(dIn, src);
        if (tryCuda("permute fwd", [&]{
                cuda_ops::permuteConvOut(dOut, dIn, oc, oh, ow, n, false); })) {
            down(gpu, dOut, total); cmp("permute fwd", fwd, gpu);
        }
        cudaFree(dIn); cudaFree(dOut); }

    printf("maxpool:\n");
    {   // 1 channel, 4x4 input, 2x2 non-overlapping windows -> 2x2 out, batch 2
        const int c = 1, h = 4, w = 4, kh = 2, kw = 2, ph = 2, pw = 2, n = 2;
        const int inN = c * h * w * n, outN = c * ph * pw * n;
        std::vector<float> src(inN);
        for (int i = 0; i < inN; i++) src[i] = (float)((i * 7) % 23) - 11.0f;

        std::vector<float> vc(outN, 0.0f);
        std::vector<int>   ic(outN, -1);
        cpu_ops::maxPool(vc.data(), ic.data(), src.data(), c, h, w, kh, kw, ph, pw, n);

        // each recorded index must point at the value that was selected
        bool consistent = true;
        for (int i = 0; i < outN; i++)
            if (ic[i] < 0 || ic[i] >= inN || src[ic[i]] != vc[i]) consistent = false;
        if (!consistent) fails++;
        printf("  %-14s %-6s argmax indices point at the selected values\n",
               "maxpool idx", consistent ? "OK" : "FAIL");

        float *dIn, *dVal; int* dIdx;
        cudaMalloc(&dIn, inN * 4); cudaMalloc(&dVal, outN * 4); cudaMalloc(&dIdx, outN * 4);
        up(dIn, src);
        if (tryCuda("maxpool", [&]{
                cuda_ops::maxPool(dVal, dIdx, dIn, c, h, w, kh, kw, ph, pw, n); })) {
            down(gpu, dVal, outN); cmp("maxpool val", vc, gpu);
            std::vector<int> ig(outN); cudaMemcpy(ig.data(), dIdx, outN * 4, cudaMemcpyDeviceToHost);
            bool same = true;
            for (int i = 0; i < outN; i++) if (ig[i] != ic[i]) same = false;
            if (!same) fails++;
            printf("  %-14s %-6s\n", "maxpool idx gpu", same ? "OK" : "FAIL");
        }
        cudaFree(dIn); cudaFree(dVal); cudaFree(dIdx); }

    printf("scatterAdd:\n");
    {   // duplicate targets on purpose: the CUDA kernel must use atomicAdd
        const int tgtN = 6, srcN = 5;
        int idx[srcN] = {0, 3, 3, 5, 0};
        std::vector<float> contrib(srcN);
        for (int i = 0; i < srcN; i++) contrib[i] = 1.0f + i;

        std::vector<float> tc(tgtN, 0.0f);
        cpu_ops::scatterAdd(tc.data(), idx, contrib.data(), srcN);
        // idx {0,3,3,5,0} x contrib {1,2,3,4,5}:
        //   target[0] = 1+5 = 6,  target[3] = 2+3 = 5,  target[5] = 4
        std::vector<float> want{6.0f, 0.0f, 0.0f, 5.0f, 0.0f, 4.0f};
        cmp("scatterAdd cpu", want, tc);

        // UNCOMMENT once cuda_ops::scatterAdd exists (needs atomicAdd — the
        // duplicate indices above are what make a plain += race).
        /*
        float *dTgt, *dSrc; int* dIdx;
        cudaMalloc(&dTgt, tgtN * 4); cudaMalloc(&dSrc, srcN * 4); cudaMalloc(&dIdx, srcN * 4);
        cudaMemset(dTgt, 0, tgtN * 4);
        up(dSrc, contrib);
        cudaMemcpy(dIdx, idx, srcN * 4, cudaMemcpyHostToDevice);
        if (tryCuda("scatterAdd", [&]{
                cuda_ops::scatterAdd(dTgt, dIdx, dSrc, srcN); })) {
            down(gpu, dTgt, tgtN); cmp("scatterAdd", tc, gpu);
        }
        cudaFree(dTgt); cudaFree(dSrc); cudaFree(dIdx);
        */ }


    printf("conv buffers (result must not depend on prior contents):\n");
    {   // pad = 1, so there ARE padding positions in the im2col matrix and
        // col2im does not touch every output element. Both ops therefore have
        // to establish their own output: im2col by writing 0.0f into padding,
        // col2im by clearing before it accumulates. Relying on the caller to
        // hand over a zeroed buffer is what broke when Tensor::im2col and
        // Tensor::col2im moved from zeros() to empty(). Non-square throughout.
        const int cC = 2, cH = 4, cW = 3, kh = 3, kw = 2, st = 1, pd = 1, cN = 2;
        const int oH = (cH + 2*pd - kh) / st + 1;        // 4
        const int oW = (cW + 2*pd - kw) / st + 1;        // 4
        const int colLen = cC * kh * kw;                 // 12
        const int nCols  = oH * oW * cN;                 // 32
        const int imgN   = cC * cH * cW * cN;            // 48
        const int colN   = colLen * nCols;               // 384

        std::vector<float> img(imgN), cols(colN);
        for (int i = 0; i < imgN; i++) img[i]  = 1.0f + (i % 9) * 0.5f;
        for (int i = 0; i < colN; i++) cols[i] = 0.25f * ((i % 11) - 5);

        // What a recycled allocator block looks like. A fresh cudaMalloc
        // usually arrives zeroed, which is why this bug hides today; a caching
        // allocator hands back the previous tensor's data instead.
        const float DIRT = -7777.0f;
        const int   bigN = colN > imgN ? colN : imgN;

        float *dImg, *dCols, *dOut;
        cudaMalloc(&dImg, imgN * 4); cudaMalloc(&dCols, colN * 4);
        cudaMalloc(&dOut, bigN * 4);
        up(dImg, img); up(dCols, cols);

        auto dirty = [&](float* d, int n) {
            std::vector<float> junk(n, DIRT);
            cudaMemcpy(d, junk.data(), n * 4, cudaMemcpyHostToDevice); };

        // --- im2col: clean run is the reference, dirty run must match it ---
        std::vector<float> iref(colN, 0.0f), idirt(colN, DIRT);
        cpu_ops::im2col(iref.data(),  img.data(), cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        cpu_ops::im2col(idirt.data(), img.data(), cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        cmp("im2col cpu", iref, idirt);

        cudaMemset(dOut, 0, colN * 4);
        cuda_ops::im2col(dOut, dImg, cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        down(gpu, dOut, colN); cmp("im2col ref", iref, gpu);

        dirty(dOut, colN);
        cuda_ops::im2col(dOut, dImg, cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        down(gpu, dOut, colN); cmp("im2col gpu", iref, gpu);

        // --- col2im: accumulates, so a dirty buffer corrupts every element ---
        std::vector<float> cref(imgN, 0.0f), cdirt(imgN, DIRT);
        cpu_ops::col2im(cref.data(),  cols.data(), cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        cpu_ops::col2im(cdirt.data(), cols.data(), cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        cmp("col2im cpu", cref, cdirt);

        cudaMemset(dOut, 0, imgN * 4);
        cuda_ops::col2im(dOut, dCols, cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        down(gpu, dOut, imgN); cmp("col2im ref", cref, gpu);

        dirty(dOut, imgN);
        cuda_ops::col2im(dOut, dCols, cC, cH, cW, kh, kw, st, pd, oH, oW, cN, nCols);
        down(gpu, dOut, imgN); cmp("col2im gpu", cref, gpu);

        cudaFree(dImg); cudaFree(dCols); cudaFree(dOut); }

    printf("contiguous (general strided gather):\n");
    {   // (a) 2-D transposed view: must reproduce exactly what ops::transpose
        //     produced, since this kernel replaces that special case.
        const int r = 5, c = 3, n2 = r * c;
        std::vector<float> src2(n2);
        for (int i = 0; i < n2; i++) src2[i] = 1.0f + i;

        std::vector<float> ref(n2, 0.0f);
        cpu_ops::transpose(ref.data(), src2.data(), r, c);          // the old path

        // the same data viewed as [c,r] with transposed strides (1, c)
        std::vector<float> packed(n2, 0.0f);
        cpu_ops::contiguous(packed.data(), src2.data(), {c, r}, {1, c}, n2);
        cmp("contig 2D cpu", ref, packed);

        float *dS2, *dP2;
        cudaMalloc(&dS2, n2 * 4); cudaMalloc(&dP2, n2 * 4);
        up(dS2, src2); cudaMemset(dP2, 0, n2 * 4);
        cuda_ops::contiguous(dP2, dS2, {c, r}, {1, c}, n2);
        down(gpu, dP2, n2); cmp("contig 2D gpu", packed, gpu);
        cudaFree(dS2); cudaFree(dP2); }

    {   // (b) 3-D permute: [2,3,4] contiguous strides (12,4,1).
        //     permute({2,0,1}) -> shape [4,2,3], strides (1,12,4).
        const int A3 = 2, B3 = 3, C3 = 4, n3 = A3 * B3 * C3;
        std::vector<float> src3(n3);
        for (int i = 0; i < n3; i++) src3[i] = 1.0f + i;

        // reference computed by hand from the permutation, not by the op
        std::vector<float> want3(n3);
        for (int i = 0; i < C3; i++)
            for (int j = 0; j < A3; j++)
                for (int k = 0; k < B3; k++)
                    want3[(i * A3 + j) * B3 + k] = src3[j * (B3 * C3) + k * C3 + i];

        std::vector<float> got3(n3, 0.0f);
        cpu_ops::contiguous(got3.data(), src3.data(), {C3, A3, B3}, {1, B3 * C3, C3}, n3);
        cmp("contig 3D cpu", want3, got3);

        float *dS3, *dP3;
        cudaMalloc(&dS3, n3 * 4); cudaMalloc(&dP3, n3 * 4);
        up(dS3, src3); cudaMemset(dP3, 0, n3 * 4);
        cuda_ops::contiguous(dP3, dS3, {C3, A3, B3}, {1, B3 * C3, C3}, n3);
        down(gpu, dP3, n3); cmp("contig 3D gpu", want3, gpu);
        cudaFree(dS3); cudaFree(dP3); }

    {   // (c) stride-0 broadcast: [3,1] read as [3,4] with strides (1,0).
        //     Every column must repeat the source element.
        const int rb = 3, cb = 4, nb = rb * cb;
        std::vector<float> col3{7.0f, 8.0f, 9.0f};
        std::vector<float> wantB(nb);
        for (int i = 0; i < rb; i++) for (int j = 0; j < cb; j++) wantB[i * cb + j] = col3[i];

        std::vector<float> gotB(nb, 0.0f);
        cpu_ops::contiguous(gotB.data(), col3.data(), {rb, cb}, {1, 0}, nb);
        cmp("contig bcast cpu", wantB, gotB);

        float *dSb, *dPb;
        cudaMalloc(&dSb, rb * 4); cudaMalloc(&dPb, nb * 4);
        up(dSb, col3); cudaMemset(dPb, 0, nb * 4);
        cuda_ops::contiguous(dPb, dSb, {rb, cb}, {1, 0}, nb);
        down(gpu, dPb, nb); cmp("contig bcast gpu", wantB, gpu);
        cudaFree(dSb); cudaFree(dPb); }


    printf("sigmoid:\n");
    up(dA, A); up(dG, G);
    {   // Independent references, not just CPU-vs-CUDA. A formula that is wrong
        // the same way on both backends would pass a differential test alone.
        std::vector<float> wantF(N);
        for (int i = 0; i < N; i++) wantF[i] = 1.0f / (1.0f + expf(-A[i]));

        cpu.assign(N, 0); cpu_ops::sigmoid(cpu.data(), A.data(), N);
        cmp("sigmoid ref", wantF, cpu);

        cudaMemset(dO, 0, N * 4); cuda_ops::sigmoid(dO, dA, N);
        down(gpu, dO, N); cmp("sigmoid gpu", wantF, gpu);

        // every output must land strictly inside (0,1)
        bool ranged = true;
        for (int i = 0; i < N; i++) if (!(gpu[i] > 0.0f && gpu[i] < 1.0f)) ranged = false;
        if (!ranged) fails++;
        printf("  %-14s %-6s outputs within (0,1)\n", "sigmoid range", ranged ? "OK" : "FAIL");

        // backward takes the sigmoid OUTPUT s, not the input: d/dx = s*(1-s).
        // Passing the input instead would still run, so check against a
        // hand-computed reference rather than the other backend.
        std::vector<float> wantB(N);
        for (int i = 0; i < N; i++) wantB[i] = G[i] * wantF[i] * (1.0f - wantF[i]);

        std::vector<float> gotB(N, 0.0f);
        cpu_ops::sigmoidBackward(gotB.data(), G.data(), wantF.data(), N);
        cmp("sigmoidBwd ref", wantB, gotB);

        float* dS; cudaMalloc(&dS, N * 4); up(dS, wantF);
        cudaMemset(dO, 0, N * 4);
        cuda_ops::sigmoidBackward(dO, dG, dS, N);
        down(gpu, dO, N); cmp("sigmoidBwd gpu", wantB, gpu);

        // sanity: feeding the INPUT where the output belongs must NOT agree —
        // catches a backward that silently expects the wrong tensor.
        std::vector<float> wrong(N, 0.0f);
        cpu_ops::sigmoidBackward(wrong.data(), G.data(), A.data(), N);
        bool differs = false;
        for (int i = 0; i < N; i++) if (fabsf(wrong[i] - wantB[i]) > 1e-4f) differs = true;
        if (!differs) fails++;
        printf("  %-14s %-6s backward reads the output, not the input\n",
               "sigmoid arg", differs ? "OK" : "FAIL");
        cudaFree(dS); }


    printf("leakyRelu:\n");
    up(dA, A); up(dG, G);
    {   const float SL = 0.2f;

        std::vector<float> wantF(N);
        for (int i = 0; i < N; i++) wantF[i] = A[i] > 0.0f ? A[i] : SL * A[i];

        cpu.assign(N, 0); cpu_ops::leakyRelu(cpu.data(), A.data(), SL, N);
        cmp("leakyRelu ref", wantF, cpu);
        cudaMemset(dO, 0, N * 4); cuda_ops::leakyRelu(dO, dA, SL, N);
        down(gpu, dO, N); cmp("leakyRelu gpu", wantF, gpu);

        // slope 0 must reduce to plain relu — a free cross-check against an op
        // that is already trusted
        std::vector<float> asRelu(N, 0.0f), zeroSlope(N, 0.0f);
        cpu_ops::relu(asRelu.data(), A.data(), N);
        cpu_ops::leakyRelu(zeroSlope.data(), A.data(), 0.0f, N);
        cmp("slope 0 == relu", asRelu, zeroSlope);

        std::vector<float> wantB(N);
        for (int i = 0; i < N; i++) wantB[i] = G[i] * (A[i] > 0.0f ? 1.0f : SL);

        std::vector<float> gotB(N, 0.0f);
        cpu_ops::leakyReluBackward(gotB.data(), G.data(), A.data(), SL, N);
        cmp("leakyReluBwd ref", wantB, gotB);

        cudaMemset(dO, 0, N * 4);
        cuda_ops::leakyReluBackward(dO, dG, dA, SL, N);
        down(gpu, dO, N); cmp("leakyReluBwd gpu", wantB, gpu);

        // The whole point of the layer: negative inputs still pass gradient.
        // A copy-paste of reluBackward would zero these and look fine otherwise.
        int neg = 0, leaked = 0;
        for (int i = 0; i < N; i++)
            if (A[i] < 0.0f && G[i] != 0.0f) { neg++; if (gpu[i] != 0.0f) leaked++; }
        bool leaks = neg > 0 && leaked == neg;
        if (!leaks) fails++;
        printf("  %-14s %-6s %d/%d negative inputs still pass gradient\n",
               "leak check", leaks ? "OK" : "FAIL", leaked, neg); }

    printf("\n%d op(s) disagree between CPU and CUDA\n", fails);
    return fails == 0 ? 0 : 1;
}
