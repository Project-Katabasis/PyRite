// BatchNorm2D correctness by NUMERICAL gradient check.
//
// The adjoint trick used for ConvTranspose2D does not apply here: BatchNorm is
// not linear in x, because mu and var themselves depend on x. So instead we
// perturb one element at a time and compare the measured change in a scalar
// objective against the analytic gradient.
//
//   L      = sum(y * y_weight)         (an arbitrary fixed linear read-out)
//   dL/dx  = backward(y_weight)
//   numeric= (L(x+h) - L(x-h)) / 2h
//
// This is the check that catches a backward missing its two mean terms: that
// error leaves the forward correct and the gradient merely *wrong*, which no
// amount of eyeballing a loss curve will reveal.
#include <cstdio>
#include <cmath>
#include <vector>
#include "pyrite/tensor.h"
#include "pyrite/layers/batchNorm2d.h"

static int fails = 0;

static float objective(BatchNorm2D& bn, const Tensor& x, const Tensor& w) {
    Tensor y = bn.forward(x);
    Tensor p = Tensor::elementMul(y, w).to(Device::CPU);
    double s = 0.0;
    for (int i = 0; i < p.size(); i++) s += p.at(i);
    return (float)s;
}

static void report(const char* tag, float analytic, float numeric, float tol) {
    float denom = fmaxf(1e-3f, fmaxf(fabsf(analytic), fabsf(numeric)));
    bool ok = fabsf(analytic - numeric) / denom < tol;
    if (!ok) fails++;
    printf("  %-22s %-6s analytic %+.5f  numeric %+.5f\n",
           tag, ok ? "OK" : "FAIL", analytic, numeric);
}

int main() {
    printf("BatchNorm2D — numerical gradient check\n\n");
    Tensor::setDevice(Device::CPU);         // finite differences need CPU precision

    const int C = 3, H = 2, Wd = 2, N = 4;
    const int ROWS = C * H * Wd;
    const float h = 1e-3f;

    std::vector<float> xd(ROWS * N), wd(ROWS * N);
    for (int i = 0; i < ROWS * N; i++) {
        xd[i] = 0.7f * sinf(0.9f * i) + 0.3f * cosf(0.4f * i);   // spread, non-degenerate
        wd[i] = 0.5f * cosf(0.6f * i) - 0.2f;
    }
    Tensor w(wd, {ROWS, N});

    BatchNorm2D bn(C, H, Wd);

    // analytic gradients: one forward to populate the caches, then backward
    Tensor x(xd, {ROWS, N});
    bn.forward(x);
    Tensor dx = bn.backward(w).to(Device::CPU);
    auto p = bn.parameters();
    Tensor dgamma = p[0].second->to(Device::CPU);
    Tensor dbeta  = p[1].second->to(Device::CPU);

    printf("d(loss)/dx at a few positions:\n");
    for (int idx : {0, 5, 7, ROWS * N - 1}) {
        std::vector<float> plus = xd, minus = xd;
        plus[idx]  += h;
        minus[idx] -= h;
        float lp = objective(bn, Tensor(plus,  {ROWS, N}), w);
        float lm = objective(bn, Tensor(minus, {ROWS, N}), w);
        char tag[32]; snprintf(tag, sizeof tag, "dx[%d]", idx);
        report(tag, dx.at(idx), (lp - lm) / (2 * h), 2e-2f);
    }

    // gamma and beta: perturb the parameter itself
    printf("d(loss)/dgamma and d(loss)/dbeta:\n");
    for (int c = 0; c < C; c++) {
        {   Tensor& g = *p[0].first;
            float orig = g.at(c);
            std::vector<float> gp(C), gm(C);
            for (int k = 0; k < C; k++) gp[k] = gm[k] = g.at(k);
            gp[c] = orig + h;  gm[c] = orig - h;
            Tensor saved = g;
            g = Tensor(gp, {C, 1});  float lp = objective(bn, x, w);
            g = Tensor(gm, {C, 1});  float lm = objective(bn, x, w);
            g = saved;
            char tag[32]; snprintf(tag, sizeof tag, "dgamma[%d]", c);
            report(tag, dgamma.at(c), (lp - lm) / (2 * h), 2e-2f);
        }
        {   Tensor& b = *p[1].first;
            std::vector<float> bp(C), bm(C);
            for (int k = 0; k < C; k++) bp[k] = bm[k] = b.at(k);
            bp[c] += h;  bm[c] -= h;
            Tensor saved = b;
            b = Tensor(bp, {C, 1});  float lp = objective(bn, x, w);
            b = Tensor(bm, {C, 1});  float lm = objective(bn, x, w);
            b = saved;
            char tag[32]; snprintf(tag, sizeof tag, "dbeta[%d]", c);
            report(tag, dbeta.at(c), (lp - lm) / (2 * h), 2e-2f);
        }
    }

    // structural: the forward must actually normalise
    printf("forward statistics:\n");
    {
        BatchNorm2D fresh(C, H, Wd);                 // gamma=1, beta=0 -> pure normalise
        Tensor y = fresh.forward(x).to(Device::CPU);
        const int M = H * Wd * N;
        bool ok = true;
        for (int c = 0; c < C; c++) {
            double mean = 0.0, sq = 0.0;
            for (int s = 0; s < H * Wd; s++)
                for (int n = 0; n < N; n++) {
                    float v = y.at((c * H * Wd + s) * N + n);
                    mean += v; sq += (double)v * v;
                }
            mean /= M;  double var = sq / M - mean * mean;
            if (fabs(mean) > 1e-3 || fabs(var - 1.0) > 1e-2) ok = false;
            printf("    channel %d: mean %+.6f  var %.6f\n", c, mean, var);
        }
        if (!ok) fails++;
        printf("  %-22s %-6s each channel ~N(0,1)\n", "normalisation", ok ? "OK" : "FAIL");
    }

    printf("\n%d check(s) failed\n", fails);
    return fails == 0 ? 0 : 1;
}
