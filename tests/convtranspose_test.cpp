// ConvTranspose2D correctness, via the adjoint (dot-product) identity.
//
// forward() is a linear operator A. backward() is its transpose, by definition —
// "transposed convolution" literally means the transpose of the convolution
// operator. For any linear A and any x, y:
//
//     <A x, y>  ==  <x, A^T y>
//
// so forward and backward must satisfy
//
//     sum(forward(x) * y)  ==  sum(x * backward(y))
//
// The output is also linear in W, which gives a second identity for free:
//
//     sum(forward(x) * y)  ==  sum(W * dW)
//
// Together these pin down the index arithmetic and the operand orientation in
// both directions without needing a hand-computed reference. An error in the
// permute, the im2col/col2im pairing, or the matmul operand order breaks one
// of the two sums.
#include <cstdio>
#include <cmath>
#include <vector>
#include "pyrite/tensor.h"
#include "pyrite/layers/convTranspose2d.h"
#include "pyrite/layers/conv2d.h"

static int fails = 0;

static float dot(const Tensor& a, const Tensor& b) {
    Tensor x = a.contiguous().to(Device::CPU);
    Tensor y = b.contiguous().to(Device::CPU);
    double s = 0.0;
    for (int i = 0; i < x.size(); i++) s += (double)x.at(i) * (double)y.at(i);
    return (float)s;
}

static void check(const char* tag, float a, float b) {
    float denom = fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
    bool ok = fabsf(a - b) / denom < 1e-4f;
    if (!ok) fails++;
    printf("  %-26s %-6s  %.6f vs %.6f\n", tag, ok ? "OK" : "FAIL", a, b);
}

static void adjointTest(const char* name, int in_C, int inH, int inW,
                        int out_C, int kH, int kW, int stride, int pad, int N) {
    ConvTranspose2D ct(in_C, inH, inW, out_C, kH, kW, stride, pad);

    int outH = (inH - 1) * stride - 2 * pad + kH;
    int outW = (inW - 1) * stride - 2 * pad + kW;

    Tensor x = Tensor::random({in_C * inH * inW, N}, -1.0f, 1.0f);
    Tensor Ax = ct.forward(x);

    printf("%s: [%d,%d,%d] -> [%d,%d,%d]  (stride %d, pad %d)\n",
           name, in_C, inH, inW, out_C, outH, outW, stride, pad);

    bool shapeOk = Ax.shape()[0] == out_C * outH * outW && Ax.shape()[1] == N;
    if (!shapeOk) fails++;
    printf("  %-26s %-6s  got [%d,%d] want [%d,%d]\n", "output shape",
           shapeOk ? "OK" : "FAIL", Ax.shape()[0], Ax.shape()[1], out_C * outH * outW, N);

    Tensor y = Tensor::random(Ax.shape(), -1.0f, 1.0f);
    Tensor ATy = ct.backward(y);

    bool gradShapeOk = ATy.shape()[0] == in_C * inH * inW && ATy.shape()[1] == N;
    if (!gradShapeOk) fails++;
    printf("  %-26s %-6s  got [%d,%d] want [%d,%d]\n", "input-grad shape",
           gradShapeOk ? "OK" : "FAIL", ATy.shape()[0], ATy.shape()[1], in_C * inH * inW, N);

    if (shapeOk && gradShapeOk) {
        float lhs = dot(Ax, y);
        check("<Ax,y> == <x,A^T y>", lhs, dot(x, ATy));

        auto p = ct.parameters();                  // {{&W, &dW}}
        check("<Ax,y> == <W,dW>", lhs, dot(*p[0].first, *p[0].second));
    }
    printf("\n");
}

int main() {
    printf("ConvTranspose2D — adjoint identities\n\n");

    adjointTest("1->1 3x3 s1",  1, 4, 4, 1, 3, 3, 1, 0, 2);
    adjointTest("2->3 3x3 s1",  2, 5, 5, 3, 3, 3, 1, 0, 3);
    adjointTest("3->2 2x2 s2",  3, 4, 4, 2, 2, 2, 2, 0, 2);   // stride 2: upsampling
    adjointTest("1->4 4x4 s2",  1, 7, 7, 4, 4, 4, 2, 1, 2);   // stride 2 + padding

    // Conv2D satisfies the same identity — if this fails, the test is wrong,
    // not the layer.
    printf("Conv2D (control — the same identity must hold)\n");
    {
        const int C = 2, H = 6, Wd = 6, OC = 3, k = 3, N = 2;
        Conv2D cv(C, H, Wd, OC, k, k, 1, 0);
        Tensor x = Tensor::random({C * H * Wd, N}, -1.0f, 1.0f);
        Tensor Ax = cv.forward(x);
        Tensor y = Tensor::random(Ax.shape(), -1.0f, 1.0f);
        Tensor ATy = cv.backward(y);
        // Conv2D has a bias, so <Ax,y> picks up a bias term; compare the
        // input-gradient identity only, with the bias contribution removed.
        auto p = cv.parameters();
        float biasTerm = dot(*p[1].first, *p[1].second);
        check("<Ax,y> - bias == <x,A^T y>", dot(Ax, y) - biasTerm, dot(x, ATy));
    }

    printf("\n%d check(s) failed\n", fails);
    return fails == 0 ? 0 : 1;
}
