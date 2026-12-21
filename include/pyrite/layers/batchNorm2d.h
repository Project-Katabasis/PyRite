#pragma once
#include "pyrite/layers/layer.h"
#include "pyrite/tensor.h"

// Per-channel batch normalisation.
//
// Input/output layout is PyRite's usual [C*H*W, N]. Because that memory is
// identical to [C, H*W*N] (row c*HW+s, column n  ==  element (c, s*N+n)), the
// layer reshapes to [C, M] with M = H*W*N and then every per-channel statistic
// is an ordinary row-wise reduction — i.e. colSum.
//
// Inherits Layer, NOT ActivationFunction: gamma and beta are learnable, and
// ActivationFunction stubs parameters() out to {}.
//
// Training-mode only for now. There are no running statistics, so this must be
// used with a batch large enough for the statistics to mean something (a DCGAN
// samples in batches, so that is fine). Adding eval mode later needs a
// setTraining() hook on Layer.
class BatchNorm2D : public Layer {
public:
    BatchNorm2D(int channels, int height, int width, float eps = 1e-5f);

    Tensor forward(Tensor input) override;
    Tensor backward(Tensor grad) override;
    std::vector<std::pair<Tensor*, Tensor*>> parameters() override;

private:
    int C, H, W;
    float eps;

    Tensor gamma, dGamma;   // [C,1] learnable scale
    Tensor beta,  dBeta;    // [C,1] learnable shift

    Tensor xhat_cache;      // [C, M] normalised input
    Tensor invStd_cache;    // [C,1] 1/sqrt(var + eps)
    int M = 0;              // H*W*N, set each forward (N varies with batch)
};
