#pragma once
#include "pyrite/tensor.h"
#include "pyrite/activations/activationFunction.h"

// LeakyReLU: f(x) = x > 0 ? x : slope*x
//
// Unlike ReLU, a negative input still passes gradient (scaled by `slope`).
// That matters in a GAN discriminator: a plain ReLU unit that goes negative
// stops contributing gradient permanently, and D degrades without recovering.
// 0.2 is the DCGAN convention (PyTorch's own default is 0.01).
class LeakyReLU : public ActivationFunction {
    public:
        explicit LeakyReLU(float slope = 0.2f);
        Tensor forward(Tensor input) override;
        Tensor backward(Tensor grad) override;

    private:
        float slope;
        Tensor input_cache;   // the condition is on sign(x), so cache the INPUT
};
