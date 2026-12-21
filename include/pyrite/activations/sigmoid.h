#pragma once
#include "pyrite/tensor.h"
#include "pyrite/activations/activationFunction.h"

class Sigmoid : public ActivationFunction {
    public:
        Sigmoid();
        Tensor forward(Tensor input) override;
        Tensor backward(Tensor grad) override;

    private:
        Tensor output_cache;   // sigmoid's derivative is s*(1-s) — cache the OUTPUT
};