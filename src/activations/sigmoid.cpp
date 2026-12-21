#include "pyrite/tensor.h"
#include "pyrite/activations/sigmoid.h"
#include <cmath>

Sigmoid::Sigmoid() : output_cache(Tensor::zeros({1})) {}

Tensor Sigmoid::forward(Tensor input){
    Tensor out = Tensor::sigmoid(input);
    output_cache = out;
    return out;
}

Tensor Sigmoid::backward(Tensor grad){
    return Tensor::sigmoidBackward(output_cache, grad);
}