#include "pyrite/tensor.h"
#include "pyrite/activations/leakyRelu.h"


LeakyReLU::LeakyReLU(float slope) : slope(slope), input_cache(Tensor::zeros({1})) {}

Tensor LeakyReLU::forward(Tensor input){
    input_cache = input;
    return Tensor::leakyRelu(input, slope);
}

Tensor LeakyReLU::backward(Tensor grad){
    return Tensor::leakyReluBackward(input_cache, grad, slope);
}
