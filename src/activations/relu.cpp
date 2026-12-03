#include "pyrite/tensor.h"
#include "pyrite/activations/relu.h"


ReLU::ReLU() : input_cache(Tensor::zeros({1})) {}

Tensor ReLU::forward(Tensor input){
    input_cache = input;
    return Tensor::relu(input);
}

Tensor ReLU::backward(Tensor grad){
    return Tensor::reluBackward(input_cache, grad);
}