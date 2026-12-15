#include "pyrite/tensor.h"
#include "pyrite/loss/softmaxCrossEntropy.h"
#include <cmath>


SoftmaxCrossEntropy::SoftmaxCrossEntropy() : softmax_cache(Tensor::zeros({1})), target_cache(Tensor::zeros({1})) {}

Tensor SoftmaxCrossEntropy::forward(Tensor prediction, Tensor target) {
    int cols = prediction.shape()[1];
    target_cache = target;
    Tensor partials = Tensor::softmaxCEColumns(prediction, target, softmax_cache, -1.0f / cols);
    return Tensor::sum(partials);
}

Tensor SoftmaxCrossEntropy::backward() {
    int cols = softmax_cache.shape()[1];
    //return Tensor::scalarMul(Tensor::matSub(softmax_cache, target_cache), 1.0f / cols);
    return Tensor::subScaled(softmax_cache, target_cache, 1.0f / cols);
}