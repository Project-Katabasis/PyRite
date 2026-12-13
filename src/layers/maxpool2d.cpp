#include "pyrite/tensor.h"
#include <vector>
#include "pyrite/layers/maxpool2d.h"
#include <limits>

MaxPool2D::MaxPool2D(int in_C, int in_H, int in_W, int kH, int kW): in_C(in_C), in_H(in_H), in_W(in_W), kH(kH), kW(kW) {};

Tensor MaxPool2D::forward(Tensor input){
    //std::cout << "MaxPool input shape: " << input.shape()[0] << " " << input.shape()[1] << std::endl;
    int N = input.shape()[1]; 
    int poolH = in_H / kH;
    int poolW = in_W / kW;
    return Tensor::maxPool(input, in_C, in_H, in_W, kH, kW, poolH, poolW, argmax_cache);
}

Tensor MaxPool2D::backward(Tensor grad){
    int N = grad.shape()[1];
    Tensor grad_input = Tensor::zeros({in_C * in_H * in_W, N}, grad.device());
    Tensor::scatterAdd(grad_input, argmax_cache, grad);
    return grad_input;
}

std::vector<std::pair<Tensor*, Tensor*>> MaxPool2D::parameters(){
    return {};
}