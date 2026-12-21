#include "pyrite/tensor.h"
#include "pyrite/layers/convTranspose2d.h"
#include <cmath>
#include <vector>


ConvTranspose2D::ConvTranspose2D(int in_C, int in_H, int in_W, int out_C, int kH, int kW, int stride, int pad): in_C(in_C), in_H(in_H), in_W(in_W), 
out_C(out_C), kH(kH), kW(kW), stride(stride), pad(pad),
W(Tensor::random({in_C, out_C*kH*kW}, -xavierRange(out_C*kH*kW, in_C), xavierRange(out_C*kH*kW, in_C))),
dW(Tensor::zeros({in_C, out_C*kH*kW})) {};

float ConvTranspose2D::xavierRange(int input_size, int output_size) const {
    return sqrt(6.0f / (input_size + output_size));
}

Tensor ConvTranspose2D::forward(Tensor input){
    int N = input.shape()[1];
    int outH = (in_H - 1) * stride - 2*pad + kH;
    int outW = (in_W - 1) * stride - 2*pad + kW;
    input_cache = Tensor::permuteConvOut(input, in_C, in_H, in_W, N, true);

    Tensor cols = Tensor::matMul(W.transpose(0, 1), input_cache);

    return Tensor::col2im(cols, out_C, outH, outW, kH, kW, stride, pad, N);
}

Tensor ConvTranspose2D::backward(Tensor grad){
    int N = grad.shape()[1];
    int outH = (in_H - 1) * stride - 2*pad + kH;
    int outW = (in_W - 1) * stride - 2*pad + kW;

    Tensor gcols = Tensor::im2col(grad, out_C, outH, outW, kH, kW, stride, pad);

    dW = Tensor::matMul(input_cache, gcols.transpose(0, 1));
    Tensor dPermuted = Tensor::matMul(W, gcols);             

    return Tensor::permuteConvOut(dPermuted, in_C, in_H, in_W, N, false);
}


std::vector<std::pair<Tensor*, Tensor*>> ConvTranspose2D::parameters(){
    return {{&W, &dW}};
}
