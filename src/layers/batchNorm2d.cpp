#include "pyrite/tensor.h"
#include "pyrite/layers/batchNorm2d.h"
#include <stdexcept>
//Future work make this a fused kernel
BatchNorm2D::BatchNorm2D(int channels, int height, int width, float eps)
    : C(channels), H(height), W(width), eps(eps),
      gamma(Tensor::zeros({channels, 1})), dGamma(Tensor::zeros({channels, 1})),
      beta(Tensor::zeros({channels, 1})),  dBeta(Tensor::zeros({channels, 1})),
      xhat_cache(Tensor::zeros({1})), invStd_cache(Tensor::zeros({1}))
{
    gamma = Tensor::scalarAdd(gamma, 1.0f);
}


Tensor BatchNorm2D::forward(Tensor input) {
    if (input.shape()[0] != C * H * W)
        throw std::invalid_argument("BatchNorm2D: input rows must be C*H*W");

    const int N = input.shape()[1];
    M = H * W * N;

    Tensor x = input.reshape({C, M});

    // mean over each channel's row
    Tensor mu = Tensor::scalarMul(Tensor::colSum(x), 1.0f / M);          
    // centre once and reuse for both the variance and the normalisation
    Tensor xc = Tensor::matSub(x, Tensor::broadcast(mu, M));             

    Tensor var = Tensor::scalarMul(
        Tensor::colSum(Tensor::elementMul(xc, xc)), 1.0f / M);           


    Tensor std_ = Tensor::sqrtElm(Tensor::scalarAdd(var, eps));          
    Tensor ones = Tensor::scalarAdd(Tensor::zeros({C, 1}, x.device()), 1.0f);
    invStd_cache = Tensor::elementDiv(ones, std_);    

    xhat_cache = Tensor::elementMul(xc, Tensor::broadcast(invStd_cache, M));

    Tensor y = Tensor::matAdd(
        Tensor::elementMul(xhat_cache, Tensor::broadcast(gamma, M)),
        Tensor::broadcast(beta, M));                                     

    return y.reshape(input.shape());                                   
}


Tensor BatchNorm2D::backward(Tensor grad) {
    const int N = grad.shape()[1];
    Tensor dy = grad.reshape({C, M});

    dGamma = Tensor::colSum(Tensor::elementMul(dy, xhat_cache));        
    dBeta  = Tensor::colSum(dy);                                        

    Tensor dxhat = Tensor::elementMul(dy, Tensor::broadcast(gamma, M));  

    Tensor meanDxhat = Tensor::scalarMul(Tensor::colSum(dxhat), 1.0f / M);
    Tensor meanDxhatXhat = Tensor::scalarMul(Tensor::colSum(Tensor::elementMul(dxhat, xhat_cache)), 1.0f / M);

    Tensor t = Tensor::matSub(dxhat, Tensor::broadcast(meanDxhat, M));
    t = Tensor::matSub(t, Tensor::elementMul(xhat_cache, Tensor::broadcast(meanDxhatXhat, M)));

    Tensor dx = Tensor::elementMul(t, Tensor::broadcast(invStd_cache, M));

    return dx.reshape(grad.shape());
}

std::vector<std::pair<Tensor*, Tensor*>> BatchNorm2D::parameters() {
    return {{&gamma, &dGamma}, {&beta, &dBeta}};
}
