#pragma once
#include <vector>
#include <iostream>
#include <functional>
#include <memory>
#include "pyrite/memory/storage.h"
#include "pyrite/memory/allocator.h"
#include "pyrite/memory/dtype.h"

class Tensor {
public:
    // std::vector<float> data;
    Tensor to(Device device) const;
    Device device() const;
    DType dtype() const { return dtype_; }
    
    //Accessor function for Shape
    const std::vector<int>& shape() const { return shape_; }

    const std::vector<int>& strides() const { return strides_; }
    int offset() const {return offset_;}
    bool isContiguous() const;

    bool requires_grad;

    template<typename T> T* data_ptr() {
        checkDType(DTypeOf<T>::value);
        return static_cast<T*>(storage_->data()) + offset_;
    }

    template<typename T> const T* data_ptr() const {
        checkDType(DTypeOf<T>::value);
        return static_cast<const T*>(storage_->data()) + offset_;
    }

    Tensor(const std::vector<float>& data, std::vector<int> shape, bool requires_grad = false, Device device = default_device_);

    // 1D convenience: infers shape {data.size()}. Delegates, so it is NOT a
    // separate initialisation site — anything the main constructor must set
    // (dtype_, and strides_ when those land) is handled in one place.
    explicit Tensor(const std::vector<float>& data)
        : Tensor(data, { (int)data.size() }) {}

    Tensor();

    static Tensor random(std::vector<int> shape, float min = 0.0f, float max = 1.0f);
    static Tensor randn(std::vector<int> shape, float mean = 0.0f, float stddev = 1.0f);
    static Tensor zeros(std::vector<int> shape, Device device = default_device_, DType dtype = DType::Float32);
    static Tensor empty(std::vector<int> shape, Device device = default_device_, DType dtype = DType::Float32);


    static Tensor matAdd(Tensor a, Tensor b);
    static Tensor matSub(Tensor a, Tensor b);
    static Tensor matMul(Tensor a, Tensor b);
    // static Tensor transpose(Tensor tensor);
    Tensor permute(const std::vector<int>& order) const;
    Tensor transpose(int d0, int d1) const;

    static Tensor scalarMul(Tensor tensor, float num);
    static Tensor scalarAdd(Tensor tensor, float num);
    static Tensor subScaled(Tensor a, Tensor b, float scale);   // (a - b) * scale
    static Tensor addScaled(Tensor a, Tensor b, float scale);   // (a + b) * scale

    static Tensor elementMul(Tensor a, Tensor b);
    static Tensor elementDiv(Tensor a, Tensor b);
    static Tensor sum(Tensor tensor);
    static Tensor funcApply(Tensor tensor, std::function<float(float)> functionApplied);
    static Tensor colSum(Tensor tensor);
    static Tensor broadcast(Tensor tensor, int cols);
    static Tensor colSelect(Tensor tensor, std::vector<int> indices);
    
    static Tensor sqrtElm(Tensor tensor);
    static Tensor logElm(Tensor tensor);
    static Tensor relu(Tensor tensor);
    static Tensor reluBackward(Tensor tensor, Tensor grad);
    static Tensor leakyRelu(Tensor tensor, float slope);
    static Tensor leakyReluBackward(Tensor tensor, Tensor grad, float slope);
    static Tensor sigmoid(Tensor tensor);
    static Tensor sigmoidBackward(Tensor tensor, Tensor grad);

    //convolutional functions
    static Tensor im2col(Tensor input, int in_C, int in_H, int in_W,
                        int kH, int kW, int stride, int pad);

    static Tensor col2im(Tensor cols, int in_C, int in_H, int in_W,
                        int kH, int kW, int stride, int pad, int N);

    // element access
    float at(int i) const;
    int argmax() const;

    // scatter
    static void scatterAdd(Tensor& target, const Tensor& indices, const Tensor& source);

    // reorder (conv2d index shuffle)
    static Tensor reorder(const Tensor& input, const std::vector<int>& dst_to_src, std::vector<int> shape);

    // softmax (column-wise)
    static Tensor softmax(const Tensor& input);

    
    static Device default_device_;
    static void setDevice(Device device);

    // Shares storage with the source — no data movement. Element count must match.
    Tensor reshape(std::vector<int> shape) const;
    Tensor contiguous() const;
    
    //adam step for fused adam kernel use
    static void adamStep(Tensor& weight, Tensor& momentum, Tensor& velocity, const Tensor& grad, float lr, float b1, float b2, float eps, float mCorr, float vCorr);
    static Tensor softmaxCEColumns(const Tensor& pred, const Tensor& target, Tensor& softmaxOut, float scale);
    
    static Tensor permuteConvOut(const Tensor& in, int out_C, int outH, int outW, int N, bool inverse);

    // Pooled values returned; the winning input index per window goes to
    // argmaxOut, which is (re)allocated here as an Int32 tensor.
    static Tensor maxPool(const Tensor& in, int in_C, int in_H, int in_W,
                          int kH, int kW, int poolH, int poolW, Tensor& argmaxOut);

    void print() const;
    int size() const;




    private:
        std::vector<int> shape_;   // Dimensions of Tensor
        std::vector<int> strides_; // How far to move to get to Next in each dimension, i.e. its 4 to next row, 1 to next col (4, 1)
        int offset_ = 0; // Offset is where to start for first element

        void setContiguousStrides();

        // Raw storage, no dtype check: only for byte-wise copies, where the
        // element type genuinely doesn't matter. Everything else uses data_ptr<T>().
        void* bytePtr() { return static_cast<char*>(storage_->data()) + offset_ * elemSize(dtype_); }
        const void* bytePtr() const { return static_cast<const char*>(storage_->data()) + offset_ * elemSize(dtype_); }
        
        struct Uninit {};
        Tensor(std::vector<int> shape, Device device, DType dtype, Uninit);
        std::shared_ptr<Storage> storage_;
        
        //data type functions
        DType dtype_ = DType::Float32;
        void checkDType(DType want) const;
};