// Minimal pybind11 surface for PyRite.
//
// Ownership note: Network stores raw Layer*/Loss*/Optimizer* and never deletes
// them. Rather than change that C++ contract, every add/set_* binding carries
// py::keep_alive<1, 2>() — "keep argument 2 alive as long as argument 1 lives".
// Without it, `net.add(pyrite.Dense(784,128))` would let Python collect the
// temporary Dense immediately and leave Network holding a dangling pointer.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "pyrite/tensor.h"
#include "pyrite/network.h"
#include "pyrite/dataLoader.h"
#include "pyrite/layers/dense.h"
#include "pyrite/layers/conv2d.h"
#include "pyrite/layers/maxpool2d.h"
#include "pyrite/layers/batchNorm2d.h"
#include "pyrite/layers/convTranspose2d.h"
#include "pyrite/layers/flatten.h"
#include "pyrite/activations/relu.h"
#include "pyrite/activations/sigmoid.h"
#include "pyrite/activations/leakyRelu.h"
#include "pyrite/loss/softmaxCrossEntropy.h"
#include "pyrite/loss/mse.h"
#include "pyrite/optimizers/adam.h"
#include "pyrite/optimizers/sgd.h"

namespace py = pybind11;

// numpy -> Tensor. Copies: zero-copy would need the Tensor to outlive the
// array and share its strides, which is a later problem.
static Tensor tensorFromNumpy(py::array_t<float, py::array::c_style | py::array::forcecast> a) {
    py::buffer_info info = a.request();
    std::vector<int> shape;
    for (auto d : info.shape) shape.push_back((int)d);
    const float* p = static_cast<const float*>(info.ptr);
    return Tensor(std::vector<float>(p, p + info.size), shape);
}

// Tensor -> numpy. Stages to host and packs, so a view or a device tensor works.
static py::array_t<float> tensorToNumpy(const Tensor& t) {
    Tensor host = t.contiguous().to(Device::CPU);
    std::vector<py::ssize_t> shape;
    for (int d : host.shape()) shape.push_back(d);
    py::array_t<float> out(shape);
    std::memcpy(out.request().ptr, host.data_ptr<float>(), host.size() * sizeof(float));
    return out;
}

PYBIND11_MODULE(pyrite, m) {
    m.doc() = "PyRite — a from-scratch C++/CUDA deep learning library";

    py::enum_<Device>(m, "Device")
        .value("CPU", Device::CPU)
        .value("CUDA", Device::CUDA);

    py::enum_<DType>(m, "DType")
        .value("Float32", DType::Float32)
        .value("Int32", DType::Int32);

    py::class_<Tensor>(m, "Tensor")
        .def(py::init(&tensorFromNumpy), py::arg("array"))
        .def_static("zeros",  [](std::vector<int> s){ return Tensor::zeros(s); })
        .def_static("random", &Tensor::random,
                    py::arg("shape"), py::arg("min") = 0.0f, py::arg("max") = 1.0f)
        .def_static("randn",  &Tensor::randn,
                    py::arg("shape"), py::arg("mean") = 0.0f, py::arg("stddev") = 1.0f)
        .def("numpy",      &tensorToNumpy)
        .def("to",         &Tensor::to, py::arg("device"))
        .def("transpose",  &Tensor::transpose, py::arg("d0"), py::arg("d1"))
        .def("reshape",    &Tensor::reshape, py::arg("shape"))
        .def("contiguous", &Tensor::contiguous)
        .def("item",       [](const Tensor& t){ return t.at(0); })
        .def_property_readonly("shape",      &Tensor::shape)
        .def_property_readonly("strides",    &Tensor::strides)
        .def_property_readonly("dtype",      &Tensor::dtype)
        .def_property_readonly("device",     &Tensor::device)
        .def_property_readonly("contiguous_", &Tensor::isContiguous)
        .def("size", &Tensor::size)
        .def("__repr__", [](const Tensor& t){
            std::string s = "<pyrite.Tensor shape=[";
            for (size_t i = 0; i < t.shape().size(); i++)
                s += std::to_string(t.shape()[i]) + (i + 1 < t.shape().size() ? ", " : "");
            return s + "] device=" + (t.device() == Device::CUDA ? "CUDA" : "CPU") + ">";
        });

    m.def("set_device", &Tensor::setDevice, py::arg("device"),
          "Default device for newly allocated tensors.");

    py::class_<Layer>(m, "Layer");
    py::class_<Dense,      Layer>(m, "Dense").def(py::init<int,int>());
    py::class_<Conv2D,     Layer>(m, "Conv2D")
        .def(py::init<int,int,int,int,int,int,int,int>(),
             py::arg("in_C"), py::arg("in_H"), py::arg("in_W"), py::arg("out_C"),
             py::arg("kH"), py::arg("kW"), py::arg("stride") = 1, py::arg("pad") = 0);
    py::class_<MaxPool2D,  Layer>(m, "MaxPool2D").def(py::init<int,int,int,int,int>());
    py::class_<BatchNorm2D, Layer>(m, "BatchNorm2D")
        .def(py::init<int,int,int,float>(), py::arg("channels"), py::arg("height"),
             py::arg("width"), py::arg("eps") = 1e-5f);
    py::class_<ConvTranspose2D, Layer>(m, "ConvTranspose2D")
        .def(py::init<int,int,int,int,int,int,int,int>(),
             py::arg("in_C"), py::arg("in_H"), py::arg("in_W"), py::arg("out_C"),
             py::arg("kH"), py::arg("kW"), py::arg("stride") = 1, py::arg("pad") = 0);
    py::class_<Flatten,    Layer>(m, "Flatten").def(py::init<>());
    py::class_<ReLU,       Layer>(m, "ReLU").def(py::init<>());
    py::class_<Sigmoid,    Layer>(m, "Sigmoid").def(py::init<>());
    py::class_<LeakyReLU,  Layer>(m, "LeakyReLU")
        .def(py::init<float>(), py::arg("slope") = 0.2f);

    py::class_<Loss>(m, "Loss")
        .def("forward",  &Loss::forward, py::arg("prediction"), py::arg("target"),
             "Populates the loss's internal caches; required before backward().")
        .def("backward", &Loss::backward);
    py::class_<SoftmaxCrossEntropy, Loss>(m, "SoftmaxCrossEntropy").def(py::init<>());
    py::class_<MSE,                 Loss>(m, "MSE").def(py::init<>());

    py::class_<Optimizer>(m, "Optimizer");
    py::class_<Adam, Optimizer>(m, "Adam")
        .def(py::init<>())
        .def(py::init<float,float,float,float>(),
             py::arg("lr"), py::arg("b1"), py::arg("b2"), py::arg("eps"));
    py::class_<SGD, Optimizer>(m, "SGD").def(py::init<float>(), py::arg("lr"));

    py::class_<DataLoader>(m, "DataLoader")
        .def(py::init<Tensor,Tensor,int,bool>(),
             py::arg("inputs"), py::arg("targets"), py::arg("batch_size"), py::arg("shuffle") = true)
        .def("reset", &DataLoader::reset)
        .def("has_next", &DataLoader::has_next)
        .def("next", &DataLoader::next);

    py::class_<Network>(m, "Network")
        .def(py::init<>())
        .def("add",            &Network::add,            py::arg("layer"),  py::keep_alive<1, 2>())
        .def("set_loss",       &Network::set_loss,       py::arg("loss"),   py::keep_alive<1, 2>())
        .def("set_optimizer",  &Network::set_optimizer,  py::arg("opt"),    py::keep_alive<1, 2>())
        .def("set_dataloader", &Network::set_dataLoader, py::arg("loader"), py::keep_alive<1, 2>())
        .def("set_epochs",     &Network::set_epochs)
        .def("set_verbose",    &Network::set_verbose)
        .def("forward",        &Network::forward)
        .def("train",          &Network::train)
        .def("backward",       &Network::backward)
        .def("backward_from",  &Network::backwardFrom)
        .def("step",           &Network::step)
        .def("train_epochs",   &Network::trainEpochs)
        .def("losses",         &Network::getLosses);
}
