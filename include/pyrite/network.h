#pragma once
#include <vector>

#include "pyrite/tensor.h"
#include "pyrite/activations/activationFunction.h"
#include "pyrite/layers/layer.h"
#include "pyrite/loss/loss.h"
#include "pyrite/optimizers/optimizer.h"
#include "pyrite/dataLoader.h"

class Network{
    public:
        Network();

        void add(Layer* layer);
        
        void set_optimizer(Optimizer* Optimizer);

        void set_loss(Loss* Loss);

        void set_epochs(int Epochs);

        void set_dataLoader(DataLoader* DataLoader);
        void set_verbose(bool verbose);

        std::vector<float> getLosses();

        Tensor forward(Tensor input);

        // Returns the gradient at the network's INPUT, so it can be fed into
        // an upstream network (e.g. a GAN generator behind a discriminator).
        Tensor backward();

        // Same reverse pass, but seeded with an externally supplied gradient
        // instead of loss->backward(). Used when this network's output was
        // consumed by another network rather than by a loss.
        void backwardFrom(Tensor grad);

        void step();

        Tensor train(Tensor input, Tensor target);

        void trainEpochs();

    private:
        std::vector<Layer*> layers;
        Loss* loss;
        int epochs;
        Optimizer* optimizer;
        DataLoader* dataLoader;
        std::vector<float> loss_history;
        std::vector<float> acc_history;
        bool verbose;
    };