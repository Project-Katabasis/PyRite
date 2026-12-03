#pragma once
#include <cstddef>
#include <memory>
#include <vector>
#include "pyrite/memory/storage.h"
#include "pyrite/memory/device.h"

// Device-resident array of ints, for integer side-data that must sit on the
// same device as the tensors it indexes: maxpool argmax indices, gather
// indices, dataloader permutations.
//
// Tensor is float-only, but Storage is byte-oriented, so this is just a thin
// int-typed view over the same allocation path (and therefore the same
// Allocator — including any future caching allocator).
//
// Convention: ops:: that take an `int*` expect it to already be resident on
// the op's Device. Callers hold an IndexBuffer; they don't upload per call.
class IndexBuffer {
public:
    IndexBuffer() : n_(0) {}
    IndexBuffer(int n, Device device);

    // Resize if needed, then copy host data in. Reallocates only on growth.
    void upload(const std::vector<int>& host, Device device);

    int* data();
    const int* data() const;
    int size() const { return n_; }
    Device device() const;

private:
    std::shared_ptr<Storage> storage_;
    int n_;
};
