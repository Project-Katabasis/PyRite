#include "pyrite/memory/indexBuffer.h"
#include "pyrite/memory/deviceAllocators.h"
#include "pyrite/ops/ops.h"
#include <stdexcept>

IndexBuffer::IndexBuffer(int n, Device device) : n_(n) {
    storage_ = std::make_shared<Storage>((size_t)n * sizeof(int), device, allocatorFor(device));
}

void IndexBuffer::upload(const std::vector<int>& host, Device device) {
    int n = (int)host.size();
    if (!storage_ || n != n_ || storage_->device() != device) {
        storage_ = std::make_shared<Storage>((size_t)n * sizeof(int), device, allocatorFor(device));
        n_ = n;
    }
    if (n == 0) return;
    ops::copy(storage_->data(), device, host.data(), Device::CPU, (size_t)n * sizeof(int));
}

int* IndexBuffer::data() {
    return storage_ ? static_cast<int*>(storage_->data()) : nullptr;
}

const int* IndexBuffer::data() const {
    return storage_ ? static_cast<const int*>(storage_->data()) : nullptr;
}

Device IndexBuffer::device() const {
    return storage_ ? storage_->device() : Device::CPU;
}
