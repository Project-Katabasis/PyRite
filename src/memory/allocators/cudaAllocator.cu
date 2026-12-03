#include <cstddef>
#include "pyrite/memory/allocator.h"
#include "pyrite/memory/device.h"
#include "pyrite/memory/allocators/cudaAllocator.h"
#include <cstdlib>

void* CUDAAllocator::allocate(size_t bytes){
    if (bytes == 0) return nullptr;   // skip a driver round-trip
    void* ptr;
    cudaMalloc(&ptr, bytes);
    return ptr;
}


void CUDAAllocator::deallocate(void* ptr, size_t bytes){
    if (!ptr) return;
    cudaFree(ptr);
}