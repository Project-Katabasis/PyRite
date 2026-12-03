#include <cstddef>
#include "pyrite/memory/allocator.h"
#include "pyrite/memory/device.h"
#include "pyrite/memory/allocators/cpuAllocator.h"
#include <cstdlib>

void* CPUAllocator::allocate(size_t bytes){
    if (bytes == 0) return nullptr;
    return malloc(bytes);
}


void CPUAllocator::deallocate(void* ptr, size_t bytes){
    free(ptr);
}