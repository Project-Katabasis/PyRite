#include "pyrite/memory/deviceAllocators.h"
#include "pyrite/memory/allocators/cpuAllocator.h" 
#include "pyrite/memory/allocators/cudaAllocator.h"


Allocator* allocatorFor(Device device) {
    static CPUAllocator  cpu;
    static CUDAAllocator cuda;
    return (device == Device::CUDA) ? static_cast<Allocator*>(&cuda)
                                    : static_cast<Allocator*>(&cpu);
}
