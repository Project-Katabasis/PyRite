#pragma once
#include <cstddef>

enum class DType { Float32, Float16, BFloat16, Int32, Int64 };

inline size_t elemSize(DType d) {
    switch (d) {
        case DType::Float16:
        case DType::BFloat16: return 2;
        case DType::Int64:    return 8;
        default:              return 4;   // Float32, Int32
    }
}

// Maps a C++ type to its DType tag. Only types with a specialization below can
// be used with Tensor::data_ptr<T>() — anything else fails to COMPILE, which is
// what you want: data_ptr<double>() should never be a runtime error.
template<typename T> struct DTypeOf;
template<> struct DTypeOf<float> { static constexpr DType value = DType::Float32; };
template<> struct DTypeOf<int>   { static constexpr DType value = DType::Int32; };