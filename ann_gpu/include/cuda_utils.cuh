#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

#define ANN_CUDA_CHECK(call)                                                     \
    do {                                                                         \
        cudaError_t ann_cuda_err__ = (call);                                      \
        if (ann_cuda_err__ != cudaSuccess) {                                      \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__        \
                      << " - " << cudaGetErrorString(ann_cuda_err__) << "\n";   \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                        \
    } while (0)

namespace ann {

inline void cuda_synchronize_checked() {
    ANN_CUDA_CHECK(cudaGetLastError());
    ANN_CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace ann
