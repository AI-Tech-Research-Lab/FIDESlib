#pragma once

#include "CudaUtils.cuh"
#include "Workspace.hpp"
#include "Diagnostics.hpp"
#include <cuda_runtime.h>

namespace FIDESlib {

// Short-lived CUDA pointer arrays bypass the slab allocator. Preserve their
// native stream ordering and account them only inside a workspace profile.
template<class T>
void TemporaryMallocAsync(T** ptr, size_t bytes, cudaStream_t stream) {
    auto result = cudaMallocAsync(ptr, bytes, stream);
    if (result != cudaSuccess)
        ReportCudaFailure(result, __FILE__, __LINE__, false);
    if (auto* measurement = fideslib::memory::Diagnostics::current)
        measurement->addArray(*ptr, bytes);
    if (auto w = fideslib::memory::Workspace::current.lock(); w && !w->suppressed && *ptr)
        w->allocated(*ptr, bytes, false);
}

inline void TemporaryFreeAsync(void* ptr, cudaStream_t stream) {
    if (auto* measurement = fideslib::memory::Diagnostics::current)
        measurement->removeArray(ptr);
    if (auto w = fideslib::memory::Workspace::current.lock())
        w->freed(ptr);
    auto result = cudaFreeAsync(ptr, stream);
    if (result != cudaSuccess)
        ReportCudaFailure(result, __FILE__, __LINE__, false);
}

} // namespace FIDESlib
