// GPU harness 共用工具。學生不需要修改這個檔案。
#pragma once
#include "io.h"
#include <cuda_runtime.h>

#define CUDA_CHECK(x)                                                                 \
    do {                                                                              \
        cudaError_t err_ = (x);                                                       \
        if (err_ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(err_), \
                         __FILE__, __LINE__);                                         \
            std::exit(3);                                                             \
        }                                                                             \
    } while (0)

// 先暖身 1 次，再量 5 次取最快（毫秒）。每次呼叫前都會先執行 reset()（不計時）。
template <class Reset, class Run> double time_gpu(Reset reset, Run run, int reps = 5) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    reset();
    run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int i = 0; i < reps; i++) {
        reset();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(s));
        run();
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        CUDA_CHECK(cudaGetLastError());
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
        if (ms < best) best = ms;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return best;
}
