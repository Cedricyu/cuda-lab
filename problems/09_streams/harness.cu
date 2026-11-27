// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
// 這題跟前面不同：輸入、輸出都在 CPU 的 pinned memory，host↔device 的複製也要計時。
#include "harness.h"
#include <chrono>
#include <cstring>
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f), iters = read_one<int>(f);
    auto in = read_vec<float>(f, n);
    std::fclose(f);
    size_t bytes = (size_t)n * sizeof(float);
    float *hIn, *hOut, *dIn, *dOut;
    CUDA_CHECK(cudaMallocHost(&hIn, bytes));
    CUDA_CHECK(cudaMallocHost(&hOut, bytes));
    CUDA_CHECK(cudaMalloc(&dIn, bytes));
    CUDA_CHECK(cudaMalloc(&dOut, bytes));
    std::memcpy(hIn, in.data(), bytes);

    // 用 CPU 時鐘量：solve() 開始到 GPU 全部做完。
    // 不用 cudaEvent，因為 event 記在預設 stream 上，不一定會等你自己開的 non-blocking stream。
    auto reset = [&] {
        std::memset(hOut, 0, bytes);
        CUDA_CHECK(cudaMemset(dIn, 0, bytes));  // 每次都清掉，一定要重新把輸入複製過去
        CUDA_CHECK(cudaMemset(dOut, 0, bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    auto once = [&] {
        auto t0 = std::chrono::steady_clock::now();
        solve(hIn, hOut, n, iters, dIn, dOut);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGetLastError());
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    reset();
    once();  // 暖身
    double best = 1e30;
    for (int i = 0; i < 5; i++) {
        reset();
        double ms = once();
        if (ms < best) best = ms;
    }
    write_vec(argv[2], hOut, n);
    std::printf("TIME_MS %.6f\n", best);
}
