// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto data = read_vec<unsigned char>(f, n);
    std::fclose(f);
    unsigned char* dd;
    unsigned int* dh;
    CUDA_CHECK(cudaMalloc(&dd, n + 1));
    CUDA_CHECK(cudaMalloc(&dh, 256 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy(dd, data.data(), n, cudaMemcpyHostToDevice));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dh, 0, 256 * sizeof(unsigned int))); },
                         [&] { solve(dd, n, dh); });
    std::vector<unsigned int> h(256);
    CUDA_CHECK(cudaMemcpy(h.data(), dh, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    write_vec(argv[2], h.data(), 256);
    std::printf("TIME_MS %.6f\n", ms);
}
