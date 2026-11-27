// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto a = read_vec<int>(f, n);
    std::fclose(f);
    int* da;
    long long* dout;
    CUDA_CHECK(cudaMalloc(&da, n * sizeof(int) + 1));
    CUDA_CHECK(cudaMalloc(&dout, sizeof(long long)));
    CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dout, 0, sizeof(long long))); },
                         [&] { solve(da, n, dout); });
    long long out;
    CUDA_CHECK(cudaMemcpy(&out, dout, sizeof(long long), cudaMemcpyDeviceToHost));
    write_vec(argv[2], &out, 1);
    std::printf("TIME_MS %.6f\n", ms);
}
