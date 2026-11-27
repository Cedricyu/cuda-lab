// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto in = read_vec<int>(f, n);
    std::fclose(f);
    int *din, *dout;
    CUDA_CHECK(cudaMalloc(&din, n * sizeof(int) + 1));
    CUDA_CHECK(cudaMalloc(&dout, n * sizeof(int) + 1));
    CUDA_CHECK(cudaMemcpy(din, in.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dout, 0, n * sizeof(int))); },
                         [&] { solve(din, dout, n); });
    std::vector<int> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), dout, n * sizeof(int), cudaMemcpyDeviceToHost));
    write_vec(argv[2], out.data(), n);
    std::printf("TIME_MS %.6f\n", ms);
}
