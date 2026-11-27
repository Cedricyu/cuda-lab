// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto a = read_vec<float>(f, n), b = read_vec<float>(f, n);
    std::fclose(f);
    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc(&da, n * sizeof(float) + 1));
    CUDA_CHECK(cudaMalloc(&db, n * sizeof(float) + 1));
    CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float) + 1));
    CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dc, 0, n * sizeof(float))); },
                         [&] { solve(da, db, dc, n); });
    std::vector<float> c(n);
    CUDA_CHECK(cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost));
    write_vec(argv[2], c.data(), n);
    std::printf("TIME_MS %.6f\n", ms);
}
