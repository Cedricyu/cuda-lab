// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int N = read_one<int>(f);
    size_t nn = (size_t)N * N;
    auto A = read_vec<float>(f, nn), B = read_vec<float>(f, nn);
    std::fclose(f);
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, nn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, nn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, nn * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), nn * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), nn * sizeof(float), cudaMemcpyHostToDevice));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dC, 0, nn * sizeof(float))); },
                         [&] { solve(dA, dB, dC, N); });
    std::vector<float> C(nn);
    CUDA_CHECK(cudaMemcpy(C.data(), dC, nn * sizeof(float), cudaMemcpyDeviceToHost));
    write_vec(argv[2], C.data(), nn);
    std::printf("TIME_MS %.6f\n", ms);
}
