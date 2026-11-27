// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int H = read_one<int>(f), W = read_one<int>(f), R = read_one<int>(f);
    int K = 2 * R + 1;
    size_t hw = (size_t)H * W, kk = (size_t)K * K;
    auto img = read_vec<float>(f, hw);
    auto filt = read_vec<float>(f, kk);
    std::fclose(f);
    float *dImg, *dFilt, *dOut;
    CUDA_CHECK(cudaMalloc(&dImg, hw * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dFilt, kk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, hw * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dImg, img.data(), hw * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dFilt, filt.data(), kk * sizeof(float), cudaMemcpyHostToDevice));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dOut, 0, hw * sizeof(float))); },
                         [&] { solve(dImg, H, W, dFilt, R, dOut); });
    std::vector<float> out(hw);
    CUDA_CHECK(cudaMemcpy(out.data(), dOut, hw * sizeof(float), cudaMemcpyDeviceToHost));
    write_vec(argv[2], out.data(), hw);
    std::printf("TIME_MS %.6f\n", ms);
}
