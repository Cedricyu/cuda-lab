// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int W = read_one<int>(f), H = read_one<int>(f), max_iter = read_one<int>(f);
    float x0 = read_one<float>(f), y0 = read_one<float>(f), scale = read_one<float>(f);
    std::fclose(f);
    size_t n = (size_t)W * H;
    int* dOut;
    CUDA_CHECK(cudaMalloc(&dOut, n * sizeof(int)));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dOut, 0, n * sizeof(int))); },
                         [&] { solve(W, H, x0, y0, scale, max_iter, dOut); });
    std::vector<int> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), dOut, n * sizeof(int), cudaMemcpyDeviceToHost));
    write_vec(argv[2], out.data(), n);
    std::printf("TIME_MS %.6f\n", ms);
}
