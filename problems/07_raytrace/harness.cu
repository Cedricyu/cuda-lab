// 判題用 harness，請勿修改。你的程式寫在 solution.cu。
#include "harness.h"
#ifndef SOLUTION_FILE
#define SOLUTION_FILE "solution.cu"
#endif
#include SOLUTION_FILE

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int W = read_one<int>(f), H = read_one<int>(f), S = read_one<int>(f);
    auto sph = read_vec<float>(f, (size_t)S * 7);
    std::fclose(f);
    size_t npix = (size_t)W * H * 3;
    float *dSph = nullptr, *dOut;
    if (S > 0) {
        CUDA_CHECK(cudaMalloc(&dSph, sph.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dSph, sph.data(), sph.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&dOut, npix * sizeof(float)));
    double ms = time_gpu([&] { CUDA_CHECK(cudaMemset(dOut, 0, npix * sizeof(float))); },
                         [&] { solve(dSph, S, W, H, dOut); });
    std::vector<float> out(npix);
    CUDA_CHECK(cudaMemcpy(out.data(), dOut, npix * sizeof(float), cudaMemcpyDeviceToHost));
    write_vec(argv[2], out.data(), npix);
    std::printf("TIME_MS %.6f\n", ms);
}
