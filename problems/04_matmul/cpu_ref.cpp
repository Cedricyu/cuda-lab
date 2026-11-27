#include "io.h"
#include <algorithm>
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int N = read_one<int>(f);
    size_t nn = (size_t)N * N;
    auto A = read_vec<float>(f, nn), B = read_vec<float>(f, nn);
    std::fclose(f);
    std::vector<float> C(nn);
    // i-k-j 迴圈順序（對快取友善的單執行緒版本）
    double ms = time_cpu([&] {
        std::fill(C.begin(), C.end(), 0.0f);
        for (int i = 0; i < N; i++)
            for (int k = 0; k < N; k++) {
                float aik = A[(size_t)i * N + k];
                const float* brow = &B[(size_t)k * N];
                float* crow = &C[(size_t)i * N];
                for (int j = 0; j < N; j++) crow[j] += aik * brow[j];
            }
    });
    write_vec(argv[2], C.data(), nn);
    std::printf("TIME_MS %.6f\n", ms);
}
