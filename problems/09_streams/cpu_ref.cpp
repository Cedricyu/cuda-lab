// 這題的 CPU 基準開 O3 讓迴圈向量化（SSE，一次算 4 個），不然 perf 要跑 5 秒
#pragma GCC optimize("O3")
#include "io.h"
#include <algorithm>
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f), iters = read_one<int>(f);
    auto in = read_vec<float>(f, n);
    std::fclose(f);
    std::vector<float> out(n);
    // 規格見 README。每次處理 1024 個元素、迴圈內外交換，讓編譯器可以向量化
    double ms = time_cpu([&] {
        const int B = 1024;
        static float v[B], x[B];  // 獨立的小陣列，編譯器才確定沒有重疊，可以向量化
        for (int b = 0; b < n; b += B) {
            int m = std::min(B, n - b);
            for (int i = 0; i < m; i++) x[i] = v[i] = in[b + i];
            for (int k = 0; k < iters; k++)
                for (int i = 0; i < m; i++) v[i] = 0.9f * v[i] + 0.1f * x[i] * x[i] - 0.05f * v[i] * v[i];
            for (int i = 0; i < m; i++) out[b + i] = v[i];
        }
    });
    write_vec(argv[2], out.data(), n);
    std::printf("TIME_MS %.6f\n", ms);
}
