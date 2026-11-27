#include "io.h"
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int W = read_one<int>(f), H = read_one<int>(f), max_iter = read_one<int>(f);
    float x0 = read_one<float>(f), y0 = read_one<float>(f), scale = read_one<float>(f);
    std::fclose(f);
    std::vector<int> out((size_t)W * H);
    // 照 README 的規格，一個像素一個像素算
    double ms = time_cpu([&] {
        for (int py = 0; py < H; py++)
            for (int px = 0; px < W; px++) {
                float cx = x0 + (px + 0.5f) * scale;
                float cy = y0 - (py + 0.5f) * scale;
                float zx = 0.0f, zy = 0.0f;
                int i = 0;
                for (; i < max_iter; i++) {
                    float x2 = zx * zx, y2 = zy * zy;
                    if (x2 + y2 > 4.0f) break;
                    zy = 2.0f * zx * zy + cy;
                    zx = x2 - y2 + cx;
                }
                out[(size_t)py * W + px] = i;
            }
    });
    write_vec(argv[2], out.data(), out.size());
    std::printf("TIME_MS %.6f\n", ms);
}
