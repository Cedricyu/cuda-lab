#include "io.h"
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int H = read_one<int>(f), W = read_one<int>(f), R = read_one<int>(f);
    int K = 2 * R + 1;
    auto img = read_vec<float>(f, (size_t)H * W);
    auto filt = read_vec<float>(f, (size_t)K * K);
    std::fclose(f);
    std::vector<float> out((size_t)H * W);
    // 直接照定義算：每個像素看 K×K 的鄰居，超出圖片的地方當作 0
    double ms = time_cpu([&] {
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = 0.0f;
                for (int dy = -R; dy <= R; dy++) {
                    int yy = y + dy;
                    if (yy < 0 || yy >= H) continue;
                    for (int dx = -R; dx <= R; dx++) {
                        int xx = x + dx;
                        if (xx < 0 || xx >= W) continue;
                        acc += img[(size_t)yy * W + xx] * filt[(dy + R) * K + (dx + R)];
                    }
                }
                out[(size_t)y * W + x] = acc;
            }
    });
    write_vec(argv[2], out.data(), out.size());
    std::printf("TIME_MS %.6f\n", ms);
}
