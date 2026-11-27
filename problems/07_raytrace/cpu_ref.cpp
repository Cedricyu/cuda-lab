#include "io.h"
#include <cmath>

// 跟 README 的規格一模一樣的單執行緒版本
struct Sphere { float cx, cy, cz, r, cr, cg, cb; };

static const float EPS = 1e-4f;
static const float TAN_HALF_FOV = 0.57735026919f;  // tan(30°)，垂直視角 60°

// 回傳 ray(o + t·d) 打到球的最小 t > EPS；沒打到回傳 -1
static inline float hit_sphere(const Sphere& s, float ox, float oy, float oz, float dx, float dy, float dz) {
    float ocx = ox - s.cx, ocy = oy - s.cy, ocz = oz - s.cz;
    float b = ocx * dx + ocy * dy + ocz * dz;
    float c = ocx * ocx + ocy * ocy + ocz * ocz - s.r * s.r;
    float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    float sq = std::sqrt(disc);
    float t = -b - sq;
    if (t > EPS) return t;
    t = -b + sq;
    if (t > EPS) return t;
    return -1.0f;
}

int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int W = read_one<int>(f), H = read_one<int>(f), S = read_one<int>(f);
    auto sph = read_vec<Sphere>(f, S);
    std::fclose(f);
    std::vector<float> out((size_t)W * H * 3);

    float Lx = -0.4f, Ly = 0.8f, Lz = 0.4f;
    float Ln = std::sqrt(Lx * Lx + Ly * Ly + Lz * Lz);
    Lx /= Ln; Ly /= Ln; Lz /= Ln;
    float aspect = (float)W / (float)H;

    double ms = time_cpu([&] {
        for (int py = 0; py < H; py++)
            for (int px = 0; px < W; px++) {
                float u = (2.0f * (px + 0.5f) / W - 1.0f) * aspect * TAN_HALF_FOV;
                float v = (1.0f - 2.0f * (py + 0.5f) / H) * TAN_HALF_FOV;
                float inv = 1.0f / std::sqrt(u * u + v * v + 1.0f);
                float dx = u * inv, dy = v * inv, dz = -inv;

                // 1. 主光線：找最近的球
                float best = 1e30f;
                int hit = -1;
                for (int i = 0; i < S; i++) {
                    float t = hit_sphere(sph[i], 0, 0, 0, dx, dy, dz);
                    if (t > 0.0f && t < best) { best = t; hit = i; }
                }
                float r, g, b;
                if (hit < 0) {  // 2. 沒打到：天空漸層
                    float k = 0.5f * (dy + 1.0f);
                    r = (1.0f - k) + k * 0.5f;
                    g = (1.0f - k) + k * 0.7f;
                    b = 1.0f;
                } else {        // 3. 打到：Lambert 光照 + 陰影
                    const Sphere& s = sph[hit];
                    float hx = best * dx, hy = best * dy, hz = best * dz;
                    float nx = (hx - s.cx) / s.r, ny = (hy - s.cy) / s.r, nz = (hz - s.cz) / s.r;
                    float diff = nx * Lx + ny * Ly + nz * Lz;
                    if (diff > 0.0f) {
                        float sx = hx + nx * 1e-3f, sy = hy + ny * 1e-3f, sz = hz + nz * 1e-3f;
                        for (int i = 0; i < S; i++)
                            if (hit_sphere(sph[i], sx, sy, sz, Lx, Ly, Lz) > 0.0f) { diff = 0.0f; break; }
                    } else {
                        diff = 0.0f;
                    }
                    float shade = 0.1f + 0.9f * diff;
                    r = s.cr * shade; g = s.cg * shade; b = s.cb * shade;
                }
                size_t o = ((size_t)py * W + px) * 3;
                out[o] = r; out[o + 1] = g; out[o + 2] = b;
            }
    });
    write_vec(argv[2], out.data(), out.size());
    std::printf("TIME_MS %.6f\n", ms);
}
