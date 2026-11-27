#include "io.h"
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto a = read_vec<float>(f, n), b = read_vec<float>(f, n);
    std::fclose(f);
    std::vector<float> c(n);
    double ms = time_cpu([&] { for (int i = 0; i < n; i++) c[i] = a[i] + b[i]; });
    write_vec(argv[2], c.data(), n);
    std::printf("TIME_MS %.6f\n", ms);
}
