#include "io.h"
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto a = read_vec<int>(f, n);
    std::fclose(f);
    volatile long long sink = 0;
    long long s = 0;
    double ms = time_cpu([&] {
        s = 0;
        for (int i = 0; i < n; i++) s += a[i];
        sink = s;
    });
    write_vec(argv[2], &s, 1);
    std::printf("TIME_MS %.6f\n", ms);
}
