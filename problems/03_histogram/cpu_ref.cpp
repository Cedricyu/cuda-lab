#include "io.h"
#include <cstring>
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto d = read_vec<unsigned char>(f, n);
    std::fclose(f);
    unsigned int h[256];
    double ms = time_cpu([&] {
        std::memset(h, 0, sizeof(h));
        for (int i = 0; i < n; i++) h[d[i]]++;
    });
    write_vec(argv[2], h, 256);
    std::printf("TIME_MS %.6f\n", ms);
}
