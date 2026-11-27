#include "io.h"
int main(int argc, char** argv) {
    FILE* f = open_or_die(argv[1], "rb");
    int n = read_one<int>(f);
    auto in = read_vec<int>(f, n);
    std::fclose(f);
    std::vector<int> out(n);
    double ms = time_cpu([&] {
        int s = 0;
        for (int i = 0; i < n; i++) { s += in[i]; out[i] = s; }
    });
    write_vec(argv[2], out.data(), n);
    std::printf("TIME_MS %.6f\n", ms);
}
