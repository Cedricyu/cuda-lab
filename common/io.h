// 讀寫測資用的小工具（CPU / GPU harness 共用）
#pragma once
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

inline FILE* open_or_die(const char* path, const char* mode) {
    FILE* f = std::fopen(path, mode);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
    return f;
}

template <class T> T read_one(FILE* f) {
    T v;
    if (std::fread(&v, sizeof(T), 1, f) != 1) { std::fprintf(stderr, "bad input\n"); std::exit(2); }
    return v;
}

template <class T> std::vector<T> read_vec(FILE* f, size_t n) {
    std::vector<T> v(n);
    if (n && std::fread(v.data(), sizeof(T), n, f) != n) { std::fprintf(stderr, "bad input\n"); std::exit(2); }
    return v;
}

template <class T> void write_vec(const char* path, const T* data, size_t n) {
    FILE* f = open_or_die(path, "wb");
    if (n) std::fwrite(data, sizeof(T), n, f);
    std::fclose(f);
}

// CPU 基準計時：至少跑 1 次，最多 3 次或累積超過 2 秒，取最快一次（毫秒）
template <class Run> double time_cpu(Run run) {
    double best = 1e30, total = 0;
    for (int i = 0; i < 3 && total < 2000.0; i++) {
        auto t0 = std::chrono::steady_clock::now();
        run();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total += ms;
        if (ms < best) best = ms;
    }
    return best;
}
