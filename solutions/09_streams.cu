// 09 參考解：切成好幾段，用多個 stream 讓「複製」和「計算」重疊
//
// 時間軸（4 段為例，H = 複製進去，K = kernel，D = 複製出來）：
//   copy engine : H0 H1 H2 H3 D0 D1 D2 D3
//   SM          :    K0 K1 K2 K3
// 第 c 段的 kernel 只要等自己那段 H 做完就能開始，不用等全部複製完。
//
// 發出指令的順序很重要：這張 RTX 5060 只有 1 個 copy engine（asyncEngineCount = 1），
// H 和 D 會排進同一條佇列。如果照「H0 K0 D0 H1 K1 D1 ...」的順序發，D0 要等 K0 算完，
// 會把排在後面的 H1 卡住，結果什麼都沒重疊到。所以先把所有 H 發出去，再發 kernel，最後發 D。

__global__ void work_kernel(const float* __restrict__ in, float* __restrict__ out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i], v = x, x2 = 0.1f * x * x;
    for (int k = 0; k < iters; k++) v = 0.9f * v + x2 - 0.05f * v * v;
    out[i] = v;
}

void solve(const float* h_in, float* h_out, int n, int iters, float* d_in, float* d_out) {
    const int S = 8;            // stream 數
    const int MIN_CHUNK = 1 << 16;
    int chunks = S;
    while (chunks > 1 && (n + chunks - 1) / chunks < MIN_CHUNK) chunks--;  // 太小就不要切，省下排程的開銷
    int len = (n + chunks - 1) / chunks;

    static cudaStream_t st[S];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < S; i++) cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking);
        init = true;
    }

    for (int c = 0; c < chunks; c++) {
        int off = c * len, m = min(len, n - off);
        if (m <= 0) break;
        cudaMemcpyAsync(d_in + off, h_in + off, (size_t)m * sizeof(float), cudaMemcpyHostToDevice, st[c]);
    }
    for (int c = 0; c < chunks; c++) {
        int off = c * len, m = min(len, n - off);
        if (m <= 0) break;
        work_kernel<<<(m + 255) / 256, 256, 0, st[c]>>>(d_in + off, d_out + off, m, iters);
    }
    for (int c = 0; c < chunks; c++) {
        int off = c * len, m = min(len, n - off);
        if (m <= 0) break;
        cudaMemcpyAsync(h_out + off, d_out + off, (size_t)m * sizeof(float), cudaMemcpyDeviceToHost, st[c]);
    }
}
