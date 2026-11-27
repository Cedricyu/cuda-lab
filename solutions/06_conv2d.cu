// 參考解：06 影像濾波（constant memory 放濾波器 + shared memory tiling 含 halo + 每個 thread 算 4 個輸出）
#define TW 32           // 每個 block 負責 32×32 個輸出
#define TH 32
#define RPT 4           // 每個 thread 算同一欄、上下相鄰的 4 個輸出
#define MAXR 3
#define MAXK (2 * MAXR + 1)

__constant__ float cFilt[MAXK * MAXK];

template <int R>
__global__ void conv2d_kernel(const float* __restrict__ img, int H, int W, float* __restrict__ out) {
    constexpr int K = 2 * R + 1;
    constexpr int SW = TW + 2 * R, SH = TH + 2 * R;
    __shared__ float tile[SH][SW];

    int x0 = blockIdx.x * TW - R, y0 = blockIdx.y * TH - R;   // tile 左上角在圖片中的座標（含 halo）
    int tid = threadIdx.y * blockDim.x + threadIdx.x, nthr = blockDim.x * blockDim.y;
    for (int idx = tid; idx < SH * SW; idx += nthr) {           // 整個 block 合作把 tile 搬進來，圖片外補 0
        int ly = idx / SW, lx = idx % SW;
        int gy = y0 + ly, gx = x0 + lx;
        tile[ly][lx] = (gy >= 0 && gy < H && gx >= 0 && gx < W) ? img[(size_t)gy * W + gx] : 0.0f;
    }
    __syncthreads();

    int tx = threadIdx.x, ry = threadIdx.y * RPT;               // 這個 thread 負責 tile 內第 ry..ry+3 列、第 tx 欄
    float acc[RPT] = {};
#pragma unroll
    for (int dx = 0; dx < K; dx++) {
        float v[RPT + 2 * R];                                    // 這一欄上下 4+2R 個值，4 個輸出共用
#pragma unroll
        for (int j = 0; j < RPT + 2 * R; j++) v[j] = tile[ry + j][tx + dx];
#pragma unroll
        for (int dy = 0; dy < K; dy++) {
            float w = cFilt[dy * K + dx];
#pragma unroll
            for (int r = 0; r < RPT; r++) acc[r] += v[r + dy] * w;
        }
    }
    int x = blockIdx.x * TW + tx;
#pragma unroll
    for (int r = 0; r < RPT; r++) {
        int y = blockIdx.y * TH + ry + r;
        if (x < W && y < H) out[(size_t)y * W + x] = acc[r];
    }
}

void solve(const float* img, int H, int W, const float* filt, int R, float* out) {
    int K = 2 * R + 1;
    cudaMemcpyToSymbolAsync(cFilt, filt, K * K * sizeof(float), 0, cudaMemcpyDeviceToDevice);
    dim3 block(TW, TH / RPT);
    dim3 grid((W + TW - 1) / TW, (H + TH - 1) / TH);
    switch (R) {
        case 1: conv2d_kernel<1><<<grid, block>>>(img, H, W, out); break;
        case 2: conv2d_kernel<2><<<grid, block>>>(img, H, W, out); break;
        default: conv2d_kernel<3><<<grid, block>>>(img, H, W, out); break;
    }
}
