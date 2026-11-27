// 參考解：04 矩陣乘法（shared memory tiling + 每個 thread 算 4 個輸出）
#define TILE 32
#define RPT 4  // 每個 thread 負責同一欄的 4 列

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;  // block = (32, 8)
    int col = blockIdx.x * TILE + tx;
    int row0 = blockIdx.y * TILE + ty;
    float acc[RPT] = {0, 0, 0, 0};
    for (int t = 0; t < N; t += TILE) {
        for (int r = 0; r < RPT; r++) {
            int row = row0 + r * (TILE / RPT);
            int ly = ty + r * (TILE / RPT);
            As[ly][tx] = (row < N && t + tx < N) ? A[(size_t)row * N + t + tx] : 0.0f;
            Bs[ly][tx] = (t + ly < N && col < N) ? B[(size_t)(t + ly) * N + col] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TILE; k++) {
            float b = Bs[k][tx];
#pragma unroll
            for (int r = 0; r < RPT; r++) acc[r] += As[ty + r * (TILE / RPT)][k] * b;
        }
        __syncthreads();
    }
    for (int r = 0; r < RPT; r++) {
        int row = row0 + r * (TILE / RPT);
        if (row < N && col < N) C[(size_t)row * N + col] = acc[r];
    }
}

void solve(const float* A, const float* B, float* C, int N) {
    dim3 block(TILE, TILE / RPT);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    matmul_kernel<<<grid, block>>>(A, B, C, N);
}
