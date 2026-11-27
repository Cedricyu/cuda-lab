// 參考解：01 向量加法（grid-stride loop）
__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        c[i] = a[i] + b[i];
}

void solve(const float* a, const float* b, float* c, int n) {
    int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 65535) grid = 65535;
    add_kernel<<<grid, block>>>(a, b, c, n);
}
