// 參考解：03 直方圖（shared memory 私有化）
// 每個 block 先在 shared memory 統計自己的直方圖，最後再加回全域記憶體，
// 大幅減少對同一個全域位址的 atomic 競爭。
__global__ void hist_kernel(const unsigned char* data, int n, unsigned int* hist) {
    __shared__ unsigned int local[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) local[i] = 0;
    __syncthreads();
    // 一次讀 4 個 byte
    int n4 = n / 4;
    const uchar4* d4 = reinterpret_cast<const uchar4*>(data);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        uchar4 v = d4[i];
        atomicAdd(&local[v.x], 1u);
        atomicAdd(&local[v.y], 1u);
        atomicAdd(&local[v.z], 1u);
        atomicAdd(&local[v.w], 1u);
    }
    if (blockIdx.x == 0)
        for (int i = n4 * 4 + threadIdx.x; i < n; i += blockDim.x) atomicAdd(&local[data[i]], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (local[i]) atomicAdd(&hist[i], local[i]);
}

void solve(const unsigned char* data, int n, unsigned int* hist) {
    int sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int block = 256;
    int grid = sms * 8;
    int need = (n / 4 + block - 1) / block;
    if (grid > need) grid = need;
    if (grid < 1) grid = 1;
    hist_kernel<<<grid, block>>>(data, n, hist);
}
