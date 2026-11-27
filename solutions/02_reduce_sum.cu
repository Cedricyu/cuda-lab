// 參考解：02 陣列總和
// 每個 thread 先用 grid-stride 累加到暫存器，block 內用 warp shuffle + shared memory 合併，
// 每個 block 最後只做一次 atomicAdd。
__global__ void sum_kernel(const int* a, int n, long long* out) {
    long long s = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        s += a[i];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
    __shared__ long long warp_sum[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) warp_sum[wid] = s;
    __syncthreads();
    if (wid == 0) {
        s = (lane < blockDim.x / 32) ? warp_sum[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
        if (lane == 0) atomicAdd((unsigned long long*)out, (unsigned long long)s);
    }
}

void solve(const int* a, int n, long long* out) {
    int sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int block = 256;
    int grid = sms * 8;
    int need = (n + block - 1) / block;
    if (grid > need) grid = need;
    if (grid < 1) grid = 1;
    sum_kernel<<<grid, block>>>(a, n, out);
}
