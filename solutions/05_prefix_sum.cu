// 參考解：05 前綴和（三階段 scan，遞迴處理 block 總和）
// 1. 每個 block 掃描自己負責的 1024 個元素，並記下 block 總和
// 2. 對 block 總和陣列做 exclusive scan（遞迴呼叫同一套方法）
// 3. 每個 block 把前面所有 block 的總和加回去
#define BLOCK 1024

__device__ int block_inclusive_scan(int v) {
    __shared__ int warp_tot[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 1; off < 32; off <<= 1) {
        int t = __shfl_up_sync(0xffffffff, v, off);
        if (lane >= off) v += t;
    }
    if (lane == 31) warp_tot[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int w = warp_tot[lane];
        for (int off = 1; off < 32; off <<= 1) {
            int t = __shfl_up_sync(0xffffffff, w, off);
            if (lane >= off) w += t;
        }
        warp_tot[lane] = w;
    }
    __syncthreads();
    if (wid > 0) v += warp_tot[wid - 1];
    return v;
}

__global__ void scan_blocks(const int* in, int* out, int* block_sums, int n) {
    int i = blockIdx.x * BLOCK + threadIdx.x;
    int v = (i < n) ? in[i] : 0;
    v = block_inclusive_scan(v);
    if (i < n) out[i] = v;
    if (block_sums && threadIdx.x == BLOCK - 1) block_sums[blockIdx.x] = v;
}

__global__ void add_offsets(int* out, const int* scanned_sums, int n) {
    if (blockIdx.x == 0) return;
    int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i < n) out[i] += scanned_sums[blockIdx.x - 1];
}

// scratch：暫存 block 總和的空間，由 solve 一次配置好
static void scan_rec(const int* in, int* out, int n, int* scratch) {
    int blocks = (n + BLOCK - 1) / BLOCK;
    if (blocks == 1) {
        scan_blocks<<<1, BLOCK>>>(in, out, nullptr, n);
        return;
    }
    int* sums = scratch;
    int* sums_scan = scratch + blocks;
    scan_blocks<<<blocks, BLOCK>>>(in, out, sums, n);
    scan_rec(sums, sums_scan, blocks, scratch + 2 * blocks);  // block 總和的 inclusive scan
    add_offsets<<<blocks, BLOCK>>>(out, sums_scan, n);
}

void solve(const int* in, int* out, int n) {
    // 暫存空間只配置一次並重複使用（cudaMalloc / cudaFree 很慢，而且 cudaFree 會讓 GPU 同步）
    static int* scratch = nullptr;
    static size_t cap = 0;
    size_t need = 0;
    for (size_t m = n; m > 1; m = (m + BLOCK - 1) / BLOCK) need += 2 * ((m + BLOCK - 1) / BLOCK);
    if (need > cap) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, need * sizeof(int));
        cap = need;
    }
    if (n > 0) scan_rec(in, out, n, scratch);
}
