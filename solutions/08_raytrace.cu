// 參考解：08 光線追蹤（每個 block 先篩出「可能跟自己有關」的球，存成 shared memory 清單）
//
// 1. 主光線：一個 16×16 的 block 只會看到畫面上的一小塊，那一小塊對應一個四角錐（視錐）。
//    整個 block 一起把 S 顆球掃一遍，只留下跟四角錐相交的球（通常只剩幾顆到幾十顆）。
// 2. 陰影光線：先算出這個 block 所有「需要檢查陰影」的落點的包圍盒，所有陰影光線都是從盒子裡沿著光的方向射出去，
//    所以只要留下「投影到垂直光線的平面上、跟盒子的投影重疊」而且不在盒子後面的球。
// 3. 每個 thread 只對清單裡的球做測試。
#define BX 16
#define BY 16
#define NT (BX * BY)
#define MAXS 2048
#define EPS 1e-4f
#define TAN_HALF_FOV 0.57735026919f

__device__ __forceinline__ float hit_sphere(const float* s, float ox, float oy, float oz, float dx, float dy, float dz) {
    float ocx = ox - s[0], ocy = oy - s[1], ocz = oz - s[2];
    float b = ocx * dx + ocy * dy + ocz * dz;
    float c = ocx * ocx + ocy * ocy + ocz * ocz - s[3] * s[3];
    float disc = b * b - c;
    if (disc < 0.0f) return -1.0f;
    float sq = sqrtf(disc);
    float t = -b - sq;
    if (t > EPS) return t;
    t = -b + sq;
    if (t > EPS) return t;
    return -1.0f;
}

__device__ __forceinline__ float block_reduce(float v, bool is_max, float* buf) {
    for (int o = 16; o > 0; o >>= 1) {
        float w = __shfl_down_sync(0xffffffff, v, o);
        v = is_max ? fmaxf(v, w) : fminf(v, w);
    }
    int tid = threadIdx.y * BX + threadIdx.x;
    __syncthreads();
    if ((tid & 31) == 0) buf[tid >> 5] = v;
    __syncthreads();
    v = buf[0];
    for (int i = 1; i < NT / 32; i++) v = is_max ? fmaxf(v, buf[i]) : fminf(v, buf[i]);
    return v;
}

__global__ void render_kernel(const float* __restrict__ sph, int S, int W, int H, float* __restrict__ out) {
    __shared__ int list[MAXS];
    __shared__ int count;
    __shared__ float red[NT / 32];

    int px = blockIdx.x * BX + threadIdx.x, py = blockIdx.y * BY + threadIdx.y;
    int tid = threadIdx.y * BX + threadIdx.x;
    float Lx = -0.4f, Ly = 0.8f, Lz = 0.4f;
    float Ln = sqrtf(Lx * Lx + Ly * Ly + Lz * Lz);
    Lx /= Ln; Ly /= Ln; Lz /= Ln;
    float aspect = (float)W / (float)H;

    // ---- 1. 篩選主光線會碰到的球：四個側面（平面都通過原點）
    float uL = (2.0f * (blockIdx.x * BX) / W - 1.0f) * aspect * TAN_HALF_FOV;
    float uR = (2.0f * (blockIdx.x * BX + BX) / W - 1.0f) * aspect * TAN_HALF_FOV;
    float vT = (1.0f - 2.0f * (blockIdx.y * BY) / H) * TAN_HALF_FOV;
    float vB = (1.0f - 2.0f * (blockIdx.y * BY + BY) / H) * TAN_HALF_FOV;
    float iL = rsqrtf(1 + uL * uL), iR = rsqrtf(1 + uR * uR), iT = rsqrtf(1 + vT * vT), iB = rsqrtf(1 + vB * vB);
    if (tid == 0) count = 0;
    __syncthreads();
    for (int i = tid; i < S; i += NT) {
        const float* s = sph + 7 * i;
        float cx = s[0], cy = s[1], cz = s[2], r = s[3] * 1.001f + 1e-3f;
        if ((cx + uL * cz) * iL >= -r && (-cx - uR * cz) * iR >= -r &&
            (cy + vB * cz) * iB >= -r && (-cy - vT * cz) * iT >= -r)
            list[atomicAdd(&count, 1)] = i;
    }
    __syncthreads();
    int nPrim = count;

    bool inside = px < W && py < H;
    float dx = 0, dy = 0, dz = -1, best = 1e30f;
    int hit = -1;
    if (inside) {
        float u = (2.0f * (px + 0.5f) / W - 1.0f) * aspect * TAN_HALF_FOV;
        float v = (1.0f - 2.0f * (py + 0.5f) / H) * TAN_HALF_FOV;
        float inv = 1.0f / sqrtf(u * u + v * v + 1.0f);
        dx = u * inv; dy = v * inv; dz = -inv;
        for (int k = 0; k < nPrim; k++) {
            int i = list[k];
            float t = hit_sphere(sph + 7 * i, 0, 0, 0, dx, dy, dz);
            if (t > 0.0f && (t < best || (t == best && i < hit))) { best = t; hit = i; }
        }
    }

    // ---- 2. 算落點、法向量、要不要檢查陰影
    float hx = 0, hy = 0, hz = 0, nx = 0, ny = 0, nz = 0, diff = 0;
    bool need = false;
    if (hit >= 0) {
        const float* s = sph + 7 * hit;
        hx = best * dx; hy = best * dy; hz = best * dz;
        nx = (hx - s[0]) / s[3]; ny = (hy - s[1]) / s[3]; nz = (hz - s[2]) / s[3];
        diff = nx * Lx + ny * Ly + nz * Lz;
        need = diff > 0.0f;
    }
    float sx = hx + nx * 1e-3f, sy = hy + ny * 1e-3f, sz = hz + nz * 1e-3f;

    // ---- 3. 篩選陰影光線會碰到的球：把落點的包圍盒投影到垂直 L 的平面上
    float INF = 1e30f;
    float bx0 = block_reduce(need ? sx : INF, false, red), bx1 = block_reduce(need ? sx : -INF, true, red);
    float by0 = block_reduce(need ? sy : INF, false, red), by1 = block_reduce(need ? sy : -INF, true, red);
    float bz0 = block_reduce(need ? sz : INF, false, red), bz1 = block_reduce(need ? sz : -INF, true, red);
    __syncthreads();
    if (tid == 0) count = 0;
    __syncthreads();
    if (bx0 <= bx1) {
        // e1、e2 和 L 互相垂直
        float e1x = Ly, e1y = -Lx, e1z = 0;
        float e1n = rsqrtf(e1x * e1x + e1y * e1y);
        e1x *= e1n; e1y *= e1n;
        float e2x = Ly * e1z - Lz * e1y, e2y = Lz * e1x - Lx * e1z, e2z = Lx * e1y - Ly * e1x;
        float a0 = INF, a1 = -INF, b0 = INF, b1 = -INF, l0 = INF;
        for (int c = 0; c < 8; c++) {
            float qx = (c & 1) ? bx1 : bx0, qy = (c & 2) ? by1 : by0, qz = (c & 4) ? bz1 : bz0;
            float a = qx * e1x + qy * e1y + qz * e1z, b = qx * e2x + qy * e2y + qz * e2z, l = qx * Lx + qy * Ly + qz * Lz;
            a0 = fminf(a0, a); a1 = fmaxf(a1, a); b0 = fminf(b0, b); b1 = fmaxf(b1, b); l0 = fminf(l0, l);
        }
        for (int i = tid; i < S; i += NT) {
            const float* s = sph + 7 * i;
            float r = s[3] * 1.001f + 1e-2f;
            float a = s[0] * e1x + s[1] * e1y + s[2] * e1z;
            float b = s[0] * e2x + s[1] * e2y + s[2] * e2z;
            float l = s[0] * Lx + s[1] * Ly + s[2] * Lz;
            if (a >= a0 - r && a <= a1 + r && b >= b0 - r && b <= b1 + r && l >= l0 - r)
                list[atomicAdd(&count, 1)] = i;
        }
    }
    __syncthreads();
    int nShadow = count;

    if (!inside) return;
    float r, g, b;
    if (hit < 0) {
        float k = 0.5f * (dy + 1.0f);
        r = (1.0f - k) + k * 0.5f; g = (1.0f - k) + k * 0.7f; b = 1.0f;
    } else {
        if (need) {
            for (int k = 0; k < nShadow; k++)
                if (hit_sphere(sph + 7 * list[k], sx, sy, sz, Lx, Ly, Lz) > 0.0f) { diff = 0.0f; break; }
        } else diff = 0.0f;
        const float* s = sph + 7 * hit;
        float shade = 0.1f + 0.9f * diff;
        r = s[4] * shade; g = s[5] * shade; b = s[6] * shade;
    }
    size_t o = ((size_t)py * W + px) * 3;
    out[o] = r; out[o + 1] = g; out[o + 2] = b;
}

void solve(const float* spheres, int S, int W, int H, float* out) {
    dim3 block(BX, BY), grid((W + BX - 1) / BX, (H + BY - 1) / BY);
    render_kernel<<<grid, block>>>(spheres, S, W, H, out);
}
