// 參考解：06 Mandelbrot（每個 thread 一個像素 + 主心形／左邊圓的快速判斷）
__global__ void mandelbrot_kernel(int W, int H, float x0, float y0, float scale, int max_iter, int* out) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    float cx = x0 + (px + 0.5f) * scale;
    float cy = y0 - (py + 0.5f) * scale;
    // 主心形和左邊那顆圓（period-2 bulb）裡的點一定不會發散，直接跳過
    float qx = cx - 0.25f, q = qx * qx + cy * cy;
    if (q * (q + qx) <= 0.25f * cy * cy || (cx + 1.0f) * (cx + 1.0f) + cy * cy <= 0.0625f) {
        out[py * W + px] = max_iter;
        return;
    }
    float zx = 0.0f, zy = 0.0f;
    int i = 0;
    for (; i < max_iter; i++) {
        float x2 = zx * zx, y2 = zy * zy;
        if (x2 + y2 > 4.0f) break;
        zy = 2.0f * zx * zy + cy;
        zx = x2 - y2 + cx;
    }
    out[py * W + px] = i;
}
void solve(int W, int H, float x0, float y0, float scale, int max_iter, int* out) {
    dim3 block(16, 16), grid((W + 15) / 16, (H + 15) / 16);
    mandelbrot_kernel<<<grid, block>>>(W, H, x0, y0, scale, max_iter, out);
}
