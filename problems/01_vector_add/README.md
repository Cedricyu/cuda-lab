# 01 向量加法

```cpp
void solve(const float* a, const float* b, float* c, int n);
```

計算 `c[i] = a[i] + b[i]`，`0 <= i < n`。

- `1 <= n <= 16,777,216`
- `a`、`b`、`c` 都是 GPU 上的指標

## 測資

| 名稱 | 內容 |
|---|---|
| n1 | n = 1 |
| small | n = 1000，不是 block 大小的倍數 |
| mid | n = 1,048,579 |
| perf | n = 16,777,216，量加速比 |

## 提示

- 每個 thread 的全域 index：`blockIdx.x * blockDim.x + threadIdx.x`
- grid 大小 `(n + block - 1) / block`，記得在 kernel 裡檢查 `i < n`
- 這題受記憶體頻寬限制，寫對就接近最快了；進階可以試試 grid-stride loop
