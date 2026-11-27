# 04 矩陣乘法

```cpp
void solve(const float* A, const float* B, float* C, int N);
```

`A`、`B`、`C` 都是 N×N、row-major 的 float 矩陣，計算 `C = A × B`：

```
C[i*N + j] = Σ_k A[i*N + k] * B[k*N + j]
```

- `1 <= N <= 1024`，元素範圍在 [-1, 1]
- 允許誤差：`|輸出 - 答案| <= 1e-3 + 1e-3 × |答案|`

## 測資

| 名稱 | 內容 |
|---|---|
| n1 / small / mid | N = 1、17、100 |
| odd | N = 255，不是 tile 大小的倍數 |
| perf | N = 1024 |

## 提示

- 天真版：每個 thread 算一個 `C[i][j]`，用 2D block（例如 16×16），大約 150x 左右
- **Tiling**：block 合作把 A、B 的一小塊（例如 32×32）載入 shared memory，`__syncthreads()` 之後再重複使用，減少全域記憶體讀取
- 讓每個 thread 算多個輸出（例如同一欄的 4 個），把 B 的值留在暫存器重複使用，才拿得到 ★
- N 不是 tile 的倍數時，tile 超出範圍的部分要補 0
