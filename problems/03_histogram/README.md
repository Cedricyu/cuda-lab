# 03 直方圖

```cpp
void solve(const unsigned char* data, int n, unsigned int* hist);
```

`hist[v]` = `data` 中等於 `v` 的元素個數，`v = 0..255`。呼叫前 `hist` 已經清成 0。

- `1 <= n <= 67,108,864`

## 測資

| 名稱 | 內容 |
|---|---|
| n1 / small | n = 1、1000，均勻分布 |
| odd | n = 1,000,003，不是 4 的倍數 |
| same | n = 1,048,576，全部都是 7（最嚴重的 atomic 競爭） |
| perf | n = 67,108,864，集中在 128 附近（像照片的亮度分布） |

## 提示

- 直接 `atomicAdd(&hist[data[i]], 1)` 就能 AC，但很多 thread 同時搶幾個 bin，會拿不到 ★
- **私有化**：每個 block 在 shared memory 開一份 `unsigned int local[256]`，先在裡面統計，最後再加回 `hist`
- 一次讀 4 個 byte（`uchar4`）可以減少記憶體指令；如果用了，記得處理 `n % 4` 剩下的尾巴
