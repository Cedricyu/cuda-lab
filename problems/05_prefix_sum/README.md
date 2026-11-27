# 05 前綴和（Inclusive Scan）

```cpp
void solve(const int* in, int* out, int n);
```

`out[i] = in[0] + in[1] + ... + in[i]`。

- `1 <= n <= 16,777,216`，`-3 <= in[i] <= 10`（結果不會超過 `int` 範圍）
- 需要暫存空間可以自己 `cudaMalloc`，但這會算進時間，建議用 `static` 變數只配置一次

## 測資

| 名稱 | 內容 |
|---|---|
| n1 / small | n = 1、1000 |
| edge | n = 1025，剛好跨過 1024（常見的 block 大小） |
| mid | n = 1,000,003 |
| perf | n = 16,777,216 |

## 提示

- 這題難在 block 之間有相依性：第 k 個 block 的結果需要前面所有 block 的總和
- Hillis-Steele（每輪 `out[i] += out[i - 2^d]`，跑 log n 輪全域記憶體）雖然平行，但只有 1x 左右，會被判 SLOW
- 三階段做法：
  1. 每個 block 在 shared memory 掃描自己那一段，並寫出 block 總和
  2. 掃描「block 總和」陣列（數量很多時可以遞迴）
  3. 每個 block 把前面 block 的累計總和加回去
- block 內的掃描可以用 `__shfl_up_sync` 在 warp 內完成，再合併各 warp
