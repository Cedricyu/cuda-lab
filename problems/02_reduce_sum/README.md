# 02 陣列總和

```cpp
void solve(const int* a, int n, long long* out);
```

把 `a[0..n-1]` 全部加起來存到 `*out`。呼叫前 `*out` 已經是 0。

- `1 <= n <= 16,777,216`，`-1000 <= a[i] <= 1000`
- 總和可能超過 `int` 範圍（測資 `overflow`），要用 64 位元累加

## 測資

| 名稱 | 內容 |
|---|---|
| n1 / small / mid | n = 1、777、1,000,003 |
| overflow | n = 4,194,304，全部是 1000 |
| perf | n = 16,777,216 |

## 提示

- 每個元素都對同一個位址 `atomicAdd`，大量 thread 會在那裡排隊，比 CPU 還慢（會被判 SLOW）
- 標準做法：每個 thread 先累加多個元素 → block 內用 shared memory 或 `__shfl_down_sync` 合併 → 每個 block 只做一次 `atomicAdd`
- 64 位元 atomic：`atomicAdd((unsigned long long*)out, (unsigned long long)x)`，二補數加法對負數一樣正確
