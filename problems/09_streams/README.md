# 09 CUDA stream

```cpp
void solve(const float* h_in, float* h_out, int n, int iters, float* d_in, float* d_out);
```

前八題的資料一開始就在 GPU 上，計時只算 kernel。實際的程式通常是：資料在 CPU → 複製到 GPU → 算 → 複製回 CPU。這題**連複製一起計時**，要練的是用 **stream** 讓「複製」和「計算」同時進行。

kernel 已經寫在 `solution.cu` 裡，而且一開始就能 AC。你要改的是 `solve()` 怎麼安排工作。

## 規格

對每個元素：

```
x = h_in[i]
v = x
重複 iters 次：v = 0.9f * v + 0.1f * x * x - 0.05f * v * v
h_out[i] = v
```

- `h_in`、`h_out`：CPU 上的 **pinned memory**（用 `cudaMallocHost` 配置的），各 `n` 個 float
- `d_in`、`d_out`：已經配置好的 GPU 緩衝區，各 `n` 個 float，可以自由使用
- 每次呼叫前，`h_out`、`d_in`、`d_out` 都會被清成 0。所以每次都一定要把輸入重新複製過去
- 計時從呼叫 `solve()` 開始，到 GPU 上所有工作（包含你開的每一個 stream）都結束為止。`solve()` 回傳前不需要自己 sync
- 誤差容許：相對 1e-4、絕對 1e-5
- `1 <= n <= 16,777,216`，`0 <= iters <= 4096`

## 測資

| 名稱 | 內容 |
|---|---|
| n1 | n = 1 |
| small | n = 1000，iters = 100 |
| zero | n = 777，iters = 0（輸出等於輸入） |
| odd | n = 1,000,003，iters = 64（切不整齊） |
| perf | n = 4,194,304，iters = 2048 |

## stream 是什麼

stream 是一條 GPU 的**工作佇列**。同一個 stream 裡的工作一定照順序一個接一個做；**不同 stream 的工作之間沒有順序**，GPU 可以同時做。

- 沒指定 stream 時，用的是預設 stream（stream 0）。`cudaMemcpy` 和 `kernel<<<g, b>>>` 都在這裡排隊，所以前面八題都是一件做完才做下一件
- GPU 裡有兩種硬體可以同時工作：**copy engine**（負責 host↔device 複製）和 **SM**（跑 kernel）。工作全部排在同一個 stream，同一時間只會用到其中一種

```cpp
cudaStream_t s;
cudaStreamCreate(&s);                                         // 建立
cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);  // 非同步複製，排進 s
kernel<<<grid, block, 0, s>>>(...);                           // 第 4 個參數是 stream（第 3 個是 dynamic shared memory 大小）
cudaStreamSynchronize(s);                                     // 等 s 裡的工作做完
cudaStreamDestroy(s);
```

`cudaMemcpyAsync` 要搭配 **pinned memory** 才會真的非同步。一般 `malloc` 出來的記憶體，作業系統可能會把它換頁出去，driver 只好先複製到一塊暫存的 pinned 緩衝區，就沒辦法跟計算重疊。這題的 `h_in`、`h_out` 已經是 pinned 了。

## 現在的寫法慢在哪

```
時間 →
copy engine : [====== H2D 全部 ======]                         [====== D2H 全部 ======]
SM          :                         [==== kernel 全部 ====]
```

三件事輪流做，每一刻都只有一種硬體在忙。切成 4 段、每段用自己的 stream：

```
copy engine : [H0][H1][H2][H3]          [D0][D1][D2][D3]
SM          :     [K0][K1][K2][K3]
```

第 0 段複製完就可以開始算，同時第 1 段在複製。複製的時間大約是計算的 1.7 倍，所以最快的情況下，總時間接近「只算複製」的時間，計算整個藏起來了。

## 提示

- 先用 `cudaGetDeviceProperties` 看 `asyncEngineCount`：RTX 5060 是 **1**，表示 H2D 和 D2H **共用一個 copy engine**，不能同時進行，只有「複製」和「計算」可以重疊
- **發指令的順序很重要**。直覺的寫法是每一段依序做「複製進去 → 算 → 複製出來」：

  ```cpp
  for (c = 0; c < 4; c++) { H2D(c, s[c]); kernel(c, s[c]); D2H(c, s[c]); }
  ```

  在這台機器（WSL2）上實測，這樣**比原本還慢**（116x vs 127x）。原因：所有複製共用一個 copy engine，在硬體上大致照發出的順序做。D0 要等 K0 算完才能開始，而排在 D0 後面的 H1 就跟著被卡住，結果完全沒有重疊。換一個發指令的順序就好了，想想看要怎麼排
- 切幾段？太少，重疊的部分少，一開始和最後還是只有一種硬體在忙；太多，每段都有啟動的開銷。試試 2、4、8、16 段
- 最後一段可能不滿，記得處理 `n` 不能整除的情況
- `cudaStreamCreate` 本身也要花時間，可以考慮只建一次（例如用 `static` 變數）
- 用時間軸看最清楚，可以直接看到每個 stream 的複製和 kernel 有沒有疊在一起。先跑一次 `python3 judge.py 9`，再執行：

  ```bash
  python3 problems/09_streams/timeline.py
  ```

  它會用 `nsys` 量 `build/09_streams`（judge 最後編譯的版本），把最後一次 `solve()` 畫成每個 stream 一行的文字時間軸，並算出重疊省下多少時間。原始的 `nsys` 報表在 `build/streams.nsys-rep`，也可以拿到 Windows 上用 Nsight Systems 圖形介面打開

## 實測（RTX 5060）

| 寫法 | 加速 |
|---|---|
| 原本的寫法（全部複製 → 全部算 → 全部複製回來） | 127x |
| 4 段，每段依序 H2D → kernel → D2H | 116x（SLOW 的邊緣） |
| 2 段，順序排對 | 178x |
| 4～16 段，順序排對 | 214x ★ |
