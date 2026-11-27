# CUDA 平行化練習

九題 GPU 平行程式練習，附本機判題程式。每題你只要改 `problems/<題目>/solution.cu`，執行 `judge.py`，判題程式就會：

1. 第一次執行時自動產生測資（`problems/*/tests/`，約 500 MB），並用 CPU 單執行緒參考解算出標準答案與基準時間
2. 用 `nvcc` 編譯你的 `solution.cu`（搭配該題的 `harness.cu`）
3. 逐筆跑測資、比對答案
4. 在效能測資（`perf`）上計算 **加速比 = CPU 單執行緒時間 ÷ 你的 GPU 時間**

## 怎麼跑

```bash
python3 judge.py          # 全部題目
python3 judge.py 3        # 只跑第 3 題
python3 judge.py 2 --sol 我的解答.cu
python3 judge.py --regen  # 換電腦或想重量 CPU 基準時，重新產生測資
```

需要：CUDA Toolkit（`nvcc`）、`g++`、Python 3 + numpy。

## 題目

| 題目 | 主題 | 會練到 | 通過 / 進階 ★ |
|---|---|---|---|
| [01 向量加法](problems/01_vector_add/README.md) | `c = a + b` | thread index、grid/block 大小、邊界檢查 | 10x / 25x |
| [02 陣列總和](problems/02_reduce_sum/README.md) | reduction | shared memory、warp shuffle、減少 atomic | 5x / 20x |
| [03 直方圖](problems/03_histogram/README.md) | histogram | atomic 競爭、shared memory 私有化 | 10x / 200x |
| [04 矩陣乘法](problems/04_matmul/README.md) | GEMM | tiling、記憶體合併存取、暫存器重用 | 50x / 350x |
| [05 前綴和](problems/05_prefix_sum/README.md) | inclusive scan | 多 block 協作、階層式演算法 | 4x / 9x |
| [06 Mandelbrot 碎形](problems/06_mandelbrot/README.md) | 碎形 | 一個 thread 一個像素、2D grid、warp divergence | 500x / 3500x |
| [07 影像濾波](problems/07_conv2d/README.md) | 2D 卷積 | 2D tiling + halo、constant memory、暫存器重用 | 100x / 700x |
| [08 光線追蹤](problems/08_raytrace/README.md) | ray tracing | 計算量瓶頸、以 block 為單位篩選、shared memory 清單 | 150x / 3000x |
| [09 CUDA stream](problems/09_streams/README.md) | 複製與計算重疊 | stream、`cudaMemcpyAsync`、pinned memory、發指令的順序 | 100x / 190x |

門檻是在 RTX 5060 上依參考解與天真解實測校準的：天真寫法通常能過「通過」門檻（01、02、05 例外，太天真會被判 SLOW），要拿 ★ 就得做該題的經典最佳化。換了 GPU，數字會不太一樣。

## 判定結果

| 結果 | 意思 |
|---|---|
| `AC` | 全部答對，加速比也達到門檻 |
| `WA` | 答案錯誤（會顯示第一個錯的位置、你的輸出和正確答案） |
| `RE` | 執行錯誤，例如 CUDA illegal memory access（多半是陣列越界） |
| `TLE` | 單筆測資超過 30 秒 |
| `CE` | 編譯錯誤 |
| `SLOW` | 答案正確，但加速比低於門檻 |

## 規則

- 只改 `solution.cu`。`harness.cu`、`cpu_ref.cpp`、`common/` 是判題用的。
- `solve()` 收到的指標都已經在 GPU 上；harness 負責 host↔device 複製，這部分**不計時**（第 9 題例外：資料在 CPU 上，複製也要計時）。
- 計時從呼叫 `solve()` 開始，到 GPU 工作全部結束為止（暖身 1 次後量 5 次，取最快一次）。
- 每次呼叫 `solve()` 前，輸出緩衝區都會被清成 0。
- 不可以使用 cuBLAS、CUB、Thrust 等函式庫，要自己寫 kernel。
- 參考解放在 `solutions/`，卡住再看。可以用 `python3 judge.py --sol-dir solutions` 驗證。

## 除錯小技巧

```bash
compute-sanitizer build/01_vector_add problems/01_vector_add/tests/small.in /tmp/out.bin
```

`compute-sanitizer` 會指出越界存取發生在哪一行（judge 編譯時有加 `-lineinfo`）。先跑過一次 judge，`build/` 底下才會有執行檔。
