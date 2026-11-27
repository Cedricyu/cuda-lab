# 07 影像濾波（2D 卷積）

```cpp
void solve(const float* img, int H, int W, const float* filt, int R, float* out);
```

`img` 和 `out` 是 H×W、row-major 的 float 圖片，`filt` 是 K×K 的濾波器（`K = 2R + 1`）。每個輸出像素是「以它為中心的 K×K 鄰居」和濾波器逐格相乘再加總：

```
out[y*W + x] = Σ_{dy=-R..R} Σ_{dx=-R..R}  img[(y+dy)*W + (x+dx)] * filt[(dy+R)*K + (dx+R)]
```

- **超出圖片的像素當作 0**（zero padding）
- 濾波器**不翻轉**，`filt[0]` 對應左上角的鄰居（嚴格說這叫 correlation，影像處理和深度學習裡通常也叫卷積）
- `1 <= H, W <= 4096`，`1 <= R <= 3`（3×3、5×5、7×7）
- 圖片在 [0, 1]，濾波器在 [-1, 1] 而且不對稱，把濾波器上下或左右弄反都會 WA
- 允許誤差：`|輸出 - 答案| <= 1e-4 + 1e-4 × |答案|`

## 拿真的照片看效果

同一個 `solve()`，換不同的濾波器，就能做出模糊、銳化、邊緣偵測、浮雕：

![同一張照片套上 6 種濾波器](example.jpg)

```bash
python3 problems/07_conv2d/demo.py            # 用你的 solution.cu 跑上面這幾種濾波器
python3 problems/07_conv2d/demo.py --cpu      # 還沒寫 GPU 版時，先用 CPU 參考解看效果
python3 problems/07_conv2d/demo.py --image 我的照片.jpg
```

結果會存在 `build/demo_07/`。示範程式也會把你的輸出跟 numpy 算的答案比對，哪個濾波器算錯會直接標出來。預設的照片是 matplotlib 附的 Grace Hopper 肖像（公有領域）。

| 濾波器 | 長相 | 為什麼會有這個效果 |
|---|---|---|
| 平均模糊 | 全部都是 1/49 | 每個像素換成鄰居的平均，細節被抹平 |
| 高斯模糊 | 中間大、外圍小 | 也是平均，但離中心越近權重越大，比較自然 |
| 銳化 | 中間 5、上下左右 -1 | 自己放大，減掉鄰居，跟鄰居不一樣的地方（邊緣）被加強 |
| 邊緣偵測 | 中間 8、周圍 -1 | 總和是 0：平坦的地方變成 0（黑），只剩變化大的地方 |
| Sobel | 左 -1 -2 -1、右 1 2 1 | 右邊減左邊，只對左右方向的亮度變化有反應，所以抓到的是垂直的邊 |
| 浮雕 | 左上負、右下正 | 像光從一個角度打過來，邊緣一邊亮一邊暗 |

## 測資

| 名稱 | 內容 |
|---|---|
| n1 | 1×1，3×3 濾波器 |
| small | 17×23，3×3 濾波器 |
| edge | 5×4，7×7 濾波器，濾波器比圖片還大 |
| thin | 2000×3，5×5 濾波器，又高又窄 |
| odd | 1000×777，5×5 濾波器，不是 tile 大小的倍數 |
| perf | 4096×4096，7×7 濾波器 |

## 提示

- 天真版：跟第 4 題一樣用 2D block，每個 thread 算一個像素。注意 `x` 要用 `threadIdx.x`，相鄰的 thread 才會讀寫相鄰的像素（x、y 弄反會慢將近 4 倍，過不了門檻）
- 相鄰的輸出像素會用到幾乎一樣的鄰居：7×7 時，每個輸入像素會被 49 個 thread 各讀一次。**Tiling**：block 先把它要的那塊圖片載進 shared memory，再從 shared memory 讀
- tile 要比 block 負責的輸出區域**每邊多 R 格**（halo），halo 落在圖片外面的地方要補 0
- 濾波器很小、所有 thread 都讀同一格，可以放進 `__constant__` 記憶體。`filt` 已經在 GPU 上，用 `cudaMemcpyToSymbol(符號, filt, 大小, 0, cudaMemcpyDeviceToDevice)` 複製過去
- 只做 tiling 大約 400x。要拿 ★：讓每個 thread 算**同一欄、上下相鄰**的好幾個輸出，同一欄的鄰居讀進暫存器後可以給這幾個輸出共用；把 R 做成 template 參數，讓迴圈能完全展開
