# 06 Mandelbrot 碎形

```cpp
void solve(int W, int H, float x0, float y0, float scale, int max_iter, int* out);
```

每個像素對應複數平面上的一個點 c，反覆計算 `z = z² + c`，看要幾次 |z| 才會超過 2（發散）。把每個像素的次數上色，就是下面這張圖。

![整個 Mandelbrot 集合，以及放大的海馬谷](example.jpg)

前面五題的瓶頸幾乎都在記憶體：怎麼讀得少、讀得連續。這題反過來，完全不用讀記憶體，**只有計算**。每個像素的計算完全獨立，一個 thread 算一個像素就能 AC，難的是怎麼面對「每個 thread 的工作量差很多」。

## 規格

`out[py*W + px]` 是像素 `(px, py)` 的迭代次數（`py = 0` 是最上面一列）：

```
cx = x0 + (px + 0.5f) * scale          ← (x0, y0) 是畫面左上角，scale 是一個像素的寬度
cy = y0 - (py + 0.5f) * scale          ← 往下走 y 變小
zx = 0, zy = 0
for (i = 0; i < max_iter; i++) {
    x2 = zx * zx;  y2 = zy * zy;
    if (x2 + y2 > 4.0f) break;         ← |z| > 2，發散了
    zy = 2.0f * zx * zy + cy;
    zx = x2 - y2 + cx;
}
out = i                                 ← 從來沒發散的話是 max_iter
```

- 全部用 **float**，運算順序照上面寫。答案要**完全一樣**（逐一比對，不允許誤差）
- 這題編譯時加了 `-fmad=false`：碎形的邊界是混沌的，`a * b + c` 如果被合併成一個 FMA 指令（少一次捨入），迭代次數就可能整個不同。關掉之後，GPU 每一步的結果都跟 CPU 一模一樣
- `1 <= W, H <= 4096`，`1 <= max_iter <= 10000`

## 測資

| 名稱 | 內容 |
|---|---|
| n1 | 1×1，剛好在集合裡面（跑滿 max_iter） |
| small | 64×48，整個集合，max_iter = 100 |
| thin | 3×1000，又窄又高 |
| odd | 333×199，放大海馬谷，max_iter = 500 |
| perf | 1920×1080，整個集合，max_iter = 1024 |

## 看自己畫出來的圖

```bash
python3 problems/06_mandelbrot/demo.py          # 用你的 solution.cu
python3 problems/06_mandelbrot/demo.py --cpu    # 用 CPU 參考解
python3 problems/06_mandelbrot/demo.py --center -0.745 0.11 --width 0.02 --iter 1000   # 放大海馬谷
```

結果存在 `build/demo_06/`。可以換 `--center`、`--width` 到處放大看看。

## 提示

- 天真版：跟第 4 題一樣用 2D block（例如 16×16），`px` 用 `threadIdx.x`、`py` 用 `threadIdx.y`，每個 thread 照規格算一個像素。記得檢查 `px < W`、`py < H`。這樣大約 **1500x**
- 為什麼加速比比前幾題高這麼多？因為這題完全不用讀記憶體，只有計算，GPU 幾千個核心可以全速跑。第 8 題的光線追蹤也是計算量瓶頸，可以先在這題熟悉
- **Warp divergence**：同一個 warp 的 32 個 thread 一起執行。有的像素 3 次就發散，有的要跑滿 1024 次，整個 warp 要等最慢的那個跑完，先結束的 thread 只能閒著。下面是每個像素的迭代次數（越亮越多），工作量很不平均：

  ![每個像素的迭代次數](iterations.jpg)

  試試看把 block 換成 32×4、8×8、256×1，速度幾乎不變：因為工作量大部分集中在黑色的集合內部，不管怎麼切，那些像素都得跑滿
- 要拿 ★：跑滿 max_iter 的像素佔了大部分時間，但其實可以**不用算**。集合裡最大的兩塊（中間的心形和左邊那顆圓）有公式可以直接判斷，落在裡面的點一定不會發散，直接寫 `max_iter`。公式自己查「Mandelbrot cardioid bulb checking」。這不會改變答案，因為那些點本來就會跑滿
