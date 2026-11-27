#!/usr/bin/env python3
"""06 影像濾波示範：拿一張真的照片，用你的 solve() 套上幾種常見的濾波器，存成圖片看效果。

用法（在 cuda-lab/ 底下執行）：
  python3 problems/06_conv2d/demo.py                       # 用你的 problems/06_conv2d/solution.cu
  python3 problems/06_conv2d/demo.py --sol solutions/06_conv2d.cu   # 用參考解
  python3 problems/06_conv2d/demo.py --cpu                 # 用 CPU 參考解（還沒寫 GPU 版時先看效果）
  python3 problems/06_conv2d/demo.py --image 我的照片.jpg   # 換成自己的圖片

輸出在 build/demo_06/：每個濾波器一張 PNG，加上一張全部並排的 overview.png。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import judge  # noqa: E402  共用 judge.py 的編譯設定

# 名稱、濾波器、顯示方式（"clip"：直接截到 [0,1]；"abs"：取絕對值再放大，給邊緣偵測用）
FILTERS = [
    ("原圖", np.array([[1.0]]), "clip"),
    ("平均模糊 7×7", np.full((7, 7), 1 / 49), "clip"),
    ("高斯模糊 5×5", np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1]) / 256, "clip"),
    ("銳化 3×3", np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]), "clip"),
    ("邊緣偵測 3×3", np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]), "abs"),
    ("垂直邊緣 Sobel", np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]), "abs"),
    ("浮雕 3×3", np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]), "clip"),
]
FONT_CANDIDATES = [
    "/mnt/c/Windows/Fonts/msjh.ttc",  # WSL：微軟正黑體
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msjh.ttc",
]


def default_image():
    import matplotlib
    return Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"


def load_gray(path, max_side):
    im = Image.open(path).convert("L")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def pad_filter(f):
    """1×1 的「原圖」濾波器補成 3×3（題目規定 R >= 1）。"""
    if f.shape[0] >= 3:
        return f.astype(np.float32)
    g = np.zeros((3, 3), np.float32)
    g[1, 1] = f[0, 0]
    return g


def numpy_conv(img, filt):
    """用 numpy 照定義算一次，拿來檢查 solve() 的答案。"""
    R = filt.shape[0] // 2
    H, W = img.shape
    p = np.pad(img, R)
    out = np.zeros_like(img)
    for dy in range(2 * R + 1):
        for dx in range(2 * R + 1):
            out += p[dy:dy + H, dx:dx + W] * filt[dy, dx]
    return out


def build(use_cpu, sol):
    p = next(q for q in judge.PROBLEMS if q.pid == "06_conv2d")
    judge.BUILD.mkdir(exist_ok=True)
    if use_cpu:
        exe = judge.BUILD / "06_conv2d_cpu"
        r = judge.run(["g++", "-O2", "-std=c++17", f"-I{judge.COMMON}", str(HERE / "cpu_ref.cpp"), "-o", str(exe)])
    else:
        exe, r = judge.build_solution(p, sol)
    if r.returncode != 0:
        sys.exit("編譯失敗：\n" + (r.stderr or r.stdout))
    return exe


def to_display(out, mode):
    if mode == "abs":
        a = np.abs(out)
        out = a / max(np.percentile(a, 99.5), 1e-6)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def overview(tiles, path):
    font = next((ImageFont.truetype(f, 22) for f in FONT_CANDIDATES if os.path.exists(f)), None)
    h, w = tiles[0][1].shape
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    label_h, gap = 36, 8
    sheet = Image.new("L", (cols * (w + gap) + gap, rows * (h + label_h + gap) + gap), 255)
    draw = ImageDraw.Draw(sheet)
    for k, (name, arr) in enumerate(tiles):
        x = gap + (k % cols) * (w + gap)
        y = gap + (k // cols) * (h + label_h + gap)
        draw.text((x + 4, y + 6), name if font else f"filter {k}", fill=0, font=font)
        sheet.paste(Image.fromarray(arr), (x, y + label_h))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser(description="06 影像濾波示範")
    ap.add_argument("--image", type=Path, default=None, help="輸入圖片（預設是 matplotlib 附的 Grace Hopper 照片）")
    ap.add_argument("--sol", type=Path, default=HERE / "solution.cu", help="要用的 solution.cu")
    ap.add_argument("--cpu", action="store_true", help="改用 CPU 參考解")
    ap.add_argument("--max-side", type=int, default=600, help="圖片長邊縮到多少像素以內")
    ap.add_argument("--out", type=Path, default=judge.BUILD / "demo_06")
    args = ap.parse_args()

    src = args.image or default_image()
    img = load_gray(src, args.max_side)
    H, W = img.shape
    exe = build(args.cpu, args.sol.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    who = "CPU 參考解" if args.cpu else args.sol
    print(f"圖片 {src.name}：{W}×{H}，使用 {who}\n")

    tiles = []
    for k, (name, f, mode) in enumerate(FILTERS):
        filt = pad_filter(f)
        R = filt.shape[0] // 2
        inp, outp = args.out / "tmp.in", args.out / "tmp.out"
        inp.write_bytes(judge.i32(H) + judge.i32(W) + judge.i32(R) + img.tobytes() + filt.tobytes())
        r = subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"{name}：執行失敗\n{r.stderr}")
        out = np.fromfile(outp, dtype=np.float32).reshape(H, W)
        err = float(np.max(np.abs(out - numpy_conv(img, filt))))
        ms = judge.parse_time(r.stdout)
        status = "✓" if err <= 1e-3 else "✗ 跟正確答案不一樣"
        print(f"  {2*R+1}×{2*R+1}  {ms:8.3f} ms  最大誤差 {err:.2e}  {status}  {name}")
        disp = to_display(out, mode)
        Image.fromarray(disp).save(args.out / f"{k}_{name.split()[0]}.png")
        tiles.append((name, disp))
    inp.unlink(missing_ok=True)
    outp.unlink(missing_ok=True)

    overview(tiles, args.out / "overview.png")
    print(f"\n輸出：{args.out}/overview.png（以及每個濾波器各一張）")
    if not args.cpu and all(np.all(t[1] == 0) for t in tiles):
        print("所有輸出都是黑的：solution.cu 可能還沒寫，先用 --cpu 看看效果")


if __name__ == "__main__":
    main()
