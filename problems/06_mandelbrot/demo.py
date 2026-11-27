#!/usr/bin/env python3
"""06 Mandelbrot 示範：用你的 solve() 畫碎形，存成 PNG。

用法（在 cuda-lab/ 底下執行）：
  python3 problems/06_mandelbrot/demo.py                                  # 用你的 solution.cu
  python3 problems/06_mandelbrot/demo.py --sol solutions/06_mandelbrot.cu # 用參考解
  python3 problems/06_mandelbrot/demo.py --cpu                            # 用 CPU 參考解
  python3 problems/06_mandelbrot/demo.py --center -0.745 0.11 --width 0.02 --iter 1000   # 放大海馬谷

輸出：build/demo_06/mandelbrot.png（上色後的碎形）和 iterations.png（每個像素的迭代次數，越亮越多）
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import judge  # noqa: E402


def build(cpu, sol):
    p = next(q for q in judge.PROBLEMS if q.pid == "06_mandelbrot")
    judge.BUILD.mkdir(exist_ok=True)
    if cpu:
        exe = judge.BUILD / "06_mandelbrot_cpu"
        r = judge.run(["g++", "-O2", "-std=c++17", f"-I{judge.COMMON}", str(HERE / "cpu_ref.cpp"), "-o", str(exe)])
    else:
        exe, r = judge.build_solution(p, sol)
    if r.returncode != 0:
        sys.exit("編譯失敗：\n" + (r.stderr or r.stdout))
    return exe


def colorize(it, max_iter):
    """發散得越慢越亮；集合裡面（跑滿 max_iter）塗黑。"""
    t = np.sqrt(it / max_iter)
    rgb = np.stack([9 * (1 - t) * t ** 3, 15 * (1 - t) ** 2 * t ** 2, 8.5 * (1 - t) ** 3 * t], axis=-1)
    rgb = np.clip(rgb, 0, 1)
    rgb[it >= max_iter] = 0
    return (rgb * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="06 Mandelbrot 示範")
    ap.add_argument("--sol", type=Path, default=HERE / "solution.cu")
    ap.add_argument("--cpu", action="store_true", help="改用 CPU 參考解")
    ap.add_argument("--size", type=int, nargs=2, default=[1600, 1000], metavar=("W", "H"))
    ap.add_argument("--center", type=float, nargs=2, default=[-0.65, 0.0], metavar=("X", "Y"))
    ap.add_argument("--width", type=float, default=3.4, help="畫面橫向涵蓋多寬")
    ap.add_argument("--iter", type=int, default=1024, help="max_iter")
    ap.add_argument("--out", type=Path, default=judge.BUILD / "demo_06")
    args = ap.parse_args()

    W, H = args.size
    args.out.mkdir(parents=True, exist_ok=True)
    inp, outp = args.out / "view.in", args.out / "view.out"
    inp.write_bytes(judge.gen_mandel(W, H, args.iter, *args.center, args.width)(None))
    exe = build(args.cpu, args.sol.resolve())
    r = subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"執行失敗\n{r.stderr}")
    it = np.fromfile(outp, dtype=np.int32).reshape(H, W)
    inp.unlink(missing_ok=True)
    outp.unlink(missing_ok=True)

    who = "CPU 參考解" if args.cpu else args.sol
    print(f"{W}×{H}，max_iter = {args.iter}，使用 {who}：{judge.parse_time(r.stdout):.3f} ms")
    print(f"平均每個像素迭代 {it.mean():.0f} 次，最多 {it.max()} 次；{(it >= args.iter).mean():.0%} 的像素在集合裡面（跑滿）")
    if it.max() == 0:
        print("全部都是 0：solution.cu 可能還沒寫，先用 --cpu 看看效果")
    Image.fromarray(colorize(it, args.iter)).save(args.out / "mandelbrot.png")
    Image.fromarray((np.sqrt(it / args.iter) * 255).astype(np.uint8)).save(args.out / "iterations.png")
    print(f"輸出：{args.out}/mandelbrot.png、iterations.png")


if __name__ == "__main__":
    main()
