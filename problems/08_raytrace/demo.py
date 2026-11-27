#!/usr/bin/env python3
"""08 光線追蹤示範：用你的 solve() 畫一張場景，存成 PNG。

用法（在 cuda-lab/ 底下執行）：
  python3 problems/08_raytrace/demo.py                                # 用你的 solution.cu
  python3 problems/08_raytrace/demo.py --sol solutions/08_raytrace.cu # 用參考解
  python3 problems/08_raytrace/demo.py --cpu                          # 用 CPU 參考解
  python3 problems/08_raytrace/demo.py --spheres 2000 --seed 7 --width 1920 --height 1080

輸出：build/demo_08/render.png（另外會把跟正確答案不一樣的像素標成紅色，存成 diff.png）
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
    p = next(q for q in judge.PROBLEMS if q.pid == "08_raytrace")
    judge.BUILD.mkdir(exist_ok=True)
    if cpu:
        exe = judge.BUILD / "08_raytrace_cpu"
        r = judge.run(["g++", "-O2", "-std=c++17", f"-I{judge.COMMON}", str(HERE / "cpu_ref.cpp"), "-o", str(exe)])
    else:
        exe, r = judge.build_solution(p, sol)
    if r.returncode != 0:
        sys.exit("編譯失敗：\n" + (r.stderr or r.stdout))
    return exe


def render(exe, inp, outp, W, H):
    r = subprocess.run([str(exe), str(inp), str(outp)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"執行失敗\n{r.stderr}")
    return np.fromfile(outp, dtype=np.float32).reshape(H, W, 3), judge.parse_time(r.stdout)


def main():
    ap = argparse.ArgumentParser(description="08 光線追蹤示範")
    ap.add_argument("--sol", type=Path, default=HERE / "solution.cu")
    ap.add_argument("--cpu", action="store_true", help="改用 CPU 參考解")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--spheres", type=int, default=512)
    ap.add_argument("--seed", type=int, default=7005)
    ap.add_argument("--out", type=Path, default=judge.BUILD / "demo_08")
    args = ap.parse_args()

    W, H, S = args.width, args.height, args.spheres
    args.out.mkdir(parents=True, exist_ok=True)
    inp, outp, ref = args.out / "scene.in", args.out / "mine.out", args.out / "ref.out"
    inp.write_bytes(judge.gen_scene(W, H, S)(np.random.default_rng(args.seed)))

    exe = build(args.cpu, args.sol.resolve())
    img, ms = render(exe, inp, outp, W, H)
    who = "CPU 參考解" if args.cpu else args.sol
    print(f"{W}×{H}，{S} 顆球，使用 {who}：{ms:.3f} ms")
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(args.out / "render.png")

    if not args.cpu:  # 跟 CPU 參考解比對，把不一樣的像素標紅
        want, cpu_ms = render(build(True, None), inp, ref, W, H)
        bad = ~np.all(np.isclose(img, want, rtol=1e-3, atol=1e-3), axis=2)
        print(f"CPU 參考解：{cpu_ms:.1f} ms（加速 {cpu_ms / max(ms, 1e-6):.0f}x）")
        print(f"跟正確答案不一樣的像素：{int(bad.sum())} / {W * H}")
        diff = (np.clip(want, 0, 1) * 255 * 0.35).astype(np.uint8)
        diff[bad] = [255, 0, 0]
        Image.fromarray(diff).save(args.out / "diff.png")
    for f in (inp, outp, ref):
        f.unlink(missing_ok=True)
    print(f"輸出：{args.out}/render.png")


if __name__ == "__main__":
    main()
