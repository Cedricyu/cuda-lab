#!/usr/bin/env python3
"""用 nsys 量 build/09_streams，把最後一次 solve() 畫成文字時間軸。

用法：
  python3 problems/09_streams/timeline.py              # 量 judge 最後編譯的 build/09_streams
  python3 problems/09_streams/timeline.py --width 120  # 畫寬一點

先跑過一次 `python3 judge.py 9`，build/ 底下才會有執行檔與測資。
"""
import argparse
import csv
import io
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "build" / "09_streams"
INP = ROOT / "problems" / "09_streams" / "tests" / "perf.in"
REP = ROOT / "build" / "streams"

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=int, default=100)
args = ap.parse_args()

for f in (EXE, INP):
    if not f.exists():
        sys.exit(f"找不到 {f}，請先跑一次 python3 judge.py 9")

subprocess.run(["nsys", "profile", "-o", str(REP), "--force-overwrite", "true",
                str(EXE), str(INP), str(ROOT / "build" / "streams_out.bin")],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
out = subprocess.run(["nsys", "stats", "--force-export=true", "--report", "cuda_gpu_trace",
                      "--format", "csv", f"{REP}.nsys-rep"],
                     check=True, capture_output=True, text=True).stdout
rows = list(csv.DictReader(io.StringIO("\n".join(l for l in out.splitlines() if l.count(",") > 5))))

# harness 每次呼叫 solve() 前都會 memset 清緩衝區，用它把每一次分開，只看最後一次
runs, cur = [], []
for r in rows:
    if "memset" in r["Name"]:
        if cur:
            runs.append(cur)
        cur = []
    else:
        cur.append(r)
if cur:
    runs.append(cur)
ev = runs[-1]

def kind(name):
    if "Host-to-Device" in name: return "H"
    if "Device-to-Host" in name: return "D"
    return "K"

t0 = min(int(r["Start (ns)"]) for r in ev)
t1 = max(int(r["Start (ns)"]) + int(r["Duration (ns)"]) for r in ev)
span = t1 - t0
W = args.width
streams = sorted({r["Strm"] for r in ev}, key=int)

print(f"最後一次 solve()：GPU 從第一個動作到最後一個動作共 {span / 1e6:.2f} ms\n")
print("H = 複製進去 (H2D)   K = kernel   D = 複製回來 (D2H)\n")
for s in streams:
    line = [" "] * W
    for r in ev:
        if r["Strm"] != s:
            continue
        a = (int(r["Start (ns)"]) - t0) * W // span
        b = max(a + 1, (int(r["Start (ns)"]) + int(r["Duration (ns)"]) - t0) * W // span)
        for i in range(a, min(b, W)):
            line[i] = kind(r["Name"])
    print(f"stream {s:>3} |{''.join(line)}|")
print(f"{'':10} 0{'':{W - 9}}{span / 1e6:6.2f} ms")

tot = {"H": 0, "K": 0, "D": 0}
for r in ev:
    tot[kind(r["Name"])] += int(r["Duration (ns)"])
busy = sum(tot.values())
print(f"\n各自加總：H2D {tot['H'] / 1e6:.2f} ms、kernel {tot['K'] / 1e6:.2f} ms、D2H {tot['D'] / 1e6:.2f} ms，"
      f"合計 {busy / 1e6:.2f} ms")
print(f"實際只花 {span / 1e6:.2f} ms → 重疊省下 {(busy - span) / 1e6:.2f} ms（{(busy - span) / busy * 100:.0f}%）")
