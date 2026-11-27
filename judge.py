#!/usr/bin/env python3
"""CUDA 平行化練習判題程式。

用法：
  python3 judge.py                 # 評測全部題目（problems/*/solution.cu）
  python3 judge.py 2 4             # 只評測第 2、4 題
  python3 judge.py 3 --sol my.cu   # 用指定檔案當第 3 題的解答
  python3 judge.py --sol-dir solutions   # 用 solutions/ 底下的同名檔案（驗證參考解）
  python3 judge.py --regen         # 刪掉測資與 CPU 基準，重新產生
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
COMMON = ROOT / "common"
BUILD = ROOT / "build"
TIME_LIMIT_S = 30

# ---------------------------------------------------------------- 終端機顏色
USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


GREEN, RED, YELLOW, CYAN, DIM, BOLD = "32", "31", "33", "36", "2", "1"


# ---------------------------------------------------------------- 題目設定
@dataclass
class Case:
    name: str
    desc: str
    gen: callable  # (rng) -> bytes（輸入檔內容）
    perf: bool = False


@dataclass
class Problem:
    pid: str
    title: str
    out_dtype: str
    pass_speedup: float  # 效能測資的最低加速比（相對 CPU 單執行緒）
    star_speedup: float  # 進階目標
    cases: list = field(default_factory=list)
    rtol: float = 0.0
    atol: float = 0.0
    nvcc_flags: list = field(default_factory=list)  # 這題額外的編譯選項
    max_bad_frac: float = 0.0  # 允許超出誤差的元素比例（光線追蹤在球的輪廓上，浮點誤差可能讓「打到／沒打到」翻轉）


def i32(x):
    return np.array([x], dtype=np.int32).tobytes()


def gen_vec_add(n):
    def g(rng):
        a = rng.uniform(-100, 100, n).astype(np.float32)
        b = rng.uniform(-100, 100, n).astype(np.float32)
        return i32(n) + a.tobytes() + b.tobytes()
    return g


def gen_ints(n, lo, hi):
    def g(rng):
        return i32(n) + rng.integers(lo, hi + 1, n, dtype=np.int32).tobytes()
    return g


def gen_const_int(n, v):
    def g(rng):
        return i32(n) + np.full(n, v, dtype=np.int32).tobytes()
    return g


def gen_bytes_uniform(n):
    def g(rng):
        return i32(n) + rng.integers(0, 256, n, dtype=np.uint8).tobytes()
    return g


def gen_bytes_const(n, v):
    def g(rng):
        return i32(n) + np.full(n, v, dtype=np.uint8).tobytes()
    return g


def gen_bytes_skewed(n):
    # 類似影像亮度分布：集中在中間，很多 thread 會搶同幾個 bin
    def g(rng):
        x = np.clip(rng.normal(128, 12, n), 0, 255).astype(np.uint8)
        return i32(n) + x.tobytes()
    return g


def gen_matrix(N):
    def g(rng):
        A = rng.uniform(-1, 1, N * N).astype(np.float32)
        B = rng.uniform(-1, 1, N * N).astype(np.float32)
        return i32(N) + A.tobytes() + B.tobytes()
    return g


def gen_conv(H, W, R):
    # 圖片在 [0, 1]（像亮度），濾波器在 [-1, 1] 且不對稱，左右或上下顛倒都會被抓到
    def g(rng):
        K = 2 * R + 1
        img = rng.uniform(0, 1, H * W).astype(np.float32)
        filt = rng.uniform(-1, 1, K * K).astype(np.float32)
        return i32(H) + i32(W) + i32(R) + img.tobytes() + filt.tobytes()
    return g


def gen_scene(W, H, S):
    # 第 0 顆是當地板的大球，其他是散落在地板上的小球（可能互相重疊）
    # 每顆球 7 個 float：cx, cy, cz, r, cr, cg, cb
    def g(rng):
        sph = np.zeros((S, 7), np.float32)
        if S > 0:
            sph[0] = [0, -1001, -20, 1000, 0.75, 0.75, 0.7]
        m = S - 1
        if m > 0:
            r = rng.uniform(0.15, 1.0, m)
            sph[1:, 0] = rng.uniform(-14, 14, m)
            sph[1:, 1] = -1 + r
            sph[1:, 2] = rng.uniform(-45, -5, m)
            sph[1:, 3] = r
            sph[1:, 4:7] = rng.uniform(0.15, 1.0, (m, 3))
        return i32(W) + i32(H) + i32(S) + sph.tobytes()
    return g


def gen_mandel(W, H, max_iter, cx, cy, width):
    # 畫面中心 (cx, cy)、橫向寬度 width；輸入存的是左上角 (x0, y0) 和每個像素的大小 scale
    def g(rng):
        scale = width / W
        x0 = cx - width / 2
        y0 = cy + scale * H / 2
        return (i32(W) + i32(H) + i32(max_iter)
                + np.array([x0, y0, scale], dtype=np.float32).tobytes())
    return g


def gen_stream(n, iters):
    def g(rng):
        return i32(n) + i32(iters) + rng.random(n, dtype=np.float32).tobytes()
    return g


PROBLEMS = [
    Problem("01_vector_add", "向量加法", "float32", pass_speedup=10, star_speedup=25,
            rtol=1e-6, atol=1e-6, cases=[
                Case("n1", "n = 1", gen_vec_add(1)),
                Case("small", "n = 1000（不是 block 大小的倍數）", gen_vec_add(1000)),
                Case("mid", "n = 1,048,579", gen_vec_add(1_048_579)),
                Case("perf", "n = 16,777,216", gen_vec_add(1 << 24), perf=True),
            ]),
    Problem("02_reduce_sum", "陣列總和", "int64", pass_speedup=5, star_speedup=20, cases=[
        Case("n1", "n = 1", gen_ints(1, -1000, 1000)),
        Case("small", "n = 777", gen_ints(777, -1000, 1000)),
        Case("mid", "n = 1,000,003", gen_ints(1_000_003, -1000, 1000)),
        Case("overflow", "n = 4,194,304，全部是 1000（總和超過 int 範圍）", gen_const_int(1 << 22, 1000)),
        Case("perf", "n = 16,777,216", gen_ints(1 << 24, -1000, 1000), perf=True),
    ]),
    Problem("03_histogram", "直方圖", "uint32", pass_speedup=10, star_speedup=200, cases=[
        Case("n1", "n = 1", gen_bytes_uniform(1)),
        Case("small", "n = 1000", gen_bytes_uniform(1000)),
        Case("odd", "n = 1,000,003（不是 4 的倍數）", gen_bytes_uniform(1_000_003)),
        Case("same", "n = 1,048,576，全部是同一個值", gen_bytes_const(1 << 20, 7)),
        Case("perf", "n = 67,108,864，集中在中間的分布", gen_bytes_skewed(1 << 26), perf=True),
    ]),
    Problem("04_matmul", "矩陣乘法", "float32", pass_speedup=50, star_speedup=350,
            rtol=1e-3, atol=1e-3, cases=[
                Case("n1", "N = 1", gen_matrix(1)),
                Case("small", "N = 17", gen_matrix(17)),
                Case("mid", "N = 100", gen_matrix(100)),
                Case("odd", "N = 255（不是 tile 大小的倍數）", gen_matrix(255)),
                Case("perf", "N = 1024", gen_matrix(1024), perf=True),
            ]),
    Problem("05_prefix_sum", "前綴和", "int32", pass_speedup=4, star_speedup=9, cases=[
        Case("n1", "n = 1", gen_ints(1, -3, 10)),
        Case("small", "n = 1000", gen_ints(1000, -3, 10)),
        Case("edge", "n = 1025（剛好跨過 1024）", gen_ints(1025, -3, 10)),
        Case("mid", "n = 1,000,003", gen_ints(1_000_003, -3, 10)),
        Case("perf", "n = 16,777,216", gen_ints(1 << 24, -3, 10), perf=True),
    ]),
    # 碎形的邊界是混沌的：乘加被合併成 FMA（少一次捨入）就會讓迭代次數整個不同，
    # 所以關掉 FMA，GPU 的每一步運算都跟 CPU 一樣，答案可以逐一比對
    Problem("06_mandelbrot", "Mandelbrot 碎形", "int32", pass_speedup=500, star_speedup=3500,
            nvcc_flags=["-fmad=false"], cases=[
                Case("n1", "1×1，在集合裡面（跑滿 max_iter）", gen_mandel(1, 1, 100, -0.2, 0.0, 0.01)),
                Case("small", "64×48，整個集合，max_iter = 100", gen_mandel(64, 48, 100, -0.7, 0.0, 3.0)),
                Case("thin", "3×1000，又窄又高", gen_mandel(3, 1000, 200, -0.7, 0.0, 0.01)),
                Case("odd", "333×199，放大海馬谷，max_iter = 500", gen_mandel(333, 199, 500, -0.745, 0.11, 0.02)),
                Case("perf", "1920×1080，整個集合，max_iter = 1024", gen_mandel(1920, 1080, 1024, -0.65, 0.0, 3.6), perf=True),
            ]),
    Problem("07_conv2d", "影像濾波", "float32", pass_speedup=100, star_speedup=700,
            rtol=1e-4, atol=1e-4, cases=[
                Case("n1", "1×1，3×3 濾波器", gen_conv(1, 1, 1)),
                Case("small", "17×23，3×3 濾波器", gen_conv(17, 23, 1)),
                Case("edge", "5×4，7×7 濾波器（比圖片還大）", gen_conv(5, 4, 3)),
                Case("thin", "2000×3，5×5 濾波器（又高又窄）", gen_conv(2000, 3, 2)),
                Case("odd", "1000×777，5×5 濾波器（不是 tile 大小的倍數）", gen_conv(1000, 777, 2)),
                Case("perf", "4096×4096，7×7 濾波器", gen_conv(4096, 4096, 3), perf=True),
            ]),
    Problem("08_raytrace", "光線追蹤", "float32", pass_speedup=150, star_speedup=3000,
            rtol=1e-3, atol=1e-3, max_bad_frac=0.0005, cases=[
                Case("n1", "1×1，1 顆球", gen_scene(1, 1, 1)),
                Case("empty", "37×19，0 顆球（只有天空）", gen_scene(37, 19, 0)),
                Case("small", "64×48，8 顆球", gen_scene(64, 48, 8)),
                Case("odd", "333×111，50 顆球（不是 block 大小的倍數）", gen_scene(333, 111, 50)),
                Case("many", "320×240，2048 顆球（球的數量上限）", gen_scene(320, 240, 2048)),
                Case("perf", "1280×720，512 顆球", gen_scene(1280, 720, 512), perf=True),
            ]),
    Problem("09_streams", "CUDA stream", "float32", pass_speedup=100, star_speedup=190,
            rtol=1e-4, atol=1e-5, cases=[
                Case("n1", "n = 1", gen_stream(1, 10)),
                Case("small", "n = 1000，iters = 100", gen_stream(1000, 100)),
                Case("zero", "n = 777，iters = 0（輸出等於輸入）", gen_stream(777, 0)),
                Case("odd", "n = 1,000,003，iters = 64（切不整齊）", gen_stream(1_000_003, 64)),
                Case("perf", "n = 4,194,304，iters = 2048", gen_stream(1 << 22, 2048), perf=True),
            ]),
]


# ---------------------------------------------------------------- 工具
def run(cmd, cwd=None, timeout=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def parse_time(stdout):
    for line in stdout.splitlines():
        if line.startswith("TIME_MS"):
            return float(line.split()[1])
    return None


def tests_dir(p):
    return ROOT / "problems" / p.pid / "tests"


def ensure_tests(p):
    """產生測資（.in），並用 CPU 單執行緒參考解算出標準答案（.ans）與基準時間。"""
    td = tests_dir(p)
    td.mkdir(exist_ok=True)
    meta_path = td / "cpu_ms.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    missing = [cs for cs in p.cases
               if not (td / f"{cs.name}.in").exists() or not (td / f"{cs.name}.ans").exists()
               or cs.name not in meta]
    if not missing:
        return meta

    BUILD.mkdir(exist_ok=True)
    exe = BUILD / f"{p.pid}_cpu"
    src = ROOT / "problems" / p.pid / "cpu_ref.cpp"
    r = run(["g++", "-O2", "-std=c++17", f"-I{COMMON}", str(src), "-o", str(exe)])
    if r.returncode != 0:
        sys.exit(f"CPU 參考解編譯失敗：\n{r.stderr}")

    for idx, cs in enumerate(p.cases):
        if cs not in missing:
            continue
        print(c(f"  產生測資 {cs.name} …", DIM), flush=True)
        rng = np.random.default_rng(1000 * int(p.pid[:2]) + idx)
        (td / f"{cs.name}.in").write_bytes(cs.gen(rng))
        r = run([str(exe), str(td / f"{cs.name}.in"), str(td / f"{cs.name}.ans")])
        if r.returncode != 0:
            sys.exit(f"CPU 參考解執行失敗：\n{r.stderr}")
        meta[cs.name] = parse_time(r.stdout)
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def build_solution(p, sol_path):
    BUILD.mkdir(exist_ok=True)
    exe = BUILD / p.pid
    harness = ROOT / "problems" / p.pid / "harness.cu"
    cmd = ["nvcc", "-O2", "-std=c++17", "-arch=native", "-lineinfo", *p.nvcc_flags, f"-I{COMMON}",
           f'-DSOLUTION_FILE="{sol_path.resolve()}"', str(harness), "-o", str(exe)]
    r = run(cmd, cwd=harness.parent)
    return exe, r


def compare(p, got_path, ans_path):
    """回傳 (是否正確, 錯誤說明)。"""
    want = np.fromfile(ans_path, dtype=p.out_dtype)
    got = np.fromfile(got_path, dtype=p.out_dtype) if got_path.exists() else np.array([], p.out_dtype)
    if got.size != want.size:
        return False, f"輸出長度 {got.size}，應該是 {want.size}"
    if p.out_dtype.startswith("float"):
        if not np.all(np.isfinite(got)):
            bad = np.flatnonzero(~np.isfinite(got))
            i = int(bad[0])
            return False, f"有 {bad.size} 個 NaN/Inf，第一個在 [{i}]"
        ok = np.isclose(got, want, rtol=p.rtol, atol=p.atol)
    else:
        ok = got == want
    if ok.all():
        return True, ""
    bad = np.flatnonzero(~ok)
    allowed = int(p.max_bad_frac * want.size)
    if bad.size <= allowed:
        return True, ""
    i = int(bad[0])
    extra = f"（最多允許 {allowed} 個）" if allowed else ""
    return False, f"{bad.size} 個位置錯誤{extra}，第一個是 [{i}]：輸出 {got[i]}，應該是 {want[i]}"


# ---------------------------------------------------------------- 評測
def judge_problem(p, sol_path):
    print()
    print(c(f"■ {p.pid}  {p.title}", BOLD), c(f"（{sol_path.relative_to(ROOT) if sol_path.is_relative_to(ROOT) else sol_path}）", DIM))
    if not sol_path.exists():
        print(c(f"  找不到 {sol_path}", RED))
        return "CE", None

    meta = ensure_tests(p)
    exe, r = build_solution(p, sol_path)
    if r.returncode != 0:
        print(c("  CE 編譯錯誤", RED))
        lines = (r.stderr or r.stdout).strip().splitlines()
        for line in lines[:25]:
            print("    " + line)
        if len(lines) > 25:
            print(c(f"    …（還有 {len(lines) - 25} 行）", DIM))
        return "CE", None

    td = tests_dir(p)
    out_dir = BUILD / "out"
    out_dir.mkdir(exist_ok=True)
    verdict, perf_speedup = "AC", None

    for cs in p.cases:
        got = out_dir / f"{p.pid}_{cs.name}.out"
        got.unlink(missing_ok=True)
        label = f"  {cs.name:<9}"
        desc = c(cs.desc, DIM)
        try:
            r = run([str(exe), str(td / f"{cs.name}.in"), str(got)], timeout=TIME_LIMIT_S)
        except subprocess.TimeoutExpired:
            print(f"{label}{c('TLE', RED)}  超過 {TIME_LIMIT_S} 秒  {desc}")
            verdict = "TLE"
            continue
        if r.returncode != 0:
            msg = (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1]
            print(f"{label}{c('RE ', RED)}  {msg}  {desc}")
            verdict = "RE" if verdict == "AC" else verdict
            continue
        ok, why = compare(p, got, td / f"{cs.name}.ans")
        gpu_ms = parse_time(r.stdout)
        cpu_ms = meta.get(cs.name)
        timing = ""
        if gpu_ms is not None:
            timing = f"GPU {gpu_ms:8.3f} ms"
            if cs.perf and cpu_ms:
                sp = cpu_ms / max(gpu_ms, 1e-6)
                timing += f"  CPU {cpu_ms:8.3f} ms  加速 {sp:7.1f}x"
        if not ok:
            print(f"{label}{c('WA ', RED)}  {why}  {desc}")
            verdict = "WA" if verdict == "AC" else verdict
            continue
        print(f"{label}{c('OK ', GREEN)}  {timing}  {desc}")
        if cs.perf and gpu_ms is not None and cpu_ms:
            perf_speedup = cpu_ms / max(gpu_ms, 1e-6)

    if verdict == "AC" and perf_speedup is not None:
        if perf_speedup < p.pass_speedup:
            verdict = "SLOW"
            print(c(f"  答案正確，但加速比 {perf_speedup:.1f}x 低於門檻 {p.pass_speedup:g}x", YELLOW))
    return verdict, perf_speedup


def resolve_selection(names):
    if not names:
        return PROBLEMS
    out = []
    for s in names:
        if s.isdigit():  # 題號：只比對開頭，不然 "0" 會比對到每一題
            hits = [p for p in PROBLEMS if p.pid.startswith(s.zfill(2))]
        else:
            hits = [p for p in PROBLEMS if s in p.pid]
        if not hits:
            sys.exit(f"找不到題目：{s}（可用：{', '.join(p.pid for p in PROBLEMS)}）")
        out.extend(h for h in hits if h not in out)
    return out


def main():
    ap = argparse.ArgumentParser(description="CUDA 平行化練習判題程式")
    ap.add_argument("problems", nargs="*", help="題號或名稱，例如 1、03、matmul；不填就是全部")
    ap.add_argument("--sol", type=Path, help="指定解答檔（只能搭配一題）")
    ap.add_argument("--sol-dir", type=Path, help="從這個資料夾找 <題目名稱>.cu 當解答")
    ap.add_argument("--regen", action="store_true", help="重新產生測資與 CPU 基準時間")
    args = ap.parse_args()

    for tool in ("nvcc", "g++"):
        if shutil.which(tool) is None:
            sys.exit(f"找不到 {tool}，請確認 CUDA Toolkit 與 g++ 已安裝並在 PATH 中")

    selected = resolve_selection(args.problems)
    if args.sol and len(selected) != 1:
        sys.exit("--sol 只能搭配一題，例如：python3 judge.py 2 --sol my.cu")
    if args.regen:
        for p in selected:
            shutil.rmtree(tests_dir(p), ignore_errors=True)

    results = []
    for p in selected:
        if args.sol:
            sol = args.sol
        elif args.sol_dir:
            sol = args.sol_dir / f"{p.pid}.cu"
        else:
            sol = ROOT / "problems" / p.pid / "solution.cu"
        results.append((p, *judge_problem(p, sol.resolve())))

    print()
    print(c("結果", BOLD))
    colors = {"AC": GREEN, "SLOW": YELLOW}
    for p, v, sp in results:
        sp_txt = f"{sp:7.1f}x" if sp is not None else "      -"
        goal = f"門檻 {p.pass_speedup:g}x / 進階 {p.star_speedup:g}x"
        star = c(" ★", YELLOW) if v == "AC" and sp is not None and sp >= p.star_speedup else ""
        print(f"  {p.pid:<15} {c(f'{v:<4}', colors.get(v, RED))}  加速 {sp_txt}  {c(goal, DIM)}{star}")
    n_ac = sum(v == "AC" for _, v, _ in results)
    print(f"\n  通過 {n_ac}/{len(results)} 題")
    sys.exit(0 if n_ac == len(results) else 1)


if __name__ == "__main__":
    main()
