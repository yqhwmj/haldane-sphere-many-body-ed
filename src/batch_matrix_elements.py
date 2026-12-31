"""
batch_matrix_elements.py

批量调用现有 matrix_element_calculator.py 计算一系列 (q, l_max) 相互作用矩阵元。

设计原则：
1. 不修改核心矩阵元程序；本脚本只负责“参数网格 + 调度 + 日志 + 断点续跑”。
2. 每个 (q, l_max) 任务按顺序运行；单个任务内部仍由原程序使用多进程并行。
3. 成功任务记录到 JSON；再次运行时默认跳过，--force 可强制重算。
4. 自动检查 l_max >= |q| 且 l_max-|q| 为整数。

用法：
    python batch_matrix_elements.py
    python batch_matrix_elements.py --dry-run
    python batch_matrix_elements.py --force

把本脚本放到与 matrix_element_calculator.py 同一目录（通常是 src/）即可。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from runio import compute_run_id, resolve_run, atomic_json


# ============================================================
# 1. 用户配置：只需要主要修改这里
# ============================================================

# 每组 q 的 l_max 范围。角动量层级固定按 1 递增。
# start / stop 都包含。
#
# 示例：
# q=1   : 6, 7, 8
# q=3/2 : 5.5, 6.5, 7.5
BATCH_RANGES = [
    {
        "q": "1",
        "lmax_start": "1",
        "lmax_stop": "2",
    },
]

# 与当前 many-body ED 归一化约定一致：矩阵元数据库统一用 k_2D=1。
K_2D = 1.0

# 原矩阵元程序中的过滤阈值。
THRESHOLD = 1.0e-10

# 每个子任务提交给原矩阵元程序的任务块大小。
CHUNK_SIZE = 100

# 单个矩阵元任务内部的并行进程数。
# 批处理脚本本身不并行多个 l_max，避免 CPU/RAM 过度占用。
NUM_WORKERS = min(os.cpu_count() or 1, 16)

# 如果你的核心脚本文件名就是 matrix_element_calculator.py，不需要改。
# 若当前实际文件名不同，也可在这里直接写绝对/相对文件名。
CALCULATOR_FILENAME = "matrix_element_calculator.py"


# ============================================================
# 2. 路径与状态文件
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
BATCH_DIR = RESULTS_DIR / "matrix_element_batch"
LOG_DIR = BATCH_DIR / "logs"
STATUS_FILE = BATCH_DIR / "batch_status.json"

BATCH_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. 参数工具
# ============================================================

def parse_fraction(value) -> Fraction:
    """把 3/2、1.5、2 等统一转换为 Fraction。"""
    text = str(value).strip()
    try:
        return Fraction(text)
    except Exception:
        return Fraction(float(text)).limit_denominator(1000)


def fraction_to_cli(value: Fraction) -> str:
    """尽量以简单、精确的 CLI 字符串输出。"""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def fraction_to_tag(value: Fraction) -> str:
    """用于日志文件名。"""
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}over{value.denominator}"


def validate_q_lmax(q: Fraction, lmax: Fraction) -> None:
    if q < 0 or (2*q).denominator != 1:
        raise ValueError("q must be a nonnegative integer or half-integer")
    q_abs = abs(q)
    if lmax < q_abs:
        raise ValueError(f"l_max={lmax} 必须 >= |q|={q_abs}")
    if (lmax - q_abs).denominator != 1:
        raise ValueError(
            f"q={q}, l_max={lmax} 不合法：l_max-|q| 必须为整数。"
        )


def generate_jobs():
    """根据 BATCH_RANGES 生成全部 (q, l_max) 任务。"""
    jobs = []

    for item in BATCH_RANGES:
        q = parse_fraction(item["q"])
        start = parse_fraction(item["lmax_start"])
        stop = parse_fraction(item["lmax_stop"])

        if stop < start:
            raise ValueError(
                f"q={q}: lmax_stop={stop} 小于 lmax_start={start}"
            )

        lmax = start
        while lmax <= stop:
            validate_q_lmax(q, lmax)
            jobs.append((q, lmax))
            lmax += 1

    # 去重，同时保留原顺序
    unique = []
    seen = set()
    for q, lmax in jobs:
        key = (q, lmax)
        if key not in seen:
            seen.add(key)
            unique.append((q, lmax))

    return unique


# ============================================================
# 4. 核心脚本定位
# ============================================================

def find_calculator() -> Path:
    explicit = SCRIPT_DIR / CALCULATOR_FILENAME
    if explicit.exists():
        return explicit

    # 兼容聊天下载时自动出现的 (1) 文件名。
    candidates = [
        SCRIPT_DIR / "matrix_element_calculator.py",
        SCRIPT_DIR / "matrix_element_calculator(1).py",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "没有找到 matrix_element_calculator.py。\n"
        f"请把 batch_matrix_elements.py 放到核心脚本同一目录，"
        f"或修改 CALCULATOR_FILENAME。\n当前目录：{SCRIPT_DIR}"
    )


# ============================================================
# 5. 断点状态
# ============================================================

def load_status():
    if not STATUS_FILE.exists():
        return {"jobs": {}}

    try:
        with STATUS_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise RuntimeError(f"Cannot read batch status: {STATUS_FILE}") from exc

    if "jobs" not in data or not isinstance(data["jobs"], dict):
        data["jobs"] = {}

    return data


def save_status(status):
    atomic_json(STATUS_FILE, status)


def job_key(q: Fraction, lmax: Fraction) -> str:
    return (f"q={fraction_to_cli(q)}|lmax={fraction_to_cli(lmax)}"
            f"|k={K_2D!r}|threshold={THRESHOLD!r}")


def has_valid_result(q, lmax, run_id):
    if not run_id or run_id != compute_run_id(q, lmax, K_2D, THRESHOLD):
        return False
    try:
        directory, meta = resolve_run(run_id)
        return ((directory / meta["matrix_file"]).stat().st_size > 0
                and float(meta["q"]) == float(q)
                and float(meta["l_max"]) == float(lmax)
                and float(meta["k_2D"]) == K_2D
                and float(meta["threshold"]) == THRESHOLD)
    except (OSError, ValueError, KeyError):
        return False


# ============================================================
# 6. 单个子任务
# ============================================================

def run_one_job(calculator: Path, q: Fraction, lmax: Fraction, dry_run=False):
    q_cli = fraction_to_cli(q)
    lmax_cli = fraction_to_cli(lmax)

    cmd = [
        sys.executable,
        str(calculator),
        "-q", q_cli,
        "-l", lmax_cli,
        "-k", str(K_2D),
        "-t", f"{THRESHOLD:.16g}",
        "-c", str(CHUNK_SIZE),
        "-w", str(NUM_WORKERS),
        "-y",
    ]

    log_file = LOG_DIR / (
        f"q_{fraction_to_tag(q)}__lmax_{fraction_to_tag(lmax)}__{compute_run_id(q,lmax,K_2D,THRESHOLD)}.log"
    )

    print("\n" + "=" * 90)
    print(f"任务: q={q_cli}, l_max={lmax_cli}")
    print("命令:")
    print("  " + " ".join(cmd))
    print(f"日志: {log_file}")
    print("=" * 90)

    if dry_run:
        return {
            "returncode": 0,
            "run_id": None,
            "log_file": str(log_file),
            "elapsed_seconds": 0.0,
            "dry_run": True,
        }

    start = time.time()
    run_id = None
    run_id_pattern = re.compile(r"^\s*run_id\s*[:=]\s*([A-Za-z0-9_-]+)")

    with log_file.open("w", encoding="utf-8") as log:
        log.write("COMMAND:\n")
        log.write(" ".join(cmd) + "\n\n")
        log.flush()

        process = subprocess.Popen(
            cmd,
            cwd=str(SCRIPT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        assert process.stdout is not None

        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()

            match = run_id_pattern.search(line)
            if match:
                run_id = match.group(1)

        returncode = process.wait()

    elapsed = time.time() - start

    return {
        "returncode": int(returncode),
        "run_id": run_id,
        "log_file": str(log_file),
        "elapsed_seconds": elapsed,
        "dry_run": False,
    }


# ============================================================
# 7. 主流程
# ============================================================

def main(force=False, dry_run=False, stop_on_error=True):
    calculator = find_calculator()
    jobs = generate_jobs()
    status = load_status()

    print("\n" + "#" * 90)
    print("相互作用矩阵元批量计算")
    print("#" * 90)
    print(f"核心脚本       : {calculator}")
    print(f"任务总数       : {len(jobs)}")
    print(f"k_2D           : {K_2D}")
    print(f"threshold      : {THRESHOLD}")
    print(f"chunk_size     : {CHUNK_SIZE}")
    print(f"workers/job    : {NUM_WORKERS}")
    print(f"状态文件       : {STATUS_FILE}")
    print(f"日志目录       : {LOG_DIR}")
    print(f"force          : {force}")
    print(f"dry_run        : {dry_run}")
    print("#" * 90)

    print("\n计划任务：")
    for idx, (q, lmax) in enumerate(jobs, start=1):
        print(
            f"  {idx:>2}/{len(jobs)}  "
            f"q={fraction_to_cli(q):>4}, "
            f"l_max={fraction_to_cli(lmax):>5}"
        )

    success_count = 0
    skip_count = 0
    fail_count = 0

    for idx, (q, lmax) in enumerate(jobs, start=1):
        key = job_key(q, lmax)
        previous = status["jobs"].get(key, {})

        if (
            not force
            and previous.get("status") == "success"
            and has_valid_result(q, lmax, previous.get("run_id"))
            and not dry_run
        ):
            skip_count += 1
            print(
                f"\n[{idx}/{len(jobs)}] 跳过已完成任务: {key} "
                f"run_id={previous.get('run_id')}"
            )
            continue

        print(f"\n[{idx}/{len(jobs)}] 开始: {key}")

        status["jobs"][key] = {
            "status": "running",
            "q": fraction_to_cli(q),
            "l_max": fraction_to_cli(lmax),
            "k_2D": K_2D,
            "threshold": THRESHOLD,
            "chunk_size": CHUNK_SIZE,
            "num_workers": NUM_WORKERS,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if not dry_run:
            save_status(status)

        try:
            result = run_one_job(
                calculator=calculator,
                q=q,
                lmax=lmax,
                dry_run=dry_run,
            )
        except KeyboardInterrupt:
            print("\n用户中断。状态已保留，下次重新运行可继续。")
            if not dry_run:
                status["jobs"][key]["status"] = "interrupted"
                status["jobs"][key]["finished_at"] = time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                save_status(status)
            raise
        except Exception as exc:
            result = {
                "returncode": -1,
                "run_id": None,
                "log_file": None,
                "elapsed_seconds": 0.0,
                "error": repr(exc),
            }

        ok = result["returncode"] == 0 and has_valid_result(q, lmax, result.get("run_id"))

        if dry_run:
            print(f"DRY RUN 完成: {key}")
            success_count += 1
            continue

        status["jobs"][key].update({
            "status": "success" if ok else "failed",
            "returncode": result.get("returncode"),
            "run_id": result.get("run_id"),
            "log_file": result.get("log_file"),
            "elapsed_seconds": result.get("elapsed_seconds"),
            "error": result.get("error"),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        save_status(status)

        if ok:
            success_count += 1
            print(
                f"\n完成: {key} | "
                f"run_id={result.get('run_id')} | "
                f"耗时={result.get('elapsed_seconds', 0.0):.1f}s"
            )
        else:
            fail_count += 1
            print(
                f"\n失败: {key} | "
                f"returncode={result.get('returncode')} | "
                f"日志={result.get('log_file')}"
            )
            if stop_on_error:
                print("stop_on_error=True，停止后续任务。")
                break

    print("\n" + "#" * 90)
    print("批处理结束")
    print("#" * 90)
    print(f"成功: {success_count}")
    print(f"跳过: {skip_count}")
    print(f"失败: {fail_count}")
    print(f"状态: {STATUS_FILE}")
    print(f"日志: {LOG_DIR}")
    print("#" * 90)
    return fail_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="批量调用 matrix_element_calculator.py 计算多个 (q,l_max)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="已成功任务也重新计算",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示将执行的任务和命令，不真正计算",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="某个任务失败后继续后续任务",
    )
    parser.add_argument("--range", action="append", nargs=3, metavar=("Q","START","STOP"),
                        help="Specify q and inclusive l_max range; repeat for additional q")
    parser.add_argument("--k-2d", type=float, default=K_2D)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()
    if not math.isfinite(args.k_2d) or not math.isfinite(args.threshold) or args.threshold < 0:
        parser.error("k_2D and threshold must be finite; threshold >= 0")
    if args.workers <= 0 or args.chunk_size <= 0:
        parser.error("workers and chunk size must be positive")
    if args.range:
        BATCH_RANGES = [{"q": q, "lmax_start": lo, "lmax_stop": hi}
                        for q, lo, hi in args.range]
    K_2D, THRESHOLD = args.k_2d, args.threshold
    CHUNK_SIZE, NUM_WORKERS = args.chunk_size, args.workers
    failures = main(
        force=args.force,
        dry_run=args.dry_run,
        stop_on_error=not args.continue_on_error,
    )
    sys.exit(1 if failures else 0)
