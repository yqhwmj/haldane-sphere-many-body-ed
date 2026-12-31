# -*- coding: utf-8 -*-
"""
磁单极谐函数接触相互作用矩阵元计算（优化版）

相对于旧版的核心优化
--------------------
1. 不再四重遍历 N_sp^4 后再判断 m1+m2=m3+m4。
   先按 two_M = 2(m_i+m_j) 对所有“有序单粒子对 (i,j)”分组，
   只在同一 two_M 组内组合 (i,j) 与 (k,l)。

2. 不再把全部四元组一次性保存到 task_chunks。
   使用流式 chunk 生成器，内存中只保留当前少量 chunk。

3. 并行任务采用“有界 in-flight futures”。
   不再一次 submit 所有 chunk，避免大量 Future 和参数副本占用内存。

4. ProcessPoolExecutor 使用 initializer 注入只读上下文。
   每个任务只传递当前 chunk，不重复序列化 valid_states/q/k_2D/threshold。

5. 每个 worker 预计算所有单粒子态的归一化因子和 SymPy 导数表达式，
   避免在每一个四体矩阵元中重复执行相同的 normalization 和 diff。

6. 清理重复/未使用 import，并保留原来的保存格式和命令行接口，
   因而可直接供 runio.py、many_body_hamiltonian.py 以及批处理脚本继续使用。

注意
----
- 本版仍然计算与旧版相同的“有序” (i,j,k,l) 矩阵元集合，
  没有额外利用 i<->j / k<->l 等交换对称性，因此不会改变下游哈密顿量计数逻辑。
- V_matrix_dict 最终仍完整保存在内存中，以保持与现有 pickle/runio 格式兼容。
  如果未来 l_max 再显著提高，结果字典本身可能成为新的内存瓶颈；那时应再升级为
  分块磁盘存储格式，而不是改变本文件的物理矩阵元定义。
"""

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from pathlib import Path

from scipy.integrate import quad
from sympy import diff, lambdify, symbols


# ============================================================================
# Project paths / runio
# ============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from runio import save_matrix_elements  # noqa: E402

PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)



# ============================================================================
# Worker-global read-only context
# ============================================================================

X_SYMBOL = symbols("x")

G_VALID_STATES = None
G_Q = None
G_K_2D = None
G_THRESHOLD = None
G_NORMALIZATIONS = None
G_DERIVATIVE_EXPRS = None


def _normalization_uncached(l, m, q):
    """旧公式的纯函数实现，供主函数和 worker 预计算使用。"""
    l_float = float(l)
    m_float = float(m)
    q_float = float(q)

    if l_float < abs(q_float) or abs(m_float) > l_float:
        return 0.0

    try:
        n = int(round(l_float + m_float))

        sign_factor = -1.0 if (n % 2) else 1.0
        denominator = (2.0 ** l_float) * math.factorial(n)
        prefactor = sign_factor / denominator

        lm_minus = int(round(l_float - m_float))
        lm_plus = int(round(l_float + m_float))
        lq_minus = int(round(l_float - q_float))
        lq_plus = int(round(l_float + q_float))

        numerator = (
            (2.0 * l_float + 1.0)
            * math.factorial(lm_minus)
            * math.factorial(lm_plus)
        )
        denominator_frac = (
            4.0
            * math.pi
            * math.factorial(lq_minus)
            * math.factorial(lq_plus)
        )

        sqrt_factor = math.sqrt(numerator / denominator_frac)
        return prefactor * sqrt_factor

    except Exception as exc:
        raise RuntimeError(
            f"归一化计算错误: l={l}, m={m}, q={q}, 错误: {exc}"
        ) from exc


def compute_normalization(l, m, q):
    """
    根据原代码公式计算归一化因子 M_lm。

    保留此公开函数，方便旧脚本/测试代码继续调用。
    """
    try:
        return _normalization_uncached(l, m, q)
    except Exception as exc:
        print(exc)
        return 0.0


def _build_derivative_expr(l, m, q):
    """构造单粒子态对应的导数表达式，只在 worker 初始化时计算一次。"""
    n = int(round(float(l) + float(m)))
    base_expr = (
        (1 - X_SYMBOL) ** (float(l) - float(q))
        * (1 + X_SYMBOL) ** (float(l) + float(q))
    )
    return diff(base_expr, X_SYMBOL, n)


def _init_matrix_worker(valid_states, q, k_2D, threshold):
    """
    每个子进程仅初始化一次。

    预计算：
      - valid_states
      - 每个单粒子态的 M_lm
      - 每个单粒子态的导数表达式
    """
    global G_VALID_STATES
    global G_Q
    global G_K_2D
    global G_THRESHOLD
    global G_NORMALIZATIONS
    global G_DERIVATIVE_EXPRS

    G_VALID_STATES = list(valid_states)
    G_Q = q
    G_K_2D = float(k_2D)
    G_THRESHOLD = float(threshold)

    G_NORMALIZATIONS = [
        _normalization_uncached(l, m, q)
        for l, m in G_VALID_STATES
    ]

    G_DERIVATIVE_EXPRS = [
        _build_derivative_expr(l, m, q)
        for l, m in G_VALID_STATES
    ]


def compute_analytical_V(
    q,
    l1,
    m1,
    l2,
    m2,
    l3,
    m3,
    l4,
    m4,
    k_2D,
):
    """
    原始公开接口：计算一个矩阵元
        V_{l1m1,l2m2 ; l3m3,l4m4}.

    该函数用于兼容/单点检查；批量主流程使用下面的 worker 预计算版本。
    """
    if abs((m1 + m2) - (m3 + m4)) > 1.0e-10:
        return 0.0

    M1 = compute_normalization(l1, m1, q)
    M2 = compute_normalization(l2, m2, q)
    M3 = compute_normalization(l3, m3, q)
    M4 = compute_normalization(l4, m4, q)

    if M1 == 0.0 or M2 == 0.0 or M3 == 0.0 or M4 == 0.0:
        return 0.0

    n1 = int(round(float(l1) + float(m1)))
    n2 = int(round(float(l2) + float(m2)))
    n3 = int(round(float(l3) + float(m3)))
    n4 = int(round(float(l4) + float(m4)))

    derivative_product = 1
    for l_i, n_i in zip(
        [l1, l2, l3, l4],
        [n1, n2, n3, n4],
    ):
        base_expr = (
            (1 - X_SYMBOL) ** (float(l_i) - float(q))
            * (1 + X_SYMBOL) ** (float(l_i) + float(q))
        )
        derivative_product *= diff(base_expr, X_SYMBOL, n_i)

    m_t = (m1 + m2 + m3 + m4) / 2.0
    weight_factor = (
        (1 - X_SYMBOL) ** (2.0 * float(q) + m_t)
        * (1 + X_SYMBOL) ** (-2.0 * float(q) + m_t)
    )

    integrand_expr = weight_factor * derivative_product
    integrand_func = lambdify(X_SYMBOL, integrand_expr, "numpy")

    try:
        integral, _ = quad(
            integrand_func,
            -1.0,
            1.0,
            points=[-1.0, 1.0],
            limit=100,
            epsabs=1.0e-10,
            epsrel=1.0e-10,
        )
    except Exception as exc:
        raise RuntimeError(
            f"积分错误: {(l1,m1,l2,m2,l3,m3,l4,m4)}, {exc}"
        ) from exc
    value = 2.0 * math.pi * float(k_2D) * M1 * M2 * M3 * M4 * integral
    if not math.isfinite(value):
        raise RuntimeError("Non-finite two-body matrix element")
    return value


def _compute_V_from_indices(i, j, k, l_idx):
    """worker 内部快速路径：复用预计算的归一化和导数表达式。"""
    l1, m1 = G_VALID_STATES[i]
    l2, m2 = G_VALID_STATES[j]
    l3, m3 = G_VALID_STATES[k]
    l4, m4 = G_VALID_STATES[l_idx]

    # 理论上任务生成器已经保证守恒；这里保留廉价保险检查。
    if abs((m1 + m2) - (m3 + m4)) > 1.0e-10:
        return 0.0

    Mprod = (
        G_NORMALIZATIONS[i]
        * G_NORMALIZATIONS[j]
        * G_NORMALIZATIONS[k]
        * G_NORMALIZATIONS[l_idx]
    )

    if Mprod == 0.0:
        return 0.0

    derivative_product = (
        G_DERIVATIVE_EXPRS[i]
        * G_DERIVATIVE_EXPRS[j]
        * G_DERIVATIVE_EXPRS[k]
        * G_DERIVATIVE_EXPRS[l_idx]
    )

    # 由守恒关系可知 m_t = m1+m2 = m3+m4；保留与旧代码等价的写法。
    m_t = (m1 + m2 + m3 + m4) / 2.0

    weight_factor = (
        (1 - X_SYMBOL) ** (2.0 * float(G_Q) + m_t)
        * (1 + X_SYMBOL) ** (-2.0 * float(G_Q) + m_t)
    )

    integrand_expr = weight_factor * derivative_product
    integrand_func = lambdify(X_SYMBOL, integrand_expr, "numpy")

    try:
        integral, _ = quad(
            integrand_func,
            -1.0,
            1.0,
            points=[-1.0, 1.0],
            limit=100,
            epsabs=1.0e-10,
            epsrel=1.0e-10,
        )
    except Exception as exc:
        raise RuntimeError(f"积分错误: {(i,j,k,l_idx)}, {exc}") from exc

    value = (
        2.0
        * math.pi
        * G_K_2D
        * Mprod
        * integral
    )
    if not math.isfinite(value):
        raise RuntimeError(f"Non-finite two-body matrix element: {(i,j,k,l_idx)}")
    return value


def _compute_chunk_worker(args_chunk):
    """处理一个流式 chunk，仅返回超过 threshold 的非零矩阵元。"""
    results = {}

    for i, j, k, l_idx in args_chunk:
        V_val = _compute_V_from_indices(i, j, k, l_idx)
        if abs(V_val) > G_THRESHOLD:
            results[(i, j, k, l_idx)] = V_val

    return results


# ============================================================================
# State mapping
# ============================================================================

class StateIndexMapper:
    """态映射系统：管理量子态与索引的映射关系。"""

    def __init__(self, q, l_max):
        qf, lf = float(q), float(l_max)
        if not (math.isfinite(qf) and math.isfinite(lf)) or qf < 0 or abs(2*qf-round(2*qf)) > 1e-10:
            raise ValueError("q must be a nonnegative integer or half-integer")
        if lf < qf or abs(lf-qf-round(lf-qf)) > 1e-10:
            raise ValueError("l_max must equal q plus a nonnegative integer")
        self.q = q
        self.l_max = float(l_max)
        self.l_min = float(abs(q))
        self._total_states = self._calculate_total_states()
        self._valid_states = self._generate_valid_states()

    def _calculate_total_states(self):
        """计算总态数：sum_{l=l_min}^{l_max} (2l+1)。"""
        total = 0
        l_val = self.l_min
        while l_val <= self.l_max + 1.0e-12:
            total += int(round(2.0 * l_val + 1.0))
            l_val += 1.0
        return total

    def _generate_valid_states(self):
        """生成所有有效 (l,m) 单粒子态。"""
        states = []
        l_val = self.l_min

        while l_val <= self.l_max + 1.0e-12:
            two_l = int(round(2.0 * l_val))
            for two_m in range(-two_l, two_l + 1, 2):
                states.append((l_val, two_m / 2.0))
            l_val += 1.0

        return states

    def get_index(self, l, m):
        """通过公式计算索引：(l,m) -> index。"""
        l = float(l)
        m = float(m)

        if not (
            self.l_min - 1.0e-12 <= l <= self.l_max + 1.0e-12
            and -l - 1.0e-12 <= m <= l + 1.0e-12
        ):
            return None
        if abs(l-self.l_min-round(l-self.l_min)) > 1e-10 or abs(m+l-round(m+l)) > 1e-10:
            return None

        states_before = 0
        l_prime = self.l_min
        while l_prime < l - 1.0e-12:
            states_before += int(round(2.0 * l_prime + 1.0))
            l_prime += 1.0

        offset = int(round(m + l))
        return states_before + offset

    def get_state(self, index):
        """通过索引返回量子态 (l,m)。"""
        if index < 0 or index >= self._total_states:
            return None
        return self._valid_states[index]

    def total_states(self):
        return self._total_states

    def get_valid_states(self):
        return self._valid_states


# ============================================================================
# Momentum-conserving pair grouping / streaming chunks
# ============================================================================

def build_pair_groups(valid_states):
    """
    将所有“有序”单粒子对 (i,j) 按 two_M = 2(m_i+m_j) 分组。

    复杂度从旧版任务筛选的 O(N_sp^4) 降为 O(N_sp^2)。
    """
    pair_groups = defaultdict(list)

    two_m_values = [
        int(round(2.0 * float(m)))
        for _, m in valid_states
    ]

    n_states = len(valid_states)

    for i in range(n_states):
        two_m_i = two_m_values[i]
        for j in range(n_states):
            key = two_m_i + two_m_values[j]
            pair_groups[key].append((i, j))

    return dict(pair_groups)


def count_momentum_conserving_combinations(pair_groups):
    """同一 two_M 组中任意两个有序 pair 组合，故总数为 sum_M n_M^2。"""
    return sum(len(pairs) ** 2 for pairs in pair_groups.values())


def iter_momentum_conserving_chunks(pair_groups, chunk_size):
    """
    流式生成满足 m1+m2=m3+m4 的 (i,j,k,l) chunk。

    内存复杂度不再与全部合法四元组数成正比，只与 chunk_size 成正比。
    """
    chunk = []

    for key in sorted(pair_groups):
        pairs = pair_groups[key]

        for i, j in pairs:
            for k, l_idx in pairs:
                chunk.append((i, j, k, l_idx))

                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []

    if chunk:
        yield chunk


# ============================================================================
# Formatting / input helpers
# ============================================================================

def format_state(state):
    """格式化量子态为 (l,m) 字符串。"""
    l, m = map(float, state)

    if abs(l - round(l)) < 1.0e-9:
        l_str = str(int(round(l)))
    else:
        l_str = f"{int(round(2.0 * l))}/2"

    if abs(m - round(m)) < 1.0e-9:
        m_str = str(int(round(m)))
    else:
        m_str = f"{int(round(2.0 * m))}/2"

    return f"({l_str}, {m_str})"


def parse_number(s):
    """把 '3/2'、'1.5'、'2' 统一转成 Fraction。"""
    s = str(s).strip().replace("，", ",").replace(" ", "")

    if "/" in s:
        a, b = s.split("/", 1)
        return Fraction(int(a), int(b))

    try:
        return Fraction(s)
    except Exception:
        return Fraction(float(s)).limit_denominator(100)


def _ask(prompt, default, cast, validate=None):
    while True:
        raw = input(f"  {prompt} [默认 {default}]：").strip()
        if raw == "":
            return default

        try:
            val = cast(raw)
        except Exception:
            print("    输入无效，请重新输入")
            continue

        if validate is None or validate(val):
            return val

        print("    取值不合法，请重新输入")


def ask_parameters_interactive(defaults):
    """交互式设置计算参数。"""
    print("\n" + "=" * 68)
    print("矩阵元计算参数设置（优化版）")
    print("=" * 68)
    print("  · q / l_max 支持半整数，可输入 3/2 或 1.5")
    print("  · threshold 支持科学计数法，如 1e-10")
    print("  · max_in_flight 控制同时排队的 chunk 数，防止 Future 过多占内存")
    print("  · 直接回车 = 使用默认值")
    print("=" * 68)

    cur = dict(defaults)
    print("  当前参数：")
    for key, value in cur.items():
        print(f"    {key:<15} = {value}")
    print("-" * 68)

    if input("  全部使用默认值请直接回车，逐个修改请输入 y：").strip().lower() != "y":
        return cur

    while True:
        q = _ask("磁单极强度 q", cur["q"], parse_number)
        l_max = _ask("最大角量子数 l_max", cur["l_max"], parse_number)

        if l_max < abs(q):
            print(f"    错误：l_max 必须 >= |q| = {abs(q)}")
            continue

        if (l_max - abs(q)).denominator != 1:
            print(
                "    错误：l_max - |q| 必须是整数"
                f"（当前为 {l_max - abs(q)}）"
            )
            continue

        break

    workers = _ask(
        f"并行进程数 num_workers（本机 {os.cpu_count() or 1} 核）",
        cur["num_workers"],
        int,
        lambda v: 0 < v <= 128,
    )

    max_in_flight_default = cur.get("max_in_flight")
    if max_in_flight_default is None:
        max_in_flight_default = max(2, 2 * workers)

    return {
        "q": q,
        "l_max": float(l_max),
        "k_2D": float(_ask("二维相互作用强度 k_2D", cur["k_2D"], parse_number)),
        "threshold": _ask("矩阵元阈值 threshold", cur["threshold"], float),
        "chunk_size": _ask(
            "任务块大小 chunk_size",
            cur["chunk_size"],
            int,
            lambda v: v > 0,
        ),
        "num_workers": workers,
        "max_in_flight": _ask(
            "最大排队 chunk 数 max_in_flight",
            max_in_flight_default,
            int,
            lambda v: v > 0,
        ),
    }


# ============================================================================
# Execution helpers
# ============================================================================

def _merge_result_dict(target, source):
    """集中封装结果合并，便于未来改为磁盘流式存储。"""
    target.update(source)


def _run_serial(
    pair_groups,
    chunk_size,
    total_chunks,
    valid_states,
    q,
    k_2D,
    threshold,
):
    """真正串行模式，便于调试，也避免 num_workers=1 时创建进程池。"""
    _init_matrix_worker(valid_states, q, k_2D, threshold)

    result_dict = {}
    report_every = max(1, total_chunks // 100)

    for completed, chunk in enumerate(
        iter_momentum_conserving_chunks(pair_groups, chunk_size),
        start=1,
    ):
        _merge_result_dict(result_dict, _compute_chunk_worker(chunk))

        if completed % report_every == 0 or completed == total_chunks:
            print(f"已完成 {completed}/{total_chunks} 任务块")

    return result_dict


def _run_parallel_bounded(
    pair_groups,
    chunk_size,
    total_chunks,
    valid_states,
    q,
    k_2D,
    threshold,
    num_workers,
    max_in_flight,
):
    """
    有界并行：始终只让有限数量 Future 处于 pending 状态。

    这样即使有数十万 chunk，也不会一次创建数十万个 Future。
    """
    result_dict = {}
    chunk_iter = iter_momentum_conserving_chunks(pair_groups, chunk_size)
    pending = set()
    completed = 0
    exhausted = False
    report_every = max(1, total_chunks // 100)

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_matrix_worker,
        initargs=(valid_states, q, k_2D, threshold),
    ) as executor:

        while len(pending) < max_in_flight and not exhausted:
            try:
                chunk = next(chunk_iter)
            except StopIteration:
                exhausted = True
                break
            pending.add(executor.submit(_compute_chunk_worker, chunk))

        while pending:
            done, pending = wait(
                pending,
                return_when=FIRST_COMPLETED,
            )

            for future in done:
                try:
                    local_result = future.result()
                except Exception as exc:
                    # 直接失败，不静默丢失任何 chunk。
                    for other in pending:
                        other.cancel()
                    raise RuntimeError(
                        f"子进程矩阵元计算失败: {exc}"
                    ) from exc

                _merge_result_dict(result_dict, local_result)
                completed += 1

                if completed % report_every == 0 or completed == total_chunks:
                    print(f"已完成 {completed}/{total_chunks} 任务块")

            while len(pending) < max_in_flight and not exhausted:
                try:
                    chunk = next(chunk_iter)
                except StopIteration:
                    exhausted = True
                    break
                pending.add(executor.submit(_compute_chunk_worker, chunk))

    if completed != total_chunks:
        raise RuntimeError(
            f"任务块完成数不一致: completed={completed}, expected={total_chunks}"
        )

    return result_dict


# ============================================================================
# Main calculation
# ============================================================================

def main(
    q,
    l_max,
    k_2D,
    threshold,
    chunk_size,
    num_workers,
    max_in_flight=None,
):
    start_time = time.time()

    q = q if isinstance(q, Fraction) else parse_number(q)
    l_max = float(l_max)
    k_2D = float(k_2D)
    threshold = float(threshold)
    chunk_size = int(chunk_size)
    num_workers = int(num_workers)

    if max_in_flight is None:
        max_in_flight = max(2, 2 * num_workers)
    max_in_flight = int(max_in_flight)

    if q < 0 or (2*q).denominator != 1:
        raise ValueError("q must be a nonnegative integer or half-integer")
    if not all(math.isfinite(v) for v in (l_max, k_2D, threshold)) or threshold < 0:
        raise ValueError("l_max and k_2D must be finite; threshold must be finite and nonnegative")
    if l_max < float(abs(q)) - 1.0e-12:
        raise ValueError(f"l_max 必须 >= |q| = {abs(q)}")

    q_abs_float = float(abs(q))
    n_shells_float = l_max - q_abs_float
    if abs(n_shells_float - round(n_shells_float)) > 1.0e-9:
        raise ValueError("l_max - |q| 必须是整数（角动量按整数步长递增）")

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须 > 0")
    if num_workers <= 0:
        raise ValueError("num_workers 必须 > 0")
    if max_in_flight <= 0:
        raise ValueError("max_in_flight 必须 > 0")

    print("开始计算磁单极谐函数相互作用矩阵元（优化版）...")
    print("=" * 72)
    print(f"q               = {q}")
    print(f"l_max           = {l_max}")
    print(f"k_2D            = {k_2D}")
    print(f"threshold       = {threshold:.3e}")
    print(f"chunk_size      = {chunk_size}")
    print(f"num_workers     = {num_workers}")
    print(f"max_in_flight   = {max_in_flight}")
    print("=" * 72)

    # --------------------------------------------------------------------
    # State mapping
    # --------------------------------------------------------------------
    mapper = StateIndexMapper(q, l_max)
    num_states = mapper.total_states()
    valid_states = mapper.get_valid_states()

    print(f"创建态映射器完成: 单粒子态总数 = {num_states}")

    if num_states != len(valid_states):
        raise RuntimeError(
            f"StateIndexMapper 内部不一致: total_states={num_states}, "
            f"len(valid_states)={len(valid_states)}"
        )

    # --------------------------------------------------------------------
    # O(N_sp^2) pair grouping instead of O(N_sp^4) brute-force screening
    # --------------------------------------------------------------------
    print("\n按 m_i+m_j 分组有序单粒子对...")
    task_prepare_start = time.time()

    pair_groups = build_pair_groups(valid_states)
    total_combinations = num_states ** 4
    valid_combinations = count_momentum_conserving_combinations(pair_groups)
    total_chunks = (valid_combinations + chunk_size - 1) // chunk_size

    pair_group_sizes = [len(v) for v in pair_groups.values()]
    max_pair_group_size = max(pair_group_sizes) if pair_group_sizes else 0
    task_prepare_time = time.time() - task_prepare_start

    print(f"全部四元组数 N_sp^4       = {total_combinations}")
    print(f"角动量守恒四元组数       = {valid_combinations}")
    print(f"two_M 分组数量            = {len(pair_groups)}")
    print(f"最大 pair group 大小      = {max_pair_group_size}")
    print(f"流式任务块数              = {total_chunks}")
    print(f"任务准备时间              = {task_prepare_time:.3f} s")
    print(
        "任务列表内存策略          = streaming "
        f"(仅保留约 {max_in_flight} 个 in-flight chunk)"
    )

    # --------------------------------------------------------------------
    # Matrix elements
    # --------------------------------------------------------------------
    print("\n开始计算矩阵元（解析表达式）...")
    comp_start = time.time()

    if valid_combinations == 0:
        V_matrix_dict = {}
    elif num_workers == 1:
        print("使用真正串行模式。")
        V_matrix_dict = _run_serial(
            pair_groups=pair_groups,
            chunk_size=chunk_size,
            total_chunks=total_chunks,
            valid_states=valid_states,
            q=q,
            k_2D=k_2D,
            threshold=threshold,
        )
    else:
        print(
            "使用有界并行模式: "
            f"workers={num_workers}, max_in_flight={max_in_flight}"
        )
        V_matrix_dict = _run_parallel_bounded(
            pair_groups=pair_groups,
            chunk_size=chunk_size,
            total_chunks=total_chunks,
            valid_states=valid_states,
            q=q,
            k_2D=k_2D,
            threshold=threshold,
            num_workers=num_workers,
            max_in_flight=max_in_flight,
        )

    comp_time = time.time() - comp_start
    valid_matrix_elements = len(V_matrix_dict)

    # --------------------------------------------------------------------
    # Save with the same core payload schema as the old version
    # --------------------------------------------------------------------
    payload = {
        "parameters": {
            "q": float(q),
            "l_max": l_max,
            "k_2D": k_2D,
            "threshold": threshold,
            "matrix_elements_include_k_2D": True,
        },
        "matrix_elements": V_matrix_dict,
        "index_to_state": {
            i: valid_states[i]
            for i in range(num_states)
        },
        "statistics": {
            "algorithm": "pair_sum_grouping_streaming_v2",
            "total_combinations": total_combinations,
            "momentum_conserved": valid_combinations,
            "computed_elements": valid_matrix_elements,
            "filtered_out": valid_combinations - valid_matrix_elements,
            "filter_ratio": (
                (valid_combinations - valid_matrix_elements) / valid_combinations
                if valid_combinations > 0
                else 0.0
            ),
            "pair_group_count": len(pair_groups),
            "max_pair_group_size": max_pair_group_size,
            "chunk_size": chunk_size,
            "total_chunks": total_chunks,
            "num_workers": num_workers,
            "max_in_flight": max_in_flight,
            "task_preparation_time": task_prepare_time,
            "computation_time": comp_time,
            "total_time": time.time() - start_time,
        },
    }

    run_dir, meta = save_matrix_elements(
        q,
        l_max,
        k_2D,
        threshold,
        payload,
        num_states,
    )

    # --------------------------------------------------------------------
    # Summary
    # --------------------------------------------------------------------
    elapsed_time = time.time() - start_time

    print("\n计算完成! 结果摘要:")
    print("=" * 72)
    print(f"单粒子态数                     : {num_states}")
    print(f"全部四元组数                   : {total_combinations}")
    print(f"角动量守恒四元组数             : {valid_combinations}")
    print(f"有效矩阵元数 (|V|>{threshold}) : {valid_matrix_elements}")
    print(f"被 threshold 过滤数            : {valid_combinations - valid_matrix_elements}")

    if valid_combinations > 0:
        print(
            "过滤比例                       : "
            f"{(valid_combinations - valid_matrix_elements) / valid_combinations * 100:.2f}%"
        )

    print(f"任务准备时间                   : {task_prepare_time:.3f} s")
    print(f"矩阵元计算时间                 : {comp_time:.2f} s")
    print(f"总运行时间                     : {elapsed_time:.2f} s")
    print(f"矩阵元已保存至                 : {run_dir / meta['matrix_file']}")
    print(f"run_id                         : {meta['run_id']}")
    print("=" * 72)

    # --------------------------------------------------------------------
    # Preview
    # --------------------------------------------------------------------
    if valid_matrix_elements > 0:
        print("\n矩阵元详细列表（前 10 个有效矩阵元）:")
        print("=" * 100)
        print(
            f"{'索引组合':<22} | "
            f"{'量子态组合 (初态 -> 末态)':<55} | "
            f"{'矩阵元值':>16}"
        )
        print("-" * 100)

        for key, value in list(V_matrix_dict.items())[:10]:
            states = [valid_states[idx] for idx in key]
            initial_states = states[2:]
            final_states = states[:2]

            initial_str = " + ".join(format_state(s) for s in initial_states)
            final_str = " + ".join(format_state(s) for s in final_states)
            state_str = f"{initial_str} -> {final_str}"

            value_real = float(value.real) if hasattr(value, "real") else float(value)
            print(
                f"{str(key):<22} | "
                f"{state_str:<55} | "
                f"{value_real:16.8e}"
            )

        if valid_matrix_elements > 10:
            print(f"...（还有 {valid_matrix_elements - 10} 个矩阵元未显示）")
        print("=" * 100)
    else:
        print("\n警告: 未找到任何有效矩阵元!")

    return run_dir, meta


# ============================================================================
# CLI
# ============================================================================

def _build_parser():
    parser = argparse.ArgumentParser(
        description="磁单极谐函数相互作用矩阵元计算（pair-sum 流式优化版）"
    )

    parser.add_argument("-q", default=None, help="磁单极强度，如 3/2 或 1.5")
    parser.add_argument("-l", "--l-max", default=None, help="最大角量子数，如 15/2")
    parser.add_argument("-k", "--k-2d", default=None, help="二维相互作用强度，如 1")
    parser.add_argument("-t", "--threshold", default=None, help="矩阵元阈值，如 1e-10")
    parser.add_argument("-c", "--chunk-size", type=int, default=None, help="任务块大小")
    parser.add_argument("-w", "--workers", type=int, default=None, help="并行进程数")
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=None,
        help="最多同时排队的 chunk 数；默认 2*workers",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="跳过交互，直接使用默认/命令行参数",
    )

    return parser


def cli_main():
    parser = _build_parser()
    args = parser.parse_args()

    params = {
        "q": Fraction(2, 2),
        "l_max": Fraction(10, 2),
        "k_2D": Fraction(1),
        "threshold": 1.0e-10,
        "chunk_size": 100,
        "num_workers": min(os.cpu_count() or 1, 16),
        "max_in_flight": None,
    }

    cli_given = False

    if args.q is not None:
        params["q"] = parse_number(args.q)
        cli_given = True

    if args.l_max is not None:
        params["l_max"] = parse_number(args.l_max)
        cli_given = True

    if args.k_2d is not None:
        params["k_2D"] = parse_number(args.k_2d)
        cli_given = True

    if args.threshold is not None:
        params["threshold"] = float(args.threshold)
        cli_given = True

    if args.chunk_size is not None:
        params["chunk_size"] = int(args.chunk_size)
        cli_given = True

    if args.workers is not None:
        params["num_workers"] = int(args.workers)
        cli_given = True

    if args.max_in_flight is not None:
        params["max_in_flight"] = int(args.max_in_flight)
        cli_given = True

    if not cli_given and not args.yes:
        params = ask_parameters_interactive(params)

    if not isinstance(params["q"], Fraction):
        params["q"] = parse_number(params["q"])

    params["l_max"] = float(params["l_max"])
    params["k_2D"] = float(params["k_2D"])
    params["threshold"] = float(params["threshold"])
    params["chunk_size"] = int(params["chunk_size"])
    params["num_workers"] = int(params["num_workers"])

    if params.get("max_in_flight") is not None:
        params["max_in_flight"] = int(params["max_in_flight"])

    main(**params)


if __name__ == "__main__":
    cli_main()
