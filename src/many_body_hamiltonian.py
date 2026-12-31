import argparse
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


sys.path.insert(0, str(Path(__file__).resolve().parent))
from runio import resolve_run, choose_run_interactive

# ====== 路径配置（与脚本1完全一致：基于文件自身位置推算）======
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"        # 脚本1 生成的矩阵元
RESULTS_DIR = PROJECT_ROOT / "results"  # 脚本输出的能谱、哈密顿量

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

REAL = 1 # 修改相互作用强度
G_basis_states = None
G_state_to_index = None

# ====== 数值安全参数（统一管理）======
DEFAULT_DEGENERACY_ABS_TOL = 1.0e-10
DEFAULT_DEGENERACY_REL_TOL = 1.0e-10
DEFAULT_HERMITICITY_TOL = 1.0e-10
DEFAULT_DENSE_DIM_THRESHOLD = 2500

def get_real_scale():
    return REAL

def set_real_scale(x: float):
    global REAL
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("interaction scale must be finite")
    REAL = x

def _init_worker_context(fock_pack):
    """
    每个子进程启动时调用一次，把大对象注入到子进程全局变量，避免每个任务重复序列化。
    """
    global G_basis_states, G_state_to_index
    G_basis_states = fock_pack['basis_states']
    G_state_to_index = fock_pack['state_to_index']

def _find_state_transitions_worker(i, j, k, l):
    """
    在子进程中使用全局上下文(G_basis_states/G_state_to_index),
    返回满足 i,j -> k,l 的 (initial_idx, final_idx) 列表。
    """
    state_pairs = []
    n_basis = len(G_basis_states)
    for initial_idx in range(n_basis):
        initial_occ = list(G_basis_states[initial_idx])
        
        # 出射条件
        if i == j:
            if initial_occ[i] < 2:
                continue
        else:
            if initial_occ[i] < 1 or initial_occ[j] < 1:
                continue
        
        # 应用跃迁: i,j -> k,l^+
        final_occ = list(initial_occ)
        final_occ[i] -= 1
        final_occ[j] -= 1
        final_occ[k] += 1
        final_occ[l] += 1
        if min(final_occ) < 0:
            continue
        
        final_idx = G_state_to_index.get(tuple(final_occ), -1)
        if final_idx != -1:
            state_pairs.append((initial_idx, final_idx))
    
    return state_pairs

def _boson_coeff_worker(initial_idx, final_idx, i, j, k, l):
    """
    玻色子统计因子(按“先湮灭、后产生”的次序)。
    使用全局的 G_basis_states。
    """
    initial_occ = list(G_basis_states[initial_idx])
    factor = 1.0
    intermediate_occ = initial_occ[:]
    # 湮灭
    if i == j:
        if intermediate_occ[i] >= 2:
            factor *= np.sqrt(intermediate_occ[i] * (intermediate_occ[i] - 1))
            intermediate_occ[i] -= 2
        else:
            return 0.0
    else:
        if intermediate_occ[i] >= 1 and intermediate_occ[j] >= 1:
            factor *= np.sqrt(intermediate_occ[i] * intermediate_occ[j])
            intermediate_occ[i] -= 1
            intermediate_occ[j] -= 1
        else:
            return 0.0
    # 产生
    if k == l:
        factor *= np.sqrt((intermediate_occ[k] + 1) * (intermediate_occ[k] + 2))
    else:
        factor *= np.sqrt((intermediate_occ[k] + 1) * (intermediate_occ[l] + 1))
    return factor

def _process_chunk_worker(chunk, interaction_scale=1.0, tmp_dir=None, drop_tol=1e-12):
    """
    子进程处理一个小块 chunk。生成局部稀疏矩阵并保存到 tmp_dir，返回文件路径。
    仅接收少量数据: [((i,j,k,l), V), ...]; 大上下文通过全局变量访问。
    """
    n_basis = len(G_basis_states) # 子进程内可见
    rows, cols, data = [], [], []
    for (i, j, k, l), V_val in chunk:
        # 0.5 因子用于去除 (i,j)<->(j,i) 等对称的重复计数
        V_real = 0.5 * interaction_scale * float(np.real(V_val))
        if abs(V_real) < drop_tol:
            continue

        for initial_idx, final_idx in _find_state_transitions_worker(i, j, k, l):
            coeff = _boson_coeff_worker(initial_idx, final_idx, i, j, k, l)
            if abs(coeff) < drop_tol:
                continue
            me = V_real * coeff
            if abs(me) > drop_tol:
                rows.append(final_idx)
                cols.append(initial_idx)
                data.append(me)

    # 生成局部块（合并重复项）
    if rows:
        rows = np.asarray(rows, dtype=np.int32)
        cols = np.asarray(cols, dtype=np.int32)
        data = np.asarray(data, dtype=np.float64)
        coo = sp.coo_matrix((data, (rows, cols)), shape=(n_basis, n_basis))
        coo.sum_duplicates()
        block = coo.tocsr()
    else:
        block = sp.csr_matrix((n_basis, n_basis))

    # 确保临时目录存在
    tmp_dir = Path(tmp_dir) if tmp_dir else Path.cwd()
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 生成唯一文件名并保存
    fname = f"block_{os.getpid()}_{time.time_ns()}.npz"
    path = tmp_dir / fname
    sp.save_npz(path, block)
    return path




class FockSpace:
    """Fock 空间生成与管理类。

    支持两种可叠加的 Hilbert 空间约化：

    1. 固定总磁量子数 M=L_z（内部使用 two_M=2M 的整数表示）；
    2. 固定多体非相互作用激发能上限

           E_exc = sum_alpha n_alpha (epsilon_alpha-epsilon_LLL) <= E_cut.

    当 target_two_M=None 且 energy_cutoff=None 时，保持旧代码的完整 Fock
    空间行为，便于和旧结果逐点核对。
    """

    def __init__(
            self,
            n_particles,
            single_particle_states,
            orbital_excitation_energies=None,
            target_two_M=None,
            energy_cutoff=None,
            cutoff_tolerance=1.0e-12):
        """
        Parameters
        ----------
        n_particles : int
            粒子数。
        single_particle_states : list[(l,m)]
            单粒子轨道。
        orbital_excitation_energies : sequence[float] or None
            每个轨道相对于 LLL 的单粒子激发能（单位与 H0 相同）。
            若为 None，则视为全 0；只有不使用能量 cutoff 时才应如此。
        target_two_M : int or None
            目标 2M=2L_z。None 表示不限制 L_z。
        energy_cutoff : float or None
            多体总激发能 cutoff。None 表示不做能量截断。
        """
        self.n_particles = int(n_particles)
        self.single_particle_states = list(single_particle_states)
        self.n_orbitals = len(self.single_particle_states)
        self.target_two_M = None if target_two_M is None else int(target_two_M)
        self.energy_cutoff = None if energy_cutoff is None else float(energy_cutoff)
        self.cutoff_tolerance = float(cutoff_tolerance)

        if self.n_particles <= 0:
            raise ValueError("n_particles 必须为正整数")
        if self.n_orbitals <= 0:
            raise ValueError("single_particle_states 不能为空")
        if not np.isfinite(self.cutoff_tolerance) or self.cutoff_tolerance < 0:
            raise ValueError("cutoff_tolerance must be finite and nonnegative")
        if self.energy_cutoff is not None and (not np.isfinite(self.energy_cutoff) or self.energy_cutoff < 0):
            raise ValueError("energy_cutoff 必须 >= 0")

        if orbital_excitation_energies is None:
            if self.energy_cutoff is not None:
                raise ValueError("energy_cutoff requires orbital_excitation_energies")
            self.orbital_excitation_energies = np.zeros(self.n_orbitals, dtype=float)
        else:
            arr = np.array(orbital_excitation_energies, dtype=float, copy=True)
            if arr.shape != (self.n_orbitals,):
                raise ValueError(
                    "orbital_excitation_energies 长度必须与单粒子轨道数一致"
                )
            # 数值舍入可能产生 -1e-16 之类的小负数。
            arr[np.abs(arr) < self.cutoff_tolerance] = 0.0
            if not np.all(np.isfinite(arr)) or np.min(arr) < -self.cutoff_tolerance:
                raise ValueError("单粒子激发能不能为负")
            self.orbital_excitation_energies = arr

        # 对半整数 m 使用 two_m=2m，避免浮点比较。
        self.two_m_values = np.asarray(
            [int(round(2.0 * float(m))) for _, m in self.single_particle_states],
            dtype=int,
        )

        # 递归剪枝使用的安全上下界。
        self._remaining_min_two_m = np.zeros(self.n_orbitals + 1, dtype=int)
        self._remaining_max_two_m = np.zeros(self.n_orbitals + 1, dtype=int)
        self._remaining_min_exc = np.zeros(self.n_orbitals + 1, dtype=float)

        for i in range(self.n_orbitals - 1, -1, -1):
            if i == self.n_orbitals - 1:
                self._remaining_min_two_m[i] = self.two_m_values[i]
                self._remaining_max_two_m[i] = self.two_m_values[i]
                self._remaining_min_exc[i] = self.orbital_excitation_energies[i]
            else:
                self._remaining_min_two_m[i] = min(
                    self.two_m_values[i], self._remaining_min_two_m[i + 1]
                )
                self._remaining_max_two_m[i] = max(
                    self.two_m_values[i], self._remaining_max_two_m[i + 1]
                )
                self._remaining_min_exc[i] = min(
                    self.orbital_excitation_energies[i], self._remaining_min_exc[i + 1]
                )

        self.basis_states = []
        self.state_to_index = {}
        self._generate_basis()

        if len(self.basis_states) == 0:
            raise RuntimeError(
                "筛选后 Fock 空间为空。请检查 target_lz / energy_cutoff / "
                "单粒子 l_max 是否相容。"
            )

    @property
    def target_lz(self):
        if self.target_two_M is None:
            return None
        return self.target_two_M / 2.0

    def _generate_basis_unrestricted(self):
        """旧版完整 Fock 空间生成方式，用于向后兼容和基准验证。"""

        orbital_indices = list(range(self.n_orbitals))
        all_combinations = combinations_with_replacement(
            orbital_indices, self.n_particles
        )

        for comb in all_combinations:
            occupation = [0] * self.n_orbitals
            for orb_idx in comb:
                occupation[orb_idx] += 1
            self.basis_states.append(tuple(occupation))

    def _m_target_still_reachable(self, orbital_index, particles_left, two_M_used):
        """粗粒度但严格安全的 M 剪枝：剩余粒子是否仍可能达到目标 M。"""
        if self.target_two_M is None:
            return True
        if particles_left == 0:
            return two_M_used == self.target_two_M
        if orbital_index >= self.n_orbitals:
            return False

        min_possible = (
            two_M_used
            + particles_left * int(self._remaining_min_two_m[orbital_index])
        )
        max_possible = (
            two_M_used
            + particles_left * int(self._remaining_max_two_m[orbital_index])
        )
        return min_possible <= self.target_two_M <= max_possible

    def _energy_target_still_reachable(self, orbital_index, particles_left, energy_used):
        """能量下界剪枝：即使把剩余粒子放入最低激发能轨道也不能满足 cutoff 时停止。"""
        if self.energy_cutoff is None:
            return True
        if energy_used > self.energy_cutoff + self.cutoff_tolerance:
            return False
        if particles_left == 0:
            return True
        if orbital_index >= self.n_orbitals:
            return False

        minimum_additional = (
            particles_left * float(self._remaining_min_exc[orbital_index])
        )
        return (
            energy_used + minimum_additional
            <= self.energy_cutoff + self.cutoff_tolerance
        )

    def _generate_recursive(
            self,
            orbital_index,
            particles_left,
            energy_used,
            two_M_used,
            occupation):
        """在生成过程中同时执行能量与 L_z 剪枝，避免先生成完整空间。"""

        if particles_left == 0:
            if self.target_two_M is not None and two_M_used != self.target_two_M:
                return
            if (
                self.energy_cutoff is not None
                and energy_used > self.energy_cutoff + self.cutoff_tolerance
            ):
                return
            self.basis_states.append(tuple(occupation))
            return

        if orbital_index >= self.n_orbitals:
            return

        if not self._m_target_still_reachable(
            orbital_index, particles_left, two_M_used
        ):
            return

        if not self._energy_target_still_reachable(
            orbital_index, particles_left, energy_used
        ):
            return

        excitation = float(self.orbital_excitation_energies[orbital_index])
        two_m = int(self.two_m_values[orbital_index])

        for n_here in range(particles_left + 1):
            new_energy = energy_used + n_here * excitation

            # excitation >= 0，因此一旦超 cutoff，后续更大的 n_here 也必然超出。
            if (
                self.energy_cutoff is not None
                and new_energy > self.energy_cutoff + self.cutoff_tolerance
            ):
                break

            occupation[orbital_index] = n_here
            self._generate_recursive(
                orbital_index + 1,
                particles_left - n_here,
                new_energy,
                two_M_used + n_here * two_m,
                occupation,
            )

        occupation[orbital_index] = 0

    def _generate_basis(self):
        """生成 Fock 基。无截断时复现旧逻辑；有截断时使用递归剪枝。"""
        start = time.time()

        if self.target_two_M is None and self.energy_cutoff is None:
            self._generate_basis_unrestricted()
        else:
            occupation = [0] * self.n_orbitals
            self._generate_recursive(
                orbital_index=0,
                particles_left=self.n_particles,
                energy_used=0.0,
                two_M_used=0,
                occupation=occupation,
            )

        self.state_to_index = {
            state: idx for idx, state in enumerate(self.basis_states)
        }

        elapsed = time.time() - start
        print("生成 Fock 空间完成:")
        print(f"  粒子数 N              = {self.n_particles}")
        print(f"  单粒子轨道数          = {self.n_orbitals}")
        if self.target_two_M is None:
            print("  Lz sector             = unrestricted")
        else:
            print(f"  Lz sector             = {self.target_lz}")
        if self.energy_cutoff is None:
            print("  excitation E_cut      = unrestricted")
        else:
            print(f"  excitation E_cut      = {self.energy_cutoff}")
        print(f"  Fock 空间维数         = {len(self.basis_states)}")
        print(f"  basis 生成时间        = {elapsed:.3f} s")

    def get_basis_size(self):
        """返回 Fock 空间维数。"""
        return len(self.basis_states)

    def get_state_index(self, occupation):
        """返回给定占有数态的索引。"""
        return self.state_to_index.get(tuple(occupation), -1)

    def get_occupation_numbers(self, state_idx):
        """返回索引对应态的占有数。"""
        if 0 <= state_idx < len(self.basis_states):
            return list(self.basis_states[state_idx])
        return None

    def get_state_excitation_energy(self, occupation):
        """返回某 Fock 态相对于全 LLL 配置的非相互作用激发能。"""
        return float(
            np.dot(np.asarray(occupation, dtype=float), self.orbital_excitation_energies)
        )

    def get_state_two_M(self, occupation):
        """返回某 Fock 态的 2L_z（整数）。"""
        return int(np.dot(np.asarray(occupation, dtype=int), self.two_m_values))

    def print_basis_info(self, max_display=10):
        """打印基矢信息。"""
        print("\nFock 空间信息:")
        print(f"- 粒子数: {self.n_particles}")
        print(f"- 单粒子轨道数: {self.n_orbitals}")
        print(f"- Fock 空间维数: {self.get_basis_size()}")
        print(f"- Lz sector: {self.target_lz if self.target_two_M is not None else 'unrestricted'}")
        print(f"- excitation E_cut: {self.energy_cutoff if self.energy_cutoff is not None else 'unrestricted'}")

        print(f"\n前{max_display}个基矢:")
        for i in range(min(max_display, len(self.basis_states))):
            occ = self.basis_states[i]
            orbital_info = []
            for orb_idx, n in enumerate(occ):
                if n > 0:
                    l, m = self.single_particle_states[orb_idx]
                    orbital_info.append(f"轨道{orb_idx}(l={l},m={m}):{n}个粒子")
            extra = (
                f"2M={self.get_state_two_M(occ)}, "
                f"Eexc={self.get_state_excitation_energy(occ):.8g}"
            )
            print(f"态 {i}: {occ} -> {', '.join(orbital_info)} | {extra}")

class ManyBodyHamiltonian:
    """多体哈密顿量构建器"""
    
    def __init__(
            self,
            n_particles,
            matrix_data_path,
            num_workers=None,
            output_dir=None,
            custom_filename=None,
            nnz_sparse_threshold=500000,
            energy_cutoff=None,
            restrict_lz=False,
            target_lz=None,
            dense_dim_threshold=DEFAULT_DENSE_DIM_THRESHOLD,
            hermiticity_tolerance=DEFAULT_HERMITICITY_TOL,
            interaction_scale=None):
        """
        初始化多体哈密顿量构建器。

        新增参数
        --------
        energy_cutoff : float or None
            多体总非相互作用激发能 cutoff：
                sum n_alpha (epsilon_alpha-epsilon_LLL) <= energy_cutoff.
            None 表示不做能量截断。
        restrict_lz : bool
            True 时只构造一个固定 L_z 扇区。target_lz=None 时自动选择
            所有 SU(2) multiplet 都包含的最小 |M| 扇区：整数总角动量用 M=0，
            半整数总角动量用 M=+1/2。
        target_lz : float or None
            手动指定 M=L_z。只要给出该参数，就会自动启用 L_z 限制。
        dense_dim_threshold : int
            允许将稀疏哈密顿量转为稠密矩阵并做完整对角化的最大 Hilbert
            空间维数。只有 LLL 且同时满足维数阈值与 nnz 阈值时才使用稠密算法。
        hermiticity_tolerance : float
            Hermiticity 检查容差。实际判据为
                max|H-H^†| <= tol * max(1, max|H|).

        默认 energy_cutoff=None, restrict_lz=False，因此不改变旧代码的态空间定义。
        """
        self.n_particles = int(n_particles)
        # None retains the legacy set_real_scale() interface. An explicit
        # per-instance multiplier takes precedence over that global setting.
        self.interaction_scale = None if interaction_scale is None else float(interaction_scale)
        if self.interaction_scale is not None and not np.isfinite(self.interaction_scale):
            raise ValueError("interaction_scale must be finite")
        self._built_interaction_scale = None
        self.matrix_data_path = str(matrix_data_path)
        self.num_workers = mp.cpu_count() if num_workers is None else max(1, int(num_workers))
        self.matrix_data = None
        self.V_matrix_dict = None
        self.index_to_state = None
        self.single_particle_states = None
        self.single_particle_energies = None
        self.output_dir = Path(output_dir) if output_dir else RESULTS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.custom_filename = custom_filename
        self.nnz_sparse_threshold = int(nnz_sparse_threshold)
        self.dense_dim_threshold = int(dense_dim_threshold)
        self.hermiticity_tolerance = float(hermiticity_tolerance)

        if self.nnz_sparse_threshold <= 0:
            raise ValueError("nnz_sparse_threshold 必须为正整数")
        if self.dense_dim_threshold <= 0:
            raise ValueError("dense_dim_threshold 必须为正整数")
        if self.hermiticity_tolerance <= 0:
            raise ValueError("hermiticity_tolerance 必须为正数")

        self.energy_cutoff = None if energy_cutoff is None else float(energy_cutoff)
        if self.energy_cutoff is not None and (not np.isfinite(self.energy_cutoff) or self.energy_cutoff < 0):
            raise ValueError("energy_cutoff 必须 >= 0")

        # 显式 target_lz 自动打开 sector 限制。
        self.restrict_lz = bool(restrict_lz or target_lz is not None)
        self.requested_target_lz = target_lz
        self.target_two_M = None
        self.target_lz = None
        self.epsilon_lll = None
        self.orbital_excitation_energies = None

        os.makedirs(self.output_dir, exist_ok=True)

        self.load_matrix_data()

        self.single_particle_states = [
            self.index_to_state[i] for i in range(len(self.index_to_state))
        ]

        # 必须先得到单粒子能量，才能按总激发能生成 Fock 空间。
        self.calculate_single_particle_energies()
        self.epsilon_lll = min(self.single_particle_energies.values())
        self.orbital_excitation_energies = np.asarray(
            [
                self.single_particle_energies[state] - self.epsilon_lll
                for state in self.single_particle_states
            ],
            dtype=float,
        )
        self.orbital_excitation_energies[
            np.abs(self.orbital_excitation_energies) < 1.0e-12
        ] = 0.0

        q = float(self.matrix_data['parameters']['q'])
        self.target_two_M = self._resolve_target_two_M(q, target_lz)
        self.target_lz = (
            None if self.target_two_M is None else self.target_two_M / 2.0
        )

        self.fock_space = FockSpace(
            n_particles=self.n_particles,
            single_particle_states=self.single_particle_states,
            orbital_excitation_energies=self.orbital_excitation_energies,
            target_two_M=self.target_two_M,
            energy_cutoff=self.energy_cutoff,
        )

        self.H0 = None
        self.H_int = None
        self.H_full = None
        self.last_hermiticity_error = None
        self.last_spectrum_info = None

        print("初始化完成:")
        print(f"  并行工作进程          = {self.num_workers}")
        print(f"  Lz 限制               = {self.restrict_lz}")
        print(f"  target Lz             = {self.target_lz}")
        print(f"  excitation E_cut      = {self.energy_cutoff}")
        print(f"  truncated basis dim   = {self.fock_space.get_basis_size()}")
        print(f"  dense dim threshold   = {self.dense_dim_threshold}")
        print(f"  Hermiticity tolerance = {self.hermiticity_tolerance:.1e}")

    @staticmethod
    def _levels_close(e1, e2, abs_tol=DEFAULT_DEGENERACY_ABS_TOL,
                      rel_tol=DEFAULT_DEGENERACY_REL_TOL):
        """统一的能级近简并判据。

        使用 NumPy 标准 isclose 形式：
            |e1-e2| <= abs_tol + rel_tol*|e2|.
        所有简并、去简并和 gap 判定都调用这一处，避免不同位置使用
        1e-3 / 1e-8 / 1e-12 等不一致标准。
        """
        return bool(np.isclose(
            float(e1), float(e2),
            atol=float(abs_tol),
            rtol=float(rel_tol),
        ))

    def _resolve_target_two_M(self, q, target_lz):
        """确定目标 2M，并检查 q/N/sector 的整数-半整数相容性。"""
        if not self.restrict_lz:
            return None

        two_q_float = 2.0 * float(q)
        two_q = int(round(two_q_float))
        if abs(two_q_float - two_q) > 1.0e-10:
            raise ValueError(
                f"q={q} 不是整数或半整数，无法可靠使用 2M 整数 sector 标记"
            )

        # N 个单粒子 m 的总 2M 与 N*(2q) 具有相同奇偶性。
        required_parity = (self.n_particles * two_q) % 2

        if target_lz is None:
            target_two_M = 0 if required_parity == 0 else 1
        else:
            twice = 2.0 * float(target_lz)
            target_two_M = int(round(twice))
            if abs(twice - target_two_M) > 1.0e-10:
                raise ValueError("target_lz 必须是整数或半整数")
            if target_two_M % 2 != required_parity:
                raise ValueError(
                    f"target_lz={target_lz} 与 q={q}, N={self.n_particles} 不相容。"
                    f"允许的 2M 奇偶性必须为 {required_parity}。"
                )

        return target_two_M

    def load_matrix_data(self):
        """加载预计算的矩阵元数据"""
        try:
            with open(self.matrix_data_path, 'rb') as f:
                self.matrix_data = pickle.load(f)
                
            self.V_matrix_dict = self.matrix_data['matrix_elements']
            self.index_to_state = self.matrix_data['index_to_state']
            if self.matrix_data['parameters'].get('matrix_elements_include_k_2D', True) is not True:
                raise ValueError("Expected matrix elements that already include file k_2D")
            
            print(f"成功加载矩阵元数据:")
            print(f"  磁单极强度 q = {self.matrix_data['parameters']['q']}")
            print(f"  最大角量子数 l_max = {self.matrix_data['parameters']['l_max']}")
            print(f"  相互作用强度 k_2D = {self.matrix_data['parameters']['k_2D']}")
            print(f"  有效矩阵元数 = {len(self.V_matrix_dict)}")
            
        except FileNotFoundError:
            raise FileNotFoundError(f"未找到矩阵元数据文件: {self.matrix_data_path}")
        except Exception as e:
            raise RuntimeError(f"加载数据文件失败: {str(e)}")
    


    def generate_filename(self, file_type="hamiltonian", suffix=""):
        """生成包含矩阵元参数和多体截断参数的文件名，避免不同截断互相覆盖。"""
        if self.matrix_data is None:
            self.load_matrix_data()

        parameters = self.matrix_data['parameters']
        q = parameters.get('q', 0)
        l_max = parameters.get('l_max', 0)
        raw_k = float(parameters.get('k_2D', 1.0))
        k_2D = raw_k * self.saved_interaction_scale()

        def tag_number(value):
            if value is None:
                return "all"
            return f"{float(value):g}".replace('-', 'm').replace('.', 'p')

        m_tag = "Mall" if self.target_lz is None else f"M{tag_number(self.target_lz)}"
        ecut_tag = (
            "Ecutall" if self.energy_cutoff is None
            else f"Ecut{tag_number(self.energy_cutoff)}"
        )

        if self.custom_filename:
            base_name = (
                f"{self.custom_filename}_N{self.n_particles}_q{q}_"
                f"lsp{l_max}_k{k_2D}_{m_tag}_{ecut_tag}"
            )
        else:
            base_name = (
                f"N{self.n_particles}_q{q}_lsp{l_max}_k{k_2D}_{m_tag}_{ecut_tag}"
            )

        base_name = base_name.replace('.', 'p').replace(' ', '_')

        filename = f"{base_name}_{file_type}"
        if suffix:
            filename += f"_{suffix}"

        if file_type == "hamiltonian":
            filename += ".npz"
        elif file_type in ["eigenvalues", "eigenvectors", "occupation"]:
            filename += ".pkl"
        elif file_type == "summary":
            filename += ".txt"

        return self.output_dir / filename

    def calculate_single_particle_energies(self):
        """计算单粒子能级"""
        self.single_particle_energies = {}
        q = float(self.matrix_data['parameters']['q'])
        if not np.isfinite(q) or q < 0 or abs(2*q-round(2*q)) > 1e-10:
            raise ValueError("q must be a nonnegative integer or half-integer")
        
        for idx, state in self.index_to_state.items():
            l, m = state
            energy=(
            l*(l+1)-q**2
            )/(2*(q+1))
            self.single_particle_energies[state] = energy
        
        print(f"计算单粒子能级完成: {len(self.single_particle_energies)}个能级")
    
    def get_truncation_info(self):
        """返回当前多体 Hilbert 空间截断信息，便于扫描脚本写入 CSV。"""
        return {
            'restrict_lz': self.restrict_lz,
            'target_lz': self.target_lz,
            'energy_cutoff': self.energy_cutoff,
            'single_particle_lmax': float(self.matrix_data['parameters']['l_max']),
            'basis_size': self.fock_space.get_basis_size(),
            'epsilon_lll': self.epsilon_lll,
        }

    def build_non_interacting_hamiltonian(self):
        """构建非相互作用部分哈密顿量（对角元）"""
        print("构建非相互作用哈密顿量...")
        n_basis = self.fock_space.get_basis_size()
        rows, cols, data = [], [], []
        
        for state_idx in range(n_basis):
            occupation = self.fock_space.get_occupation_numbers(state_idx)
            energy = 0.0 
            
            for orb_idx, n in enumerate(occupation):
                if n > 0:
                    state = self.single_particle_states[orb_idx]
                    energy += n * self.single_particle_energies.get(state, 0.0)
            
            rows.append(state_idx)
            cols.append(state_idx)
            data.append(energy)
        
        self.H0 = sp.csr_matrix((data, (rows, cols)), shape=(n_basis, n_basis))
        print(f"非相互作用哈密顿量构建完成，非零元: {self.H0.nnz}")
        return self.H0
    
    def _calculate_matrix_element_coefficient(self, initial_idx, final_idx, i, j, k, l):
        """
        计算矩阵元系数（玻色子统计因子）
        已添加边界检查确保物理正确性
        """
        initial_occ = self.fock_space.get_occupation_numbers(initial_idx)
        final_occ = self.fock_space.get_occupation_numbers(final_idx)
        
        factor = 1.0
        
        intermediate_occ = initial_occ.copy()

        if i == j:
            if intermediate_occ[i] >= 2:
                factor *= np.sqrt(intermediate_occ[i] * (intermediate_occ[i] - 1))
                intermediate_occ[i] -= 2
            else:
                return 0.0
        else:
            if intermediate_occ[i] >= 1 and intermediate_occ[j] >= 1:
                factor *= np.sqrt(intermediate_occ[i] * intermediate_occ[j])
                intermediate_occ[i] -= 1  
                intermediate_occ[j] -= 1  
            else:
                return 0.0
        

        if k == l:
            factor *= np.sqrt((intermediate_occ[k] + 1) * (intermediate_occ[k] + 2))
        else:
            factor *= np.sqrt((intermediate_occ[k] + 1) * (intermediate_occ[l] + 1))
        
        return factor

    
    def build_interaction_hamiltonian(self, chunk_size=100, drop_tol=1e-12):
        """构建相互作用部分哈密顿量（模块级 worker + initializer 注入上下文）"""
        if int(chunk_size) != chunk_size or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if not np.isfinite(drop_tol) or drop_tol < 0:
            raise ValueError("drop_tol must be finite and nonnegative")
        chunk_size = int(chunk_size)
        requested_scale = self.requested_interaction_scale()
        self.H_full = None
        self.last_spectrum_info = None
        print(f"构建相互作用哈密顿量（并行处理，块大小: {chunk_size}）...")
        start_time = time.time()
        
        n_basis = self.fock_space.get_basis_size()
        
        # 为本次构建创建临时目录
        # 取出预计算矩阵元
        matrix_items = list(self.V_matrix_dict.items())
        if not matrix_items:
            print("警告: 矩阵元数据为空，返回零矩阵 H_int")
            self.H_int = sp.csr_matrix((n_basis, n_basis))
            self._built_interaction_scale = requested_scale
            return self.H_int
        if requested_scale == 0:
            self.H_int = sp.csr_matrix((n_basis, n_basis))
            self._built_interaction_scale = 0.0
            return self.H_int
        tmp_dir = Path(tempfile.mkdtemp(prefix="tmp_blocks_", dir=self.output_dir))
        
        chunks = [matrix_items[i:i + chunk_size] for i in range(0, len(matrix_items), chunk_size)]
        print(f"将 {len(matrix_items)} 个矩阵元分成 {len(chunks)} 个块进行并行处理")
        
        # V 已包含文件的 k_2D。先按存储的矩阵元构造基准矩阵，
        # 最后只乘一次外部比例；drop_tol 不随扫描比例改变。
        interaction_scale = 1.0
        
        # 打包一次上下文
        fock_pack = {
            'basis_states': self.fock_space.basis_states,
            'state_to_index': self.fock_space.state_to_index
        }
        
        # 累加器
        H_acc = sp.csr_matrix((n_basis, n_basis))
        
        try:

            # ============================================================
            # TRUE SERIAL MODE
            # ============================================================

            if self.num_workers is not None and self.num_workers <= 1:

                print(
                    f"使用真正串行模式处理 "
                    f"{len(chunks)} 个块"
                )

                # 主进程直接初始化全局上下文
                # 不启动任何 ProcessPoolExecutor
                _init_worker_context(fock_pack)

                report_step = max(
                    1,
                    len(chunks) // 10
                )

                for idx, chunk in enumerate(
                    chunks,
                    start=1
                ):

                    path = _process_chunk_worker(
                        chunk,
                        interaction_scale,
                        tmp_dir,
                        drop_tol
                    )

                    block = sp.load_npz(
                        path
                    ).tocsr()

                    H_acc = H_acc + block

                    try:
                        os.remove(path)
                    except OSError:
                        pass

                    if (
                        idx % report_step == 0
                        or
                        idx == len(chunks)
                    ):

                        print(
                            f"串行处理进度: "
                            f"{idx}/{len(chunks)} 块"
                        )


            # ============================================================
            # SINGLE CHUNK
            # ============================================================

            elif len(chunks) == 1:

                print(
                    "仅有一个块，主进程直接处理"
                )

                _init_worker_context(
                    fock_pack
                )

                path = _process_chunk_worker(
                    chunks[0],
                    interaction_scale,
                    tmp_dir,
                    drop_tol
                )

                block = sp.load_npz(
                    path
                ).tocsr()

                H_acc = H_acc + block

                try:
                    os.remove(path)
                except OSError:
                    pass


            # ============================================================
            # PARALLEL MODE
            # ============================================================

            else:

                max_workers = (
                    self.num_workers
                    if self.num_workers
                    else mp.cpu_count()
                )

                max_workers = max(
                    1,
                    min(
                        max_workers,
                        len(chunks)
                    )
                )

                print(
                    f"使用并行模式，"
                    f"工作进程数: {max_workers}"
                )

                with ProcessPoolExecutor(

                    max_workers=max_workers,

                    initializer=_init_worker_context,

                    initargs=(
                        fock_pack,
                    )

                ) as executor:


                    futures = {

                        executor.submit(

                            _process_chunk_worker,

                            chunk,

                            interaction_scale,

                            tmp_dir,

                            drop_tol

                        ): idx

                        for idx, chunk
                        in enumerate(chunks)

                    }


                    completed = 0

                    report_step = max(
                        1,
                        len(chunks) // 10
                    )


                    for fut in as_completed(
                        futures
                    ):

                        idx = futures[fut]


                        try:

                            path = fut.result()


                        except Exception as e:

                            print(
                                f"处理块 {idx} 异常，"
                                f"该块改为主进程串行。"
                            )

                            print(
                                f"异常: {e}"
                            )

                            traceback.print_exc()


                            _init_worker_context(
                                fock_pack
                            )


                            path = _process_chunk_worker(

                                chunks[idx],

                                interaction_scale,

                                tmp_dir,

                                drop_tol

                            )


                        block = sp.load_npz(
                            path
                        ).tocsr()


                        H_acc = (
                            H_acc
                            +
                            block
                        )


                        try:
                            os.remove(path)
                        except OSError:
                            pass


                        completed += 1


                        if (
                            completed % report_step == 0
                            or
                            completed == len(chunks)
                        ):

                            print(
                                f"处理进度: "
                                f"{completed}/"
                                f"{len(chunks)} 块"
                            )


        except Exception as e:

            # ============================================================
            # GLOBAL FALLBACK TO SERIAL
            # ============================================================

            print(
                "进程池初始化/调度异常，"
                "整体改为真正串行。"
            )

            print(
                f"异常: {e}"
            )

            traceback.print_exc()


            # 清空之前可能已经累加的结果
            #
            # 这一点很重要：
            # 如果并行阶段已经成功处理了一部分块，
            # 然后这里重新计算全部块，
            # 不清零会重复计数。
            H_acc = sp.csr_matrix(
                (n_basis, n_basis)
            )


            _init_worker_context(
                fock_pack
            )


            report_step = max(
                1,
                len(chunks) // 10
            )


            for idx, chunk in enumerate(
                chunks,
                start=1
            ):

                path = _process_chunk_worker(

                    chunk,

                    interaction_scale,

                    tmp_dir,

                    drop_tol

                )


                block = sp.load_npz(
                    path
                ).tocsr()


                H_acc = (
                    H_acc
                    +
                    block
                )


                try:
                    os.remove(path)
                except OSError:
                    pass


                if (
                    idx % report_step == 0
                    or
                    idx == len(chunks)
                ):

                    print(
                        f"回退串行进度: "
                        f"{idx}/"
                        f"{len(chunks)} 块"
                    )


        finally:

            # ============================================================
            # CLEAN TEMP DIRECTORY
            # ============================================================

            try:

                shutil.rmtree(
                    tmp_dir
                )

            except Exception:

                pass
        
        self.H_int = H_acc.tocsr() if requested_scale == 1.0 else (H_acc * requested_scale).tocsr()
        self.H_int.eliminate_zeros()
        self._built_interaction_scale = requested_scale
        
        elapsed = time.time() - start_time
        rate = len(matrix_items) / elapsed if elapsed > 0 else float('inf')
        print("相互作用哈密顿量构建完成!")
        print(f" 非零元: {self.H_int.nnz}")
        print(f" 处理时间: {elapsed:.2f} 秒")
        print(f" 处理速率: {rate:.2f} 矩阵元/秒")
        return self.H_int

    def requested_interaction_scale(self):
        return get_real_scale() if self.interaction_scale is None else self.interaction_scale

    def saved_interaction_scale(self):
        return (self.requested_interaction_scale() if self._built_interaction_scale is None
                else self._built_interaction_scale)


    
    def check_hermiticity(self, tolerance=None, raise_on_fail=True):
        """检查当前完整哈密顿量是否满足 H = H^†。

        判据：
            max|H-H^†| <= tol * max(1, max|H|).

        不对矩阵做任何自动对称化；若超出容差，默认直接报错，以免掩盖
        二体矩阵元、索引映射或截断实现中的问题。
        """
        if self.H_full is None:
            raise RuntimeError("H_full 尚未构建，无法检查 Hermiticity")

        tol = self.hermiticity_tolerance if tolerance is None else float(tolerance)
        if tol <= 0:
            raise ValueError("Hermiticity tolerance 必须为正数")

        H = self.H_full

        if sp.issparse(H):
            H_csr = H.tocsr()
            diff = (H_csr - H_csr.getH()).tocsr()
            diff.eliminate_zeros()

            if diff.nnz == 0:
                max_error = 0.0
            else:
                max_error = float(np.max(np.abs(diff.data)))

            if H_csr.nnz == 0:
                matrix_scale = 0.0
            else:
                matrix_scale = float(np.max(np.abs(H_csr.data)))
        else:
            H_arr = np.asarray(H)
            diff = H_arr - H_arr.conj().T
            max_error = float(np.max(np.abs(diff))) if diff.size else 0.0
            matrix_scale = float(np.max(np.abs(H_arr))) if H_arr.size else 0.0

        allowed_error = tol * max(1.0, matrix_scale)
        relative_error = max_error / max(1.0, matrix_scale)
        passed = max_error <= allowed_error

        self.last_hermiticity_error = {
            'max_abs_error': max_error,
            'relative_error': relative_error,
            'matrix_scale': matrix_scale,
            'allowed_error': allowed_error,
            'tolerance': tol,
            'passed': passed,
        }

        print("Hermiticity 检查:")
        print(f"  max|H-H^†|            = {max_error:.3e}")
        print(f"  max|H|                = {matrix_scale:.3e}")
        print(f"  允许误差              = {allowed_error:.3e}")
        print(f"  结果                   = {'PASS' if passed else 'FAIL'}")

        if (not passed) and raise_on_fail:
            raise RuntimeError(
                "哈密顿量未通过 Hermiticity 检查："
                f"max|H-H^†|={max_error:.3e} > {allowed_error:.3e}。"
                "请检查二体矩阵元、Fock 态索引映射和截断逻辑。"
            )

        return passed, max_error, relative_error

    def build_full_hamiltonian(self):
        """构建完整哈密顿量，并在返回前严格检查 Hermiticity。"""
        if self.H0 is None:
            self.build_non_interacting_hamiltonian()
        if self.H_int is None or (self._built_interaction_scale is not None
                                  and self._built_interaction_scale != self.requested_interaction_scale()):
            self.build_interaction_hamiltonian()

        self.H_full = (self.H0 + self.H_int).tocsr()
        self.H_full.sum_duplicates()
        self.H_full.eliminate_zeros()

        print(f"完整哈密顿量构建完成!")
        print(f"  矩阵维度: {self.H_full.shape}")
        print(f"  非零元素数: {self.H_full.nnz}")
        print(f"  稀疏度: {self.H_full.nnz / (self.fock_space.get_basis_size()**2) * 100:.6f}%")

        # 截断空间中的投影 Hamiltonian 仍必须 Hermitian。
        self.check_hermiticity(
            tolerance=self.hermiticity_tolerance,
            raise_on_fail=True,
        )

        return self.H_full

    def diagonalize(
            self,
            k=10,
            degeneracy_tolerance=DEFAULT_DEGENERACY_ABS_TOL,
            relative_tolerance=DEFAULT_DEGENERACY_REL_TOL):
        """对角化哈密顿量，并统一处理简并与能隙。

        参数
        ----
        k : int
            稀疏 eigsh 时请求的最低本征值数量。
        degeneracy_tolerance : float
            简并判断绝对容差。
        relative_tolerance : float
            简并判断相对容差。

        说明
        ----
        LLL 情况只有在同时满足
            Ndim <= dense_dim_threshold
        和
            nnz <= nnz_sparse_threshold
        时才转为稠密矩阵。这样避免“nnz 不大但 Ndim 很大”导致 toarray()
        瞬间占用数 GB 内存。非 LLL 默认继续使用稀疏 eigsh。
        """
        if self.H_full is None or (self._built_interaction_scale is not None
                                   and self._built_interaction_scale != self.requested_interaction_scale()):
            self.build_full_hamiltonian()

        abs_tol = float(degeneracy_tolerance)
        rel_tol = float(relative_tolerance)
        if abs_tol < 0 or rel_tol < 0:
            raise ValueError("简并判断容差必须 >= 0")

        # 读取参数并判定是否 LLL（l_max == q）
        params = self.matrix_data.get('parameters', {})
        q = params.get('q', 0.0)
        l_max = params.get('l_max', 0.0)
        is_lll = abs(l_max - q) < 1e-12

        Ndim = self.H_full.shape[0]
        if Ndim == 0:
            raise RuntimeError("Hilbert 空间维数为 0，无法对角化")

        nnz_count = (
            self.H_full.nnz
            if sp.issparse(self.H_full)
            else int(np.count_nonzero(self.H_full))
        )

        dense_by_dim = Ndim <= self.dense_dim_threshold
        dense_by_nnz = nnz_count <= self.nnz_sparse_threshold
        use_dense_lll = is_lll and dense_by_dim and dense_by_nnz

        # 仅矩阵本体的 float64 粗略内存；实际 eigh 还需要本征向量和工作区。
        dense_matrix_gib = (Ndim * Ndim * 8.0) / (1024.0 ** 3)

        if Ndim <= 4:
            print(
                f"开始对角化（Hilbert 维数 Ndim={Ndim}，"
                "直接使用稠密矩阵）..."
            )
            H_dense = (
                self.H_full.toarray()
                if sp.issparse(self.H_full)
                else np.asarray(self.H_full)
            )
            eigenvalues, eigenvectors = np.linalg.eigh(H_dense)
            spectrum_complete = True

        elif use_dense_lll:
            print(
                "开始对角化（LLL，小型 Hilbert 空间，使用稠密矩阵完整谱）..."
            )
            print(
                f"  Ndim={Ndim} <= {self.dense_dim_threshold}, "
                f"nnz={nnz_count} <= {self.nnz_sparse_threshold}"
            )
            print(f"  稠密矩阵本体预计约 {dense_matrix_gib:.3f} GiB")
            H_dense = (
                self.H_full.toarray()
                if sp.issparse(self.H_full)
                else np.asarray(self.H_full)
            )
            eigenvalues, eigenvectors = np.linalg.eigh(H_dense)
            spectrum_complete = True

        else:
            if Ndim <= 1:
                # 理论上 Ndim=1 已被 Ndim<=4 分支覆盖，这里只是保险。
                H_dense = (
                    self.H_full.toarray()
                    if sp.issparse(self.H_full)
                    else np.asarray(self.H_full)
                )
                eigenvalues, eigenvectors = np.linalg.eigh(H_dense)
                spectrum_complete = True
            else:
                k_use = min(max(1, int(k)), Ndim - 1)

                reasons = []
                if not is_lll:
                    reasons.append("非 LLL")
                if not dense_by_dim:
                    reasons.append(
                        f"Ndim={Ndim}>{self.dense_dim_threshold}"
                    )
                if not dense_by_nnz:
                    reasons.append(
                        f"nnz={nnz_count}>{self.nnz_sparse_threshold}"
                    )
                reason = "；".join(reasons) if reasons else "稀疏算法"

                print(
                    f"开始对角化（{reason}，使用 eigsh，"
                    f"目标最低 {k_use} 个本征值）..."
                )
                print(
                    f"  若转稠密，矩阵本体预计约 {dense_matrix_gib:.3f} GiB；"
                    "当前避免 toarray()。"
                )

                eigenvalues, eigenvectors = spla.eigsh(
                    self.H_full,
                    k=k_use,
                    which='SA',
                    return_eigenvectors=True,
                )
                spectrum_complete = False

        # 排序
        sorted_indices = np.argsort(eigenvalues)
        eigenvalues_sorted = np.asarray(eigenvalues)[sorted_indices]
        eigenvectors_sorted = np.asarray(eigenvectors)[:, sorted_indices]

        print(f"对角化完成，找到 {len(eigenvalues_sorted)} 个本征值")
        print(f"基态能量: {eigenvalues_sorted[0]:.12f}")

        num_to_print = min(20, len(eigenvalues_sorted))
        print(f"\n前 {num_to_print} 个本征值具体数值:")
        for i in range(num_to_print):
            print(f"  本征值 {i}: {eigenvalues_sorted[i]:.12f}")

        # --------------------------------------------------------
        # 统一简并判定：寻找第一个不与基态近简并的能级
        # --------------------------------------------------------
        ground_energy = float(eigenvalues_sorted[0])
        first_excited_index = 1

        while first_excited_index < len(eigenvalues_sorted):
            if not self._levels_close(
                eigenvalues_sorted[first_excited_index],
                ground_energy,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
            ):
                break
            first_excited_index += 1

        degeneracy = first_excited_index

        if first_excited_index < len(eigenvalues_sorted):
            first_excited_energy = float(
                eigenvalues_sorted[first_excited_index]
            )
            gap = first_excited_energy - ground_energy
            gap_found = True
        else:
            first_excited_energy = float('nan')
            gap = float('nan')
            gap_found = False

        if gap_found:
            print(f"第一非简并激发态能量: {first_excited_energy:.12f}")
            print(f"能隙: {gap:.12e}")
        else:
            print(
                "警告: 当前已计算的本征值中没有找到与基态分离的能级。"
            )
            if spectrum_complete:
                print(
                    "  已获得完整谱，因此在当前容差下所有能级均被判为简并。"
                )
            else:
                print(
                    "  当前为稀疏部分谱；不能据此判断 gap=0。"
                    "请增大 k 后重新计算。"
                )

        degeneracy_exact = bool(gap_found or spectrum_complete)
        if degeneracy_exact:
            if degeneracy > 1:
                print(f"当前计算空间中的基态简并数: {degeneracy}")
            else:
                print("当前计算空间中的基态非简并")
        else:
            print(
                f"当前部分谱中至少发现 {degeneracy} 个基态简并本征值；"
                "真实简并数可能更大。"
            )

        # --------------------------------------------------------
        # 统一去简并化：与上面的判据完全相同
        # --------------------------------------------------------
        unique_energies = [ground_energy]
        current_energy = ground_energy

        for i in range(1, len(eigenvalues_sorted)):
            candidate = float(eigenvalues_sorted[i])
            if not self._levels_close(
                candidate,
                current_energy,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
            ):
                current_energy = candidate
                unique_energies.append(current_energy)

        self.last_spectrum_info = {
            'ground_energy': ground_energy,
            'first_excited_energy': first_excited_energy,
            'gap': gap,
            'gap_found': gap_found,
            'degeneracy': degeneracy,
            'degeneracy_exact': degeneracy_exact,
            'abs_tolerance': abs_tol,
            'relative_tolerance': rel_tol,
            'spectrum_complete': spectrum_complete,
            'num_eigenvalues': len(eigenvalues_sorted),
        }

        print(f"去简并化能级数: {len(unique_energies)}")
        print(
            f"简并判据: atol={abs_tol:.1e}, rtol={rel_tol:.1e}"
        )

        return eigenvalues_sorted, eigenvectors_sorted, unique_energies

    def compute_orbital_occupations(self, state_vector):
        """计算单粒子轨道的期望占有数"""
        n_orbitals = self.fock_space.n_orbitals
        orbital_occupations = np.zeros(n_orbitals)
        
        for state_idx, amplitude in enumerate(state_vector):
            prob = np.abs(amplitude)**2     #Fock态出现的概率
            occupation_numbers = self.fock_space.get_occupation_numbers(state_idx)     #Fock态的具体占有数分布
            
            #对每个轨道，累加所有Fock态的贡献
            for orb_idx in range(n_orbitals):
                orbital_occupations[orb_idx] += occupation_numbers[orb_idx] * prob
        
        return orbital_occupations

    def identify_dominant_fock_states(self, state_vector, top_k=5):
        """识别对量子态贡献最大的前k个Fock态"""
        components = []
        
        for state_idx, amplitude in enumerate(state_vector):
            weight = np.abs(amplitude)**2
            occupation = self.fock_space.get_occupation_numbers(state_idx)
            
            components.append({
                'weight': weight,
                'amplitude': amplitude,
                'occupation': occupation,
                'state_idx': state_idx
            })
        
        # 按权重降序排列
        components.sort(key=lambda x: x['weight'], reverse=True)
        
        print(f"\n主要Fock态贡献 (前{top_k}个):")
        print("=" * 60)
        for i, comp in enumerate(components[:top_k]):
            occ_str = self._format_occupation(comp['occupation'])
            print(f"{i+1}. 权重: {comp['weight']:.4f} | 振幅: {comp['amplitude']:.4f}")
            print(f"   占有数分布: {occ_str}")
            print(f"   Fock态索引: {comp['state_idx']}")
            print("-" * 40)
        
        return components[:top_k]

    def _compute_participation_ratio(self, state_vector):
        """计算参与率：1/∑|c_i|⁴，度量量子态复杂性"""
        weights = np.abs(state_vector)**2
        participation = 1.0 / np.sum(weights**2)  # ∑|c_i|⁴ = ∑(weights²)
        return participation

    def _format_occupation(self, occupation):
        """格式化占有数分布为字符串"""
        parts = []
        for orb_idx, n in enumerate(occupation):
            if n > 0:
                l, m = self.single_particle_states[orb_idx]
                parts.append(f"{n}@({l},{m})")
        return "[" + " ".join(parts) + "]"

    def save_hamiltonian(self, filename=None, suffix=""):
        """保存哈密顿量到文件，支持自定义文件名"""
        if self.H_full is None:
            self.build_full_hamiltonian()
        
        if filename is None:
            filename = self.generate_filename("hamiltonian", suffix)
        
        sp.save_npz(filename, self.H_full)
        print(f"哈密顿量已保存至: {filename}")
        return filename

    def save_eigen_data(self, eigenvalues, eigenvectors, suffix=""):
        """保存本征数据，包含完整的参数信息"""
        
        
        if self.matrix_data is None:
            self.load_matrix_data()  
        
        filename = self.generate_filename("eigenvalues", suffix)
        raw_k = float(self.matrix_data['parameters']['k_2D'])
        # 构建包含完整参数信息的数据结构
        data = {
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors,
            'basis_states': self.fock_space.basis_states, 
            'single_particle_states': self.single_particle_states,
            'simulation_parameters': {
                
           
                'k_2D': raw_k * self.saved_interaction_scale(),
                'matrix_k_2D': raw_k,
                'interaction_scale': self.saved_interaction_scale(),
                'n_particles': self.n_particles,
                'q': self.matrix_data['parameters']['q'],
                'Nphi': int(2 * self.matrix_data['parameters']['q']), 
                'l_max': self.matrix_data['parameters']['l_max'], 
                'matrix_data_path': self.matrix_data_path,
                'n_orbitals': self.fock_space.n_orbitals, 
                'basis_size': self.fock_space.get_basis_size(),
                'restrict_lz': self.restrict_lz,
                'target_lz': self.target_lz,
                'energy_cutoff': self.energy_cutoff,
                'epsilon_lll': self.epsilon_lll,
            },
            'timestamp': time.time(),
            'timestamp_readable': time.strftime('%Y-%m-%d %H:%M:%S'),
            'file_version': '1.1' 
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"本征数据已保存至: {filename}")
        return filename

    def save_occupation_data(self, occupation_data, suffix=""):
        """保存占有数数据"""
        filename = self.generate_filename("occupation", suffix)
        
        with open(filename, 'wb') as f:
            pickle.dump(occupation_data, f)
        
        print(f"占有数数据已保存至: {filename}")
        return filename

    def save_analysis_summary(self, analysis_results, suffix=""):
        """保存分析总结"""
        filename = self.generate_filename("summary", suffix)
        raw_k = float(self.matrix_data['parameters'].get('k_2D', 1.0))
        effective_k = raw_k * self.saved_interaction_scale()

        with open(filename, 'w') as f:
            f.write("多体系统分析总结\n")
            f.write("=" * 50 + "\n")
            f.write(f"粒子数: {self.n_particles}\n")
            f.write(f"磁单极强度 q: {self.matrix_data['parameters']['q']}\n")
            f.write(f"最大角量子数 l_max: {self.matrix_data['parameters']['l_max']}\n")
            f.write(f"Lz sector: {self.target_lz if self.target_lz is not None else 'unrestricted'}\n")
            f.write(f"多体激发能 cutoff: {self.energy_cutoff if self.energy_cutoff is not None else 'unrestricted'}\n")
            f.write(f"截断后 Hilbert 维数: {self.fock_space.get_basis_size()}\n")
            f.write(f"相互作用强度 k_2D: {effective_k}\n")
            f.write(f"分析时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for key, value in analysis_results.items(): 
                f.write(f"{key}: {value}\n")
        
        print(f"分析总结已保存至: {filename}") 
        return filename 

def ask_particles_interactive(default=3):
    """交互式询问粒子数，支持单个值或逗号分隔的批量值。"""
    print("\n" + "=" * 60)
    print("粒子数设置")
    print("=" * 60)
    print(f"  直接回车       = 使用默认 n = {default}")
    print("  输入单个数字   = 只算一个粒子数，例如 4")
    print("  输入逗号分隔   = 批量计算多个粒子数，例如 3,4,5,6")
    print("=" * 60)

    while True:
        raw = input("请输入粒子数：").strip()
        if raw == "":
            return [default]
        # 支持中文逗号
        parts = [x.strip() for x in raw.replace("，", ",").split(",") if x.strip()]
        if all(p.isdigit() and int(p) > 0 for p in parts):
            return [int(p) for p in parts]
        print("  无效输入，请输入正整数（如 4）或逗号分隔（如 3,4,5）")


def solve_ED(
        run_dir,
        meta,
        n_particles,
        interaction_scale=1.0,
        num_workers=None,
        energy_cutoff=None,
        restrict_lz=False,
        target_lz=None
    ):
    """
    自动调用 ED 求基态能量。

    新增的 energy_cutoff / restrict_lz / target_lz 只作用于多体 Fock 空间，
    不改变预计算二体矩阵元。默认值保持旧代码行为。
    """

    matrix_filename = meta.get('matrix_file', 'matrix_elements.pkl')
    matrix_path = Path(run_dir) / matrix_filename

    mb = ManyBodyHamiltonian(
        n_particles=n_particles,
        matrix_data_path=matrix_path,
        num_workers=num_workers,
        energy_cutoff=energy_cutoff,
        restrict_lz=restrict_lz,
        target_lz=target_lz,
        interaction_scale=interaction_scale,
    )

    eigenvalues, eigenvectors, unique = mb.diagonalize()
    E0 = eigenvalues[0]
    return float(E0)


def enhanced_example_usage(
        run_dir, meta, n_particles=4,
        energy_cutoff=None, restrict_lz=False, target_lz=None,
        num_workers=None, interaction_scale=None):
    """
    run_dir : 本次 run 的目录（由 resolve_run 返回）
    meta    : 该 run 的元数据（含 q / l_max / k_2D 等参数）
    n_particles : 多体参数，与矩阵元无关，可自由指定
    """


    # ---------- ① 中间数据路径：run 目录内固定名，直接命中 ----------
    matrix_data_path = run_dir / meta['matrix_file']

    # ---------- ② 矩阵元参数：从元数据读取，不再手写声明 ----------
    q     = meta['q']
    q_str = meta['q_str']
    l_max = meta['l_max']
    k_2D  = meta['k_2D']

    # ---------- ③ 进程数自动检测（上限 16）----------
    num_workers = min(os.cpu_count() or 1, 16) if num_workers is None else int(num_workers)

    # ---------- ④ 输出目录：由输入参数自动生成，多组参数不会互相覆盖 ----------
    output_directory = RESULTS_DIR / f"q{q_str}_lmax{l_max}_k{k_2D}_n{n_particles}"
    output_directory.mkdir(parents=True, exist_ok=True)

    custom_filename = ""  # 自定义文件名前缀

    print("=" * 60)
    print("多体哈密顿量构建模块")
    print("=" * 60)
    print(f"run_id     : {meta['run_id']}")
    print(f"输入矩阵元 : {matrix_data_path}")
    print(f"矩阵元参数 : q={q}, l_max={l_max}, k_2D={k_2D}, 态数={meta['num_states']}")
    print(f"多体参数   : n_particles={n_particles}")
    print(f"输出目录   : {output_directory}")
    print("=" * 60)

    # 初始化多体哈密顿量构建器
    mb_hamiltonian = ManyBodyHamiltonian(
        n_particles, str(matrix_data_path), num_workers,
        output_dir=str(output_directory),
        custom_filename=custom_filename,
        nnz_sparse_threshold=500000,
        energy_cutoff=energy_cutoff,
        restrict_lz=restrict_lz,
        target_lz=target_lz,
        interaction_scale=interaction_scale,
    )

    # 显示Fock空间信息
    mb_hamiltonian.fock_space.print_basis_info(max_display=5)

    # 构建完整哈密顿量
    H_full = mb_hamiltonian.build_full_hamiltonian()

    # 对角化并获取本征值和本征向量
    eigenvalues, eigenvectors, unique_energies = mb_hamiltonian.diagonalize(
        k=20,
        degeneracy_tolerance=DEFAULT_DEGENERACY_ABS_TOL,
        relative_tolerance=DEFAULT_DEGENERACY_REL_TOL
    )

    # 保存所有数据（使用参数化文件名）
    hamiltonian_file = mb_hamiltonian.save_hamiltonian(suffix="full")
    eigen_file = mb_hamiltonian.save_eigen_data(eigenvalues, eigenvectors)

    # diagonalize() 已经用统一容差计算好基态、简并数与真实 gap。
    spectrum_info = mb_hamiltonian.last_spectrum_info
    ground_energy = spectrum_info['ground_energy']
    first_excited_energy = spectrum_info['first_excited_energy']
    gap = spectrum_info['gap']
    degeneracy = spectrum_info['degeneracy']

    analysis_results = {
        "基态能量": ground_energy,
        "能隙": gap,
        "简并度": (
            degeneracy
            if spectrum_info['degeneracy_exact']
            else f">={degeneracy}（当前仅有部分谱）"
        ),
        "简并度是否完整": spectrum_info['degeneracy_exact'],
        "是否找到第一非简并激发态": spectrum_info['gap_found'],
        "简并绝对容差": spectrum_info['abs_tolerance'],
        "简并相对容差": spectrum_info['relative_tolerance'],
        "是否完整谱": spectrum_info['spectrum_complete'],
        "Hilbert空间维数": mb_hamiltonian.fock_space.get_basis_size(),
        "已计算本征值数": len(eigenvalues)
    }

    summary_file = mb_hamiltonian.save_analysis_summary(analysis_results)

    # 详细输出本征值信息
    print(f"\n【本征值详细分析】")
    print("-" * 40)
    print(f"计算得到的本征值数量: {len(eigenvalues)}")
    print(f"去简并化后的能级数量: {len(unique_energies)}")

    print(f"\n【基态能量分析】")
    print("-" * 40)
    print(f"基态能量: {ground_energy:.12f}")
    if spectrum_info['gap_found']:
        print(f"第一非简并激发态能量: {first_excited_energy:.12f}")
        print(f"能隙: {gap:.12e}")
    else:
        print("第一非简并激发态能量: 当前计算本征值范围内未找到")
        print("能隙: NaN（需要增大 k 或检查完整谱）")

    # ========== 简并基态分析 ==========
    print(f"\n【简并基态占有数分析】")
    print("-" * 40)

    # 1. 找出所有简并基态：与 diagonalize() 使用完全相同的统一判据
    ground_energy = eigenvalues[0]
    degenerate_indices = [0]  # 基态总是包含在内

    for i in range(1, len(eigenvalues)):
        if mb_hamiltonian._levels_close(
            eigenvalues[i],
            ground_energy,
            abs_tol=DEFAULT_DEGENERACY_ABS_TOL,
            rel_tol=DEFAULT_DEGENERACY_REL_TOL,
        ):
            degenerate_indices.append(i)
        else:
            break  # 遇到第一个非简并态就停止

    print(f"发现 {len(degenerate_indices)} 个简并基态")
    print(f"简并基态索引: {degenerate_indices}")

    # 2. 计算平均占有数分布
    n_orbitals = mb_hamiltonian.fock_space.n_orbitals     #确定单粒子轨道的总数
    avg_occupation = np.zeros(n_orbitals)                 #创建全零数组，用于累加各态的占有数
    individual_occupations = []                           #存储每个简并态的独立占有数分布

    for idx in degenerate_indices:
        state_vector = eigenvectors[:, idx]
        occupation = mb_hamiltonian.compute_orbital_occupations(state_vector)
        individual_occupations.append(occupation)
        avg_occupation += occupation

    avg_occupation /= len(degenerate_indices)

    # 3. 输出结果
    print(f"简并基态平均占有数分布 ({len(degenerate_indices)}个态平均):")
    significant_count = 0
    for orb_idx, occ in enumerate(avg_occupation):
        if occ > 0.001:
            l, m = mb_hamiltonian.single_particle_states[orb_idx]
            print(f"  轨道{orb_idx} (l={l}, m={m}): {occ:.4f}")
            significant_count += 1

    if significant_count == 0:
        print("  (无显著占据轨道)")

    # ========== 多态分析部分 ==========
    print(f"\n【多低能态占有数分析 】")
    print("=" * 70)

    num_states_to_analyze = 1

    # 分析每个低能态
    for state_idx in range(num_states_to_analyze):
        print(f"\n{'#'*60}")
        print(f"分析第 {state_idx} 个低态 (能量: {eigenvalues[state_idx]:.8f})")
        if state_idx == 0:
            print("【基态分析】")
        else:
            energy_gap = eigenvalues[state_idx] - eigenvalues[0]
            print(f"【第{state_idx}激发态】能隙: {energy_gap:.6f}")
        print(f"{'#'*60}")

        # 获取该态的波函数
        state_vector = eigenvectors[:, state_idx]

        # 分析该态的占有数分布
        occupation_distribution = mb_hamiltonian.compute_orbital_occupations(state_vector)

        print(f"单粒子轨道期望占有数分布:")
        significant_count = 0
        for orb_idx, occ in enumerate(occupation_distribution):
            if occ > 0.001:  # 只显示显著占据的轨道
                l, m = mb_hamiltonian.single_particle_states[orb_idx]
                print(f"  轨道{orb_idx} (l={l}, m={m}): {occ:.4f}")
                significant_count += 1

        if significant_count == 0:
            print("  (无显著占据轨道)")

        # 分析该态的主要Fock成分
        dominant_states = mb_hamiltonian.identify_dominant_fock_states(
            state_vector, top_k=3
        )

        # 计算参与率
        participation_ratio = mb_hamiltonian._compute_participation_ratio(state_vector)
        print(f"参与率: {participation_ratio:.2f} ")            #度量态复杂性

    print("\n完整分析完成!")
    return mb_hamiltonian

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多体哈密顿量构建")
    parser.add_argument("run_id", nargs="?", default=None,
                        help="run_id；省略则弹出交互式菜单选择")
    parser.add_argument("-n", "--n-particles", type=int, default=None,
                        help="粒子数；省略则交互式询问")
    parser.add_argument("--batch", default=None,
                        help="批量粒子数，逗号分隔，如 3,4,5")
    parser.add_argument("--energy-cutoff", type=float, default=None,
                        help="多体总激发能 cutoff；省略表示不截断")
    parser.add_argument("--restrict-lz", action="store_true",
                        help="限制到单个 Lz 扇区；默认自动选择最小 |M|")
    parser.add_argument("--target-lz", type=float, default=None,
                        help="手动指定 Lz=M，例如 0 或 0.5；给出后自动启用 Lz 限制")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Multiply the stored interaction (which already includes k_2D)")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")

    # ===== ① 确定粒子数：命令行优先，否则交互式询问 =====
    if args.batch:
        ns = [int(x) for x in args.batch.replace("，", ",").split(",") if x.strip()]
    elif args.n_particles is not None:
        ns = [args.n_particles]
    else:
        ns = ask_particles_interactive(default=3)      # ← 弹出输入对话

    # ===== ② 选择 run（只选一次，所有 n 复用同一组矩阵元）=====
    run_id = args.run_id
    if run_id is None:
        run_id = choose_run_interactive()
    run_dir, meta = resolve_run(run_id)

    # ===== ③ 逐个计算 =====
    if len(ns) > 1:
        print(f"\n批量计算粒子数：{ns}")
        print(f"使用 run：{meta['run_id']}  "
              f"(q={meta['q_str']}, l_max={meta['l_max']}, k={meta['k_2D']})")

    failed = False
    for idx, n in enumerate(ns, 1):
        if len(ns) > 1:
            print("\n" + "=" * 70)
            print(f"[{idx}/{len(ns)}] 开始计算 n_particles = {n}")
            print("=" * 70)
        try:
            enhanced_example_usage(
                run_dir, meta, n_particles=n,
                energy_cutoff=args.energy_cutoff,
                restrict_lz=args.restrict_lz,
                target_lz=args.target_lz,
                num_workers=args.workers,
                interaction_scale=args.scale,
            )
            if len(ns) > 1:
                print(f"✓ n={n} 完成")
        except Exception as e:
            print(f"✗ n={n} 失败：{type(e).__name__}: {e}")
            if len(ns) > 1:
                failed = True
                continue
            raise
    if failed:
        sys.exit(1)
