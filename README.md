# Haldane sphere many-body exact diagonalization (v0.3.0)

Python toolkit for contact-interacting bosons on a Haldane sphere. It computes
two-body matrix elements in the monopole-harmonic basis, constructs the finite
many-body Fock space and sparse Hamiltonian, and calculates low-energy
eigenpairs. Both integer and half-integer nonnegative monopole charges are
supported. This distribution is the general ED toolkit, not a paper-specific
analysis or figure-reproduction package.

## Model and conventions / 模型与量纲

- `q >= 0` is the monopole charge; `2*q` is an integer. Single-particle
  shells have `l=q,q+1,...,l_max` and `m=-l,...,l`.
- Energies are measured in the first Landau-level gap
  `Delta_q = hbar^2*(q+1)/(mass*R^2)`. The one-body energy is
  `epsilon_l/Delta_q = [l(l+1)-q^2]/[2(q+1)]`.
- `--ecut` (or `--energy-cutoff`) is a **total many-body kinetic
  excitation-energy cutoff**, in units of `Delta_q`:
  `sum(n_lm*(epsilon_l-epsilon_q))/Delta_q <= Ecut`. The unshifted kinetic
  energy, including the LLL zero-point contribution, is used in the Hamiltonian.
- `--restrict-lz` defaults to the smallest allowed absolute M (0 or +1/2).
  `--target-lz M` selects a specific sector automatically. Without either flag,
  the Fock space contains all M values. Here `M = L_z/hbar`.
- Matrix elements stored in the pickle already include the calculator input
  `k_2D`. The many-body interaction uses the standard factor 1/2 for ordered
  orbital pairs. The external scan multiplier `s` is applied **once**:
  `H(s)=H0+s*Hint_file`, with effective coupling `k_eff=s*k_2D(file)`.
  With unit-normalized angular orbitals, `k_eff=lambda/(R^2*Delta_q)`.
  If using `bar_lambda=lambda/(4*pi*R^2*Delta_q)` and a unit-coupling matrix
  file, pass `s=4*pi*bar_lambda`, not `bar_lambda`.

完整 SU(2) 多重态在单粒子截断及上述能量截断下得到保留，因此最小绝对值的
M 扇区包含每个总角动量多重态的一个磁量子数分量。固定 M 的态数与简并度不等于
全空间的态数与简并度。ED 对所选有限态空间严格对角化；它不能证明有限截断已经
收敛至无截断体系。

## Installation

Python 3.10+ is recommended. From this directory:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The supplied tests use only small systems and generate their own matrix files
in a temporary directory.

## Quick start

### Step 1: generate matrix elements

```bash
python src/matrix_element_calculator.py -q 1 -l 2 -k 1 -t 1e-10 -w 2 -y
```

Files are written under `data/runs/` with a run ID, parameters and manifest.
Paths are relative to the project, not the current working directory.
The matrix calculator groups ordered orbital pairs by their combined magnetic
quantum number, streams allowed four-tuples and bounds outstanding parallel
tasks. It also accepts `--max-in-flight`.

### Step 2: check the Fock dimension before constructing H

```bash
python src/ed_solver.py --n 2 --ecut 2 --restrict-lz --dry-run
```

The default input is the latest matrix run. Use `--run-id ID` or
`--matrix-path PATH` to choose another trusted matrix file.

### Step 3: run ED or a coupling scan

```bash
python src/ed_solver.py --n 2 --ecut 2 --restrict-lz --values 0.1,0.5,1 --k 4 --workers 2 --angular-momentum
```

The program builds the baseline Hamiltonian pieces once and reuses them at
all requested coupling multipliers. The result directory contains:

- `run.json`: complete scan configuration and input/cache identities.
- `scan.csv`: energy, energy per particle, gap within the returned spectrum,
  near-degenerate eigenpair count, basis dimension and numerical residual.
- `basis.npz`: common Fock basis, ordered orbitals and basis fingerprint.
- `eigenpairs_0000.npz`, etc.: eigenvalues, column eigenvectors, residuals,
  basis ID, input hash and coupling. Use `--no-vectors` to skip basis/vector
  output, retaining the CSV.
- With `--angular-momentum`: L²/hbar², its standard deviation, inferred L
  (NaN if it is not definite), and Lz/hbar for the first returned state.

The cache under `results/ed/matrix_cache/` is keyed by the matrix file's
SHA-256, Fock basis and orbital ordering, truncations, construction tolerance,
chunk size and solver version. Cached sparse files are checked for their
checksums, shape and Hermiticity before use. `--no-cache` bypasses disk cache;
`--rebuild-cache` rebuilds the matching cache. The baseline matrix is still
reused in memory during a scan. The `--drop-tol` applies to the stored
interaction before multiplying by s. Do not change input matrix files while
a calculation is running.

The original single-calculation interface remains available:

```bash
python src/many_body_hamiltonian.py RUN_ID -n 2 --energy-cutoff 2 --restrict-lz --workers 2 --scale 1
```

It reads the run manifest and saves the legacy-style Hamiltonian and eigenpair
files. Prefer `ed_solver.py` for repeated coupling scans and reproducible
numerical residuals.

### Step 4: optional matrix-element batch

```bash
python src/batch_matrix_elements.py --range 1 1 2 --range 3/2 3/2 5/2 --workers 2 --dry-run
python src/batch_matrix_elements.py --range 1 1 2 --workers 2
```

`--range Q START STOP` is inclusive with shell step one and repeatable.
`--k-2d`, `--threshold`, `--chunk-size` and `--workers` configure the jobs.
Default jobs are deliberately small. Completed tasks are skipped only when
the physical parameters and recorded matrix file match; use `--force` to
recalculate. The batch is sequential across runs and parallel within each run.
Do not launch multiple independent writers against the same manifest/status.

## Python modules

| File | Role |
| --- | --- |
| matrix_element_calculator.py | Monopole orbitals, contact-interaction integrals and matrix-file generation |
| many_body_hamiltonian.py | Bosonic Fock basis, two truncations, sparse Hamiltonian construction, legacy ED |
| runio.py | Run paths, metadata, atomic file replacement and manifest lookup |
| batch_matrix_elements.py | Parameter-grid matrix generation and resume |
| ed_solver.py | Generic sparse/dense low-eigenpair solver, scans, cache, residual and vector output |
| angular_momentum.py | Sparse raising operator and total-angular-momentum diagnostics |

## Changes since v0.2.1

- Adopt the updated streaming matrix computation and pruned Fock-space code.
- Add kinetic-excitation and magnetic-quantum-number truncations and preserve
  the unrestricted-basis mode.
- Correct the historical double use of the matrix file's coupling.
  For a unit-coupling matrix file, the correction does not alter the
  interaction normalization used by the previous scripts.
- Cache unscaled Hamiltonian pieces and store input/basis identities.
- Add general angular-momentum diagnostics and eigenpair residual checks.
- Prevent silent loss of matrix-element integration exceptions, report
  numerical integration warnings, and add small numerical regression tests.

See **KNOWN_ISSUES.md** for limitations. Matrix pickle files from the old
calculator use the same dictionary layout, and the legacy manifest format is
retained. However, old many-body Hamiltonians or spectra produced with a
nonunit file coupling must be recalculated; do not reuse old cache files.
Only load pickle files that you trust.

No manuscript, paper-specific scripts or production datasets are included.

License: MIT, copyright holder retained from the existing repository.
