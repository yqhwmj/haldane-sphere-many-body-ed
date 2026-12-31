# Verification of the prepared v0.3.0 update

These tests were run on the packaged Python source, with small systems under
Linux (NumPy 2.3.5, SciPy 1.17.0, SymPy 1.14.0). They did not use manuscript
data or re-run large production calculations.

## Automated regression: 10 passed

Command: `python -m unittest discover -s tests -v`

| Test | Result |
| --- | --- |
| Valid q and orbital index mapping; stable run-ID convention | PASS |
| Pair grouping vs. exhaustive four-index enumeration | PASS |
| Serial/parallel matrix coefficients and k2D proportionality | PASS |
| Fock pruning vs. exhaustive filtering and projected full Hamiltonian | PASS |
| Linear coupling, serial/parallel Hamiltonian, rescale/zero coupling | PASS |
| Analytic q=1, N=2 LLL pair energies and L² | PASS |
| Half-integer q=3/2, N=3 minimal M and L² | PASS |
| Unrestricted-basis angular momentum | PASS |
| Cache reuse, corrupted-cache rejection, rebuild and cutoff distinction | PASS |
| Sparse eigensolver vs. dense spectrum | PASS |

## Independent command-line smoke test

- Batch q=1, lmax=1: one successful job, zero failures.
- Repeat the batch: one previously verified job skipped.
- Generic ED scan, N=2, lmax=1, Ecut=0, M=0: all three energies and angular
  momenta match their analytic values.
- Repeat the scan: cached Hamiltonian pieces loaded successfully.

| External multiplier s | E0/Delta_q | gap/Delta_q | L²/hbar² (ground) |
| --- | --- | --- | --- |
| 0.25 | 0.5 | 0.0358098621956765 | 6.78e-32 |
| 0.5 | 0.5 | 0.071619724391353 | 6.78e-32 |
| 1 | 0.5 | 0.14323944878270578 | 6.78e-32 |

## Direct comparison to uploaded pre-update many-body source

Using the same unit-coupling matrix data and parameters N=6, q=1,
lmax=2, Ecut=2, M=0:

- Both basis dimensions: 46; identical Fock ordering.
- Maximum absolute entry difference in H0 and Hint: exactly zero.
- Using H=H0+4*pi*bar_lambda*Hint, dense ground energies:

| bar_lambda | Pre-update E0 | Updated E0 | Absolute difference |
| --- | --- | --- | --- |
| 0.051 | 2.2014216014002006 | 2.2014216014002006 | 0 |
| 0.151 | 3.4653511119046856 | 3.4653511119046856 | 0 |

The k_2D=2 matrix now yields twice the k_2D=1 interaction matrix (not four
times), as checked by the automated tests. Nonunit old many-body results
should be recalculated.

Quadrature emitted a roundoff warning in small-shell matrix generation; it
is intentionally visible rather than suppressed. All the above numerical
comparisons passed. This report is not a certification of high-l integration
accuracy, large-N performance or cutoff convergence for a physical study.
