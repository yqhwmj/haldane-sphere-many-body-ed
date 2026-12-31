# Numerical caveats and limitations

- The interaction constructor still scans Fock states for each allowed
  two-body matrix element. This remains the major time bottleneck for large
  spaces. Parallel execution and Fock pruning help, but the present release
  does not implement the proposed occupation-index transition algorithm.
- The interaction dictionary, Fock states, sparse matrices and some parallel
  task metadata are kept in RAM. Large cutoffs may require substantial memory
  and temporary disk space. Start with `--dry-run` and convergence tests.
- The monopole-harmonic integration uses the user's existing derivative and
  numerical quadrature formula. Roundoff/integration warnings can occur; the
  tests pass at small q and l but do not establish accuracy at large l.
  Study convergence with the matrix-element threshold, drop tolerance,
  single-particle shell cutoff and total excitation-energy cutoff.
- A global L² expectation alone is not enough to certify a definite angular
  momentum in a degenerate space. The angular-momentum module also evaluates
  the standard deviation of L². It does not rotate energy-degenerate
  eigenspaces to simultaneous L² eigenstates.
- An energy gap reported by a partial Lanczos spectrum is the separation to
  the first returned energy above the numerical ground-state cluster.
  It is not a certified degeneracy count of the full Hilbert space.
  Increase `--k` and compare sectors if appropriate.
- The default solver is for real contact-interaction matrix elements and
  nonnegative integer/half-integer q; negative q and complex-interaction
  extensions are not covered.
- Numerical validation was performed on small systems under Linux. Large
  production ED runs and Windows multiprocessing were not re-run here.
- Cache and run manifest files are intended for a single writer per
  output directory. Atomic replacement protects individual files but is
  not a multi-file transaction or a distributed lock.
- Old matrix-element pickle files are supported when trusted and produced
  using their recorded coupling. Old many-body matrices made with
  `k_2D != 1` need recalculation after the scaling fix.
