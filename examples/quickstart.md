# Quick start with a tiny N=2 system

Run these commands from the project root, in order:

```bash
python src/matrix_element_calculator.py -q 1 -l 1 -k 1 -w 1 -y
python src/ed_solver.py --n 2 --ecut 0 --restrict-lz --values 0.25,0.5,1 --k 2 --angular-momentum
```

The N=2 LLL singlet in the M=0 sector has energy 0.5 in units of Delta_q,
and the J=2 eigenstate has energy 0.5 + s*9/(20*pi). The L² values are
0 and 6. These are simple analytic checks, not paper-specific data.

Reexecute the ED command to see the cache hit. For production calculations
specify an explicit matrix run ID and inspect the Fock dimension with
`--dry-run` before building the sparse matrix.
