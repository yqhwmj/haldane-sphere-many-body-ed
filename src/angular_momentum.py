"""Total angular momentum for bosons in a (possibly truncated) Fock basis.

All angular-momentum operators here are dimensionless, in units of hbar.
The basis must contain complete single-particle l shells. A cutoff on total
kinetic excitation energy preserves l shells and hence rotational symmetry.
"""
import math
import numpy as np
from scipy import sparse


def make_lplus_matrix(mb):
    """Map the input Fock basis into all reached configurations under L_+/hbar.

    For a fixed-M input this is a rectangular M -> M+1 map, not a projection
    of L_+ back onto the original M sector. Unrestricted Fock bases also work.
    """
    orbitals = mb.single_particle_states
    labels = [(round(2*float(l)), round(2*float(m))) for l, m in orbitals]
    lookup = {key: i for i, key in enumerate(labels)}
    if len(lookup) != len(labels):
        raise ValueError("Duplicate orbital labels")
    for two_l in {l for l, _ in labels}:
        if any((two_l, m) not in lookup for m in range(-two_l, two_l+1, 2)):
            raise ValueError("Total angular momentum requires complete l shells")
    transitions = []
    for i, (l, m) in enumerate(orbitals):
        j = lookup.get((round(2*l), round(2*m)+2))
        if j is not None:
            transitions.append((i, j, math.sqrt((l-m)*(l+m+1))))
    index = {}
    rows, cols, values = [], [], []
    basis = mb.fock_space.basis_states
    for col, occ in enumerate(basis):
        for i, j, factor in transitions:
            if not occ[i]:
                continue
            target = list(occ)
            target[i] -= 1
            target[j] += 1
            row = index.setdefault(tuple(target), len(index))
            rows.append(row)
            cols.append(col)
            values.append(factor*math.sqrt(occ[i]*(occ[j]+1)))
    return sparse.coo_matrix((values,(rows,cols)), shape=(len(index),len(basis)),
                             dtype=float).tocsr()


class AngularMomentum:
    """Reuse the sparse raising map for several eigenvectors/couplings."""
    def __init__(self, mb):
        self.lplus = make_lplus_matrix(mb)
        if mb.target_lz is None:
            self.m = np.fromiter(
                (mb.fock_space.get_state_two_M(occ)/2 for occ in mb.fock_space.basis_states),
                dtype=float, count=mb.fock_space.get_basis_size())
        else:
            self.m = np.full(mb.fock_space.get_basis_size(), mb.target_lz)
        self.diag = self.m*(self.m+1)

    def apply_l2(self, psi):
        return self.lplus.getH() @ (self.lplus @ psi) + self.diag*psi

    def diagnose(self, psi, tol=1e-7):
        """Return <L²>/hbar², its standard deviation, and L if definite.

        An energy-degenerate eigenvector can be a superposition of different
        L sectors; a near-integer expectation alone is not sufficient.
        """
        psi = np.asarray(psi)
        norm = np.linalg.norm(psi)
        if psi.shape != self.m.shape or not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid state vector")
        psi = psi/norm
        l2psi = self.apply_l2(psi)
        l2 = float(np.vdot(psi,l2psi).real)
        spread = float(np.linalg.norm(l2psi-l2*psi))
        estimate = (math.sqrt(max(0.,1+4*l2))-1)/2
        candidate = round(2*estimate)/2
        definite = (abs(l2-candidate*(candidate+1)) <= tol*max(1.,abs(l2))
                    and spread <= tol*max(1.,abs(l2)))
        return {"L2": l2, "L2_std": spread,
                "L": candidate if definite else float("nan"),
                "Lz": float(np.vdot(psi,self.m*psi).real)}
