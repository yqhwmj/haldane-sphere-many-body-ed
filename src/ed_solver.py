"""Generic sparse ED and coupling scans; no paper-specific reference state.

The matrix file already contains its k_2D. The scan variable s multiplies the
stored interaction, so H(s)=H0+s*Hint_file and k_eff=s*k_2D(file).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from angular_momentum import AngularMomentum
from many_body_hamiltonian import ManyBodyHamiltonian
from runio import RESULTS_DIR, atomic_json, atomic_write, resolve_run

VERSION = "0.3.0"
CACHE_SCHEMA = 1


def file_hash(path):
    digest = hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda: f.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def key_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def basis_arrays(mb):
    basis = np.asarray(mb.fock_space.basis_states,dtype="<i8",order="C")
    orbitals = np.asarray(mb.single_particle_states,dtype="<f8",order="C")
    digest = hashlib.sha256()
    for array in (basis,orbitals):
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(memoryview(array).cast("B"))
    return basis,orbitals,digest.hexdigest()


def atomic_npz(path, **arrays):
    atomic_write(path,lambda f: np.savez_compressed(f,**arrays),binary=True)


def validate_matrix(mat, shape, tol=1e-10):
    mat = mat.tocsr()
    if mat.shape != shape or not np.all(np.isfinite(mat.data)):
        raise ValueError("Invalid Hamiltonian shape or non-finite entry")
    err = mat-mat.getH()
    error = float(np.max(np.abs(err.data))) if err.nnz else 0.
    scale = max(1.,float(np.max(np.abs(mat.data))) if mat.nnz else 0.)
    if error > tol*scale:
        raise ValueError(f"Hamiltonian is not Hermitian: {error:.4g}")
    return mat


def load_or_build_matrices(mb, source_sha, basis_id, cache_dir,
                           chunk_size=100, drop_tol=1e-12,
                           no_cache=False, rebuild=False):
    """Cache unscaled Hamiltonian pieces, keyed by source, basis and algorithm."""
    config = {"schema":CACHE_SCHEMA,"version":VERSION,"matrix_sha256":source_sha,
              "basis_sha256":basis_id,"N":mb.n_particles,
              "q":float(mb.matrix_data["parameters"]["q"]),
              "lmax":float(mb.matrix_data["parameters"]["l_max"]),
              "Ecut":mb.energy_cutoff,"M":mb.target_lz,"drop_tol":float(drop_tol),
              "chunk_size":int(chunk_size)}
    key = key_hash(config)
    folder = Path(cache_dir)/key
    h0_path, hi_path, info_path = (folder/"H0.npz",folder/"Hint_file.npz",folder/"cache.json")
    shape = (mb.fock_space.get_basis_size(),)*2
    if not no_cache and not rebuild and info_path.is_file():
        with info_path.open(encoding="utf-8") as f:
            info=json.load(f)
        if (info.get("config") != config
                or any(not p.is_file() or file_hash(p)!=info.get(p.name)
                       for p in (h0_path,hi_path))):
            raise RuntimeError("Invalid or incomplete cache. Use --rebuild-cache.")
        h0,hi=(validate_matrix(sparse.load_npz(p),shape) for p in (h0_path,hi_path))
        print(f"Cache hit: {folder}")
        return h0,hi,key

    print("Building H0 and stored-interaction matrix once...")
    if mb.requested_interaction_scale() != 1.0:
        raise ValueError("Cached Hamiltonian construction requires instance scale=1")
    h0=validate_matrix(mb.build_non_interacting_hamiltonian(),shape)
    hi=validate_matrix(mb.build_interaction_hamiltonian(chunk_size,drop_tol),shape)
    if not no_cache:
        folder.mkdir(parents=True,exist_ok=True)
        for path,mat in ((h0_path,h0),(hi_path,hi)):
            atomic_write(path,lambda f: sparse.save_npz(f,mat),binary=True)
        atomic_json(info_path,{"config":config,h0_path.name:file_hash(h0_path),
                               hi_path.name:file_hash(hi_path)})
        print(f"Cache saved: {folder}")
    return h0,hi,key


def solve_lowest(H, k=4, tol=1e-11, maxiter=None, seed=0, dense_limit=256):
    """Return sorted lowest eigenpairs plus residuals and spectral diagnostics."""
    dim=H.shape[0]
    if k<1 or dense_limit<1 or not np.isfinite(tol) or tol<=0 or dim<1:
        raise ValueError("Invalid eigensolver settings")
    H=validate_matrix(H,(dim,dim))
    count=min(k,dim)
    if dim<=dense_limit:
        eigenvalues,vectors=linalg.eigh(H.toarray(),subset_by_index=(0,count-1))
    else:
        if count>=dim:
            raise ValueError("Full dense spectrum exceeds --dense-limit; reduce --k")
        rng=np.random.default_rng(seed)
        try:
            eigenvalues,vectors=spla.eigsh(H,k=count,which="SA",v0=rng.standard_normal(dim),
                                           tol=tol,maxiter=maxiter)
        except spla.ArpackNoConvergence as exc:
            raise RuntimeError(f"ARPACK failed: returned {len(exc.eigenvalues)} eigenvalues") from exc
        order=np.argsort(eigenvalues)
        eigenvalues,vectors=eigenvalues[order],vectors[:,order]
    residuals=np.linalg.norm(H@vectors-vectors*eigenvalues,axis=0)
    # Relative backward-error scale uses the absolute row-sum bound on ||H||.
    scale=max(1.,float(np.max(np.asarray(abs(H).sum(axis=1)))))
    if not np.all(np.isfinite(residuals)) or np.max(residuals)>max(1e-10,20*tol)*scale:
        raise RuntimeError(f"Eigenpair residual check failed: {np.max(residuals):.4g}")
    return eigenvalues,vectors,residuals


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    inp=p.add_mutually_exclusive_group()
    inp.add_argument("--run-id",help="Saved matrix run ID (default: latest)")
    inp.add_argument("--matrix-path",type=Path,help="Trusted matrix_elements.pkl file")
    p.add_argument("--n","--n-particles",type=int,required=True)
    p.add_argument("--ecut","--energy-cutoff",type=float)
    p.add_argument("--restrict-lz",action="store_true")
    p.add_argument("--target-lz",type=float)
    p.add_argument("--values","--scales",default="1",help="Comma-separated multipliers of the stored interaction")
    p.add_argument("--k",type=int,default=4,help="Number of lowest eigenpairs")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--chunk-size",type=int,default=100)
    p.add_argument("--drop-tol",type=float,default=1e-12)
    p.add_argument("--eig-tol",type=float,default=1e-11)
    p.add_argument("--degeneracy-tol",type=float,default=1e-9)
    p.add_argument("--maxiter",type=int)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--dense-limit",type=int,default=256)
    p.add_argument("--angular-momentum",action="store_true",help="Evaluate ground-vector L² and its standard deviation")
    p.add_argument("--output-dir",type=Path,default=RESULTS_DIR/"ed")
    p.add_argument("--no-cache",action="store_true")
    p.add_argument("--rebuild-cache",action="store_true")
    p.add_argument("--no-vectors",action="store_true")
    p.add_argument("--dry-run",action="store_true",help="Build Fock basis only")
    a=p.parse_args(argv)
    if min(a.n,a.k,a.workers,a.chunk_size,a.dense_limit)<1 or a.seed<0 or (a.maxiter is not None and a.maxiter<1):
        p.error("N, k, workers, chunk size, dense limit and maxiter must be positive; seed >= 0")
    if not all(np.isfinite(x) for x in (a.drop_tol,a.eig_tol,a.degeneracy_tol)) or min(a.drop_tol,a.degeneracy_tol)<0 or a.eig_tol<=0:
        p.error("Invalid numerical tolerances")
    if a.no_cache and a.rebuild_cache:
        p.error("--no-cache and --rebuild-cache are mutually exclusive")
    try:
        a.scales=list(dict.fromkeys(float(x.strip()) for x in a.values.split(",")))
    except ValueError:
        p.error("--values must be comma-separated numbers")
    if not a.scales or not all(np.isfinite(a.scales)):
        p.error("At least one finite interaction multiplier is required")
    return a


def main(argv=None):
    a=parse_args(argv)
    if a.matrix_path:
        source=a.matrix_path.resolve()
    else:
        directory,meta=resolve_run(a.run_id)
        source=directory/meta["matrix_file"]
    source_sha=file_hash(source)
    mb=ManyBodyHamiltonian(a.n,source,num_workers=a.workers,energy_cutoff=a.ecut,
                           restrict_lz=a.restrict_lz,target_lz=a.target_lz,
                           interaction_scale=1.0,output_dir=a.output_dir/"work")
    if file_hash(source)!=source_sha:
        raise RuntimeError("Matrix source changed while loading")
    print(f"Source: {source}; dimension={mb.fock_space.get_basis_size()}")
    if a.dry_run:
        print("Dry run: no Hamiltonian built or diagonalized.")
        return
    basis,orbitals,bid=basis_arrays(mb)
    h0,hi,cache_key=load_or_build_matrices(mb,source_sha,bid,a.output_dir/"matrix_cache",
                                          a.chunk_size,a.drop_tol,a.no_cache,a.rebuild_cache)
    rawk=float(mb.matrix_data["parameters"]["k_2D"])
    config={"version":VERSION,"cache_key":cache_key,"basis_sha256":bid,"matrix_sha256":source_sha,
            "matrix_k_2D":rawk,"N":a.n,"q":float(mb.matrix_data["parameters"]["q"]),
            "lmax":float(mb.matrix_data["parameters"]["l_max"]),"Ecut":a.ecut,"M":mb.target_lz,
            "scales":a.scales,"k":a.k,"eig_tol":a.eig_tol,"degeneracy_tol":a.degeneracy_tol,
            "seed":a.seed,"maxiter":a.maxiter,"dense_limit":a.dense_limit,
            "angular_momentum":a.angular_momentum,"save_vectors":not a.no_vectors}
    out=a.output_dir/f"N{a.n}_{key_hash(config)[:20]}"
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/"run.json",config)
    if not a.no_vectors:
        atomic_npz(out/"basis.npz",fock_basis=basis,single_particle_states=orbitals,
                   basis_id=bid,matrix_sha256=source_sha)
    angular=AngularMomentum(mb) if a.angular_momentum else None
    rows=[]
    for i,s in enumerate(a.scales):
        H=(h0+s*hi).tocsr()
        ev,vec,res=solve_lowest(H,a.k,a.eig_tol,a.maxiter,a.seed,a.dense_limit)
        deg=int(np.count_nonzero(np.abs(ev-ev[0])<=a.degeneracy_tol))
        gap=float(ev[deg]-ev[0]) if deg<len(ev) else float("nan")
        row={"scale":s,"effective_k_2D":rawk*s,"E0":float(ev[0]),"E0_per_particle":float(ev[0])/a.n,
             "gap_in_returned_spectrum":gap,"near_degenerate_returned":deg,
             "gap_found":bool(deg<len(ev)),"spectrum_complete":bool(len(ev)==H.shape[0]),
             "basis_size":H.shape[0],"eigenpair_count":len(ev),"max_residual":float(np.max(res))}
        if angular is not None:
            row.update(angular.diagnose(vec[:,0]))
        if not a.no_vectors:
            atomic_npz(out/f"eigenpairs_{i:04d}.npz",eigenvalues=ev,eigenvectors=vec,residuals=res,
                       basis_id=bid,matrix_sha256=source_sha,scale=s,effective_k_2D=rawk*s)
        rows.append(row)
        print(row)
        def write_rows(f):
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        atomic_write(out/"scan.csv",write_rows)
    print(f"Results: {out}")
    return out


if __name__=="__main__":
    main()
