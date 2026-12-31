"""Small, independent numerical regression tests; no production data required."""
from pathlib import Path
from fractions import Fraction
import contextlib
import io
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import runio
import matrix_element_calculator as mec
import many_body_hamiltonian as mbh
from angular_momentum import AngularMomentum
from ed_solver import basis_arrays, file_hash, load_or_build_matrices, solve_lowest


class TestED(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        cls.old_runs=runio.RUNS_DIR
        runio.RUNS_DIR=cls.root/"runs"
        with contextlib.redirect_stdout(io.StringIO()):
            cls.p1=cls.make(1,2,1,1)
            cls.p2=cls.make(1,2,2,2)
            cls.plll=cls.make(1,1,1,1)
            cls.phalf=cls.make(Fraction(3,2),Fraction(3,2),1,1)

    @classmethod
    def tearDownClass(cls):
        runio.RUNS_DIR=cls.old_runs
        cls.temp.cleanup()

    @classmethod
    def make(cls,q,l,k,w):
        directory,meta=mec.main(Fraction(q),l,k,1e-12,50,w)
        return directory/meta["matrix_file"]

    def model(self,path=None,n=2,workers=1,**kwargs):
        return mbh.ManyBodyHamiltonian(n,path or self.p1,num_workers=workers,
                                       output_dir=self.root/"work",**kwargs)

    def setUp(self):
        self.sink=io.StringIO()
        self.redirect=contextlib.redirect_stdout(self.sink)
        self.redirect.__enter__()
        mbh.set_real_scale(1)

    def tearDown(self):
        mbh.set_real_scale(1)
        self.redirect.__exit__(None,None,None)

    def test_q_validation_and_index(self):
        with self.assertRaises(ValueError):
            mec.StateIndexMapper(0.25,1.25)
        mapper=mec.StateIndexMapper(Fraction(3,2),Fraction(5,2))
        self.assertEqual(mapper.total_states(),10)
        for i,state in enumerate(mapper.get_valid_states()):
            self.assertEqual(mapper.get_index(*state),i)
        self.assertIsNone(mapper.get_index(1.5,0))
        self.assertEqual(runio.compute_run_id(Fraction(1),2,1,1e-12),
                         runio.compute_run_id(1.0,2,1,1e-12))

    def test_pair_grouping_against_bruteforce(self):
        orbitals=mec.StateIndexMapper(1,2).get_valid_states()
        grouped=[item for chunk in mec.iter_momentum_conserving_chunks(
            mec.build_pair_groups(orbitals),7) for item in chunk]
        from itertools import product
        expected={indices for indices in product(range(len(orbitals)),repeat=4)
                  if sum(orbitals[i][1] for i in indices[:2])==
                     sum(orbitals[i][1] for i in indices[2:])}
        self.assertEqual(set(grouped),expected)
        self.assertEqual(len(grouped),len(expected))

    def test_matrix_coefficients_serial_parallel_and_scale(self):
        with self.p1.open("rb") as f:
            a=pickle.load(f)["matrix_elements"]
        with self.p2.open("rb") as f:
            b=pickle.load(f)["matrix_elements"]
        self.assertEqual(a.keys(),b.keys())
        np.testing.assert_allclose([b[k] for k in a],[2*a[k] for k in a],rtol=1e-12,atol=1e-12)
        for key,val in a.items():
            i,j,k,l=key
            self.assertAlmostEqual(val,a[k,l,i,j],places=11)
            self.assertAlmostEqual(val,a[j,i,k,l],places=11)

    def test_fock_cutoff_and_projected_hamiltonian(self):
        full=self.model()
        cut=self.model(restrict_lz=True,energy_cutoff=2)
        expected={x for x in full.fock_space.basis_states
                  if cut.fock_space.get_state_two_M(x)==0
                  and cut.fock_space.get_state_excitation_energy(x)<=2+1e-12}
        self.assertEqual(full.fock_space.get_basis_size(),36)
        self.assertEqual(cut.fock_space.get_basis_size(),8)
        self.assertEqual(expected,set(cut.fock_space.basis_states))
        ids=[full.fock_space.get_state_index(x) for x in cut.fock_space.basis_states]
        a=full.build_full_hamiltonian()[ids,:][:,ids].toarray()
        b=cut.build_full_hamiltonian().toarray()
        np.testing.assert_allclose(a,b,atol=1e-12)

    def test_linear_coupling_and_workers(self):
        args=dict(restrict_lz=True,energy_cutoff=2)
        a=self.model(**args)
        b=self.model(path=self.p2,workers=2,**args)
        c=self.model(workers=2,**args)
        ha=a.build_interaction_hamiltonian().toarray()
        hb=b.build_interaction_hamiltonian().toarray()
        hc=c.build_interaction_hamiltonian().toarray()
        np.testing.assert_allclose(hb,2*ha,atol=1e-12)
        np.testing.assert_allclose(hc,ha,atol=1e-12)
        mbh.set_real_scale(0.3)
        h=a.build_full_hamiltonian().toarray()
        np.testing.assert_allclose(h,a.H0.toarray()+0.3*ha,atol=1e-12)
        mbh.set_real_scale(0.)
        np.testing.assert_allclose(a.build_full_hamiltonian().toarray(),a.H0.toarray(),atol=1e-12)

    def test_analytic_pair_n2(self):
        mb=self.model(path=self.plll,restrict_lz=True,energy_cutoff=0)
        H=mb.build_full_hamiltonian()
        ev,vec,res=solve_lowest(H,k=2)
        np.testing.assert_allclose(ev,[0.5,0.5+9/(20*np.pi)],atol=1e-11)
        self.assertLess(max(res),1e-12)
        op=AngularMomentum(mb)
        self.assertAlmostEqual(op.diagnose(vec[:,0])["L2"],0.,places=10)
        self.assertAlmostEqual(op.diagnose(vec[:,1])["L2"],6.,places=10)

    def test_half_integer_sector(self):
        mb=self.model(path=self.phalf,n=3,restrict_lz=True,energy_cutoff=0)
        self.assertEqual(mb.target_lz,0.5)
        ev,vec,res=solve_lowest(mb.build_full_hamiltonian(),k=3)
        self.assertLess(max(res),1e-11)
        op=AngularMomentum(mb)
        for i in range(len(ev)):
            self.assertTrue(np.isfinite(op.diagnose(vec[:,i])["L"]))
        with self.assertRaises(ValueError):
            self.model(path=self.phalf,n=3,target_lz=0)

    def test_unrestricted_angular_momentum(self):
        mb=self.model(path=self.plll,n=1)
        op=AngularMomentum(mb)
        psi=np.ones(mb.fock_space.get_basis_size())/np.sqrt(mb.fock_space.get_basis_size())
        self.assertAlmostEqual(op.diagnose(psi)["L2"],2.,places=12)
        self.assertAlmostEqual(op.diagnose(psi)["L"],1.,places=12)

    def test_cache_identity_reuse_and_corruption(self):
        mb=self.model(restrict_lz=True,energy_cutoff=2,interaction_scale=1)
        _,_,bid=basis_arrays(mb)
        source=file_hash(self.p1)
        cache=self.root/"cache"
        h0,hi,key=load_or_build_matrices(mb,source,bid,cache)
        with patch.object(mb,"build_interaction_hamiltonian",side_effect=AssertionError("cache miss")):
            a,b,key2=load_or_build_matrices(mb,source,bid,cache)
        self.assertEqual(key,key2)
        np.testing.assert_array_equal(a.toarray(),h0.toarray())
        np.testing.assert_array_equal(b.toarray(),hi.toarray())
        (cache/key/"Hint_file.npz").write_bytes(b"bad")
        with self.assertRaises(RuntimeError):
            load_or_build_matrices(mb,source,bid,cache)
        _,_,key3=load_or_build_matrices(mb,source,bid,cache,rebuild=True)
        self.assertEqual(key,key3)
        smaller=self.model(restrict_lz=True,energy_cutoff=0,interaction_scale=1)
        _,_,other=basis_arrays(smaller)
        _,_,otherkey=load_or_build_matrices(smaller,source,other,cache)
        self.assertNotEqual(key,otherkey)

    def test_sparse_solver(self):
        mb=self.model(restrict_lz=True,energy_cutoff=2)
        H=mb.build_full_hamiltonian()
        ev,vec,res=solve_lowest(H,k=2,dense_limit=1)
        np.testing.assert_allclose(ev,np.linalg.eigvalsh(H.toarray())[:2],atol=1e-10)
        self.assertLess(max(res),1e-10)


if __name__=="__main__":
    unittest.main()
