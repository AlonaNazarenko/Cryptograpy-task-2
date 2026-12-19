import unittest
import numpy as np

import regev
import fo


class TestRegevScheme(unittest.TestCase):
    def test_correctness_small_noise(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            pk, sk, _ = regev.keygen(eta=2, rng=rng)
            for mu in (0, 1):
                for _ in range(20):
                    self.assertEqual(regev.decrypt(sk, regev.encrypt(pk, mu, rng)), mu)

    def test_centered_range(self):
        x = np.arange(-600, 600)
        c = regev.centered(x)
        self.assertTrue(np.all((c >= -128) & (c <= 128)))
        self.assertTrue(np.all((c - x) % regev.Q == 0))

    def test_boundary_asymmetry(self):
        for val, expect in [(-64, 0), (-63, 1), (64, 1), (65, 0)]:
            d = regev.centered(val + 128)
            got = 0 if abs(int(d)) <= 64 else 1
            self.assertEqual(got, expect, msg=f"e^T r = {val}")

    def test_theory_matches_bound(self):
        for eta in (2, 4):
            p0, _ = regev.theoretical_failure_rate(eta)
            self.assertEqual(p0, 0.0)
        _, p1 = regev.theoretical_failure_rate(4)
        self.assertGreater(p1, 0.0)
    
    def test_theory_wraparound(self):
        p0, p1 = regev.theoretical_failure_rate(100)
        self.assertAlmostEqual(p0, 0.5, delta=0.01)
        self.assertAlmostEqual(p1, 0.5, delta=0.01)


class TestGaussModP(unittest.TestCase):
    def test_solve(self):
        rng = np.random.default_rng(2)
        for _ in range(100):
            A = rng.integers(0, regev.Q, size=(16, 8))
            x = rng.integers(0, regev.Q, size=8)
            y = (A @ x) % regev.Q
            self.assertTrue(np.array_equal(regev.solve_mod_p(A, y), x))

    def test_inconsistent(self):
        A = np.array([[1, 0], [0, 1], [1, 1]])
        self.assertIsNone(regev.solve_mod_p(A, np.array([1, 1, 5])))

    
    def test_matches_sympy(self):
        from sympy import Matrix
        rng = np.random.default_rng(5)
        for _ in range(50):
            pk, s, e = regev.keygen(eta=5, rng=rng)
            A, b = pk
            y = (b - e) % regev.Q
            A8 = Matrix(A[:8].tolist())
            if A8.det() % regev.Q == 0:
                continue
            x_sympy = (A8.inv_mod(regev.Q) * Matrix(y[:8].tolist())).applyfunc(
                lambda t: t % regev.Q)
            self.assertEqual([int(t) for t in x_sympy], regev.solve_mod_p(A, y).tolist())


class TestDecryptionFailureAttack(unittest.TestCase):
    def test_attack_recovers_e_and_s_on_50_keys(self):
        rng = np.random.default_rng(3)
        for _ in range(60):
            pk, sk, e = regev.keygen(eta=5, rng=rng)
            oracle = regev.DecryptionOracle(sk)
            e_hat, s_hat = regev.decryption_failure_attack(pk, oracle)
            self.assertTrue(np.array_equal(e_hat, e))
            self.assertTrue(np.array_equal(s_hat, sk))
            self.assertEqual(oracle.queries, regev.M * 7)


class TestFujisakiOkamoto(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.pk, self.sk = fo.keygen(eta=5, rng=self.rng)

    def test_honest_roundtrip(self):
        for _ in range(200):
            ct, K = fo.encaps(self.pk, self.rng)
            K2, ok = fo.decaps(self.sk, ct, return_flag=True)
            self.assertTrue(ok)
            self.assertEqual(K, K2)

    def test_attack_ciphertexts_rejected(self):
        A, B = self.pk
        for i in range(regev.M):
            for d0 in range(1, 129):
                ct = (A[i].copy(), (B[i] + d0) % regev.Q)
                _, ok = fo.decaps(self.sk, ct, return_flag=True)
                self.assertFalse(ok, msg=f"i={i}, δ={d0}")

    def test_random_delta_rejected(self):
        A, B = self.pk
        for _ in range(500):
            i = int(self.rng.integers(regev.M))
            delta = self.rng.integers(-128, 129, size=fo.K_BITS)
            if not delta.any():
                delta[0] = 1
            _, ok = fo.decaps(self.sk, (A[i].copy(), (B[i] + delta) % regev.Q), return_flag=True)
            self.assertFalse(ok)

    def test_tampered_honest_ct_rejected_with_implicit_key(self):
        ct, K = fo.encaps(self.pk, self.rng)
        u, v = ct
        v2 = v.copy()
        v2[0] = (v2[0] + 1) % regev.Q
        K_bad, ok = fo.decaps(self.sk, (u, v2), return_flag=True)
        self.assertFalse(ok)
        self.assertNotEqual(K_bad, K)
        self.assertEqual(len(K_bad), 32)   

    def test_binary_search_gets_no_signal(self):
        trace = fo.attack_on_fo(self.sk, i=3)
        self.assertEqual(sum(ok for _, ok in trace), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
