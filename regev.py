import numpy as np

N, M, Q = 8, 16, 257
HALF = 128         
THRESH = 64         


def centered(x, q=Q):
    x = np.asarray(x) % q
    return np.where(x > q // 2, x - q, x)


def keygen(eta, rng, n=N, m=M, q=Q):
    A = rng.integers(0, q, size=(m, n), dtype=np.int64)
    s = rng.integers(0, q, size=n, dtype=np.int64)
    e = rng.integers(-eta, eta + 1, size=m, dtype=np.int64)
    b = (A @ s + e) % q
    pk = (A, b)
    sk = s
    return pk, sk, e          # e повертаємо лише для перевірки атаки


def encrypt(pk, mu, rng, r=None, q=Q):
    A, b = pk
    if r is None:
        r = rng.integers(0, 2, size=A.shape[0], dtype=np.int64)
    u = (A.T @ r) % q
    v = (int(b @ r) + HALF * int(mu)) % q
    return u, v


def decrypt(sk, ct, q=Q):
    u, v = ct
    d = int(centered(v - int(sk @ u), q))
    return 0 if abs(d) <= THRESH else 1



def measure_failure_rate(eta, n_keys, n_enc, rng):
    fails = {0: 0, 1: 0}    
    totals = {0: 0, 1: 0}   

    for _ in range(n_keys):
        pk, sk, _ = keygen(eta, rng)            

        for _ in range(n_enc):
            mu = int(rng.integers(0, 2))        
            ct = encrypt(pk, mu, rng)         
            mu_dec = decrypt(sk, ct)           

            if mu_dec != mu:                    
                fails[mu] += 1
            totals[mu] += 1

    return fails[0] / totals[0], fails[1] / totals[1]


def theoretical_failure_rate(eta, m=M):
    k = 2 * eta + 1
    single = np.full(k, 1.0 / (2 * k))
    single[eta] += 0.5                      
    dist = np.array([1.0])
    for _ in range(m):
        dist = np.convolve(dist, single)
    offset = m * eta                        
    vals = np.arange(len(dist)) - offset
    p0 = dist[np.abs(centered(vals)) > THRESH].sum()           
    p1 = dist[np.abs(centered(vals + HALF)) <= THRESH].sum()   
    return p0, p1


class DecryptionOracle:
    def __init__(self, sk):
        self.sk = sk
        self.queries = 0

    def __call__(self, ct):
        self.queries += 1
        return decrypt(self.sk, ct)


def recover_error_coordinate(oracle, a_i, b_i):
    lo, hi = 1, 128
    while lo < hi:
        mid = (lo + hi) // 2
        if oracle((a_i, (int(b_i) + mid) % Q)) == 1:
            hi = mid
        else:
            lo = mid + 1
    return 65 - lo


def solve_mod_p(A, y, p=Q):
    A = np.array(A, dtype=np.int64) % p
    y = np.array(y, dtype=np.int64) % p
    m, n = A.shape
    Mx = np.concatenate([A, y.reshape(-1, 1)], axis=1)
    row = 0
    pivots = []
    for col in range(n):
        piv = next((r for r in range(row, m) if Mx[r, col] != 0), None)
        if piv is None:
            continue
        Mx[[row, piv]] = Mx[[piv, row]]
        inv = pow(int(Mx[row, col]), p - 2, p)         
        Mx[row] = (Mx[row] * inv) % p
        for r in range(m):
            if r != row and Mx[r, col] != 0:
                Mx[r] = (Mx[r] - Mx[r, col] * Mx[row]) % p
        pivots.append(col)
        row += 1
        if row == m:
            break
    if len(pivots) < n:
        return None                                     
    if np.any(Mx[row:, n] != 0):
        return None                                      
    x = np.zeros(n, dtype=np.int64)
    for r, c in enumerate(pivots):
        x[c] = Mx[r, n]
    return x


def decryption_failure_attack(pk, oracle):
    A, b = pk
    e_hat = np.array([recover_error_coordinate(oracle, A[i], b[i])
                      for i in range(A.shape[0])], dtype=np.int64)
    s_hat = solve_mod_p(A, (b - e_hat) % Q)
    return e_hat, s_hat
