
import hashlib
import hmac
import numpy as np

from regev import N, M, Q, HALF, THRESH, centered

K_BITS = 32


def _bits_to_bytes(bits):
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


def H_r(sigma, m=M):
    """r = H(σ) ∈ {0,1}^m через SHAKE-128."""
    digest = hashlib.shake_128(b"FO-r|" + _bits_to_bytes(sigma)).digest((m + 7) // 8)
    return np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:m].astype(np.int64)


def ct_bytes(ct):
    u, v = ct
    return np.asarray(u, dtype="<u2").tobytes() + np.asarray(v, dtype="<u2").tobytes()


def KDF(seed_bytes, ct):
    return hashlib.sha3_256(b"FO-K|" + seed_bytes + ct_bytes(ct)).digest()


def keygen(eta, rng, k=K_BITS):
    A = rng.integers(0, Q, size=(M, N), dtype=np.int64)
    S = rng.integers(0, Q, size=(N, k), dtype=np.int64)
    E = rng.integers(-eta, eta + 1, size=(M, k), dtype=np.int64)
    B = (A @ S + E) % Q
    z = rng.bytes(32)
    pk = (A, B)
    sk = (S, z, pk)
    return pk, sk


def _enc_deterministic(pk, sigma):
    A, B = pk
    r = H_r(sigma)
    u = (A.T @ r) % Q
    v = (B.T @ r + HALF * np.asarray(sigma, dtype=np.int64)) % Q
    return u, v


def encaps(pk, rng, k=K_BITS):
    sigma = rng.integers(0, 2, size=k, dtype=np.int64)
    ct = _enc_deterministic(pk, sigma)
    return ct, KDF(_bits_to_bytes(sigma), ct)


def decode(sk, ct):
    S, _, _ = sk
    u, v = ct
    d = centered(np.asarray(v, dtype=np.int64) - S.T @ np.asarray(u, dtype=np.int64))
    return (np.abs(d) > THRESH).astype(np.int64)


def decaps(sk, ct, return_flag=False):
    S, z, pk = sk
    sigma_hat = decode(sk, ct)
    u2, v2 = _enc_deterministic(pk, sigma_hat)
    ok = hmac.compare_digest(ct_bytes((u2, v2)), ct_bytes(ct))
    key = KDF(_bits_to_bytes(sigma_hat), ct) if ok else KDF(z, ct)
    return (key, ok) if return_flag else key


def attack_on_fo(sk, i, eta_bound=12):
    S, _, pk = sk
    A, B = pk
    log = []
    for d0 in range(1, 129):
        ct = (A[i].copy(), (B[i] + d0) % Q)
        _, ok = decaps(sk, ct, return_flag=True)
        log.append((d0, ok))
    return log
