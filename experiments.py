import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import regev
import fo

SEED = 2026
OUT = "results"
os.makedirs(OUT, exist_ok=True)
log_lines = []


def log(s=""):
    print(s)
    log_lines.append(s)


def part_b_noise():
    log("(б) Частота помилок розшифрування залежно від η ")
    log(f"n={regev.N}, m={regev.M}, q={regev.Q}; 4000 ключів × 500 шифрувань на кожне η")
    log(f"{'η':>3} | {'max|e^T r|=mη':>13} | {'емп. μ=0':>10} | {'теор. μ=0':>10} | "
        f"{'емп. μ=1':>10} | {'теор. μ=1':>10}")
    rng = np.random.default_rng(SEED)
    etas = [2, 4, 6, 8, 10, 12, 20, 50, 100]
    rows = []
    for eta in etas:
        e0, e1 = regev.measure_failure_rate(eta, n_keys=4000, n_enc=500, rng=rng)
        t0, t1 = regev.theoretical_failure_rate(eta)
        rows.append((eta, e0, t0, e1, t1))
        log(f"{eta:>3} | {regev.M * eta:>13} | {e0:>10.2e} | {t0:>10.2e} | {e1:>10.2e} | {t1:>10.2e}")

      
    crng = np.random.default_rng(SEED + 10)
    R = (np.arange(2 ** regev.M)[:, None] >> np.arange(regev.M)) & 1
    ps = np.array([np.mean(np.abs(R @ crng.integers(-12, 13, regev.M)) > 64)
                   for _ in range(4000)])
    log(f"η=12, 4000 ключів: частка ключів з P_fail>0 = {np.mean(ps > 0):.2f}, "
        f"похибка середнього = {ps.std() / np.sqrt(len(ps)):.1e}")
    
    eta_arr = np.array(etas)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    def nz(col):  
        pts = [(r[0], r[col]) for r in rows if r[col] > 0]
        return [p[0] for p in pts], [p[1] for p in pts]
    ax.semilogy(*nz(2), "-", label="теорія (точна згортка), μ=0")
    ax.semilogy(*nz(4), "--", label="теорія (точна згортка), μ=1")
    ax.semilogy(*nz(1), "o", label="емпірично, μ=0")
    ax.semilogy(*nz(3), "s", label="емпірично, μ=1")
    detect = 1 / (4000 * 500 / 2)
    ax.axhline(detect, color="gray", ls=":", label="межа виявлення (~1e6 спроб на біт)")
    ax.set_xscale("log")
    ax.set_xticks(etas)
    ax.set_xticklabels([str(x) for x in etas])
    ax.minorticks_off()
    ax.set_xlabel("η")
    ax.set_ylabel("частота помилок розшифрування")
    ax.set_title("Регев: n=8, m=16, q=257, поріг |d| ≤ 64")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "failure_rate_vs_eta.png"), dpi=150)
    plt.close(fig)
    log()



def part_b_attack(n_keys=100, eta=5):
    log(f"(б) Атака на основі помилок розшифрування (η={eta}, {n_keys} ключів)")
    rng = np.random.default_rng(SEED + 1)
    ok_e = ok_s = 0
    queries = []
    t0 = time.time()
    for _ in range(n_keys):
        pk, sk, e = regev.keygen(eta, rng)
        oracle = regev.DecryptionOracle(sk)
        e_hat, s_hat = regev.decryption_failure_attack(pk, oracle)
        ok_e += np.array_equal(e_hat, e)
        ok_s += s_hat is not None and np.array_equal(s_hat, sk)
        queries.append(oracle.queries)
    log(f"e відновлено правильно: {ok_e}/{n_keys}")
    log(f"s відновлено правильно: {ok_s}/{n_keys}")
    log(f"запитів до оракула на ключ: {np.mean(queries):.1f} "
        f"(= m·⌈log2 128⌉ = {regev.M}·7 = {regev.M * 7}); час {time.time() - t0:.2f} c")

    
    pk, sk, e = regev.keygen(eta, np.random.default_rng(7))
    oracle = regev.DecryptionOracle(sk)
    e_hat, s_hat = regev.decryption_failure_attack(pk, oracle)
    log(f"приклад: e     = {e.tolist()}")
    log(f"         e_hat = {e_hat.tolist()}")
    log(f"         s     = {sk.tolist()}")
    log(f"         s_hat = {s_hat.tolist()}")

  
    A, b = pk
    i = 0
    resp = [regev.decrypt(sk, (A[i], (int(b[i]) + d) % regev.Q)) for d in range(1, 129)]
    d_star = 1 + resp.index(1)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.step(range(1, 129), resp, where="post")
    ax.axvline(d_star, color="r", ls="--", label=f"δ* = {d_star} ⇒ e_0 = 65 − δ* = {65 - d_star}")
    ax.set_xlabel("δ")
    ax.set_ylabel("відповідь оракула")
    ax.set_title(f"Запити (a_0, b_0 + δ): справжнє e_0 = {e[0]}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "oracle_step.png"), dpi=150)
    plt.close(fig)
    log()



def part_c_fo(eta=5, n_keys=50):
    log(f"(в) Перетворення Фудзісакі–Окамото (k={fo.K_BITS}, η={eta})")
    rng = np.random.default_rng(SEED + 2)
    honest_ok = honest_total = 0
    tampered_rejected = tampered_total = 0
    attack_rejected = attack_total = 0
    for _ in range(n_keys):
        pk, sk = fo.keygen(eta, rng)
        for _ in range(20):
            ct, K = fo.encaps(pk, rng)
            K2, ok = fo.decaps(sk, ct, return_flag=True)
            honest_ok += ok and K2 == K
            honest_total += 1
        A, B = pk
        for i in range(regev.M):
            for _ in range(8):
                delta = rng.integers(-128, 129, size=fo.K_BITS)
                if not delta.any():
                    delta[0] = 1
                _, ok = fo.decaps(sk, (A[i].copy(), (B[i] + delta) % regev.Q), return_flag=True)
                attack_rejected += not ok
                attack_total += 1
        ct, _ = fo.encaps(pk, rng)
        u, v = ct
        for j in range(fo.K_BITS):
            v2 = v.copy()
            v2[j] = (v2[j] + 1) % regev.Q
            _, ok = fo.decaps(sk, (u, v2), return_flag=True)
            tampered_rejected += not ok
            tampered_total += 1
    log(f"чесні шифротексти: розшифровано правильно {honest_ok}/{honest_total}")
    log(f"атакувальні (a_i, b_i + δ): відхилено {attack_rejected}/{attack_total}")
    log(f"чесні з +1 в одній координаті v: відхилено {tampered_rejected}/{tampered_total}")

    pk, sk = fo.keygen(eta, np.random.default_rng(11))
    trace = fo.attack_on_fo(sk, i=0)
    accepted = sum(ok for _, ok in trace)
    log(f"сканування δ0 = 1..128 для рядка 0: прийнято {accepted}/128 запитів —")
    log("оракул відповідає однаково (відхилення + псевдовипадковий ключ) для всіх δ,")
    log("тому поріг δ* не спостерігається і e_i не відновлюється.")
    log()


if __name__ == "__main__":
    part_b_noise()
    part_b_attack()
    part_c_fo()
    with open(os.path.join(OUT, "experiment_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
