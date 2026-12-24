"""Checks of part (b) of the strong-noise theorem and of the threshold theorem. Python and numpy only."""
import math
import random

import numpy as np

# Part (b): kappa * p_kappa against f(Lambda), d = 1, over a wide range of Lambda. p_kappa from the one-qubit formula,
# averaged over H with H drawn partly from a narrow Gaussian so that large Lambda is resolved.
y, wy = np.polynomial.legendre.leggauss(100)
Y = 20.0 * (y + 1.0)
W = 20.0 * wy


def f(L):
    return 1.5 * L / (1 + 5 * L / 3) ** 2 * (2 - (1 + 5 * L / 3) ** -0.5)


def p_kappa(kappa, L, M=40000, seed=5):
    rng = np.random.default_rng(seed)
    s = 1.0 / math.sqrt(1.0 + 2.0 * L)
    wide = rng.random(M) < 0.5
    H = rng.standard_normal((M, 3)) * np.where(wide, 1.0, s)[:, None]
    q = (H ** 2).sum(1)
    weight = 1.0 / (0.5 + 0.5 * s ** -3 * np.exp(-0.5 * q * (s ** -2 - 1.0)))
    total = 0.0
    for i in range(0, M, 5000):
        h2 = H[i:i + 5000] ** 2
        b = (2.0 / 3.0) * (L / kappa) * (h2.sum(1, keepdims=True) - h2)
        w = 1.0 / (1.0 + b)
        lb = np.log1p(b).sum(1)
        prod = np.exp(-0.5 * np.log1p(np.exp(-Y)[None, None, :] * b[:, :, None]).sum(1))
        J = ((1.0 - prod) * W).sum(1)
        Z0 = np.exp(-(5 * kappa / 16) * (lb + 2 * J))
        Za = np.exp(-1.25 * kappa * np.log1p(b))
        v = 0.75 * (Za * (1 - w)).sum(1) - Z0 / 16 * (21 - 9 * w.sum(1) + 6 * np.sqrt(w.prod(1)))
        total += float((v * weight[i:i + 5000]).sum())
    return total / M


print("part (b): sup over Lambda in [0.001, 1000] of |kappa p - f(Lambda)|")
grid = np.concatenate([10.0 ** np.linspace(-3, 3, 37)])
for kappa in (4, 16, 64, 256, 1024):
    errs = [(abs(kappa * p_kappa(kappa, L) - f(L)), L) for L in grid]
    e, L = max(errs)
    print("  kappa %5d  sup %.5f at Lambda %.3g  kappa*sup %.3f" % (kappa, e, L, kappa * e))

r = max(np.roots([4, -3, -8, 5]).real)
L0 = 0.6 * (r * r - 1)
print("r* %.6f  Lambda* %.6f  f(Lambda*) %.6f  grid max %.6f" % (r, L0, f(L0), max(f(x) for x in np.linspace(.01, 10, 100000))))

# Threshold theorem: circuits with N qubits, erasure rate kappa, d = 1 (site 1). Labels on a site are a pair of
# integers, one bit per seed coordinate; the diary holds bits 0 and 1.


def symplectic_gates():
    def om(a, b):
        return (bin((a & 1) & (b >> 1)).count("1") + bin((a >> 1) & (b & 1)).count("1")
                + bin(((a >> 2) & 1) & (b >> 3)).count("1") + bin((a >> 3) & ((b >> 2) & 1)).count("1")) % 2

    gates = []
    basis = [1, 2, 4, 8]

    def ext(img):
        k = len(img)
        if k == 4:
            gates.append(tuple(img))
            return
        for v in range(1, 16):
            if all(om(v, img[i]) == om(basis[k], basis[i]) for i in range(k)):
                ext(img + [v])

    ext([])
    assert len(gates) == 720
    return gates


GATES = symplectic_gates()


def rank(vecs):
    piv = {}
    r = 0
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                r += 1
                break
    return r


def run(N, kappa, times, rng):
    """I_t at the given increasing times; readout site 1."""
    a = [0] * N
    b = [0] * N
    a[0], b[0] = 1, 2
    nseed = 1
    t = 0.0
    out = []
    rate = N / 2 + kappa
    nxt = rng.expovariate(rate)
    for T in times:
        while t + nxt <= T:
            t += nxt
            nxt = rng.expovariate(rate)
            if rng.random() * rate < kappa:
                i = rng.randrange(N)
                a[i] ^= 1 << (2 * nseed)
                b[i] ^= 2 << (2 * nseed)
                nseed += 1
                continue
            i, j = rng.sample(range(N), 2)
            g = GATES[rng.randrange(720)]
            old = (a[i], b[i], a[j], b[j])
            new = [0, 0, 0, 0]
            for col in range(4):
                if old[col]:
                    img = g[col]
                    for row in range(4):
                        if img >> row & 1:
                            new[row] ^= old[col]
            a[i], b[i], a[j], b[j] = new
        nxt -= T - t
        t = T
        # columns of Psi are the bit positions of (a[1], b[1]); I = rank - rank without the diary columns
        rows = [a[1], b[1]]
        out.append(rank(rows) - rank([v >> 2 for v in rows]))
    return out


for N in (64, 256):
    base = 5 / 3 * math.log(N)
    times = [base + tau for tau in (-4, -2, 0, 2, 4, 7)]
    reps = 1500 if N == 64 else 500
    print("threshold, N = %d: P(I_t > 0) at t - (5/3) ln N = -4 -2 0 2 4 7" % N)
    for kappa in (0, 1, 4, 16, 64):
        rng = random.Random(1000 + kappa + N)
        hit = [0] * len(times)
        for _ in range(reps):
            for k, I in enumerate(run(N, kappa, times, rng)):
                assert 0 <= I <= 2
                hit[k] += I > 0
        print("  kappa %3d  " % kappa + " ".join("%.3f" % (h / reps) for h in hit)
              + "   kappa*max %.3f" % (kappa * max(hit) / reps))
