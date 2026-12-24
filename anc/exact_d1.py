"""Exact d=1 noisy limit law: an average over a standard Gaussian 3-vector H.
Use: from exact_d1 import exact; run as a script for a short table."""
import numpy as np

_y, _wy = np.polynomial.legendre.leggauss(160)
Y = 20.0 * (_y + 1.0)          # nodes on [0, 40]
WY = 20.0 * _wy
EU = np.exp(-Y)

def exact(kappa, taus, M=200000, seed=1, chunk=20000):
    """Return dict tau -> (P0, P1, P2, standard error of P0)."""
    rng = np.random.default_rng(seed)
    acc = {t: np.zeros(4) for t in taus}
    n = 0
    while n < M:
        H2 = rng.standard_normal((chunk, 3)) ** 2
        theta = H2.sum(1, keepdims=True) - H2
        for t in taus:
            b = (2.0 / 3.0) * np.exp(0.6 * t) * theta           # (chunk, 3)
            w = 1.0 / (1.0 + b)
            W = w.sum(1)
            R = np.sqrt(w.prod(1))
            A = (1.0 + b) ** (-1.25 * kappa)
            prod = ((1.0 + EU[None, None, :] * b[:, :, None]) ** -0.5).prod(1)
            J = ((1.0 - prod) * WY).sum(1)
            Z = (1.0 + b).prod(1) ** (-0.3125 * kappa) * np.exp(-0.625 * kappa * J)
            pos = (A * 0.75 * (1.0 - w)).sum(1) - Z * (21.0 - 9.0 * W + 6.0 * R) / 16.0
            two = Z * (3.0 - 3.0 * W + 6.0 * R) / 8.0
            p0 = 1.0 - pos
            acc[t] += [p0.sum(), (pos - two).sum(), two.sum(), (p0 ** 2).sum()]
        n += chunk
    out = {}
    for t, v in acc.items():
        p0, p1, p2 = v[:3] / n
        out[t] = (p0, p1, p2, float(np.sqrt(max(v[3] / n - p0 * p0, 0) / n)))
    return out

if __name__ == "__main__":
    for kappa in (0.25, 1.0):
        print("kappa", kappa)
        for t, v in exact(kappa, [-2, 0, 2, 4, 6]).items():
            print("  tau %3d  P0 %.4f  P1 %.4f  P2 %.4f  se %.4f" % ((t,) + v))
