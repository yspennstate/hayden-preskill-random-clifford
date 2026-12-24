"""Data for the figures: exact limit curves, the strong-noise curves and the finite-time circuits.

python anc/curves.py closed | noisy d kappa | strong | time
Each mode writes one JSON file in out/.
"""
import json
import math
import os
import sys

import numpy as np

import exact_law
import finite_n

U = np.uint64
GRID = [round(-4 + 0.25 * k, 2) for k in range(57)]
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "")


def closed():
    """noiseless limit and the curve with the Gaussians replaced by their variance"""
    g = np.random.default_rng(7).standard_normal((2000000, 3)) ** 2
    s = g.sum(1, keepdims=True)
    out = {"tau": GRID, "mean_field": {}, "limit": {}}
    for d in (1, 2, 4):
        lim, mf = [], []
        for tau in GRID:
            lam = math.exp(0.6 * tau)
            w = 1 / (1 + 2 / 3 * lam * (s - g))
            n = ((1 + 3 * w[:, 0]) / 4) ** d
            z = ((1 + 3 * w.sum(1) + 6 * np.sqrt(w.prod(1))) / 16) ** d
            lim.append(float(1 - 3 * n.mean() + 2 * z.mean()))
            v = 1 / (1 + 4 / 3 * lam)
            mf.append(1 - 3 * ((1 + 3 * v) / 4) ** d + 2 * ((1 + 9 * v + 6 * v ** 1.5) / 16) ** d)
        out["limit"][d], out["mean_field"][d] = lim, mf
        print("closed d", d, "done", flush=True)
    with open(O + "closed.json", "w") as fh:
        json.dump(out, fh)


def noisy(d, kappa):
    out = {"tau": GRID, "d": d, "kappa": kappa, "P": []}
    samples = 200000 if d == 1 else 30000
    for tau in GRID:
        v = exact_law.law(d, kappa, [tau], M=samples)[tau]
        out["P"].append(list(v))
        print("noisy d=%d kappa=%g tau=%g P=%.4f %.4f %.4f se %.4f" % ((d, kappa, tau) + v), flush=True)
        with open(O + "noisy_d%d_k%g.json" % (d, kappa), "w") as fh:
            json.dump(out, fh)


def strong():
    """kappa P(I>0) and kappa P(I=2) for d=1 as functions of a = kappa exp(3 tau/5)"""
    a = [round(float(x), 5) for x in np.exp(np.linspace(math.log(0.05), math.log(20), 33))]
    out = {"a": a, "kP": {}, "kP2": {}}
    for kappa in (1.0, 4.0, 16.0, 64.0):
        taus = [5 / 3 * math.log(x / kappa) for x in a]
        r = exact_law.law(1, kappa, taus, M=1000000, chunk=20000)
        out["kP"][kappa] = [kappa * (1 - r[t][0]) for t in taus]
        out["kP2"][kappa] = [kappa * r[t][2] for t in taus]
        print("strong kappa", kappa, "max kappa P", max(out["kP"][kappa]), flush=True)
        with open(O + "strong.json", "w") as fh:
            json.dump(out, fh)


def time_curves(N=4096, batch=8000, seed=5):
    """noiseless circuits at fixed times; the readout set of density delta is averaged exactly"""
    rng = np.random.default_rng(seed)
    SP = finite_n.symplectic()
    MASK = np.where((SP[:, :, None] >> np.arange(4)) & 1, ~U(0), U(0))
    S = np.zeros((batch, N, 2), U)
    S[:, 0, 0] = 1
    S[:, 0, 1] = 2
    ar = np.arange(batch)
    t = 0.0
    out = {"N": N, "circuits": batch, "t": [], "data": {"0.1": [], "0.3": []}}
    for k in range(1, 17):
        tc = 0.5 * k
        count = rng.poisson((tc - t) * N / 2, batch)
        t = tc
        for step in range(int(count.max())):
            gt = ar[step < count]
            n = gt.size
            i = rng.integers(0, N, n)
            j = rng.integers(0, N - 1, n)
            j += j >= i
            m = MASK[rng.integers(0, 720, n)]
            w = np.concatenate([S[gt, i], S[gt, j]], axis=1)
            new = np.bitwise_xor.reduce(m & w[:, None, :], axis=2)
            S[gt, i] = new[:, :2]
            S[gt, j] = new[:, 2:]
        cnt = []
        for v in (1, 2, 3):                       # number of sites with phi v != 0
            vv = U(v)

            def par(x):
                y = x & vv
                return (y ^ (y >> U(1))) & U(1)

            cnt.append((par(S[:, :, 0]) | par(S[:, :, 1])).sum(1).astype(float))
        occ = ((S[:, :, 0] | S[:, :, 1]) != 0).sum(1).astype(float)
        out["t"].append(tc)
        for key in out["data"]:
            q = 1 - float(key)
            g = sum(q ** c for c in cnt) / 3
            r = q ** occ
            p = np.stack([r, 3 * (g - r), 1 - 3 * g + 2 * r])
            out["data"][key].append([p.mean(1).tolist(), (p.std(1) / math.sqrt(batch)).tolist()])
            print("time t=%g delta=%s P=%.4f %.4f %.4f" % ((tc, key) + tuple(p.mean(1))), flush=True)
        with open(O + "time.json", "w") as fh:
            json.dump(out, fh)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "closed":
        closed()
    elif mode == "noisy":
        noisy(int(sys.argv[2]), float(sys.argv[3]))
    elif mode == "strong":
        strong()
    else:
        time_curves()
