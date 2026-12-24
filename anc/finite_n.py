"""Finite-N circuits: Poisson two-qubit Clifford gates and heralded erasures on N qubits.

python anc/finite_n.py N kappa circuits seed d [d ...]
Prints one line per (d, tau) with the empirical probabilities of I = 0, 1, 2 and writes out/finite_*.json.
Each circuit keeps, for every site, the two linear functionals phi_i on the seed variables (bit masks);
I is rank(Psi) - rank(Psi restricted to the noise variables) on disjoint blocks of d sites.
"""
import json
import math
import os
import sys
import time
import numpy as np

U = np.uint64
TAUS = [float(t) for t in range(-4, 11)]
MAXBLOCKS = 64

def symplectic():
    """the 720 elements of Sp(4,2) as 4x4 bit matrices"""
    def om(u, v):
        return (((u & 1) & (v >> 1)) ^ ((u >> 1) & (v & 1)) ^ ((u >> 2) & (v >> 3)) ^ ((u >> 3) & (v >> 2))) & 1
    gens = [tuple((1 << k) ^ (v if om(1 << k, v) else 0) for k in range(4)) for v in range(1, 16)]
    def ap(M, u):
        r = 0
        for k in range(4):
            if u >> k & 1:
                r ^= M[k]
        return r
    seen = {(1, 2, 4, 8)}
    todo = list(seen)
    while todo:
        M = todo.pop()
        for g in gens:
            P = tuple(ap(g, c) for c in M)
            if P not in seen:
                seen.add(P)
                todo.append(P)
    assert len(seen) == 720
    return np.array([[sum(((M[k] >> r) & 1) << k for k in range(4)) for r in range(4)] for M in sorted(seen)])

def recovered(rows):
    """rows: (2d, n, W) uint64 -> rank Psi - rank of Psi with the two diary bits removed"""
    k = rows.shape[0]
    out = None
    for sign, keep in ((1, ~U(0)), (-1, ~U(3))):
        sub = [np.zeros(rows.shape[1:], U)]
        for i in range(k):
            v = rows[i].copy()
            v[:, 0] &= keep
            sub += [s ^ v for s in sub]
        zeros = sum((~s.any(axis=1)).astype(np.int64) for s in sub)
        rk = k - np.log2(zeros).round().astype(np.int64)
        out = rk if out is None else out - rk
    return out

def run(N, kappa, batch, seed, ds):
    rng = np.random.default_rng(seed)
    SP = symplectic()
    MASK = np.where((SP[:, :, None] >> np.arange(4)) & 1, ~U(0), U(0))
    W = 1 if kappa <= 0.3 else 2
    total = N / 2 + kappa
    S = np.zeros((batch, N, 2, W), U)
    S[:, 0, 0, 0] = 1
    S[:, 0, 1, 0] = 2
    nseed = np.ones(batch, np.int64)
    dropped = 0
    t = 0.0
    ar = np.arange(batch)
    res = {}
    for tau in TAUS:
        tc = 5 / 3 * math.log(N) + tau
        if tc < 0:
            continue
        count = rng.poisson((tc - t) * total, batch)
        t = tc
        for step in range(int(count.max())):
            act = step < count
            er = act & (rng.random(batch) < kappa / total)
            gt = ar[act & ~er]
            n = gt.size
            i = rng.integers(0, N, n)
            j = rng.integers(0, N - 1, n)
            j += j >= i
            m = MASK[rng.integers(0, 720, n)]
            w = np.concatenate([S[gt, i], S[gt, j]], axis=1)
            new = np.bitwise_xor.reduce(m[:, :, :, None] & w[:, None, :, :], axis=2)
            S[gt, i] = new[:, :2]
            S[gt, j] = new[:, 2:]
            e = ar[er]
            if e.size:
                full = nseed[e] >= 32 * W
                dropped += int(full.sum())
                e = e[~full]
                i = rng.integers(0, N, e.size)
                word = 2 * nseed[e] // 64
                bit = (2 * nseed[e] % 64).astype(U)
                S[e, i, 0, word] ^= U(1) << bit
                S[e, i, 1, word] ^= U(1) << (bit + U(1))
                nseed[e] += 1
        for d in ds:
            nb = min((N - 1) // d, MAXBLOCKS)
            acc = np.zeros((3, batch))
            for b in range(nb):
                x0 = 1 + b * d
                rows = np.concatenate([S[:, x0 + k].transpose(1, 0, 2) for k in range(d)], axis=0)
                q = recovered(rows)
                for v in range(3):
                    acc[v] += (q == v) / nb
            mean = acc.mean(1)
            se = acc.std(1) / math.sqrt(batch)
            res["%d:%g" % (d, tau)] = [mean.tolist(), se.tolist()]
            print("N=%d kappa=%g d=%d tau=%+g P0=%.4f P1=%.4f P2=%.4f se<=%.4f" %
                  (N, kappa, d, tau, *mean, se.max()), flush=True)
        out = {"N": N, "kappa": kappa, "circuits": batch, "seed": seed, "dropped": dropped, "data": res}
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "finite_N%d_k%g.json" % (N, kappa)), "w") as fh:
            json.dump(out, fh)
    return res, dropped

if __name__ == "__main__":
    N, kappa, circuits, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    ds = [int(a) for a in sys.argv[5:]]
    t0 = time.time()
    res, dropped = run(N, kappa, circuits, seed, ds)
    print("done seconds %.0f dropped %d" % (time.time() - t0, dropped), flush=True)
