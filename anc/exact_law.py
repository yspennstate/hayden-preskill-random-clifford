"""Exact limit law of I_t for any number d of readout qubits and e lost early qubits.

The law is an average over d independent standard Gaussian 3-vectors H_x. Vectors u in F_2^{2d} are
integers; block x is the pair of bits (2x, 2x+1), a value 1, 2, 3 standing for the three nonzero labels.
"""
import itertools
import numpy as np

def subspaces(d):
    """all subspaces of F_2^{2d} as frozensets, grouped with their dimension"""
    n = 4 ** d
    found = {frozenset([0]): 0}
    frontier = [frozenset([0])]
    while frontier:
        W = frontier.pop()
        for v in range(1, n):
            if v not in W:
                W2 = frozenset(W | {w ^ v for w in W})
                if W2 not in found:
                    found[W2] = found[W] + 1
                    frontier.append(W2)
    return sorted(found.items(), key=lambda p: (p[1], sorted(p[0])))

def moebius_matrix(subs):
    """M[i, j] = mu(W_i, W_j) if W_i <= W_j else 0, so that P(U = W_i) = sum_j M[i, j] P(U >= W_j)"""
    m = len(subs)
    M = np.zeros((m, m))
    for i, (A, a) in enumerate(subs):
        for j, (B, b) in enumerate(subs):
            if A <= B:
                k = b - a
                M[i, j] = (-1) ** k * 2 ** (k * (k - 1) // 2)
    return M

def law(d, kappa, taus, M=100000, lost=0, seed=1, chunk=5000, nodes=80):
    """dict tau -> (P0, P1, P2, standard error of P0)"""
    y, wy = np.polynomial.legendre.leggauss(nodes)
    y = 20.0 * (y + 1.0)
    wy = 20.0 * wy
    eu = np.exp(-y)
    subs = subspaces(d)
    mob = moebius_matrix(subs)
    planes = [W for W, k in subs if k == 2]
    rng = np.random.default_rng(seed)
    acc = {t: np.zeros(5) for t in taus}
    done = 0
    while done < M:
        H2 = rng.standard_normal((chunk, d, 3)) ** 2
        theta = np.zeros((chunk, 4 ** d))
        for u in range(1, 4 ** d):
            for x in range(d):
                a = (u >> (2 * x)) & 3
                if a:
                    theta[:, u] += H2[:, x].sum(1) - H2[:, x, a - 1]
        for t in taus:
            b = (2.0 / 3.0) * np.exp(0.6 * t) * theta
            w = 1.0 / (1.0 + b)
            lnb = np.log1p(b)
            J, R = {}, {}
            for L in planes:
                idx = [u for u in L if u]
                prod = 1.0
                for u in idx:
                    prod = prod * (1.0 + b[:, u, None] * eu)
                J[L] = (1.0 - prod ** -0.5) @ wy
                R[L] = np.sqrt(w[:, idx].prod(1))
            Z = np.empty((chunk, len(subs)))
            z = np.empty_like(Z)
            n = np.empty_like(Z)
            for i, (W, k) in enumerate(subs):
                idx = [u for u in W if u]
                inside = [L for L in planes if L <= W]
                sln = lnb[:, idx].sum(1) if idx else 0.0
                sw = w[:, idx].sum(1) if idx else 0.0
                sJ = sum((J[L] for L in inside), 0.0)
                sR = sum((R[L] for L in inside), 0.0)
                Z[:, i] = np.exp(-kappa * 4.0 ** -k * (5.0 * sln + 10.0 * sJ))
                z[:, i] = 4.0 ** -k * (1.0 + 3.0 * sw + 6.0 * sR)
                n[:, i] = 2.0 ** -k * (1.0 + sw)
            Z *= z ** lost                       # lost early qubits are seeds of age zero
            PU = Z @ mob.T                       # P(U = W | H)
            p0 = (PU * z).sum(1)
            nU = (PU * n).sum(1)
            p2 = 1.0 - 3.0 * nU + 2.0 * p0
            p1 = 3.0 * (nU - p0)
            acc[t] += [p0.sum(), p1.sum(), p2.sum(), (p0 ** 2).sum(), chunk]
        done += chunk
    out = {}
    for t, v in acc.items():
        p0, p1, p2 = v[:3] / v[4]
        out[t] = (p0, p1, p2, float(np.sqrt(max(v[3] / v[4] - p0 * p0, 0) / v[4])))
    return out

if __name__ == "__main__":
    import sys, time
    d = int(sys.argv[1]); kappa = float(sys.argv[2]); M = int(sys.argv[3])
    t0 = time.time()
    for t, v in law(d, kappa, [-2, 0, 2, 4, 6], M=M).items():
        print("d=%d kappa=%g tau=%+d P0=%.4f P1=%.4f P2=%.4f se=%.4f" % ((d, kappa, t) + v), flush=True)
    print("seconds", round(time.time() - t0, 1))
