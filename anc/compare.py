"""Circuits against the limit law and the fixed-time formulas. Reads the files in out/: python anc/compare.py"""
import json
import math
import os

import numpy as np

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "")
G = np.random.default_rng(11).standard_normal((400000, 3)) ** 2


def noiseless(d, tau):
    """(P0, P1, P2) of the limit law without noise, from the formulas in eta and zeta"""
    w = 1 / (1 + 2 / 3 * math.exp(0.6 * tau) * (G.sum(1, keepdims=True) - G))
    n = (((1 + 3 * w[:, 0]) / 4) ** d).mean()
    z = (((1 + 3 * w.sum(1) + 6 * np.sqrt(w.prod(1))) / 16) ** d).mean()
    return float(z), float(3 * (n - z)), float(1 - 3 * n + 2 * z)


def limit(d, kappa, tau):
    if kappa == 0:
        return noiseless(d, tau)
    f = json.load(open(O + "noisy_d%d_k%g.json" % (d, kappa)))
    return f["P"][f["tau"].index(tau)][:3]


for N in (256, 4096):
    for kappa in (0, 0.25, 1):
        fin = json.load(open(O + "finite_N%d_k%g.json" % (N, kappa)))
        for d in (1, 2):
            worst, where, z = 0.0, None, 0.0
            for key, (mean, se) in fin["data"].items():
                dd, tau = key.split(":")
                if int(dd) != d:
                    continue
                lim = limit(d, kappa, float(tau))
                for j in range(3):
                    diff = abs(mean[j] - lim[j])
                    z = max(z, diff / max(se[j], 1e-3))
                    if diff > worst:
                        worst, where = diff, (float(tau), j, round(mean[j], 4), round(float(lim[j]), 4), round(se[j], 4))
            print("N=%d kappa=%g d=%d circuits=%d max|diff|=%.4f at %s max diff/se=%.1f dropped=%d"
                  % (N, kappa, d, fin["circuits"], worst, where, z, fin["dropped"]))

t = json.load(open(O + "time.json"))
for key, rows in t["data"].items():
    delta = float(key)
    worst, z, where = 0.0, 0.0, None
    for tc, (mean, se) in zip(t["t"], rows):
        eps = math.exp(-0.6 * tc)
        p = eps / (delta + (1 - delta) * eps)
        th = [(1 - delta) * p ** 1.5, 3 * (1 - delta) * (p - p ** 1.5), 1 - 3 * (1 - delta) * p + 2 * (1 - delta) * p ** 1.5]
        for j in range(3):
            if abs(mean[j] - th[j]) > worst:
                worst, where = abs(mean[j] - th[j]), (tc, j)
            z = max(z, abs(mean[j] - th[j]) / max(se[j], 1e-3))
    print("time delta=%s max|diff|=%.4f at %s max diff/se=%.1f" % (key, worst, where, z))

s = json.load(open(O + "strong.json"))
a = np.array(s["a"])
f = 1.5 * a / (1 + 5 * a / 3) ** 2 * (2 - (1 + 5 * a / 3) ** -0.5)
for k, v in s["kP"].items():
    print("strong kappa", k, "sup|kP-f|=%.4f max kP=%.4f max kP2=%.4f" % (np.abs(np.array(v) - f).max(), max(v), max(s["kP2"][k])))
