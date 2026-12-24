"""Two more figures: the spreading of one column in the circuit, and the best time to decode.
python anc/extra.py spread ; python anc/extra.py best   compute out/spread.json and out/best.json
python anc/extra.py plot                                 writes fig_spread.pdf and fig_best.pdf"""
import json
import math
import os
import sys
import time

import numpy as np

import exact_d1

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "")
N = 4096
T0 = 5 / 3 * math.log(N)


def spread(R=4000, seed=5):
    """R circuits at once. Occupation of the sites by one column: a gate on an occupied pair of sites leaves it
    uniform among the 15 nonzero vectors of F_2^4 (3: first site only, 3: second only, 9: both)."""
    rng = np.random.default_rng(seed)
    occ = np.zeros((R, N), dtype=bool)
    occ[:, 0] = True
    rows = np.arange(R)
    times = np.arange(0, T0 + 8.01, 0.25)
    marks = {round(T0 + tau, 6): tau for tau in (-2, 0, 2)}
    stops = sorted(set(np.round(times, 6)) | set(marks))
    m = np.ones(R)
    out_t, out_f, at = [], [], {}
    now = 0.0
    start = time.time()
    for s in stops:
        todo = rng.poisson(N / 2 * (s - now), R)     # gates of each circuit in (now, s]
        now = s
        for k in range(int(todo.max())):
            i = rng.integers(0, N, R)
            j = (i + rng.integers(1, N, R)) % N
            a = occ[rows, i]
            b = occ[rows, j]
            act = (a | b) & (k < todo)
            r = rng.integers(0, 15, R)
            na = np.where(act, r >= 3, a)            # 0..2: second only
            nb = np.where(act, (r < 3) | (r >= 6), b)  # 3..5: first only
            occ[rows, i] = na
            occ[rows, j] = nb
            m += act * (na.astype(int) + nb - a - b)
        if s in marks:
            at[marks[s]] = (m / N).tolist()
        out_t.append(float(s))
        out_f.append((m[:12] / N).tolist())
    json.dump({"N": N, "R": R, "seed": seed, "t": out_t, "f": out_f, "at": at}, open(O + "spread.json", "w"))
    print("spread done in %.0f s" % (time.time() - start))


def best():
    kappas = [float(x) for x in np.exp(np.linspace(math.log(0.1), math.log(64), 15))]
    out = {"kappa": kappas, "p": [], "tau": [], "se": []}
    start = time.time()
    for kappa in kappas:
        centre = 5 / 3 * math.log(0.79 / kappa)
        taus = [float(t) for t in centre + np.arange(-3, 6.01, 0.25)]
        r = exact_d1.exact(kappa, taus, M=20000, chunk=20000)
        t = max(taus, key=lambda x: 1 - r[x][0])
        out["p"].append(float(1 - r[t][0]))
        out["tau"].append(t)
        out["se"].append(r[t][3])
        assert t not in (taus[0], taus[-1]), (kappa, t)
        print("kappa %.3g best p %.4f at tau %.2f (%.0f s)" % (kappa, out["p"][-1], t, time.time() - start), flush=True)
        json.dump(out, open(O + "best.json", "w"))


def plot():
    import matplotlib.pyplot as plt
    import plots
    s = json.load(open(O + "spread.json"))
    fig, ax = plt.subplots(1, 2, figsize=(5.9, 2.5))
    t = np.array(s["t"])
    ax[0].plot(t, np.array(s["f"]), lw=0.8, color="#1f4e9c", alpha=0.7)
    ax[0].axvline(T0, color="0.5", lw=0.6, ls=":")
    ax[0].set_xlabel("$t$")
    ax[0].set_ylabel("fraction of sites reached")
    for (tau, vals), col in zip(sorted(s["at"].items(), key=lambda kv: float(kv[0])), plots.COL):
        v = np.sort(vals)
        lam = math.exp(0.6 * float(tau))
        x = np.linspace(0, 0.7499, 400)
        ax[1].plot(x, 1 - np.exp(-x / (lam * (1 - 4 * x / 3))), color=col, label=r"$\tau=%s$" % tau)
        ax[1].plot(v[::80], (np.arange(len(v)) / len(v))[::80], "o", ms=2.5, mfc="none", color=col, mew=0.6)
        dist = np.abs(1 - np.exp(-v / (lam * (1 - 4 * np.minimum(v, 0.7499) / 3))) - (np.arange(len(v)) + 0.5) / len(v)).max()
        print("tau", tau, "largest distance between the distribution functions %.4f" % dist)
    ax[1].set_xlabel("fraction $x$ reached at $t=\\frac{5}{3}\\ln N+\\tau$")
    ax[1].set_ylabel("probability of at most $x$")
    ax[1].legend(loc="lower right")
    plots.save(fig, "fig_spread.pdf")
    b = json.load(open(O + "best.json"))
    k = np.array(b["kappa"])
    fig, ax = plt.subplots(1, 2, figsize=(5.9, 2.4))
    fmax = 0.2965297508
    ax[0].loglog(k, b["p"], "o", ms=3.5, mfc="none", color=plots.COL[0], label=r"$\max_\tau p_\kappa(\tau)$")
    ax[0].loglog(k[k > 0.6], fmax / k[k > 0.6], color="k", lw=0.8, label=r"$f(\Lambda_*)/\kappa$")
    ax[0].legend(loc="lower left")
    ax[1].semilogx(k, b["tau"], "o", ms=3.5, mfc="none", color=plots.COL[0], label="best time")
    ax[1].semilogx(k, 5 / 3 * np.log(0.7938 / k), color="k", lw=0.8, label=r"$\frac{5}{3}\ln(\Lambda_*/\kappa)$")
    ax[1].legend(loc="upper right")
    ax[1].set_ylabel(r"$\tau$")
    for a in ax:
        a.set_xlabel(r"$\kappa$")
    plots.save(fig, "fig_best.pdf")


if __name__ == "__main__":
    {"spread": spread, "best": best, "plot": plot}[sys.argv[1]]()
