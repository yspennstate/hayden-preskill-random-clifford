"""The four figures fig_time, fig_noise, fig_collapse and fig_strong from the files in out/. Run from the folder of the paper: python anc/plots.py"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "legend.frameon": False,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1, "pdf.fonttype": 42, "font.serif": ["cmr10"],
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "")
COL = ["#1f4e9c", "#b3420f", "#2e7d32", "#7a3b8f"]


def load(name):
    return json.load(open(O + name, encoding="utf-8"))


def noiseless(d, taus):
    G = np.random.default_rng(11).standard_normal((300000, 3)) ** 2
    out = []
    for tau in taus:
        w = 1 / (1 + 2 / 3 * math.exp(0.6 * tau) * (G.sum(1, keepdims=True) - G))
        out.append((((1 + 3 * w.sum(1) + 6 * np.sqrt(w.prod(1))) / 16) ** d).mean())
    return np.array(out)


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(name, metadata={"CreationDate": None})
    plt.close(fig)


def fig_time():
    t = load("time.json")
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.3), sharey=True)
    x = np.linspace(0.01, 8.2, 300)
    for a, key in zip(ax, ("0.1", "0.3")):
        delta = float(key)
        eps = np.exp(-0.6 * x)
        p = eps / (delta + (1 - delta) * eps)
        th = [(1 - delta) * p ** 1.5, 3 * (1 - delta) * (p - p ** 1.5),
              1 - 3 * (1 - delta) * p + 2 * (1 - delta) * p ** 1.5]
        for j in range(3):
            a.plot(x, th[j], color=COL[j], label="$I_t=%d$" % j)
            a.plot(t["t"], [r[0][j] for r in t["data"][key]], "o", ms=3, color=COL[j], mfc="none")
        a.set_title(r"$\delta=%s$" % key, fontsize=9)
        a.set_xlabel("$t$")
    ax[0].set_ylabel("probability")
    ax[1].legend(loc="center right")
    save(fig, "fig_time.pdf")


def fig_noise():
    taus = np.arange(-4, 10.01, 0.25)
    fig, ax = plt.subplots(1, 2, figsize=(5.9, 2.5), sharey=True)
    for a, d in zip(ax, (1, 2)):
        for j, kappa in enumerate((0, 0.25, 1)):
            if kappa == 0:
                y = 1 - noiseless(d, taus)
            else:
                f = load("noisy_d%d_k%g.json" % (d, kappa))
                y = np.array([1 - row[0] for tau, row in zip(f["tau"], f["P"]) if tau <= 10])
                assert len(y) == len(taus)
            a.plot(taus, y, color=COL[j], label=r"$\kappa=%s$" % {0: "0", 0.25: "1/4", 1: "1"}[kappa])
            for N, mark, ms in ((256, "o", 3), (4096, "x", 3.5)):
                data = load("finite_N%d_k%g.json" % (N, kappa))["data"]
                pts = sorted((float(k.split(":")[1]), 1 - v[0][0]) for k, v in data.items() if int(k.split(":")[0]) == d)
                a.plot(*zip(*pts), mark, ms=ms, color=COL[j], mfc="none", mew=0.7)
        a.set_title("$d=%d$" % d, fontsize=9)
        a.set_xlabel(r"$\tau$")
    ax[0].set_ylabel("probability of recovering something")
    ax[0].legend(loc="upper left")
    save(fig, "fig_noise.pdf")


def fig_collapse():
    c = load("closed.json")
    fig, a = plt.subplots(figsize=(4.6, 2.7))
    for j, d in enumerate((1, 2, 4)):
        a.plot(c["tau"], c["limit"][str(d)], color=COL[j], label="$d=%d$" % d)
        a.plot(c["tau"], c["mean_field"][str(d)], "--", color=COL[j], lw=0.8)
        for N, mark, ms in ((256, "o", 3), (4096, "x", 3.5)):
            data = load("finite_N%d_k0.json" % N)["data"]
            pts = sorted((float(k.split(":")[1]), v[0][2]) for k, v in data.items() if int(k.split(":")[0]) == d)
            a.plot(*zip(*pts), mark, ms=ms, color=COL[j], mfc="none", mew=0.7)
    a.set_xlim(-4, 10)
    a.set_xlabel(r"$\tau$")
    a.set_ylabel("probability of the whole qubit")
    a.legend(loc="upper left")
    save(fig, "fig_collapse.pdf")


def fig_strong():
    s = load("strong.json")
    fig, ax = plt.subplots(1, 2, figsize=(5.9, 2.4))
    x = np.exp(np.linspace(math.log(0.05), math.log(20), 300))
    f = 1.5 * x / (1 + 5 * x / 3) ** 2 * (2 - (1 + 5 * x / 3) ** -0.5)
    for j, (k, v) in enumerate(s["kP"].items()):
        lab = r"$\kappa=%d$" % float(k)
        ax[0].plot(s["a"], v, "o-", ms=2.5, color=COL[j], label=lab, lw=0.8)
        ax[1].plot(s["a"], s["kP2"][k], "o-", ms=2.5, color=COL[j], label=lab, lw=0.8)
    ax[0].plot(x, f, "k", label=r"$f(\Lambda)$")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel(r"$\Lambda=\kappa e^{3\tau/5}$")
    ax[0].set_title(r"$\kappa\,\mathbb{P}(I_\infty>0)$", fontsize=9)
    ax[1].set_title(r"$\kappa\,\mathbb{P}(I_\infty=2)$", fontsize=9)
    ax[0].legend(loc="upper right", fontsize=7.5)
    save(fig, "fig_strong.pdf")


if __name__ == "__main__":
    fig_time()
    fig_noise()
    fig_collapse()
    fig_strong()
    print("figures written")
