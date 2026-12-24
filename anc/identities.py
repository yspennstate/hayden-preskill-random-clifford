"""Check the two one-gate identities over all 720 elements of Sp(4,2) and all pairs of maps, in exact arithmetic."""
import itertools
from fractions import Fraction as F


def om(v, w):
    """symplectic form on F_2^2, labels as integers 0..3"""
    return (((v >> 1) & w) ^ (v & (w >> 1))) & 1


def om4(a, b):
    return om(a & 3, b & 3) ^ om(a >> 2, b >> 2)


E = [1, 2, 4, 8]
group = []
for cols in itertools.product(range(16), repeat=4):
    if all(om4(cols[i], cols[j]) == om4(E[i], E[j]) for i in range(4) for j in range(i + 1, 4)):
        tab = []
        for v in range(16):
            r = 0
            for i in range(4):
                if v >> i & 1:
                    r ^= cols[i]
            tab.append(r)
        group.append(tab)
assert len(group) == 720

th1 = [F(1), F(-1, 3), F(-1, 3), F(-1, 3)]


def th2(c):
    a, b = c
    if a == 0 and b == 0:
        return F(1)
    rank1 = a == 0 or b == 0 or a == b
    return F(-1, 3) if rank1 else F(1, 3)


for x in range(4):
    for y in range(4):
        lhs = sum(th1[S[x | y << 2] & 3] + th1[S[x | y << 2] >> 2] for S in group) / 720
        a, b = th1[x], th1[y]
        assert lhs == F(2, 5) * (a + b) + F(6, 5) * a * b, (x, y)

maps = list(itertools.product(range(4), repeat=2))
for c in maps:
    for d in maps:
        total = F(0)
        for S in group:
            u = S[c[0] | d[0] << 2]
            v = S[c[1] | d[1] << 2]
            total += th2((u & 3, v & 3)) + th2((u >> 2, v >> 2))
        sc = th1[c[0]] + th1[c[1]] + th1[c[0] ^ c[1]]
        sd = th1[d[0]] + th1[d[1]] + th1[d[0] ^ d[1]]
        a, b = th2(c), th2(d)
        assert total / 720 == F(1, 10) * (a + b) + F(3, 10) * (sc * b + sd * a), (c, d)
print("both identities hold exactly:", len(group), "gates, 16 and", len(maps) ** 2, "pairs of maps")
