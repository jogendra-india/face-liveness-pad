"""Error rates against the threshold, for choosing the operating point. Uses A (cross-validated) and B 'select' only.

usage: python -m bench.threshold <embeddings dir> <feature> <C>
"""
import sys

import numpy as np

from bench.common import IN_SCOPE, clips, load
from bench.study import MINI, fit, halves, mini


def main():
    d, k, C = load(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    X, clean, A = d[k].astype(np.float32), d["variant"] == "clean", d["vendor"] == "axon"
    q = np.full(len(X), np.nan)
    fold = np.array([int(c[8:12], 16) % 5 for c in d["clip"]])
    for f in range(5):  # held-out logits for vendor A
        w, b = fit(X, d, A & (fold != f) & (clean | (d["variant"] == "aug")), C)
        m = A & clean & (fold == f); q[m] = X[m] @ w + b
    w, b = fit(X, d, A & (clean | (d["variant"] == "aug")), C)
    m = ~A & halves(d["clip"]); q[m] = X[m] @ w + b
    q += MINI * mini(d)
    print("thr   | A: BPCER APCER(all, worst type) | B select: BPCER APCER | B select stress: BPCER APCER")
    sets = [A & clean, ~A & halves(d["clip"]) & clean, ~A & halves(d["clip"]) & ~clean]
    data = [clips(d, m, q[m]) for m in sets]
    for t in np.arange(-3, 2.01, 0.5):
        out = []
        for s, a, sp in data:
            k2 = np.isin(sp, list(IN_SCOPE)); worst = max(((s[sp == x] < t).mean(), x) for x in np.unique(sp[k2]))
            out.append(f"{(s[a == 0] >= t).mean():.3f} {(s[k2] < t).mean():.3f} {worst[0]:.2f} {worst[1]:14}")
        print(f"{t:5.1f} | " + " | ".join(out))
    print("clips (live, in-scope attack):", [(int((a == 0).sum()), int(np.isin(sp, list(IN_SCOPE)).sum())) for _, a, sp in data])


if __name__ == "__main__":
    main()
