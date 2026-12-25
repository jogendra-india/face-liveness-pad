"""Pick the design on vendor A (cross-validation), B->A transfer and B 'select'. Never prints the B 'final' half.

usage: python -m bench.study <embeddings dir>
"""
import json, sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from bench.common import load, report, weights

MINI = 0.25


def halves(clip):
    return np.array([int(c[:8], 16) % 2 == 0 for c in clip])


def mini(d):
    return d["s"][:, [0, 2 if d["s"].shape[1] > 2 else 1]].mean(1)  # MiniFASNet V2 and V1SE


def fit(X, d, m, C):
    sc = StandardScaler().fit(X[m])
    lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[m]), d["attack"][m], sample_weight=weights(d["clip"][m], d["attack"][m], d["species"][m]))
    w = lr.coef_[0] / sc.scale_
    return w.astype(np.float32), float(lr.intercept_[0] - (w * sc.mean_).sum())


def main():
    d = load(sys.argv[1])
    clean, aug = d["variant"] == "clean", d["variant"] == "aug"
    A, B, sel = d["vendor"] == "axon", d["vendor"] == "unidata", halves(d["clip"])
    stress = B & sel & ~clean
    feats = sorted(k for k in d if k.startswith(("oai", "laion")))
    m = mini(d)
    print("rows", {v: int((d["variant"] == v).sum()) for v in np.unique(d["variant"])}, flush=True)

    def one(k, C, use_aug):
        X = d[k].astype(np.float32)
        w, b = fit(X, d, A & (clean | (aug if use_aug else False)), C)
        z = X @ w + b
        q = z + MINI * m
        r1, r3 = report(d, B & sel & clean, q[B & sel & clean]), report(d, stress, q[stress])
        w2, b2 = fit(X, d, B & clean, C)
        r2 = report(d, A & clean, (X @ w2 + b2 + MINI * m)[A & clean])
        return dict(f=k, C=C, aug=use_aug, sel_auc=r1["auc"], sel_eer=r1["eer"], back_auc=r2["auc"], back_eer=r2["eer"], stress_auc=r3["auc"], stress_eer=r3["eer"])

    rows = Parallel(6, "threading")(delayed(one)(k, C, a) for k in feats for C in (1e-3, 1e-2) for a in (False, True))
    rows.sort(key=lambda r: r["sel_eer"] + r["back_eer"] + r["stress_eer"] - r["sel_auc"] - r["back_auc"] - r["stress_auc"])
    for r in rows: print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))


if __name__ == "__main__":
    main()
