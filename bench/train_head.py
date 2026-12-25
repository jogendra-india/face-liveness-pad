"""Train and compare liveness heads on frozen features, with a cross-vendor protocol.

usage: python -m bench.train_head <dir with npz> [--ship name out.json]
A = axon + secondlife (CC-BY / CC-BY-NC / Apache). B = Unidata family (no-derivatives licence): NEVER trained on.
B is split by content hash: 'select' chooses the design, 'final' is only reported.
"""
import argparse, glob, json, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from bench.datasets import DATASETS
from bench.metrics import apcer, auc, bpcer, eer, threshold_at_bpcer

warnings.filterwarnings("ignore")
IN_SCOPE = {"print", "print_cut", "replay_phone", "replay_monitor", "replay_mixed"}
SCORES = ["minifas_v2", "minifas_v2_replay", "minifas_v1se", "minifas_v1se_replay", "facenox", "tv", "laptop", "phone", "book"]


def load(folder):
    parts = [dict(np.load(f, allow_pickle=False)) for f in sorted(glob.glob(f"{folder}/*.npz") + glob.glob(f"{folder}/emb-*[a-z]/*.npz"))]
    keys = set.intersection(*(set(p) for p in parts))
    d = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    clip, first = d["clip"], {}
    for c, s in zip(clip, d["dataset"]): first.setdefault(c, s)
    keep = np.array([first[c] == s for c, s in zip(clip, d["dataset"])])  # the same file in two datasets counts once
    d = {k: v[keep] for k, v in d.items()}
    d["vendor"] = np.array([DATASETS[s][2] for s in d["dataset"]])
    p = np.clip(d["scores"].astype(np.float32), 1e-4, 1 - 1e-4)
    d["s"] = np.log(p / (1 - p))
    return d


def weights(clip, attack, species):
    """Every clip counts once, every species equally, live and attack equally."""
    w = np.zeros(len(clip))
    for a in (0, 1):
        sp = np.unique(species[attack == a])
        for s in sp:
            m = species == s
            u, inv, n = np.unique(clip[m], return_inverse=True, return_counts=True)
            w[m] = 1 / n[inv] / len(u) / len(sp)
    return w * len(w) / w.sum()


def X(d, names, m):
    return np.concatenate([d[k][m].astype(np.float32) for k in names], 1)


def fit(d, names, m, C):
    sc = StandardScaler().fit(X(d, names, m))
    lr = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X(d, names, m)), d["attack"][m], sample_weight=weights(d["clip"][m], d["attack"][m], d["species"][m]))
    return lambda q: lr.decision_function(sc.transform(X(d, names, q))), sc, lr


def clips(d, m, z):
    u, i, inv = np.unique(d["clip"][m], return_index=True, return_inverse=True)
    return np.bincount(inv, z) / np.bincount(inv), d["attack"][m][i], d["species"][m][i]


def report(d, m, z):
    s, a, sp = clips(d, m, z)
    live, k = s[a == 0], (a == 1) & np.isin(sp, list(IN_SCOPE))
    thr = threshold_at_bpcer(live, 0.05)
    return dict(auc=auc(live, s[k]), eer=eer(live, s[k])[0], **{f"{x}": round(v, 3) for x, v in apcer(s[a == 1], sp[a == 1], thr)[1].items()}, n=f"{len(live)}/{k.sum()}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); a = ap.parse_args()
    d = load(a.folder)
    A, B = d["vendor"] == "axon", d["vendor"] == "unidata"
    half = np.array([int(c[:8], 16) % 2 == 0 for c in d["clip"]])
    base = ["s"]
    emb = ["e_v2", "e_v1se", "e_fx"]
    deep = sorted(k for k in d if k.split("_")[0] in ("dinov2s", "clipb32", "tinyclip", "mnv4"))
    print("frames", {v: int((d["vendor"] == v).sum()) for v in ("axon", "unidata")}, "deep", deep, flush=True)
    sets = {"scores": base, "scores+minifas_emb": base + emb, "minifas_emb": emb}
    for b in sorted({k.split("_")[0] for k in deep}):
        ks = [k for k in deep if k.startswith(b)]
        for k in ks: sets[k] = [k]
        sets[b + "_all"] = ks; sets[b + "_all+scores"] = ks + base; sets[b + "_tw+scores"] = [k for k in ks if "full" not in k] + base
    def one(name, C):
        row = {"set": name, "C": C}
        for tag, tr, te in (("A>B.select", A, B & half), ("B>A", B, A)):  # B>A is measurement only
            f, _, _ = fit(d, sets[name], tr, C)
            row[tag] = {x: (round(y, 3) if isinstance(y, float) else y) for x, y in report(d, te, f(te)).items()}
        return row

    from joblib import Parallel, delayed
    jobs = [(n, C) for n in sets for C in (1e-4, 1e-3, 1e-2, 1e-1)]
    for row in Parallel(8, "threading")(delayed(one)(*j) for j in jobs):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
