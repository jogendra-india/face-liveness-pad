"""Loading, weighting and per-clip reporting shared by the design study and the exporter."""
import glob

import numpy as np

from bench.datasets import DATASETS
from bench.metrics import apcer, auc, eer, threshold_at_bpcer

IN_SCOPE = {"print", "print_cut", "replay_phone", "replay_monitor", "replay_mixed", "replay_tablet"}


def load(folder):
    parts = [dict(np.load(f, allow_pickle=False)) for f in glob.glob(f"{folder}/**/*.npz", recursive=True)]
    # A file that is in two sets belongs to the older one, so that a "fresh" set never holds anything seen before.
    parts.sort(key=lambda p: list(DATASETS).index(str(p["dataset"][0])))
    for p in parts: p["scores"] = p["scores"][:, [0, 2]] if p["scores"].shape[1] > 2 else p["scores"]  # MiniFASNet V2 and V1SE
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


def clips(d, m, z):
    u, i, inv = np.unique(d["clip"][m], return_index=True, return_inverse=True)
    return np.bincount(inv, z) / np.bincount(inv), d["attack"][m][i], d["species"][m][i]


def report(d, m, z):
    s, a, sp = clips(d, m, z)
    live, k = s[a == 0], (a == 1) & np.isin(sp, list(IN_SCOPE))
    thr = threshold_at_bpcer(live, 0.05)
    return dict(auc=auc(live, s[k]), eer=eer(live, s[k])[0], **{f"{x}": round(v, 3) for x, v in apcer(s[a == 1], sp[a == 1], thr)[1].items()}, n=f"{len(live)}/{k.sum()}")
