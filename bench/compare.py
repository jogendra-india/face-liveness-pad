"""Compare training sets on the design half. Never prints the held-out half or the "fresh" sets.

usage: python -m bench.compare <embeddings dir>
"""
import sys

import numpy as np

from bench.common import IN_SCOPE, auc, clips, load, report
from bench.datasets import COMMERCIAL, DATASETS
from bench.study import MINI, fit, halves, mini


def training_sets(d):
    first = set(list(DATASETS)[:22])
    train = d["vendor"] == "axon"
    return {"first model": train & np.isin(d["dataset"], list(first)), "all": train, "commercial": train & np.isin(d["dataset"], list(COMMERCIAL))}


def main():
    d = load(sys.argv[1]); clean, aug = d["variant"] == "clean", d["variant"] == "aug"
    sel = (d["vendor"] == "unidata") & halves(d["clip"]); web = (d["dataset"] == "uq_webcam") & sel & clean
    sets = training_sets(d)
    print("training clips:", {k: len(np.unique(d["clip"][s])) for k, s in sets.items()})
    print("| Trained on | Design | Augmented | AUC | EER | Real rejected | Attacks accepted | Stress: EER | rejected | accepted | Webcam only: AUC |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for name, s in sets.items():
        for f in ("oai9_c10", "oai9_c13", "oai11_c10"):
            for use_aug in (False, True):
                X = d[f].astype(np.float32); w, b = fit(X, d, s & (clean | (aug if use_aug else False)), 0.001); q = X @ w + b + MINI * mini(d); row = []
                for m in (sel & clean, sel & ~clean):
                    r = report(d, m, q[m]); z, a, sp = clips(d, m, q[m]); k = np.isin(sp, list(IN_SCOPE))
                    row += ([f"{r['auc']:.3f}"] if len(row) == 0 else []) + [f"{r['eer']:.3f}", f"{(z[a == 0] >= 0).mean():.3f}", f"{(z[k] < 0).mean():.3f}"]
                z, a, _ = clips(d, web, q[web])
                print(f"| {name} | {f} | {'yes' if use_aug else 'no'} | {' | '.join(row)} | {auc(z[a == 0], z[a == 1]):.2f} |", flush=True)


if __name__ == "__main__":
    main()
