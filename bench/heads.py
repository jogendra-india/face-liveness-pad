"""Choose between the first head and the two retrained ones on data none of them has seen.

usage: python -m bench.heads <folder with scores from the benchmark run with compare=true>

Rule, written down before the "fresh" scores were looked at:
1. Ship "commercial" (openly licensed training data only) unless, on the fresh sets, it accepts or rejects wrongly at
   least 3 percentage points more than the first head.
2. Otherwise ship "all" if it is better than the first head in the sum of both errors, and by the same limit not worse in either.
3. Otherwise keep the first head.
The threshold stays at the value in models/config.json for every head.

Outcome (2026-12-25): the rule picked "commercial", and the rule was incomplete. It looked at clean pictures only. Over the
simulated conditions that head is worse than the first one in both errors (table printed at the end), so the first head
stayed in the app. The retrained heads are on the branches model-all and model-commercial.
"""
import sys

import numpy as np

from bench.evaluate import IN_SCOPE, load, names, pct
from bench.metrics import auc, eer
from pad.pipeline import CONFIG, logit

HEADS = {"first": "clip", "all": "clip_all", "commercial": "clip_commercial"}


def main():
    d = load(sys.argv[1]); every = d[(d["split"] != "A") & (d["burst"] == 0)].copy(); d = d[d["condition"] == "clean"].copy(); err = {}
    mini = CONFIG["minifas_weight"] * (d["minifas_v2"].map(logit, na_action="ignore") + d["minifas_v1se"].map(logit, na_action="ignore")) / 2
    for h, c in HEADS.items(): d["z_" + h] = d[c] + mini
    g = d.groupby(["split", "dataset", "sha", "attack", "species"], as_index=False).agg(face=("face", "max"), frac=("frac", "median"), **{"z_" + h: ("z_" + h, "mean") for h in HEADS})
    for split in ("FRESH", "FINAL", "select"):
        print(f"\n### {names[split]}\n\n| Head | Attacks accepted | Worst type | Real people rejected | EER | AUC |\n|---|---|---|---|---|---|")
        s = g[g["split"] == split]; live, att = s[s["attack"] == 0], s[(s["attack"] == 1) & s["species"].isin(IN_SCOPE)]
        for h in HEADS:
            z = "z_" + h; ok = lambda x: (x[z] < CONFIG["threshold"]) & (x["face"] > 0)
            by = ok(att).groupby(att["species"]).mean(); a, r = ok(att), ~ok(live); err[split, h] = np.array([a.mean(), r.mean()])
            l, t = live[z].dropna().values, att[z].dropna().values
            print(f"| {h} | {pct(int(a.sum()), len(a))} | {by.idxmax()} {100 * by.max():.0f} % | {pct(int(r.sum()), len(r))} | {100 * eer(l, t)[0]:.1f} % | {auc(l, t):.3f} |")
        print("\nReal people rejected by set: " + "; ".join(f"{k} " + "/".join(str(int((~((x['z_' + h] < CONFIG['threshold']) & (x['face'] > 0))).sum())) for h in HEADS) + f" of {len(x)}" for k, x in live.groupby("dataset")))
        print("Attacks accepted by type (also out of scope): " + "; ".join(f"{k} " + "/".join(str(int(((x['z_' + h] < CONFIG['threshold']) & (x['face'] > 0)).sum())) for h in HEADS) + f" of {len(x)}" for k, x in s[s["attack"] == 1].groupby("species")))
    f = {h: err["FRESH", h] for h in HEADS}; ok = lambda h: (f[h] - f["first"] < 0.03).all()
    print("\nBy the rule above:", "commercial" if ok("commercial") else "all" if ok("all") and f["all"].sum() < f["first"].sum() else "first")
    print("\n### Simulated conditions, first 3 frames, everything unseen\n\n| Condition | " + " | ".join(f"{h}: accepted / rejected" for h in HEADS) + " |\n|---|" + "---|" * len(HEADS)); mean = {h: [] for h in HEADS}
    mini = CONFIG["minifas_weight"] * (every["minifas_v2"].map(logit, na_action="ignore") + every["minifas_v1se"].map(logit, na_action="ignore")) / 2
    for h, c in HEADS.items(): every["z_" + h] = every[c] + mini
    for c, x in every.groupby(["condition", "sha", "attack", "species"], as_index=False).agg(face=("face", "max"), **{"z_" + h: ("z_" + h, "mean") for h in HEADS}).groupby("condition"):
        row, a, l = [], (x["attack"] == 1) & x["species"].isin(IN_SCOPE), x["attack"] == 0
        for h in HEADS:
            got = (x["z_" + h] < CONFIG["threshold"]) & (x["face"] > 0); mean[h].append((got[a].mean(), (~got[l]).mean())); row.append("%.1f %% / %.1f %%" % tuple(100 * v for v in mean[h][-1]))
        print(f"| {c} | " + " | ".join(row) + " |")
    print("| **mean** | " + " | ".join("**%.1f %% / %.1f %%**" % tuple(100 * np.mean(mean[h], 0)) for h in HEADS) + " |")


if __name__ == "__main__":
    main()
