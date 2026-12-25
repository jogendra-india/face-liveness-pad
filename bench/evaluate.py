"""Turn the benchmark scores into the numbers in docs/TEST_REPORT.md.

usage: python -m bench.evaluate [--gate] [folder]     default folder: bench/scores
--gate exits with an error when the committed scores miss the limits below.

Splits: A = vendor used for training (optimistic, shown for completeness), select = half of the unseen vendor used to
choose the design, FINAL = the other half, FRESH = sets from the same company added later and used only to test. Model, fusion and threshold were fixed before FINAL was looked at. The "come
closer" distance rule came afterwards, so it is reported in its own section and never mixed into the headline.
"""
import argparse, glob, sys

import numpy as np
import pandas as pd

from bench.datasets import DATASETS
from bench.metrics import auc, eer, wilson
from pad.pipeline import CONFIG

IN_SCOPE = ["print", "print_cut", "replay_phone", "replay_monitor", "replay_mixed", "replay_tablet"]
names = {"FRESH": "**FRESH: nine sets used for nothing but this test**", "FINAL": "Unseen vendor, held-out half", "select": "Unseen vendor, design half", "A": "Training vendor (optimistic)"}
LIMITS = {"apcer": 0.05, "bpcer": 0.10}


def load(folder):
    files = sorted(glob.glob(f"{folder}/*.csv.gz"))
    d = pd.concat([pd.read_csv(f, dtype={"sha": str}) for f in files], ignore_index=True)
    d = d.iloc[np.argsort(d["dataset"].map(list(DATASETS).index).values, kind="stable")]  # duplicates belong to the older set
    first = d.drop_duplicates("sha").set_index("sha")["dataset"]
    d = d[d["dataset"].values == first.loc[d["sha"]].values].copy()
    vendor = d["dataset"].map(lambda k: DATASETS[k][2])
    half = d["sha"].map(lambda c: int(c[:8], 16) % 2 == 0)
    d["split"] = np.select([vendor == "axon", vendor == "fresh", half], ["A", "FRESH", "select"], "FINAL")
    return d


def verdicts(d, by):
    """One row per presentation; no face found means no access, i.e. a rejection."""
    g = d.groupby(["split", "dataset", "sha", "attack", "species", "video"] + by, as_index=False).agg(logit=("logit", "mean"), face=("face", "max"), frac=("frac", "median"))
    g["accepted"] = (g["logit"] < CONFIG["threshold"]) & (g["face"] > 0)
    return g


def pct(k, n):
    if n == 0: return "–"
    lo, hi = wilson(k / n, n)
    return f"{100 * k / n:.1f} % ({k}/{n}; 95 % CI {100 * lo:.0f}–{100 * hi:.0f})"


def rates(g):
    live, att = g[g["attack"] == 0], g[(g["attack"] == 1) & g["species"].isin(IN_SCOPE)]
    worst = max((s["accepted"].mean() for _, s in att.groupby("species")), default=np.nan)
    ok_l, ok_a = live.dropna(subset=["logit"])["logit"].values, att.dropna(subset=["logit"])["logit"].values
    return dict(live=len(live), rej=int((~live["accepted"]).sum()), att=len(att), acc=int(att["accepted"].sum()), worst=worst,
                eer=eer(ok_l, ok_a)[0] if len(ok_l) and len(ok_a) else np.nan, auc=auc(ok_l, ok_a) if len(ok_l) and len(ok_a) else np.nan)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder", nargs="?", default="bench/scores"); ap.add_argument("--gate", action="store_true"); a = ap.parse_args()
    d = load(a.folder); clean = d[d["condition"] == "clean"]
    clip, burst = verdicts(clean, []), verdicts(clean, ["burst"])
    print(f"Threshold {CONFIG['threshold']}. Clips: {clip['sha'].nunique()}, frames: {len(clean)}.\n")
    for title, g in (("Whole clip (up to 12 frames)", clip), ("First verdict (3 frames)", burst)):
        print(f"### {title}\n\n| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |\n|---|---|---|---|---|---|---|")
        for s in [k for k in names if (g["split"] == k).any()]:
            r = rates(g[g["split"] == s]); b = r["rej"] / max(1, r["live"])
            print(f"| {names[s]} | {pct(r['acc'], r['att'])} | {100 * r['worst']:.1f} % | {pct(r['rej'], r['live'])} | {50 * (r['worst'] + b):.1f} % | {100 * r['eer']:.1f} % | {r['auc']:.3f} |")
        print()
    unseen = clip[clip["split"] != "A"]
    print("### By attack type, unseen vendor (both halves)\n\n| Attack | Accepted (APCER) |\n|---|---|")
    for s, g in unseen[unseen["attack"] == 1].groupby("species"): print(f"| {s}{'' if s in IN_SCOPE else ' (outside the brief)'} | {pct(int(g['accepted'].sum()), len(g))} |")
    print("\n### Real people by group, unseen vendor (both halves)\n\n| Set | Rejected (BPCER) |\n|---|---|")
    for s, g in unseen[unseen["attack"] == 0].groupby("dataset"): print(f"| {s} | {pct(int((~g['accepted']).sum()), len(g))} |")
    for v, g in unseen[unseen["attack"] == 0].groupby("video"): print(f"| all {'videos' if v else 'still photos'} | {pct(int((~g['accepted']).sum()), len(g))} |")
    print("\n### Simulated conditions, first 3 frames, unseen vendor (both halves)\n\n| Condition | Attacks accepted | Real people rejected |\n|---|---|---|")
    st = d[(d["split"] != "A") & (d["burst"] == 0)]
    for c, g in st.groupby("condition"):
        r = rates(verdicts(g, [])); print(f"| {c} | {pct(r['acc'], r['att'])} | {pct(r['rej'], r['live'])} |")
    print("\n### With the app's 'come closer' rule (added after FINAL was seen, so not an independent result)\n\n| Data | Asked to come closer: real / attack | Attacks accepted, of the rest | Real people rejected, of the rest |\n|---|---|---|---|")
    far = clip["frac"] < CONFIG["min_face_fraction"]
    for s in [k for k in names if (clip["split"] == k).any()]:
        g = clip[clip["split"] == s]; f = g[far[g.index]]; r = rates(g[~far[g.index]])
        print(f"| {names[s]} | {int((f['attack'] == 0).sum())} / {int(((f['attack'] == 1) & f['species'].isin(IN_SCOPE)).sum())} | {pct(r['acc'], r['att'])} | {pct(r['rej'], r['live'])} |")
    r = rates(unseen); ap_, bp = r["acc"] / r["att"], r["rej"] / r["live"]
    ok = ap_ <= LIMITS["apcer"] and bp <= LIMITS["bpcer"]
    print(f"\nGate on the unseen vendor: APCER {100 * ap_:.1f} % (limit {100 * LIMITS['apcer']:.0f} %), BPCER {100 * bp:.1f} % (limit {100 * LIMITS['bpcer']:.0f} %): {'PASS' if ok else 'FAIL'}")
    if a.gate and not ok: sys.exit(1)


if __name__ == "__main__":
    main()
