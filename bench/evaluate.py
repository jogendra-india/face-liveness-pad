"""Turn the benchmark scores into the numbers in docs/TEST_REPORT.md.

usage: python -m bench.evaluate [--gate] [folder]     default folder: bench/scores
--gate exits with an error when the committed scores miss the limits below.

Splits: A = vendor used for training (optimistic, shown for completeness), select = half of the unseen vendor used to
choose the design, FINAL = the other half, never used for any choice.
"""
import argparse, glob, sys

import numpy as np
import pandas as pd

from bench.datasets import DATASETS
from bench.metrics import auc, eer, wilson
from pad.pipeline import CONFIG

IN_SCOPE = ["print", "print_cut", "replay_phone", "replay_monitor", "replay_mixed"]
LIMITS = {"apcer": 0.10, "bpcer": 0.15}


def load(folder):
    files = sorted(glob.glob(f"{folder}/*.csv.gz"))
    d = pd.concat([pd.read_csv(f, dtype={"clip": str}) for f in files], ignore_index=True)
    first = d.drop_duplicates("clip").set_index("clip")["dataset"]
    d = d[d["dataset"].values == first.loc[d["clip"]].values].copy()
    vendor = d["dataset"].map(lambda k: DATASETS[k][2])
    half = d["clip"].map(lambda c: int(c[:8], 16) % 2 == 0)
    d["split"] = np.where(vendor == "axon", "A", np.where(half, "select", "FINAL"))
    return d


def verdicts(d, by):
    """One row per presentation; no face found means no access, i.e. a rejection."""
    g = d.groupby(["split", "dataset", "clip", "attack", "species", "video"] + by, as_index=False).agg(logit=("logit", "mean"), face=("face", "max"))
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
    names = {"FINAL": "**FINAL: unseen vendor, untouched half**", "select": "Unseen vendor, design half", "A": "Training vendor (optimistic)"}
    print(f"Threshold {CONFIG['threshold']}. Clips: {clip['clip'].nunique()}, frames: {len(clean)}.\n")
    for title, g in (("Whole clip (up to 12 frames)", clip), ("First verdict (3 frames)", burst)):
        print(f"### {title}\n\n| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |\n|---|---|---|---|---|---|---|")
        for s in ("FINAL", "select", "A"):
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
    r = rates(unseen); ap_, bp = r["acc"] / r["att"], r["rej"] / r["live"]
    ok = ap_ <= LIMITS["apcer"] and bp <= LIMITS["bpcer"]
    print(f"\nGate on the unseen vendor: APCER {100 * ap_:.1f} % (limit {100 * LIMITS['apcer']:.0f} %), BPCER {100 * bp:.1f} % (limit {100 * LIMITS['bpcer']:.0f} %): {'PASS' if ok else 'FAIL'}")
    if a.gate and not ok: sys.exit(1)


if __name__ == "__main__":
    main()
