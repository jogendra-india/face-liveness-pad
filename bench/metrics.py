"""ISO/IEC 30107-3 metrics. score: higher = more likely an attack. A presentation is accepted when score < threshold."""
import numpy as np


def apcer(score, species, thr):
    """Worst-species APCER and the per-species table."""
    table = {s: float(np.mean(score[species == s] < thr)) for s in np.unique(species)}
    return max(table.values()), table


def bpcer(live, thr):
    return float(np.mean(live >= thr))


def eer(live, attack):
    grid = np.unique(np.concatenate([live, attack]))
    far = np.searchsorted(np.sort(attack), grid, side="left") / len(attack)
    frr = 1 - np.searchsorted(np.sort(live), grid, side="left") / len(live)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(grid[i])


def auc(live, attack):
    s = np.sort(live)
    return float(np.mean((np.searchsorted(s, attack, "left") + np.searchsorted(s, attack, "right")) / 2) / len(s))


def threshold_at_bpcer(live, target):
    """Smallest threshold that rejects at most `target` of the live presentations."""
    s = np.sort(live)[::-1]
    k = int(np.floor(target * len(s)))
    return float(np.nextafter(s[k], np.inf)) if k < len(s) else float(s[-1])


def wilson(p, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
