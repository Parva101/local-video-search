"""Score NA-VMR runs: every arm from one set of recorded replies, with video-grouped bootstrap CIs.

Arms (all from the same calls):
  D0  grounding prompt alone: the localize reply's interval, or no answer if it gave none.
  D1  direct self-rejection: the decide reply alone (its own interval, or 'not present').
  H0  harness without rescue: presence from decide, boundaries from localize.
  H   full harness as run: the recorded status and interval (rescue included).
A row with an error counts against every arm: a miss on a positive, a non-rejection on a negative.
A record's optional "weight" (default 1) is how many identical rows of the split it stands for; the
NA-VMR OOD test split repeats each distinct negative 2-3 times, so weighted rates match its 3,720-row
denominator. RA_OOD_distinct counts each distinct OOD negative once.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video_search import grounding

ARMS = ("D0", "D1", "H0", "H")
# Verbatim from Flanagan, Damen, Wray, "Moment of Untruth", WACV 2025, Table 2 (Charades-STA):
# R1@0.5, R1@0.7, rejection accuracy in-domain, out-of-domain (percent).
PUBLISHED = {
    "UniVTG": (60.22, 38.55, 0.00, 0.00), "UniVTG-SVM": (53.47, 33.49, 35.89, 50.40),
    "UniVTG-NA": (55.54, 35.11, 64.11, 100.00), "CG-DETR": (57.53, 35.67, 0.00, 0.00),
    "CG-DETR-SVM": (43.79, 28.44, 82.9, 74.52), "CG-DETR-NA": (50.05, 32.34, 71.96, 100.00),
    "QD-DETR": (59.11, 36.75, 0.00, 0.00), "QD-DETR-SVM": (46.67, 30.05, 76.91, 81.59),
    "QD-DETR-NA": (55.19, 34.89, 55.91, 100.00),
}


def iou(left, right):
    inter = max(0.0, min(left[1], right[1]) - max(left[0], right[0]))
    union = max(left[1], right[1]) - min(left[0], right[0])
    return inter / union if union > 0 else 0.0


def predictions(record):
    """Return {arm: (start, end) or None} for one record; errors predict nothing and are flagged."""
    if "error" in record:
        return None
    result, end = record["result"], record["duration_probe"]
    localized = result["replies"]["localize"]["parsed"]
    decided = result["replies"]["decide"]["parsed"]

    def span(parsed):
        if parsed is None or parsed.get("kind") != "interval":
            return None
        mapped = grounding.to_source(parsed, 0.0, end)
        return (mapped["start_seconds"], mapped["end_seconds"])

    h0 = grounding.decide(localized, decided, None)
    return {"D0": span(localized), "D1": span(decided), "H0": span(h0["interval"]),
            "H": (result["interval"]["start_seconds"], result["interval"]["end_seconds"]) if result["status"] == "match" else None}


def per_row(records):
    """One scored row per key: per-arm IoU (positives) or rejected flag (negatives); errors fail every arm."""
    rows = []
    for record in records:
        predicted = predictions(record)
        row = {"vid": record["vid"], "kind": record["kind"], "error": predicted is None, "weight": record.get("weight", 1)}
        for arm in ARMS:
            value = None if predicted is None else predicted[arm]
            if record["kind"] == "pos":
                row[arm] = 0.0 if value is None or predicted is None else iou(value, record["relevant_windows"][0])
            else:
                row[arm] = predicted is not None and value is None
        rows.append(row)
    return rows


def metrics(rows):
    out = {}
    pos = [r for r in rows if r["kind"] == "pos"]
    ids = [r for r in rows if r["kind"] == "id"]
    ood = [r for r in rows if r["kind"] == "ood"]

    def pct(subset, value, weighted=True):
        total = sum(r["weight"] if weighted else 1 for r in subset)
        return 100.0 * sum((r["weight"] if weighted else 1) * value(r) for r in subset) / total if total else float("nan")

    for arm in ARMS:
        m = {"R1@0.3": pct(pos, lambda r: r[arm] >= 0.3), "R1@0.5": pct(pos, lambda r: r[arm] >= 0.5),
             "R1@0.7": pct(pos, lambda r: r[arm] >= 0.7), "mIoU": pct(pos, lambda r: r[arm]),
             "RA_ID": pct(ids, lambda r: r[arm]), "RA_OOD": pct(ood, lambda r: r[arm]),
             "RA_OOD_distinct": pct(ood, lambda r: r[arm], weighted=False)}
        m["balanced_ID"] = (m["R1@0.5"] + m["RA_ID"]) / 2
        m["balanced_OOD"] = (m["R1@0.5"] + m["RA_OOD"]) / 2
        out[arm] = m
    return out


def bootstrap(rows, reps, seed):
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["vid"]].append(row)
    videos = sorted(by_video)
    rng = random.Random(seed)
    samples = []
    for _ in range(reps):
        drawn = [row for _ in videos for row in by_video[videos[rng.randrange(len(videos))]]]
        samples.append(metrics(drawn))
    return samples


def interval(values):
    ordered = sorted(values)
    return ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--rows", type=Path, help="Expected rows; every one must have a record")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    latest = {}
    for line in args.records.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        latest[record["key"]] = record
    if args.rows:
        expected = {f"{r['kind']}|{r['qid']}|{r['vid']}" for r in map(json.loads, args.rows.read_text(encoding="utf-8").splitlines())}
        missing = expected - set(latest)
        if missing:
            raise SystemExit(f"{len(missing)} expected rows have no record; finish the run before scoring")
    records = list(latest.values())
    rows = per_row(records)
    point = metrics(rows)
    samples = bootstrap(rows, args.reps, args.seed)
    keys = ("R1@0.3", "R1@0.5", "R1@0.7", "mIoU", "RA_ID", "RA_OOD", "RA_OOD_distinct", "balanced_ID", "balanced_OOD")
    report = {"counts": {kind: sum(r["kind"] == kind for r in rows) for kind in ("pos", "id", "ood")},
              "weighted_counts": {kind: sum(r["weight"] for r in rows if r["kind"] == kind) for kind in ("pos", "id", "ood")},
              "videos": len({r["vid"] for r in rows}),
              "errors": {kind: sum(r["error"] and r["kind"] == kind for r in rows) for kind in ("pos", "id", "ood")},
              "rescue_calls": sum(1 for r in records if r.get("rescue")),
              "reasons": dict(sorted(((reason, sum(1 for r in records if "result" in r and r["result"]["reason"] == reason))
                                     for reason in {r["result"]["reason"] for r in records if "result" in r}))),
              "bootstrap": {"reps": args.reps, "seed": args.seed, "unit": "video"},
              "arms": {arm: {k: {"value": round(point[arm][k], 2), "ci95": [round(v, 2) for v in interval([s[arm][k] for s in samples])]}
                             for k in keys} for arm in ARMS},
              "paired": {f"{a}-{b}": {k: {"value": round(point[a][k] - point[b][k], 2),
                                          "ci95": [round(v, 2) for v in interval([s[a][k] - s[b][k] for s in samples])]}
                                      for k in keys}
                         for a, b in (("H", "D1"), ("H", "H0"), ("H0", "D1"), ("H", "D0"))},
              "published_charades_navmr": {name: dict(zip(("R1@0.5", "R1@0.7", "RA_ID", "RA_OOD"), values))
                                           for name, values in PUBLISHED.items()}}
    for name, (r5, r7, ra_id, ra_ood) in PUBLISHED.items():
        report["published_charades_navmr"][name]["balanced_ID"] = round((r5 + ra_id) / 2, 3)
        report["published_charades_navmr"][name]["balanced_OOD"] = round((r5 + ra_ood) / 2, 3)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"rows {report['counts']} videos {report['videos']} errors {report['errors']} rescue calls {report['rescue_calls']}")
    print("arm  " + "  ".join(f"{k:>18}" for k in keys))
    for arm in ARMS:
        cells = [f"{point[arm][k]:6.2f} [{report['arms'][arm][k]['ci95'][0]:5.1f},{report['arms'][arm][k]['ci95'][1]:5.1f}]" for k in keys]
        print(f"{arm:4} " + "  ".join(f"{c:>18}" for c in cells))
    for pair, values in report["paired"].items():
        print(f"{pair:6} " + "  ".join(f"{values[k]['value']:+6.2f} [{values[k]['ci95'][0]:+5.1f},{values[k]['ci95'][1]:+5.1f}]" for k in keys))


if __name__ == "__main__":
    main()
