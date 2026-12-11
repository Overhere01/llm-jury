"""Measure how well the jury agrees with the hand labels, and what it costs.

Usage:
    uv run python compute_agreement.py                    # newest finished jury run
    uv run python compute_agreement.py --run 1 --self-check data/labels/self_check.csv

Reads the hand labels (a CSV export of the labelling sheet's Labels tab, or
data/labels/hand_labels.csv), the jury's scores and verdicts in out/jury.sqlite,
and, if given, a CSV export of the Self-check tab. Columns are found by their
header names, so the sheet's column order doesn't matter, and rows above the
header (the sheet's summary counters) are skipped.

Prints the results and writes them to out/metrics.json for make_report.py:

    jury vs you          quadratic-weighted Cohen's kappa, exact and within-one
                         agreement, with a bootstrap 95% interval for kappa
    each juror vs you    the same, so the jury can be set against its best member;
                         the Gemma seat is citewise's current single judge
    juror vs juror       pairwise kappa
    jury + review vs you the final scores after the human review queue
    auto-settled share   items the jury settled without a human
    spot-check errors    agreed items you re-scored differently in the review queue
    self-check           your own consistency, when the Self-check tab is filled in
    time                 seconds per item, per juror and for the whole jury

With 50 items and most labels at 5, kappa is unstable (one row can move it a lot),
so the agreement percentages and the interval are reported alongside it.
"""

import argparse
import csv
import itertools
import json
import random
import sqlite3
import statistics
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent
DEFAULT_LABELS = ROOT / "data" / "labels" / "hand_labels.csv"
DEFAULT_DB = ROOT / "out" / "jury.sqlite"
DEFAULT_OUT = ROOT / "out" / "metrics.json"
SCALE = [1, 2, 3, 4, 5]
BOOTSTRAP = 2000
SEED = 31


def read_sheet_csv(path: Path, needed: dict[str, str]) -> list[dict]:
    """Rows under the header row, keyed by `needed`'s short names.

    `needed` maps a short name to the start of a header ("score": "Your score").
    The header row is the first row whose first cell is "ID".
    """
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    try:
        start = next(i for i, row in enumerate(rows) if row and row[0].strip() == "ID")
    except StopIteration:
        sys.exit(f"{path}: no header row starting with 'ID'.")
    header = [h.strip() for h in rows[start]]
    columns = {}
    for short, prefix in needed.items():
        found = [i for i, h in enumerate(header) if h.startswith(prefix)]
        if not found:
            sys.exit(f"{path}: no column starting with {prefix!r} (header: {header}).")
        columns[short] = found[0]
    return [
        {short: row[i].strip() if i < len(row) else "" for short, i in columns.items()}
        for row in rows[start + 1:]
        if row and row[0].strip()
    ]


def to_score(text: str, where: str) -> int | None:
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        sys.exit(f"{where}: {text!r} is not a score.")
    if value not in SCALE:
        sys.exit(f"{where}: {text!r} is not a whole number from 1 to 5.")
    return int(value)


def load_labels(path: Path) -> dict[str, dict]:
    rows = read_sheet_csv(path, {"id": "ID", "score": "Your score", "unsure": "Unsure"})
    labels = {}
    for row in rows:
        score = to_score(row["score"], f"{path.name} {row['id']}")
        if score is None:
            sys.exit(f"{path.name}: {row['id']} has no score. Finish labelling first.")
        labels[row["id"]] = {"score": score, "unsure": row["unsure"].upper() == "TRUE"}
    return labels


def load_self_check(path: Path) -> list[tuple[str, int, int]]:
    rows = read_sheet_csv(path, {"id": "ID", "first": "First score", "again": "Re-score"})
    pairs = []
    for row in rows:
        first, again = to_score(row["first"], path.name), to_score(row["again"], path.name)
        if first is not None and again is not None:
            pairs.append((row["id"], first, again))
    return pairs


def pick_run(db: sqlite3.Connection, run_id: int | None) -> tuple[int, dict, str]:
    """The run's id, settings and finish time."""
    if run_id is None:
        row = db.execute("SELECT run_id, settings, finished FROM runs WHERE finished IS NOT NULL ORDER BY run_id DESC").fetchone()
    else:
        row = db.execute("SELECT run_id, settings, finished FROM runs WHERE run_id = ? AND finished IS NOT NULL", (run_id,)).fetchone()
    if not row:
        sys.exit("No finished jury run" + (f" {run_id}" if run_id else "") + " in the database.")
    return row[0], json.loads(row[1]), row[2]


def kappa(a: list[int], b: list[int]) -> float | None:
    """Quadratic-weighted kappa on the fixed 1-5 scale; None when it is undefined (one rater never varies)."""
    if len(set(a)) == 1 and len(set(b)) == 1:
        return None
    value = cohen_kappa_score(a, b, labels=SCALE, weights="quadratic")
    return None if value != value else round(float(value), 3)  # NaN -> None


def interval(a: list[int], b: list[int]) -> list[float] | None:
    """Bootstrap 95% interval for kappa, resampling items with a fixed seed."""
    rng = random.Random(SEED)
    n = len(a)
    values = []
    for _ in range(BOOTSTRAP):
        idx = [rng.randrange(n) for _ in range(n)]
        k = kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            values.append(k)
    if len(values) < BOOTSTRAP / 2:
        return None
    values.sort()
    return [round(values[int(0.025 * len(values))], 3), round(values[int(0.975 * len(values)) - 1], 3)]


def compare(rater: list[int], human: list[int]) -> dict:
    n = len(human)
    return {
        "kappa": kappa(rater, human),
        "kappa_95": interval(rater, human),
        "exact": round(sum(r == h for r, h in zip(rater, human)) / n, 3),
        "within_one": round(sum(abs(r - h) <= 1 for r, h in zip(rater, human)) / n, 3),
        "mean_score": round(statistics.mean(rater), 2),
        "higher": sum(r > h for r, h in zip(rater, human)),   # items scored above the hand label
        "lower": sum(r < h for r, h in zip(rater, human)),
        "n": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="hand labels: Labels tab export (CSV)")
    parser.add_argument("--self-check", type=Path, help="Self-check tab export (CSV), once you have re-scored")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="jury results (SQLite)")
    parser.add_argument("--run", type=int, help="jury run id (default: newest finished run)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to write the metrics (JSON)")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    db = sqlite3.connect(args.db)
    run_id, settings, finished = pick_run(db, args.run)
    seats = list(settings["jurors"])

    scores: dict[str, dict[str, int | None]] = {}
    seconds: dict[str, list[float]] = {seat: [] for seat in seats}
    for item_id, seat, score, secs in db.execute(
        "SELECT item_id, juror, score, seconds FROM scores WHERE run_id = ?", (run_id,)
    ):
        scores.setdefault(item_id, {})[seat] = score
        seconds.setdefault(seat, []).append(secs)
    verdicts = {
        row[0]: {"jury": row[1], "agreed": row[2], "review": row[3], "human": row[4]}
        for row in db.execute(
            "SELECT item_id, jury_score, agreed, review, human_score FROM verdicts WHERE run_id = ?", (run_id,)
        )
    }

    # Items every juror scored and you labelled; anything else is reported, not silently dropped.
    ids = sorted(i for i in verdicts if i in labels and verdicts[i]["jury"] is not None)
    left_out = sorted(set(verdicts) - set(ids)) + sorted(set(labels) - set(verdicts))
    human = [labels[i]["score"] for i in ids]
    jury = [int(verdicts[i]["jury"]) for i in ids]  # the median of three integers is an integer

    results = {
        "run_id": run_id,
        "run_finished": finished,
        "settings": settings,
        "items": len(ids),
        "left_out": left_out,
        "label_distribution": {s: human.count(s) for s in SCALE},
        "unsure_items": sorted(i for i in ids if labels[i]["unsure"]),
        "jury_vs_human": compare(jury, human),
        "juror_vs_human": {seat: compare([scores[i][seat] for i in ids], human) for seat in seats},
        "juror_vs_juror": {
            f"{a}-{b}": kappa([scores[i][a] for i in ids], [scores[i][b] for i in ids])
            for a, b in itertools.combinations(seats, 2)
        },
    }

    # Jury plus the review queue: your review score wherever you gave one.
    reviewed = [i for i in ids if verdicts[i]["human"] is not None]
    final = [verdicts[i]["human"] if verdicts[i]["human"] is not None else int(verdicts[i]["jury"]) for i in ids]
    flagged = [i for i in ids if verdicts[i]["review"]]
    results["review"] = {
        "flagged": len(flagged),
        "reviewed": len(reviewed),
        "complete": len(reviewed) == len(flagged),
        "system_vs_human": compare(final, human) if reviewed else None,
    }

    agreed = [i for i in ids if verdicts[i]["agreed"] == 1]
    results["auto_settled_share"] = round(len(agreed) / len(ids), 3)

    spot = [i for i in ids if verdicts[i]["review"] == "spot_check" and verdicts[i]["human"] is not None]
    results["spot_check"] = {
        "reviewed": len(spot),
        "of": sum(verdicts[i]["review"] == "spot_check" for i in ids),
        "changed": sum(verdicts[i]["human"] != int(verdicts[i]["jury"]) for i in spot),
        "error_rate": round(sum(verdicts[i]["human"] != int(verdicts[i]["jury"]) for i in spot) / len(spot), 3) if spot else None,
    }

    if args.self_check:
        pairs = load_self_check(args.self_check)
        results["self_check"] = (
            {**compare([p[2] for p in pairs], [p[1] for p in pairs]), "ids": [p[0] for p in pairs]} if pairs else None
        )

    per_item = {seat: round(statistics.mean(v), 1) for seat, v in seconds.items() if v}
    results["seconds_per_item"] = {**per_item, "jury_total": round(sum(per_item.values()), 1)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print_summary(results)
    print(f"\nWrote {args.out}")


def fmt(m: dict | None) -> str:
    if not m:
        return "n/a"
    k = "undefined" if m["kappa"] is None else f"{m['kappa']:.2f}"
    ci = f" [{m['kappa_95'][0]:.2f}, {m['kappa_95'][1]:.2f}]" if m["kappa_95"] else ""
    return f"kappa {k}{ci}  exact {m['exact']:.0%}  within one {m['within_one']:.0%}  mean {m['mean_score']}"


def print_summary(r: dict) -> None:
    print(f"Run {r['run_id']}: {r['items']} items compared" + (f"; left out {r['left_out']}" if r["left_out"] else ""))
    print(f"Your labels: {r['label_distribution']}  (unsure: {len(r['unsure_items'])})\n")
    print(f"{'Jury (median)':<16} {fmt(r['jury_vs_human'])}")
    for seat, m in r["juror_vs_human"].items():
        print(f"{seat + ' alone':<16} {fmt(m)}")
    review = r["review"]
    print(f"{'Jury + review':<16} {fmt(review['system_vs_human'])}  ({review['reviewed']} of {review['flagged']} flagged items reviewed)")
    print("\nJuror vs juror kappa: " + ", ".join(
        f"{pair} {'undefined' if k is None else f'{k:.2f}'}" for pair, k in r["juror_vs_juror"].items()))
    print(f"Auto-settled: {r['auto_settled_share']:.0%} of items")
    s = r["spot_check"]
    print(f"Spot checks: {s['reviewed']} of {s['of']} reviewed" +
          (f", {s['changed']} changed ({s['error_rate']:.0%})" if s["reviewed"] else ""))
    if "self_check" in r:
        print(f"Self-check: {fmt(r['self_check'])}")
    t = r["seconds_per_item"]
    print("Seconds per item: " + ", ".join(f"{k} {v}" for k, v in t.items()))


if __name__ == "__main__":
    main()
