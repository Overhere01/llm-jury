"""Turn out/metrics.json into results.md and the README's results table.

Usage:
    uv run python make_report.py              (or: make report)

Reads the metrics that compute_agreement.py wrote and writes:

    results.md   the full results: agreement with the hand labels for the jury,
                 each juror and the jury after review; agreement between jurors;
                 workload, spot checks, self-check and time; and the caveats
    README.md    a short results table between the <!-- results:start --> and
                 <!-- results:end --> markers, added before "## Run it" the first
                 time; nothing else in the README is touched

Both are marked preliminary until every flagged item is reviewed and the
self-check is in. Only totals are published: no per-item scores.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_METRICS = ROOT / "out" / "metrics.json"
DEFAULT_RESULTS = ROOT / "results.md"
DEFAULT_README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

SEAT_NAMES = {
    "gemma": "Gemma 3 27B alone (citewise's current single judge)",
    "llama": "Llama 3.1 8B alone",
    "mistral": "Mistral Small 3.2 24B alone",
}


def num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def kappa_cell(m: dict) -> str:
    if m["kappa"] is None:
        return "undefined"
    ci = f" ({num(m['kappa_95'][0])} to {num(m['kappa_95'][1])})" if m.get("kappa_95") else ""
    return f"{num(m['kappa'])}{ci}"


def row(name: str, m: dict | None, note: str = "") -> str:
    if not m:
        return f"| {name} | {note or 'pending'} | | | |"
    return f"| {name} | {kappa_cell(m)} | {pct(m['exact'])} | {pct(m['within_one'])} | {num(m['mean_score'])} |"


def overlaps(a: dict, b: dict) -> bool:
    """Whether two kappa intervals overlap (or either is missing)."""
    if not a.get("kappa_95") or not b.get("kappa_95"):
        return True
    return a["kappa_95"][0] <= b["kappa_95"][1] and b["kappa_95"][0] <= a["kappa_95"][1]


def status(m: dict) -> tuple[bool, list[str]]:
    missing = []
    review = m["review"]
    if not review["complete"]:
        missing.append(f"{review['flagged'] - review['reviewed']} of {review['flagged']} flagged items still to review")
    if not m.get("self_check"):
        missing.append("the labeller's self-check")
    return not missing, missing


def headline(m: dict) -> list[str]:
    """Plain-language findings, worked out from the numbers rather than written by hand."""
    jury, jurors = m["jury_vs_human"], m["juror_vs_human"]
    lines = []
    best_seat = max(jurors, key=lambda s: jurors[s]["kappa"] if jurors[s]["kappa"] is not None else -2)
    best = jurors[best_seat]
    if jury["kappa"] is not None and best["kappa"] is not None:
        verb = "above" if jury["kappa"] > best["kappa"] else "below" if jury["kappa"] < best["kappa"] else "level with"
        same = all(overlaps(jury, j) for j in jurors.values())
        lines.append(
            f"The jury's kappa with the hand labels is {num(jury['kappa'])}, {verb} its best single member "
            f"({best_seat}, {num(best['kappa'])})"
            + (". Every 95% interval overlaps, so 50 items cannot tell the jury and its members apart."
               if same else ".")
        )
    if "gemma" in jurors:
        g = jurors["gemma"]
        lines.append(
            f"Against citewise's current single judge, Gemma 3 27B on the same rubric: jury {num(jury['kappa'])}, "
            f"Gemma alone {num(g['kappa'])}; exact agreement {pct(jury['exact'])} vs {pct(g['exact'])}."
        )
    higher, lower = jury["higher"], jury["lower"]
    direction = (
        f"Of the {higher + lower} items where it differs, it scores higher than the hand label on {higher} "
        f"and lower on {lower}." if higher + lower else "It never differs from the hand label."
    )
    lines.append(
        f"The jury is within one point of the hand label on {pct(jury['within_one'])} of items and matches it "
        f"exactly on {pct(jury['exact'])}. {direction}"
    )
    lines.append(f"The jury settled {pct(m['auto_settled_share'])} of items without a human.")
    return lines


def results_md(m: dict) -> str:
    final, missing = status(m)
    s = m["settings"]
    jurors = s["jurors"]
    dist = m["label_distribution"]
    out = ["# Results", ""]
    if not final:
        out += [f"> **Preliminary.** Still to come: {'; '.join(missing)}. Rerun `make metrics report` once {"it is" if len(missing) == 1 else "they are"} done.", ""]
    out += [
        f"Jury run {m['run_id']}, finished {m['run_finished'][:10]}: {m['items']} citewise answers (`qwen3:8b`) "
        f"on the FDA Food Code, scored 1–5 by three local models and by hand.",
        "",
        "## Headline",
        "",
        *[f"- {line}" for line in headline(m)],
        "",
        "## Agreement with the hand labels",
        "",
        "Quadratic-weighted Cohen's kappa (bootstrap 95% interval), the share of items with the same score, the share "
        "within one point, and the average score.",
        "",
        "| Rater | Kappa (95% interval) | Exact | Within one | Mean |",
        "| --- | --- | --- | --- | --- |",
        row("**Jury** (median of three)", m["jury_vs_human"]),
        *[row(SEAT_NAMES.get(seat, seat), mm) for seat, mm in m["juror_vs_human"].items()],
        row("Jury + human review", m["review"]["system_vs_human"],
            f"pending ({m['review']['reviewed']} of {m['review']['flagged']} flagged items reviewed)"),
        f"| Hand labels | | | | {num(m['human_mean'])} |",
        "",
        "## Agreement between jurors",
        "",
        "| Pair | Kappa |",
        "| --- | --- |",
        *[f"| {pair.replace('-', ' / ')} | {num(k)} |" for pair, k in m["juror_vs_juror"].items()],
        "",
        "## Workload and trust",
        "",
        f"- **Auto-settled:** {pct(m['auto_settled_share'])} of items. The jury agreed "
        f"({'all three within one point' if s['agree'] == 'within1' else 'identical scores'}), so no human was needed.",
        f"- **Sent to a human:** {m['review']['flagged']} items: every split verdict plus a {s['spot_check']:.0%} spot "
        f"check of agreed items.",
    ]
    sc = m["spot_check"]
    out.append(
        f"- **Spot-check error rate:** {pct(sc['error_rate'])} ({sc['changed']} of {sc['reviewed']} spot-checked items "
        f"re-scored)." if sc["reviewed"] else
        f"- **Spot-check error rate:** pending ({sc['of']} spot checks not yet reviewed)."
    )
    self_check = m.get("self_check")
    out.append(
        f"- **Labeller self-check:** {pct(self_check['exact'])} exact and {pct(self_check['within_one'])} within one "
        f"point on {self_check['n']} items re-scored days later (kappa {kappa_cell(self_check)}). This is the "
        f"ceiling a jury can reasonably reach." if self_check else
        "- **Labeller self-check:** pending."
    )
    t = m["seconds_per_item"]
    out += [
        "",
        "## Time on a laptop",
        "",
        "Seconds per item on an Apple M5 Pro (64 GB), jurors run one after another:",
        "",
        "| Juror | Model | Seconds per item |",
        "| --- | --- | --- |",
        *[f"| {seat} | `{jurors[seat]}` | {t[seat]} |" for seat in jurors if seat in t],
        f"| **Whole jury** | | **{t['jury_total']}** |",
        "",
        "## Caveats",
        "",
        f"- **Small, skewed sample.** {m['items']} items, and the hand labels are mostly 5 "
        f"({', '.join(f'{k}: {v}' for k, v in dist.items())}). With so little spread, one item can move kappa a lot, "
        f"which is why the intervals are wide and the percentages sit beside kappa.",
        "- **One labeller,** who also wrote the questions and expected answers. Labels were made before the jury ran, "
        "without seeing any model score.",
        f"- **Jurors saw the expected answer**, as the labeller did." if s.get("reference_answer") else
        "- **Jurors did not see the expected answer**, though the labeller did.",
        f"- **Settings:** temperature {s['temperature']}, seed {s['seed']}, context {s['num_ctx']} tokens for every "
        f"juror. No Qwen model sits on the jury, because `qwen3:8b` wrote the answers.",
        "- **Self-check sample swapped.** Four of the ten self-check items first drawn (Q01, Q08, Q10, Q35) were "
        "re-graded in the review queue before the self-check, so they were replaced by a fresh draw with the same "
        "seed from items the labeller had not seen again (see `SEEN_BEFORE_SELF_CHECK` in `prepare_labels.py`).",
        f"- **Unsure labels:** {len(m['unsure_items'])} of {m['items']} hand labels "
        f"{'was' if len(m['unsure_items']) == 1 else 'were'} marked unsure.",
        "",
        "Generated by `make_report.py` from `out/metrics.json`.",
        "",
    ]
    return "\n".join(out)


def readme_block(m: dict) -> str:
    final, missing = status(m)
    lines = [START, "", "## Results", ""]
    if not final:
        lines += [f"> **Preliminary:** {'; '.join(missing)}.", ""]
    lines += [
        f"{m['items']} citewise answers, scored by the jury and by hand. Quadratic-weighted kappa with the hand labels "
        "(95% interval):",
        "",
        "| Rater | Kappa | Exact | Within one |",
        "| --- | --- | --- | --- |",
        f"| **Jury** | {kappa_cell(m['jury_vs_human'])} | {pct(m['jury_vs_human']['exact'])} | "
        f"{pct(m['jury_vs_human']['within_one'])} |",
        *[f"| {seat} alone | {kappa_cell(mm)} | {pct(mm['exact'])} | {pct(mm['within_one'])} |"
          for seat, mm in m["juror_vs_human"].items()],
        "",
        f"The jury settled {pct(m['auto_settled_share'])} of items on its own, at {m['seconds_per_item']['jury_total']} "
        "seconds per item on a MacBook Pro. Full results and caveats: [results.md](results.md).",
        "",
        END,
    ]
    return "\n".join(lines)


def update_readme(path: Path, block: str) -> None:
    text = path.read_text(encoding="utf-8")
    if START in text and END in text:
        before, rest = text.split(START, 1)
        after = rest.split(END, 1)[1]
        text = before + block + after
    elif "## Run it" in text:
        text = text.replace("## Run it", block + "\n\n## Run it", 1)
    else:
        sys.exit(f"{path}: no results markers and no '## Run it' heading to put them before.")
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS, help="from compute_agreement.py (JSON)")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="where to write the full results")
    parser.add_argument("--readme", type=Path, default=DEFAULT_README, help="README to update")
    args = parser.parse_args()

    if not args.metrics.exists():
        sys.exit(f"{args.metrics} is missing: run compute_agreement.py first.")
    m = json.loads(args.metrics.read_text(encoding="utf-8"))
    dist = {int(k): v for k, v in m["label_distribution"].items()}
    m["human_mean"] = sum(k * v for k, v in dist.items()) / sum(dist.values())

    args.results.write_text(results_md(m), encoding="utf-8")
    update_readme(args.readme, readme_block(m))
    final, missing = status(m)
    print(f"Wrote {args.results} and updated {args.readme}" + ("" if final else f" (preliminary: {'; '.join(missing)})"))


if __name__ == "__main__":
    main()
