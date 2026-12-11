"""Turn a saved citewise eval run into the files for hand labelling and the jury.

Usage:
    uv run python prepare_labels.py
    uv run python prepare_labels.py --run data/citewise/run_qwen3_8b.json --seed 31

Reads the citewise question set and one saved run of answers to it, and writes:

    out/labels_import.csv   ID, Question, citewise answer, Cited page: paste into
                            the Labels tab of the labelling sheet. It holds no model
                            scores and no expected answers, so labelling stays blind.
    out/items.jsonl         One item per question for run_jury.py: the answer, the
                            pages citewise retrieved and cited, the full text of the
                            retrieved pages in rank order ("contexts", what the answer
                            model read), the expected answer, and the run's own RAGAS
                            scores, kept for reference only.
    out/self_check_ids.txt  The IDs to re-score a few days after labelling (the
                            Self-check tab), drawn with a fixed seed so a rerun picks
                            the same ones. Items re-graded in the review queue before
                            the self-check are swapped out (SEEN_BEFORE_SELF_CHECK).

IDs are Q01, Q02, ... in the line order of the question file, which must match the
order of the run's results; the script stops if it does not.

Page text comes from data/citewise/pages.json, written once by extract_pages.py; the
script stops if a retrieved page is missing from it.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "data" / "citewise" / "run_qwen3_8b.json"
DEFAULT_QUESTIONS = ROOT / "data" / "citewise" / "questions.jsonl"
DEFAULT_PAGES = ROOT / "data" / "citewise" / "pages.json"
DEFAULT_OUT = ROOT / "out"

RAGAS_FIELDS = ("faithfulness", "answer_relevancy", "context_precision", "answer_correctness")


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        run = json.load(f)
    if "results" not in run:
        sys.exit(f"{path} has no 'results': is it a citewise eval run file?")
    return run


def check_alignment(questions: list[dict], results: list[dict]) -> None:
    """Stop unless the run answers exactly these questions, in this order."""
    if len(questions) != len(results):
        sys.exit(f"The question file has {len(questions)} questions but the run has {len(results)} results.")
    for n, (q, r) in enumerate(zip(questions, results), start=1):
        if q["question"].strip() != r["question"].strip():
            sys.exit(f"Question {n} differs between the question file and the run:\n  {q['question']!r}\n  {r['question']!r}")


def make_ids(count: int) -> list[str]:
    width = max(2, len(str(count)))
    return [f"Q{n:0{width}d}" for n in range(1, count + 1)]


def cited_page_text(pages: list) -> str:
    """'67', '66, 67', or '' when the answer cites nothing (a refusal, say)."""
    return ", ".join(str(p) for p in pages or [])


def load_pages(path: Path) -> dict[str, str]:
    if not path.exists():
        sys.exit(f"{path} is missing: run extract_pages.py first (see its docstring).")
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def contexts(item_id: str, keys: list[str], pages: dict[str, str]) -> list[str]:
    """The full pages the answer model was given, in rank order."""
    missing = [k for k in keys if k not in pages]
    if missing:
        sys.exit(f"{item_id}: pages not in the page file: {', '.join(missing)}. Rerun extract_pages.py for this run.")
    return [pages[k] for k in keys]


def build_items(ids: list[str], questions: list[dict], results: list[dict], run_file: str,
                pages: dict[str, str]) -> list[dict]:
    items = []
    for item_id, q, r in zip(ids, questions, results):
        if r.get("error"):
            sys.exit(f"{item_id} has an answer error in the run ({r['error']!r}); rerun citewise for it first.")
        keys = r.get("retrieved_keys") or []
        items.append(
            {
                "id": item_id,
                "question": q["question"],
                "answer": r["answer"],
                "cited_pages": r.get("cited_pages") or [],
                "retrieved_keys": keys,
                "contexts": contexts(item_id, keys, pages),
                "expected_answer": q.get("expected_answer"),
                "source_page": q.get("source_page"),
                "answerable": q.get("expected_answer") is not None,
                "refused": r.get("refused"),
                "source_run": run_file,
                "ragas": {k: r.get(k) for k in RAGAS_FIELDS},
            }
        )
    return items


def write_labels_csv(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Question", "citewise answer", "Cited page"])
        for item in items:
            writer.writerow([item["id"], item["question"], item["answer"], cited_page_text(item["cited_pages"])])


def write_items(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# Items re-graded in the review queue (run 1) before the self-check was done. The
# labeller saw them again, and for some the jurors' reasoning, so they can't test
# consistency: any self-check pick among them is replaced by a fresh draw (same
# seed) from the items not seen. Original picks: Q01 Q03 Q08 Q09 Q10 Q26 Q31 Q35
# Q44 Q48; Q01, Q08, Q10 and Q35 were replaced on 2026-12-11.
SEEN_BEFORE_SELF_CHECK = {"Q01", "Q08", "Q10", "Q19", "Q27", "Q32", "Q35"}


def pick_self_check(ids: list[str], count: int, seed: int, exclude: set[str] = frozenset()) -> list[str]:
    if count > len(ids):
        sys.exit(f"Cannot pick {count} self-check IDs from {len(ids)} items.")
    first = random.Random(seed).sample(ids, count)
    kept = [i for i in first if i not in exclude]
    pool = [i for i in ids if i not in first and i not in exclude]
    if count - len(kept) > len(pool):
        sys.exit(f"Not enough unseen items to replace {count - len(kept)} self-check IDs.")
    replacements = random.Random(seed).sample(pool, count - len(kept))
    return sorted(kept + replacements)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="saved citewise eval run (JSON)")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="citewise question file (JSONL)")
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES, help="page texts from extract_pages.py (JSON)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--seed", type=int, default=31, help="seed for the self-check sample (default 31)")
    parser.add_argument("--self-check", type=int, default=10, help="how many IDs to re-score (default 10)")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    run = load_run(args.run)
    results = run["results"]
    check_alignment(questions, results)

    ids = make_ids(len(questions))
    items = build_items(ids, questions, results, args.run.name, load_pages(args.pages))
    self_check = pick_self_check(ids, args.self_check, args.seed, SEEN_BEFORE_SELF_CHECK)

    args.out.mkdir(parents=True, exist_ok=True)
    write_labels_csv(args.out / "labels_import.csv", items)
    write_items(args.out / "items.jsonl", items)
    (args.out / "self_check_ids.txt").write_text("\n".join(self_check) + "\n", encoding="utf-8")

    answer_model = run.get("run", {}).get("model", "unknown model")
    answerable = sum(item["answerable"] for item in items)
    print(f"{len(items)} items from {args.run.name} (answers by {answer_model}): "
          f"{answerable} answerable, {len(items) - answerable} should be refused.")
    print(f"Wrote {args.out / 'labels_import.csv'}, {args.out / 'items.jsonl'} and {args.out / 'self_check_ids.txt'}.")
    print(f"Self-check IDs (seed {args.seed}): {', '.join(self_check)}")


if __name__ == "__main__":
    main()
