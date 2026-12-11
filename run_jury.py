"""Have three local models, one from each of three families, score every answer, then apply the verdict rule.

Usage:
    uv run python run_jury.py                 # all items, all three jurors, new run
    uv run python run_jury.py --limit 2       # smoke test on the first 2 items
    uv run python run_jury.py --ids Q10 Q19 --show-reasons   # a short demo
    uv run python run_jury.py --resume 3      # finish run 3 after an interruption
    uv run python run_jury.py --agree exact   # stricter rule: all three scores identical

Reads out/items.jsonl (from prepare_labels.py) and rubric.md. Never reads your hand
labels: the jury must not see them.

Each juror sees the same prompt: the rubric word for word, the question, the 8 manual
pages citewise retrieved (what its answer model read), your expected answer (you saw
it while labelling, so the jury gets it too; --no-reference leaves it out), and the
answer. It returns a short justification and a 1-5 score as JSON that Ollama
constrains to a schema and Pydantic validates. Temperature 0 and a fixed seed keep
reruns as repeatable as Ollama allows; every juror gets the same 16k context.

Jurors run one after another, each over all items, so only one model is in memory
at a time; each is unloaded when it finishes.

Verdict rule, per item:
    jury score  = median of the three juror scores
    agreed      = all three within one point (default) or identical (--agree exact)
    review      = every item that is not agreed, plus a seeded 10% sample of the
                  agreed ones as a spot check (--spot-check)

Everything goes to out/jury.sqlite: one row per run, per juror score, and per item
verdict. A run can be resumed; scores already saved are not asked for again.
"""

import argparse
import json
import random
import sqlite3
import statistics
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

import ollama
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent
DEFAULT_ITEMS = ROOT / "out" / "items.jsonl"
DEFAULT_DB = ROOT / "out" / "jury.sqlite"
RUBRIC_FILE = ROOT / "rubric.md"

# Seat -> Ollama model. No Qwen model sits on this jury: qwen3:8b wrote the answers.
JURORS = {
    "gemma": "judge-gemma3-27b:ctx16k",   # citewise's current single judge
    "llama": "llama3.1:8b",
    "mistral": "mistral-small3.2:ctx16k",
}
CONTEXT = 16384
SEED = 31
TRIES = 3  # attempts per score before it is recorded as an error


class Verdict(BaseModel):
    """What each juror returns. The justification comes first so the score follows from it."""

    justification: str = Field(description="Two or three sentences: what is right or wrong, and whether the pages support it.")
    score: int = Field(ge=1, le=5, description="1-5 by the rubric")


def rubric_text() -> str:
    """rubric.md from its table on: the scale and the rules, without the file's own heading."""
    text = RUBRIC_FILE.read_text(encoding="utf-8")
    start = text.find("| Score")
    if start < 0:
        sys.exit(f"{RUBRIC_FILE} has no score table.")
    return text[start:].strip()


def system_prompt() -> str:
    return (
        "You are grading answers from a question-answering assistant for restaurant staff. "
        "Its knowledge source is the FDA Food Code. Score each answer from 1 to 5 using this rubric:\n\n"
        f"{rubric_text()}\n\n"
        "The answer cites pages as [p. N]. Check its claims against the manual pages given, which are the "
        "pages the assistant had in front of it. Judge only by those pages, not by outside knowledge. "
        "Reply with JSON only: a short justification, then the score."
    )


def user_prompt(item: dict, with_reference: bool) -> str:
    pages = "\n\n".join(
        f"=== PAGE {key.rsplit('#p', 1)[1]} ===\n{text}"
        for key, text in zip(item["retrieved_keys"], item["contexts"])
    )
    parts = [f"QUESTION:\n{item['question']}", f"MANUAL PAGES:\n{pages}"]
    if with_reference:
        reference = item["expected_answer"] or "The manual does not cover this; the assistant should say so."
        parts.append(f"REFERENCE ANSWER (written by the question's author):\n{reference}")
    parts.append(f"ANSWER TO GRADE:\n{item['answer']}")
    return "\n\n".join(parts)


def load_items(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"{path} is missing: run prepare_labels.py first.")
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if any("contexts" not in item for item in items):
        sys.exit(f"{path} has no page text: rerun prepare_labels.py.")
    return items


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY,
    started TEXT NOT NULL,
    finished TEXT,
    settings TEXT NOT NULL            -- JSON: jurors, rule, seed, context, prompt choices
);
CREATE TABLE IF NOT EXISTS scores (
    run_id INTEGER NOT NULL REFERENCES runs,
    item_id TEXT NOT NULL,
    juror TEXT NOT NULL,              -- seat: gemma, llama, mistral
    model TEXT NOT NULL,
    score INTEGER,                    -- NULL when every try failed
    justification TEXT,
    seconds REAL NOT NULL,            -- wall time for this score, retries included
    tries INTEGER NOT NULL,
    error TEXT,
    PRIMARY KEY (run_id, item_id, juror)
);
CREATE TABLE IF NOT EXISTS verdicts (
    run_id INTEGER NOT NULL REFERENCES runs,
    item_id TEXT NOT NULL,
    jury_score REAL,                  -- median of the juror scores; NULL if any is missing
    spread INTEGER,                   -- highest minus lowest juror score
    agreed INTEGER,                   -- 1 if the scores meet the run's agreement rule
    review TEXT,                      -- 'split', 'spot_check', 'missing_score' or NULL
    human_score INTEGER,              -- filled in by the review queue, never by this script
    review_note TEXT,                 -- the reviewer's optional note
    reviewed_at TEXT,
    PRIMARY KEY (run_id, item_id)
);
"""


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    return db


def start_run(db: sqlite3.Connection, settings: dict) -> int:
    cur = db.execute(
        "INSERT INTO runs (started, settings) VALUES (?, ?)",
        (datetime.now().isoformat(timespec="seconds"), json.dumps(settings)),
    )
    db.commit()
    return cur.lastrowid


def ask(client: ollama.Client, model: str, system: str, user: str) -> tuple[Verdict | None, int, str | None]:
    """One juror, one item: up to TRIES attempts at a schema-valid verdict."""
    error = None
    for attempt in range(1, TRIES + 1):
        try:
            reply = client.chat(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                format=Verdict.model_json_schema(),
                options={"temperature": 0, "seed": SEED, "num_ctx": CONTEXT},
                keep_alive="30m",
            )
            return Verdict.model_validate_json(reply.message.content), attempt, None
        except ValidationError as e:
            error = f"invalid reply: {e.errors()[0]['msg']}"
        except ollama.ResponseError as e:
            error = f"ollama: {e.error}"
    return None, TRIES, error


def unload(client: ollama.Client, model: str) -> None:
    client.generate(model=model, prompt="", keep_alive=0)


def score_all(db, client, run_id: int, items: list[dict], jurors: dict[str, str], with_reference: bool,
              show_reasons: bool = False) -> None:
    system = system_prompt()
    done = {(i, j) for i, j in db.execute("SELECT item_id, juror FROM scores WHERE run_id = ?", (run_id,))}
    for seat, model in jurors.items():
        todo = [item for item in items if (item["id"], seat) not in done]
        if not todo:
            print(f"{seat} ({model}): already done")
            continue
        print(f"{seat} ({model}): {len(todo)} items")
        for n, item in enumerate(todo, start=1):
            t = time.time()
            verdict, tries, error = ask(client, model, system, user_prompt(item, with_reference))
            seconds = time.time() - t
            db.execute(
                "INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, item["id"], seat, model, verdict and verdict.score, verdict and verdict.justification,
                 round(seconds, 2), tries, error),
            )
            db.commit()  # after every score, so an interruption loses at most one
            shown = verdict.score if verdict else f"ERROR ({error})"
            print(f"  [{n}/{len(todo)}] {item['id']}: {shown}  {seconds:.1f}s")
            if show_reasons and verdict:
                print(textwrap.fill(verdict.justification, width=88, initial_indent="        ",
                                    subsequent_indent="        "))
        unload(client, model)


def apply_verdicts(db, run_id: int, items: list[dict], jurors: dict[str, str], agree: str, spot_rate: float,
                   show_items: bool = False) -> None:
    scores: dict[str, dict[str, int | None]] = {}
    for item_id, seat, score in db.execute("SELECT item_id, juror, score FROM scores WHERE run_id = ?", (run_id,)):
        scores.setdefault(item_id, {})[seat] = score

    rows = []
    for item in items:
        got = [scores.get(item["id"], {}).get(seat) for seat in jurors]
        if any(s is None for s in got):
            rows.append([item["id"], None, None, None, "missing_score"])
            continue
        spread = max(got) - min(got)
        agreed = spread == 0 if agree == "exact" else spread <= 1
        rows.append([item["id"], statistics.median(got), spread, int(agreed), None if agreed else "split"])

    agreed_ids = sorted(r[0] for r in rows if r[3] == 1)
    sample = round(len(agreed_ids) * spot_rate)
    spot = set(random.Random(SEED).sample(agreed_ids, sample)) if sample else set()
    for r in rows:
        if r[0] in spot:
            r[4] = "spot_check"

    db.execute("DELETE FROM verdicts WHERE run_id = ?", (run_id,))
    db.executemany("INSERT INTO verdicts (run_id, item_id, jury_score, spread, agreed, review) VALUES (?, ?, ?, ?, ?, ?)",
                   [(run_id, *r) for r in rows])
    db.execute("UPDATE runs SET finished = ? WHERE run_id = ?", (datetime.now().isoformat(timespec="seconds"), run_id))
    db.commit()

    if show_items:
        print()
        for item, r in zip(items, rows):
            got = "  ".join(f"{seat} {scores.get(item['id'], {}).get(seat)}" for seat in jurors)
            outcome = {"split": "jurors disagree: goes to a human", "spot_check": "agreed, but picked for a spot check",
                       "missing_score": "a score is missing: goes to a human"}.get(r[4], "agreed: settled automatically")
            print(f"{item['id']}: {item['question']}")
            print(f"    {got}  ->  jury score {r[1]}, {outcome}")

    counts = {k: sum(r[4] == k for r in rows) for k in ("split", "spot_check", "missing_score")}
    print(f"\nRun {run_id}: {len(rows)} items, {len(agreed_ids)} agreed ({agree} rule), "
          f"{counts['split']} split, {counts['spot_check']} spot checks, {counts['missing_score']} missing a score.")
    n_review = counts['split'] + counts['spot_check'] + counts['missing_score']
    print(f"For review: {n_review} item{'' if n_review == 1 else 's'}.")


def select(items: list[dict], limit: int | None, ids: list[str] | None) -> list[dict]:
    if ids:
        unknown = sorted(set(ids) - {item["id"] for item in items})
        if unknown:
            sys.exit(f"Unknown item IDs: {', '.join(unknown)}")
        items = [item for item in items if item["id"] in ids]
    return items[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS, help="items from prepare_labels.py (JSONL)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite file for results")
    parser.add_argument("--limit", type=int, help="only the first N items (a smoke test)")
    parser.add_argument("--ids", nargs="+", metavar="ID", help="only these items, e.g. Q10 Q19 (a demo)")
    parser.add_argument("--show-reasons", action="store_true", help="print each juror's justification and each verdict")
    parser.add_argument("--jurors", nargs="+", choices=list(JURORS), default=list(JURORS), help="seats to run")
    parser.add_argument("--agree", choices=["within1", "exact"], default="within1",
                        help="agreement rule: all within one point (default) or identical")
    parser.add_argument("--spot-check", type=float, default=0.10, help="share of agreed items to review (default 0.10)")
    parser.add_argument("--no-reference", action="store_true", help="don't show jurors the expected answer")
    parser.add_argument("--resume", type=int, metavar="RUN_ID", help="continue an earlier run")
    args = parser.parse_args()

    items = select(load_items(args.items), args.limit, args.ids)
    jurors = {seat: JURORS[seat] for seat in args.jurors}
    db = open_db(args.db)

    if args.resume:
        row = db.execute("SELECT settings FROM runs WHERE run_id = ?", (args.resume,)).fetchone()
        if not row:
            sys.exit(f"No run {args.resume} in {args.db}.")
        settings = json.loads(row[0])
        run_id = args.resume
        jurors, with_reference = settings["jurors"], settings["reference_answer"]
        items = select(load_items(args.items), settings.get("limit"), settings.get("ids"))
        print(f"Resuming run {run_id}")
    else:
        with_reference = not args.no_reference
        settings = {
            "jurors": jurors, "agree": args.agree, "spot_check": args.spot_check, "seed": SEED,
            "temperature": 0, "num_ctx": CONTEXT, "reference_answer": with_reference,
            "items_file": args.items.name, "limit": args.limit, "ids": args.ids,
        }
        run_id = start_run(db, settings)
        print(f"Run {run_id}: {len(items)} items, jurors {', '.join(jurors.values())}")

    client = ollama.Client()
    installed = {m.model for m in client.list().models}
    missing = [m for m in jurors.values() if m not in installed]
    if missing:
        sys.exit(f"Not installed in Ollama: {', '.join(missing)}")

    t = time.time()
    score_all(db, client, run_id, items, jurors, with_reference, args.show_reasons)
    apply_verdicts(db, run_id, items, jurors, settings["agree"], settings["spot_check"], args.show_reasons)
    print(f"Took {(time.time() - t) / 60:.1f} min. Results in {args.db}.")


if __name__ == "__main__":
    main()
