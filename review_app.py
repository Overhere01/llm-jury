"""Review queue: give the final score for every item the jury sent to a human.

Usage:
    uv run streamlit run review_app.py          (or: make review)

Shows the items that run_jury.py flagged in out/jury.sqlite (split verdicts, spot
checks and items missing a juror score), one at a time: the question, citewise's
answer, the expected answer, the manual pages, and each juror's score and reasoning.
Your final score is saved to the verdicts table (human_score), with an optional note.

Self-check guard: items that are also self-check IDs (out/self_check_ids.txt) keep
the jurors' scores hidden until you confirm the self-check is done, so seeing the
jury's view can't sway your re-scores.
"""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
DB_FILE = Path(os.environ.get("JURY_DB", ROOT / "out" / "jury.sqlite"))  # JURY_DB: test on a copy
ITEMS_FILE = ROOT / "out" / "items.jsonl"
SELF_CHECK_FILE = ROOT / "out" / "self_check_ids.txt"
RUBRIC_FILE = ROOT / "rubric.md"

REASONS = {
    "split": "Split verdict: the jurors disagreed",
    "spot_check": "Spot check: the jurors agreed; this is a random check that agreement means right",
    "missing_score": "A juror gave no valid score",
}


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB_FILE)
    have = {row[1] for row in db.execute("PRAGMA table_info(verdicts)")}
    for column in ("review_note TEXT", "reviewed_at TEXT"):  # added after run_jury.py's first runs
        if column.split()[0] not in have:
            db.execute(f"ALTER TABLE verdicts ADD COLUMN {column}")
    db.commit()
    return db


@st.cache_data
def load_items() -> dict[str, dict]:
    with ITEMS_FILE.open(encoding="utf-8") as f:
        return {item["id"]: item for item in map(json.loads, filter(str.strip, f))}


def load_self_check() -> set[str]:
    return set(SELF_CHECK_FILE.read_text().split()) if SELF_CHECK_FILE.exists() else set()


def page_label(key: str) -> str:
    return f"Page {key.rsplit('#p', 1)[1]}"


def main() -> None:
    st.set_page_config(page_title="LLM jury: review queue", layout="wide")
    st.title("Review queue")

    if not DB_FILE.exists():
        st.error(f"No jury results yet ({DB_FILE.name}). Run run_jury.py first.")
        return
    db = connect()
    items = load_items()
    self_check = load_self_check()

    runs = [r[0] for r in db.execute("SELECT run_id FROM runs WHERE finished IS NOT NULL ORDER BY run_id DESC")]
    if not runs:
        st.error("No finished jury run yet.")
        return
    run_id = st.sidebar.selectbox("Jury run", runs, help="The newest finished run is first.")
    settings = json.loads(db.execute("SELECT settings FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0])

    queue = db.execute(
        "SELECT item_id, review, jury_score, spread, human_score, review_note FROM verdicts "
        "WHERE run_id = ? AND review IS NOT NULL ORDER BY item_id", (run_id,)
    ).fetchall()
    if not queue:
        st.success("Nothing to review in this run.")
        return

    done = sum(row[4] is not None for row in queue)
    st.sidebar.progress(done / len(queue), text=f"{done} of {len(queue)} reviewed")
    st.sidebar.caption(f"Agreement rule: {settings['agree']}; spot check {settings['spot_check']:.0%} of agreed items.")

    overlap = sorted(row[0] for row in queue if row[0] in self_check)
    self_check_done = True
    if overlap:
        self_check_done = st.sidebar.checkbox(
            "I've finished my self-check",
            help=f"{', '.join(overlap)} are also self-check IDs. Their juror scores stay hidden until this is ticked.",
        )

    labels = [f"{'✓' if row[4] is not None else '○'} {row[0]}" for row in queue]
    pick = st.sidebar.radio("Items", range(len(queue)), format_func=lambda i: labels[i])
    item_id, reason, jury_score, spread, human_score, note = queue[pick]
    item = items[item_id]
    hidden = item_id in self_check and not self_check_done

    st.subheader(f"{item_id}: {item['question']}")
    st.caption(REASONS.get(reason, reason))

    left, right = st.columns(2)
    with left:
        st.markdown("**citewise answer**")
        st.info(item["answer"])
        st.markdown("**Your expected answer**")
        st.write(item["expected_answer"] or "Not in the manual: citewise should refuse.")
        cited = {f"{key.rsplit('#p', 1)[0]}#p{p}" for key in item["retrieved_keys"][:1] for p in item["cited_pages"]}
        st.markdown(f"**Manual pages** (cited: {', '.join(map(str, item['cited_pages'])) or 'none'})")
        for key, text in zip(item["retrieved_keys"], item["contexts"]):
            mark = " (cited)" if key in cited else ""
            with st.expander(page_label(key) + mark, expanded=bool(mark)):
                st.markdown(text)

    with right:
        st.markdown("**Jurors**")
        if hidden:
            st.warning(f"{item_id} is a self-check item. Juror scores are hidden until you tick "
                       "\"I've finished my self-check\" in the sidebar.")
        else:
            rows = db.execute(
                "SELECT juror, model, score, justification, error FROM scores WHERE run_id = ? AND item_id = ? "
                "ORDER BY juror", (run_id, item_id)
            ).fetchall()
            for juror, model, score, justification, error in rows:
                with st.container(border=True):
                    st.markdown(f"**{juror}** · `{model}` · score **{score if score is not None else '—'}**")
                    st.write(justification or f"No valid score: {error}")
            if jury_score is not None:
                st.caption(f"Jury score (median): {jury_score:g} · spread {spread}")

        st.markdown("**Your final score**")
        with st.form(f"review-{run_id}-{item_id}"):
            options = [1, 2, 3, 4, 5]
            score = st.radio("Score (1–5)", options, horizontal=True,
                             index=options.index(human_score) if human_score else None)
            new_note = st.text_input("Note (optional)", value=note or "")
            if st.form_submit_button("Save", type="primary"):
                if score is None:
                    st.error("Pick a score first.")
                else:
                    db.execute(
                        "UPDATE verdicts SET human_score = ?, review_note = ?, reviewed_at = ? "
                        "WHERE run_id = ? AND item_id = ?",
                        (score, new_note.strip() or None, datetime.now().isoformat(timespec="seconds"), run_id, item_id),
                    )
                    db.commit()
                    st.rerun()
        with st.expander("Rubric"):
            st.markdown(RUBRIC_FILE.read_text(encoding="utf-8"))


main()
