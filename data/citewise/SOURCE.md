# Where this data comes from

Copied from [citewise](https://github.com/Overhere01/citewise) (Project 9), `main` at commit `9226125`:

| File here | citewise file | What it is |
| --- | --- | --- |
| `questions.jsonl` | `eval/questions.jsonl` | 50 hand-written questions on the FDA Food Code: 40 answerable, 10 that citewise should refuse |
| `pages.json` | built from `data/processed/fda-food-code-2026.json` by `extract_pages.py` | the full text of the 228 Food Code pages the run retrieved, keyed like the run's `retrieved_keys`, as citewise's answer model read them |
| `run_qwen3_8b.json` | `eval/runs/20261125-234919_qwen3_8b.json` | citewise's answers to those 50 questions from `qwen3:8b` (thinking on), with the pages it retrieved and cited, and RAGAS scores from `gemma3:27b` |

The question IDs Q01–Q50 are the line order of `questions.jsonl`, which matches the order of the run's results.

No Qwen model sits on the jury, because `qwen3:8b` wrote these answers.

`pages.json` is rebuilt from citewise's Docling output rather than read from its page index, because that index is rebuilt whenever citewise's library changes and no longer holds the Food Code. The Docling file was last changed before the run (commit `5baef68`), and `extract_pages.py` pins citewise's `docling-core` version (2.108.0).

The FDA Food Code is a work of the US federal government, so its text is in the public domain.
