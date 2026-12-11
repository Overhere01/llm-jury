# LLM as a Jury

Scores RAG answers with a panel of three local open-weight models from different families, and sends their disagreements to a human. Everything runs on a laptop through [Ollama](https://ollama.com), at no cost, and no data leaves the machine. The repo publishes how closely the jury agrees with human judgment.

> **Status:** work in progress. Hand labels, the jury (`run_jury.py`), the review queue (`review_app.py`), the agreement metrics (`compute_agreement.py`) and the report (`make_report.py`) are done. The results below are preliminary until the labeller's self-check is finished.

## Why a jury

A single judge model tends to prefer its own outputs, and large judges are slow and costly. [Verga et al. (Cohere, 2024)](https://arxiv.org/abs/2404.18796) found that a panel of smaller models from different families agreed with humans better than one large judge, showed less bias, and cost far less. [Elsevier](https://www.elsevier.com/connect/llms-as-a-jury-bringing-quality-to-quantity-in-genai-aided-r-and-d) uses an agree-or-escalate jury to cut expert review. Both use cloud models. This project tests whether a fully local jury holds up.

## Method

- **Test set:** the 50 questions from [citewise](https://github.com/Overhere01/citewise) (40 answerable, 10 it should refuse), with citewise's `qwen3:8b` answers. See [data/citewise/SOURCE.md](data/citewise/SOURCE.md).
- **Jurors**, all with a 16k context so none silently drops part of the cited pages:

  | Seat | Model | Family |
  | --- | --- | --- |
  | 1 | `gemma3:27b` | Gemma (citewise's current single judge) |
  | 2 | `llama3.1:8b` | Llama |
  | 3 | `mistral-small3.2` (24B) | Mistral |

  No Qwen model sits on the jury, because a Qwen model wrote the answers.
- **Rubric:** one 1–5 rubric ([rubric.md](rubric.md)), the same for every juror and for the human labels.
- **Hand labels** are made before any juror runs, without looking at model scores.
- **Verdict:** the jury's score is the median of the three jurors. Unanimous items are settled automatically, and a 10% sample of them is spot-checked. Split items go to a human review queue.
- **Agreement:** quadratic-weighted Cohen's kappa between the jury and the hand labels, for each juror alone, and between jurors.

<!-- results:start -->

## Results

> **Preliminary:** the labeller's self-check.

50 citewise answers, scored by the jury and by hand. Quadratic-weighted kappa with the hand labels (95% interval):

| Rater | Kappa | Exact | Within one |
| --- | --- | --- | --- |
| **Jury** | 0.35 (0.00 to 0.69) | 70% | 98% |
| gemma alone | 0.32 (-0.06 to 0.66) | 66% | 98% |
| llama alone | 0.36 (0.00 to 0.68) | 68% | 98% |
| mistral alone | 0.31 (0.00 to 0.60) | 66% | 96% |

The jury settled 96% of items on its own, at 47.7 seconds per item on a MacBook Pro. Full results and caveats: [results.md](results.md).

<!-- results:end -->

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Ollama with the three juror models pulled.

```bash
uv sync
uv run python prepare_labels.py
```

This writes `out/labels_import.csv` for the labelling sheet, `out/items.jsonl` for the jury (each answer with the full text of the 8 pages citewise retrieved for it), and `out/self_check_ids.txt`. The page text comes from `data/citewise/pages.json`, which `extract_pages.py` built once from citewise's Docling output; see [data/citewise/SOURCE.md](data/citewise/SOURCE.md).

Then score every answer with the jury:

```bash
make smoke   # 2 items, to check Ollama and the jurors
make demo    # 2 items with every juror's reasoning and verdict, about 2 minutes
make video   # a captioned demo video from the real run (needs ffmpeg, asciinema, agg)
make jury    # all 50 items
```

`run_jury.py` runs the jurors one after another (one model in memory at a time) at temperature 0 with a fixed seed and a 16k context, and saves every score, justification and timing to `out/jury.sqlite`. Each juror gets the rubric, the question, the 8 pages citewise retrieved, the expected answer (the human labeller saw it too; `--no-reference` leaves it out) and the answer, and replies with JSON validated against a schema. An interrupted run continues with `--resume <run id>`. The script never reads the hand labels.

Then give the final score for every item the jury flagged:

```bash
make review  # opens the review queue in the browser
```

The queue shows each split verdict and spot check with the question, the answer, the expected answer, the manual pages and every juror's score and reasoning, and saves your final score to `out/jury.sqlite`. Items that are also self-check IDs keep the juror scores hidden until you confirm the self-check is done, so the jury's view can't sway your re-scores.

Finally, measure the agreement:

```bash
make metrics                                          # hand labels vs the jury
make metrics SELF_CHECK=data/labels/self_check.csv    # plus the labeller's own consistency
```

`compute_agreement.py` reads the hand labels (`data/labels/hand_labels.csv`, or a CSV download of the Labels tab) and the jury's results, and reports quadratic-weighted Cohen's kappa with a bootstrap 95% interval, exact and within-one-point agreement for the jury, each juror alone, and the jury after human review; pairwise kappa between jurors; the share of items the jury settled on its own; the spot-check error rate; and seconds per item. Everything is also written to `out/metrics.json`. With 50 items, most of them labelled 5, kappa is unstable, which is why the percentages and the interval sit beside it.

Then write the report:

```bash
make metrics report   # recompute, then rewrite results.md and the Results section above
```

`make_report.py` writes [results.md](results.md) and the Results table in this README from `out/metrics.json`. Only totals are published, never per-item scores. Both are marked preliminary until every flagged item is reviewed and the self-check is in.

## Licences

The code is MIT-licensed. The juror models have their own terms: Gemma (Gemma Terms of Use), Llama 3.1 (Llama 3.1 Community License) and Mistral Small 3.2 (Apache 2.0).
