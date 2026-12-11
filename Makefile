# One command per step of a full run. Later steps are added as their scripts land.

.PHONY: labels jury smoke demo video review metrics report clean

labels:
	uv run python prepare_labels.py

# Score every item with all three jurors (about 45 minutes on an M5 Pro).
jury:
	uv run python run_jury.py

# Two items, separate database: checks Ollama and the jurors before a full run.
smoke:
	uv run python run_jury.py --limit 2 --db out/smoke.sqlite

# For a screen recording: two items (one the jurors agree on, one they split on), each
# juror's reasoning and the verdicts, in a fresh demo database. About 2 minutes.
# Neither item is a self-check item, so watching it before the self-check is safe.
demo:
	rm -f out/demo.sqlite
	uv run python run_jury.py --ids Q10 Q19 --show-reasons --db out/demo.sqlite

# Captioned demo video (no camera, no voice) in out/video/llm-jury-demo.mp4: records
# make demo, captures the README, review screen and results, and stitches them with
# ffmpeg. Needs: brew install ffmpeg asciinema agg, and Google Chrome. About 3 minutes.
video:
	uv run --with playwright --with markdown python demo/make_video.py

# Review queue in the browser: final scores for split verdicts and spot checks.
review:
	uv run streamlit run review_app.py

# Agreement between the jury and the hand labels; writes out/metrics.json.
# Add SELF_CHECK=data/labels/self_check.csv once the Self-check tab is filled in.
metrics:
	uv run python compute_agreement.py $(if $(SELF_CHECK),--self-check $(SELF_CHECK))

# results.md and the README's results table, from out/metrics.json.
report:
	uv run python make_report.py

# Removes only what prepare_labels.py rebuilds; jury results and reviews in out/jury.sqlite are kept.
clean:
	rm -f out/labels_import.csv out/items.jsonl out/self_check_ids.txt
