# One command per step of a full run. Later steps are added as their scripts land.

.PHONY: labels jury smoke review clean

labels:
	uv run python prepare_labels.py

# Score every item with all three jurors (about 45 minutes on an M5 Pro).
jury:
	uv run python run_jury.py

# Two items, separate database: checks Ollama and the jurors before a full run.
smoke:
	uv run python run_jury.py --limit 2 --db out/smoke.sqlite

# Review queue in the browser: final scores for split verdicts and spot checks.
review:
	uv run streamlit run review_app.py

# Removes only what prepare_labels.py rebuilds; jury results and reviews in out/jury.sqlite are kept.
clean:
	rm -f out/labels_import.csv out/items.jsonl out/self_check_ids.txt
