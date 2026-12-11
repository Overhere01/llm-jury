"""Build a captioned demo video (no camera, no voice) from the real project.

Usage (needs ffmpeg, asciinema and agg from Homebrew, Google Chrome, and Ollama for the demo run):
    uv run --with playwright --with markdown python demo/make_video.py           # record + build
    uv run --with playwright --with markdown python demo/make_video.py --reuse   # reuse the last recording

Steps:
  1. Records `make demo` (two items, every juror's reasoning) with asciinema, renders it with agg.
  2. Renders title, README, labelling, review-screen, results and closing scenes as 1920x1080
     screenshots in Chrome. The review screen runs on a copy of out/jury.sqlite, so nothing is saved.
  3. Assembles everything with ffmpeg, captions burned in, into out/video/llm-jury-demo.mp4.

The labelling scene shows questions only, never hand scores, so the video can't spoil the self-check.
"""

import argparse
import html
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "video"
W, H = 1920, 1080
CAPTION_H = 150
REPO_URL = "github.com/Overhere01/llm-jury"

CSS = f"""
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; width: {W}px; height: {H}px; overflow: hidden; background: #0d1117; color: #e6edf3;
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; }}
.stage {{ position: absolute; inset: 0 0 {CAPTION_H}px 0; display: flex; align-items: center; justify-content: center; padding: 40px 80px; }}
.caption {{ position: absolute; left: 0; right: 0; bottom: 0; height: {CAPTION_H}px; background: #161b22; border-top: 1px solid #30363d;
  display: flex; align-items: center; justify-content: center; text-align: center; padding: 0 120px; font-size: 38px; line-height: 1.3; }}
.caption.clear {{ background: transparent; border: none; }}
.card {{ background: #ffffff; color: #1f2328; border-radius: 14px; padding: 48px 64px; width: 1500px; max-height: 860px; overflow: hidden;
  box-shadow: 0 20px 60px rgba(0,0,0,.5); font-size: 24px; line-height: 1.5; }}
.card h1 {{ font-size: 46px; margin: 0 0 16px; border-bottom: 1px solid #d1d9e0; padding-bottom: 10px; }}
.card h2 {{ font-size: 32px; margin: 26px 0 12px; border-bottom: 1px solid #d1d9e0; padding-bottom: 6px; }}
.card table {{ border-collapse: collapse; margin: 10px 0; font-size: 22px; }}
.card th, .card td {{ border: 1px solid #d1d9e0; padding: 7px 14px; text-align: left; }}
.card th {{ background: #f6f8fa; }}
.card blockquote {{ margin: 12px 0; padding: 4px 18px; border-left: 4px solid #d1d9e0; color: #59636e; }}
.card code {{ background: #eff1f3; padding: 1px 6px; border-radius: 5px; font-size: 90%; }}
.card a {{ color: #0969da; text-decoration: none; }}
.title {{ text-align: center; }}
.title h1 {{ font-size: 96px; margin: 0 0 24px; }}
.title p {{ font-size: 40px; color: #9198a1; margin: 10px 0; }}
.title .url {{ color: #58a6ff; font-size: 44px; margin-top: 40px; }}
"""


def page(body: str, caption: str = "", clear: bool = False) -> str:
    cap = f'<div class="caption{" clear" if clear else ""}">{html.escape(caption)}</div>' if caption or clear else ""
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}{cap}</body></html>"


def md_card(text: str, caption: str) -> str:
    return page(f'<div class="stage"><div class="card">{markdown.markdown(text, extensions=["tables"])}</div></div>', caption)


def readme_intro() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    head = text.split("## Method")[0]
    return "\n".join(line for line in head.splitlines() if not line.startswith("> **Status"))


def results_top() -> str:
    """The results table and the workload line from results.md, plus the preliminary note if there is one."""
    text = (ROOT / "results.md").read_text(encoding="utf-8")
    table = text.split("## Agreement with the hand labels")[1].split("## Agreement between jurors")[0]
    table = "\n".join(line for line in table.splitlines() if line.startswith("|"))
    settled = next((line for line in text.splitlines() if line.startswith("- The jury settled")), "")
    note = next((line for line in text.splitlines() if line.startswith("> **Preliminary")), "")
    return (f"# Results\n\n{note}\n\nAgreement with the hand labels "
            f"(quadratic-weighted kappa, 95% interval):\n\n{table}\n\n{settled}")


def labels_table() -> str:
    items = [json.loads(line) for line in (ROOT / "out" / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = ["| ID | Question | citewise's answer (start) |", "| --- | --- | --- |"]
    for item in items[3:10]:
        answer = item["answer"].replace("|", "/")
        rows.append(f"| {item['id']} | {item['question']} | {answer[:70]}… |")
    return ("# Step 1: grade 50 answers by hand\n\nEach of citewise's 50 answers was scored 1 to 5 against the FDA Food "
            "Code, before any AI juror ran.\n\n" + "\n".join(rows) + "\n\n*…and 43 more.*")


def scenes() -> list[tuple[str, str, float]]:
    """(name, html, seconds) for every still scene, in order; 'terminal' marks where the recording goes."""
    title = page('<div class="stage"><div class="title"><h1>LLM as a Jury</h1>'
                 '<p>Three free AI models grade another AI\'s answers,</p><p>and a human settles their disagreements.</p>'
                 '<p>Everything runs on a laptop.</p></div></div>')
    return [
        ("01_title", title, 5),
        ("02_readme", md_card(readme_intro(), "One AI grading another can be biased. Does a jury of three small local models do better?"), 9),
        ("03_labels", md_card(labels_table(), "First, a human answer key: 50 answers from the citewise app, graded by hand."), 7),
        ("terminal", "", 0),
        ("05_review", "", 9),
        ("06_results", md_card(results_top(), "The result: the jury saved 96% of the grading work, but on 50 answers it was not measurably more accurate than one AI grader."), 11),
        ("07_end", page(f'<div class="stage"><div class="title"><h1>LLM as a Jury</h1><p>Code, data, method and full results:</p>'
                        f'<p class="url">{REPO_URL}</p></div></div>'), 5),
    ]


TERMINAL_CAPTIONS = [  # (start, end) in seconds of the rendered recording
    (0, 6, "make demo: three models from three different companies each grade two answers, 1 to 5, with reasons."),
    (6, 21, "Each juror reads the manual pages and explains its score. (Waiting time sped up: about 20 seconds per answer.)"),
    (21, 31, "Llama gives the second answer a 3: it thinks the answer misses the 6-hour limit. The others give 5."),
    (31, 999, "Q10: all three agree, so it is settled automatically. Q19: the jurors disagree, so it goes to a human."),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def shoot_review(browser, path: Path) -> None:
    """The review screen on Q19, served from a copy of the results database."""
    db_copy = OUT / "review_copy.sqlite"
    shutil.copy(ROOT / "out" / "jury.sqlite", db_copy)
    port = free_port()
    env = {**os.environ, "JURY_DB": str(db_copy)}
    proc = subprocess.Popen(["uv", "run", "streamlit", "run", "review_app.py", "--server.headless", "true",
                             "--server.port", str(port), "--browser.gatherUsageStats", "false",
                             "--client.toolbarMode", "minimal"],
                            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        pg = browser.new_page(viewport={"width": W * 4 // 5, "height": (H - CAPTION_H) * 4 // 5}, device_scale_factor=1.25)
        for _ in range(60):
            try:
                pg.goto(f"http://localhost:{port}", timeout=2000)
                break
            except Exception:
                time.sleep(0.5)
        pg.get_by_text("Q19", exact=False).first.wait_for(timeout=30000)
        pg.locator("[data-testid=stSidebar]").get_by_text("Q19").click()
        pg.get_by_role("heading", name="Q19", exact=False).first.wait_for(timeout=15000)
        time.sleep(2)
        pg.screenshot(path=str(OUT / "review_raw.png"))
        pg.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        db_copy.unlink(missing_ok=True)
    body = (f'<img src="file://{OUT / "review_raw.png"}" style="position:absolute;top:0;left:0;width:{W}px;height:{H - CAPTION_H}px">')
    return page(body, "The human step: the reviewer sees every juror's score and reasoning, then gives the final score.")


def record_terminal() -> None:
    cast = OUT / "demo.cast"
    cmd = "bash -c 'printf \"\\033[1;32m$\\033[0m make demo\\n\\n\"; sleep 1; make -s demo'"
    subprocess.run(["asciinema", "rec", "--headless", "--overwrite", "--window-size", "96x34", "-q", "-c", cmd, str(cast)],
                   cwd=ROOT, check=True)


def render_terminal() -> float:
    subprocess.run(["agg", "--idle-time-limit", "5", "--last-frame-duration", "8", "--font-size", "28",
                    "--cols", "92", "--rows", "33",
                    "--theme", "github-dark", "--no-loop", str(OUT / "demo.cast"), str(OUT / "demo.gif")],
                   check=True, capture_output=True)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(OUT / "demo.gif")], check=True, capture_output=True, text=True)
    return float(out.stdout.strip())


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def still_clip(png: Path, seconds: float, out: Path) -> None:
    ffmpeg("-loop", "1", "-t", str(seconds), "-i", str(png), "-r", "30", "-pix_fmt", "yuv420p",
           "-c:v", "libx264", "-crf", "20", str(out))


def terminal_clip(duration: float, captions: list[Path], out: Path) -> None:
    """Terminal recording centred above the caption bar, captions switching on cue."""
    inputs = ["-f", "lavfi", "-t", str(duration), "-i", f"color=c=0x0d1117:s={W}x{H}:r=30", "-i", str(OUT / "demo.gif")]
    for cap in captions:
        inputs += ["-loop", "1", "-t", str(duration), "-i", str(cap)]
    area = H - CAPTION_H - 40
    chain = [f"[1:v]scale=-2:{area}:flags=lanczos[term]", f"[0:v][term]overlay=(W-w)/2:20:shortest=0[v0]"]
    for i, (start, end, _) in enumerate(TERMINAL_CAPTIONS):
        chain.append(f"[v{i}][{i + 2}:v]overlay=0:0:enable='between(t,{start},{min(end, duration)})'[v{i + 1}]")
    ffmpeg(*inputs, "-filter_complex", ";".join(chain), "-map", f"[v{len(TERMINAL_CAPTIONS)}]", "-t", str(duration),
           "-r", "30", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", str(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reuse", action="store_true", help="reuse out/video/demo.cast instead of re-recording")
    args = parser.parse_args()
    for tool in ("ffmpeg", "ffprobe", "asciinema", "agg"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found: brew install ffmpeg asciinema agg")
    OUT.mkdir(parents=True, exist_ok=True)

    if not (args.reuse and (OUT / "demo.cast").exists()):
        print("Recording make demo (about 2 minutes)...")
        record_terminal()
    duration = render_terminal()

    clips = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        shot = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)

        def snap(name: str, doc: str) -> Path:
            src = OUT / f"{name}.html"
            src.write_text(doc, encoding="utf-8")
            shot.goto(src.as_uri())
            shot.wait_for_load_state("networkidle")
            png = OUT / f"{name}.png"
            shot.screenshot(path=str(png), omit_background=True)
            return png

        # caption overlays for the terminal scene: only the caption bar, on a transparent page
        caption_pngs = [snap(f"cap_{i}", page("", text).replace("background: #0d1117;", "background: transparent;", 1))
                        for i, (_, _, text) in enumerate(TERMINAL_CAPTIONS)]

        for name, doc, seconds in scenes():
            if name == "terminal":
                clip = OUT / "04_terminal.mp4"
                terminal_clip(duration, caption_pngs, clip)
            else:
                if name == "05_review":
                    doc = shoot_review(browser, OUT / "review_raw.png")
                clip = OUT / f"{name}.mp4"
                still_clip(snap(name, doc), seconds, clip)
            clips.append(clip)
        browser.close()

    listing = OUT / "clips.txt"
    listing.write_text("".join(f"file '{c}'\n" for c in clips), encoding="utf-8")
    final = OUT / "llm-jury-demo.mp4"
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c:v", "libx264", "-crf", "22", "-preset", "slow",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final))
    print(f"Wrote {final} ({final.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
