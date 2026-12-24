"""Build practice notebooks from local source without fetching game assets or models."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "Gemma": ("gemma-4-31b-on-transformers", "Gemma 4 31B QAT W4A16 CT", 897258, 371132987),
    "Drex": ("drex-max-decision-model", "Nace.AI Drex Max", 1053626, 373158819),
}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8").strip()


def build(name):
    slug, weight_name, input_id, version = SOURCES[name]
    url = "https://www.kaggle.com/code/martynaplomecka/gga-starter-" + slug
    cells = []

    def add(key, source, kind="code"):
        cell = {"id": key, "cell_type": kind, "metadata": {},
                "source": (source.strip() + "\n").splitlines(True)}
        if kind == "code":
            compile(source, key, "exec")
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("intro", f"""# Off Line · {name} practice
Use a private Kaggle notebook, the RTX PRO 6000 and internet off.
Check that [competition data](https://www.kaggle.com/competitions/generalist-gaming-agent/data)
and **{weight_name}** from the [original starter]({url}) are attached.
This notebook runs one practice game and saves a private recording and timing report.
It never starts a submission server.

Adapted from Martyna Plomecka’s starter (script {version}, Apache 2.0).
Changes include shared setup, a 60-second practice loop and timing summaries.
The original game and model licenses apply separately.""", "markdown")
    add("setup", read("starters/setup_kaggle.py") + f'\n\nMODEL_NAME = "{name}"\nmodel, processor = prepare_practice(MODEL_NAME)')
    add("policy", read(f"starters/{name.lower()}_agent.py"))
    add("metrics", read("scripts/practice_metrics.py"))
    add("runner", read("scripts/practice.py"))
    add("instructions", """## Practice
Run the following cell for each trial. Start with 1.25 seconds of pacing and then try 0.
Keep other settings fixed. Review the recording for actual movement and progress.
The timing report measures model time separately from the interval between observations.
The recording and JSON remain in the notebook output directory.""", "markdown")
    add("play", '''from gga.game import Game

GAME = "off_line"  # Other options are asteroid_capitalist, blarglike and cavebots.
PLAY_SECONDS = 60
REPLY_SECONDS = 1.25

result = run_practice(game_type=Game, agent=Agent(), name=MODEL_NAME,
                      game=GAME, seconds=PLAY_SECONDS, pacing=REPLY_SECONDS,
                      output="/kaggle/working", summarize=summarize_run)
print(json.dumps(result, indent=2))''')
    add("license", "## Starter license\n\n```text\n" + read("starters/LICENSE") + "\n```", "markdown")
    return {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
            "kaggle": {"accelerator": "nvidiaRtxPro6000", "isGpuEnabled": True,
                       "isInternetEnabled": False, "language": "python", "sourceType": "notebook",
                       "dataSources": [
                           {"sourceType": "competition", "sourceId": 165501},
                           {"sourceType": "modelInstanceVersion", "sourceId": input_id},
                       ]},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "notebooks")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        dest = args.out / f"{name.lower()}_practice.ipynb"
        contents = json.dumps(build(name), ensure_ascii=False, indent=1) + "\n"
        if dest.exists():
            if dest.read_text(encoding="utf-8") != contents:
                raise SystemExit(f"Preserving existing {dest}. Use --out with a fresh directory.")
        else:
            with dest.open("x", encoding="utf-8") as handle:
                handle.write(contents)
        print(dest)


if __name__ == "__main__":
    main()
