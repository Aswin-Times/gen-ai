# Generalist Gaming Agent

[Project plan and progress](https://chatgpt.com/space/page_6a74e95e64048191a0c900d67bb18ff5) · [Kaggle competition](https://www.kaggle.com/competitions/generalist-gaming-agent)

## First run on Kaggle

Use a private copy of the [Gemma starter](https://www.kaggle.com/code/martynaplomecka/gga-starter-gemma-4-31b-on-transformers) with its attached competition and model inputs. Import `notebooks/gemma_practice.ipynb` into that copy. Check the attached inputs after import, select the RTX PRO 6000, switch internet off and run the cells in order. If the file is missing, generate it with the build command below.

The last code cell runs **Off Line for 60 seconds**. Review the replay in the notebook output folder for a successful start and visible progress. Keep the recording and `metrics.json` private. Preserve the notebook version and attached input versions alongside the run results.

To test the effect of deliberate pacing, change only `REPLY_SECONDS` in the last code cell from 1.25 to 0 and rerun that cell. Compare refusals, actions, visible progress, model time and gaps between observations. Repeat with the [Drex starter](https://www.kaggle.com/code/martynaplomecka/gga-starter-drex-max-decision-model) and `notebooks/drex_practice.ipynb` in its own session. The other game IDs are `asteroid_capitalist`, `blarglike` and `cavebots`.

These are practice notebooks. A completed run means the loop ended normally. A replay review is still needed. Kaggle competition scores require a separate submission notebook with an inference server.

## Local project

Python 3.11 or newer is required. The current project has a private environment in `.venv`. From the project folder run

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/build_notebooks.py
.venv/bin/python scripts/check_kit.py
```

The builder preserves existing notebooks if their contents differ. Use `--out notebooks/rebuilt` for a fresh set. See [source credits](starters/NOTICE.md). The notebooks contain no game files, model weights, credentials or saved outputs.

For a fresh local environment with network access, install the official runner dependencies and Chromium.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
.venv/bin/python scripts/smoke_browser.py
```

The smoke test only checks a synthetic page, JPEG pixels, mouse and keyboard. The initial offline environment uses locally cached Playwright 1.61.0. The [official local instructions](https://www.kaggle.com/competitions/generalist-gaming-agent/data) specify 1.60.0. Align the version before comparing local game runs.

## Competition files

After joining, run this from the project folder in a terminal with network access and Codex CLI installed.

```bash
read -rsp "Kaggle API token: " KAGGLE_API_TOKEN; printf '\n'
KAGGLE_API_TOKEN="$KAGGLE_API_TOKEN" .venv/bin/python scripts/download_kaggle.py
unset KAGGLE_API_TOKEN
```

Generate a personal API token in [Kaggle settings](https://www.kaggle.com/settings) and paste it at the hidden terminal prompt. Kaggle rejected the download-only scope during Codex OAuth registration.

The script uses [Kaggle MCP](https://www.kaggle.com/docs/mcp.md) with the `download_competition_data_files` tool for `generalist-gaming-agent`. It saves the ZIP in `data/`, verifies it and imports the kit. It passes the server settings directly to Codex so the command also works when project configuration is disabled. Keep tokens and temporary download links private.

If you already have the ZIP from [Download All](https://www.kaggle.com/competitions/generalist-gaming-agent/data), run the importer directly. It looks in `data/` and `~/Downloads/` for `generalist-gaming-agent.zip`.

```bash
.venv/bin/python scripts/import_kit.py
.venv/bin/python scripts/check_kit.py data/official
```

For a different ZIP filename, supply its path to the importer. It checks the expected paths and file integrity, keeps the original ZIP, extracts into `data/official/` and records a SHA-256 digest and file counts in `logs/kit.json`. It stops if either output already exists.

Keep data, weights, personal credentials and outputs out of Git. Store local results under `logs/`. Record any new verified result, blocker and next step in the project plan.
