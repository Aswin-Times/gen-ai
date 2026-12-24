"""Run one minute of Off Line locally with the official template agent."""

import os
from pathlib import Path
import socket
import sys
from time import perf_counter

from practice import run_practice
from practice_metrics import summarize_run

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.umask(0o077)
    sys.dont_write_bytecode = True
    kit = ROOT / "data" / "official"
    runtime = ROOT / ".venv" / "gga-local"
    if not (kit / "submission/agent.py").is_file():
        sys.exit("Import the competition kit first.")
    sys.path.insert(0, str(kit))
    if runtime.is_dir():
        sys.path.insert(0, str(runtime / "packages"))
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(runtime / "browsers")
    os.environ.update(GGA_HEADLESS="1", GGA_SEED="0")

    from gga.game import Game
    from submission.agent import Agent

    class TimedTemplate(Agent):
        def step(self, obs, tools):
            start = perf_counter()
            action = super().step(obs, tools)
            self.thought_s = perf_counter() - start
            return action

    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
    except PermissionError:
        sys.exit("The game needs a local loopback socket. Run this in your Ubuntu terminal.")

    print("Starting Off Line with the official template for 60 game seconds.", flush=True)
    result = run_practice(game_type=Game, agent=TimedTemplate(), name="Official template",
                          game="off_line", seconds=60, pacing=0, output=ROOT / "logs",
                          summarize=summarize_run)
    if result["status"] != "completed":
        sys.exit(f"Off Line stopped with status {result['status']}. See the timing report.")
    print(f"Game time {result['actual_play_seconds']} s. Replay {result['replay'] or 'unavailable'}.")
    print(f"{result['turns']} decisions, {result['refused_count']} refused. "
          f"Median decision time {result['model_time_s']['median'] * 1000:.3f} ms.")


if __name__ == "__main__":
    main()
