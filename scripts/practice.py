"""Common practice loop for the two starters, with no submission API calls."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter


def run_practice(*, game_type, agent, name, game, seconds, pacing, output, summarize):
    if game not in ("off_line", "asteroid_capitalist", "blarglike", "cavebots"):
        raise ValueError("Select one of the four official practice games.")
    if not 0 < seconds <= 600:
        raise ValueError("Set a duration between 0 and 600 seconds, excluding zero.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(output) / f"{game}-{stamp}"
    run_dir.mkdir(parents=True)
    env = game_type(game, video_dir=str(run_dir))
    frames, replies, refused = [], [], []
    actions = Counter()
    record = {"status": "incomplete", "model": name, "game": game, "expired_replies": 0,
              "started_utc": stamp, "play_seconds": seconds, "reply_seconds": pacing}
    try:
        env.initialize({"minutes": seconds / 60})
        try:
            tools = env.tools()
            start = perf_counter()
            while not env.is_terminal():
                obs = env.get_observation()
                if obs.info.get("remaining_s") == 0:
                    break
                action = agent.step(obs, tools)
                result = env.handle_tool(action.tool, action.params)
                actions[action.tool] += 1
                frames.append(int(obs.frame))
                replies.append(float(agent.thought_s))
                if result.get("error") == "episode is stopped":
                    record["expired_replies"] += 1
                elif not result["ok"]:
                    refused.append(result.get("error"))
                record["last_observation_s"] = float(obs.elapsed_s)
            record["play_loop_wall_s"] = perf_counter() - start
        finally:
            env.stop()
            record["actual_play_seconds"] = getattr(env, "elapsed_s", None)
            video = getattr(env, "video", None)
            record["replay"] = Path(video).name if video and Path(video).is_file() else None

        if frames:
            record.update(summarize(model=name, game=game, play_seconds=seconds,
                                    reply_seconds=pacing, frames=frames, replies=replies,
                                    refused=refused))
        if getattr(env, "driver_error", None):
            record["status"] = "driver_error"
        elif getattr(env, "wall_capped", None) is not None:
            record["status"] = "wall_capped"
        elif frames:
            record["status"] = "completed"
    except Exception as exc:
        record["exception_type"] = type(exc).__name__
        raise
    finally:
        record["action_counts"] = dict(actions)
        report = run_dir / "metrics.json"
        report.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Practice results: {report}")
    return record
