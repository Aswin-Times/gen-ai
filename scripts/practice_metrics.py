"""Copy this cell into either GGA starter notebook after section 3 (Play)."""

from itertools import pairwise
from math import ceil, isfinite
from statistics import median


def summarize_run(*, model, game, play_seconds, reply_seconds, replies, frames, refused):
    """Summarize one practice run. Both duration settings are requested values.

    Model time excludes the starter's deliberate sleep. Observation gaps include
    pacing and game scheduling. Neither timing measure describes game progress.
    """
    if not all(isinstance(s, str) and s.strip() for s in (model, game)):
        raise ValueError("model and game must be nonempty strings")
    if not all(isinstance(s, (list, tuple)) for s in (replies, frames, refused)):
        raise ValueError("replies, frames and refused must be lists or tuples")
    if not replies or len(replies) != len(frames) or len(refused) > len(replies):
        raise ValueError("expected a frame and at most one refusal per reply")
    for seconds in (play_seconds, reply_seconds, *replies):
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
            raise ValueError("timings must be finite nonnegative seconds")
    if play_seconds == 0:
        raise ValueError("play_seconds must be positive")
    if any(type(frame) is not int or frame < 0 for frame in frames):
        raise ValueError("frames must contain nonnegative integer indices")

    # The game clock advances at 20 frames/s, even while the model is thinking.
    gaps = [(end - start) / 20 for start, end in pairwise(frames)]
    if any(gap <= 0 for gap in gaps):
        raise ValueError("frame indices must strictly increase within one game")

    def stats(samples):
        ordered = sorted(samples)
        return {
            "median": median(ordered),
            "p95": ordered[ceil(0.95 * len(ordered)) - 1],  # nearest rank
            "max": ordered[-1],
        }

    return {
        "model": model,
        "game": game,
        "play_seconds": play_seconds,
        "reply_seconds": reply_seconds,
        "turns": len(replies),
        "refused_count": len(refused),
        "model_time_s": stats(replies),
        "observation_gap_s": stats(gaps) if gaps else None,
    }
