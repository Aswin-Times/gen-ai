"""Run the practice cells locally with fake games and models, without Kaggle or a GPU."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from PIL import Image

from scripts.build_notebooks import build, SOURCES
from scripts.practice import run_practice
from scripts.practice_metrics import summarize_run


class Action:
    def __init__(self, tool, params=None):
        self.tool = tool
        self.params = params or {}


class FakeInputs(dict):
    def to(self, _):
        return self


class FakeGame:
    def __init__(self, jpeg):
        self.jpeg = jpeg
        self.actions = []
        self.stopped = False

    def initialize(self, settings):
        self.settings = settings

    def tools(self):
        return []

    def is_terminal(self):
        return len(self.actions) == 3

    def get_observation(self):
        frame = 28 * len(self.actions)
        return SimpleNamespace(
            image=self.jpeg, frame=frame, elapsed_s=frame / 20,
            info=dict(description="Test", controls="Space", width=160, height=96),
        )

    def handle_tool(self, tool, params):
        self.actions.append((tool, params))
        if len(self.actions) == 2:
            return {"ok": False, "error": "sensitive refusal"}
        return {"ok": True}

    def stop(self):
        self.stopped = True


class PracticeNotebookTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name)
        buf = io.BytesIO()
        Image.new("RGB", (160, 96), "green").save(buf, format="JPEG")
        self.game = FakeGame(buf.getvalue())

    def run_notebook(self, name, fail=False):
        notebook = build(name)
        self.assertFalse(notebook["metadata"]["kaggle"]["isInternetEnabled"])
        cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"]}
        model, processor = Mock(), Mock()
        processor.apply_chat_template.return_value = "mock"
        processor.return_value = FakeInputs(input_ids=SimpleNamespace(shape=(1, 1)))
        processor.decode.side_effect = ['click","params":{"x":999,"y":0}}', 'malformed',
                                        'press_key","params":{"key":"Space"}}']
        model.generate.return_value = MagicMock()
        # Drex option 1 is Space.
        model.predict.return_value = [[0., 1.] + [0.] * 253]
        if fail:
            model.predict.side_effect = ValueError("private failure")
        scope = dict(MODEL_NAME=name, model=model, processor=processor,
                     io=io, json=json, time=Mock(time=Mock(return_value=0.)))
        game_type = Mock(return_value=self.game)
        fake_modules = {"gga": SimpleNamespace(), "gga.protocol": SimpleNamespace(Action=Action),
                        "gga.game": SimpleNamespace(Game=game_type)}
        with patch.dict(sys.modules, fake_modules), redirect_stdout(io.StringIO()):
            for key in ("policy", "metrics", "runner", "play"):
                src = cells[key].replace("/kaggle/working", str(self.output))
                exec(compile(src, key, "exec"), scope)
        self.assertTrue(self.game.stopped)
        self.assertEqual(self.game.settings, {"minutes": 1.0})
        self.assertEqual(game_type.call_args.args[0], "off_line")
        summary = self.summary()
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["turns"], 3)
        self.assertEqual(summary["refused_count"], 1)
        self.assertEqual(summary["observation_gap_s"]["median"], 1.4)
        self.assertNotIn("score", summary)
        self.assertNotIn("sensitive refusal", str(summary))
        self.assertEqual(summary, scope["result"])

    def summary(self):
        path, = self.output.rglob("metrics.json")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_gemma_bounds_and_bad_json(self):
        self.run_notebook("Gemma")
        self.assertEqual(self.game.actions, [
            ("click", {"x": 159, "y": 0}), ("skip", {}),
            ("press_key", {"key": "Space"}),
        ])

    def test_drex_selects_space(self):
        self.run_notebook("Drex")
        for tool, params in self.game.actions:
            self.assertEqual(tool, "sequence")
            self.assertEqual(params["steps"][1]["keys"], ["Space"])

    def test_agent_error_stops_and_reports_failure(self):
        with self.assertRaises(ValueError):
            self.run_notebook("Drex", fail=True)
        self.assertTrue(self.game.stopped)
        summary = self.summary()
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(summary["exception_type"], "ValueError")
        self.assertNotIn("private failure", str(summary))

    def test_end_of_episode_and_early_stops(self):
        for expected, error, cap in (("completed", None, None),
                                     ("wall_capped", None, 0.0),
                                     ("driver_error", "private diagnostic", None)):
            with self.subTest(status=expected):
                env = Mock(driver_error=error, wall_capped=cap, elapsed_s=1.0, video=None)
                env.is_terminal.return_value = False
                env.get_observation.side_effect = [
                    SimpleNamespace(info={"remaining_s": 0.8}, frame=4, elapsed_s=0.2),
                    SimpleNamespace(info={"remaining_s": 0.0}),
                ]
                env.handle_tool.return_value = {"ok": False, "error": "episode is stopped"}
                agent = Mock(thought_s=0.2)
                agent.step.return_value = Action("skip")
                with redirect_stdout(io.StringIO()):
                    report = run_practice(game_type=Mock(return_value=env), agent=agent,
                                          name="test", game="off_line", seconds=1, pacing=0,
                                          output=self.output, summarize=summarize_run)
                agent.step.assert_called_once()
                env.stop.assert_called_once()
                self.assertEqual(report["status"], expected)
                self.assertEqual(report["actual_play_seconds"], 1.0)
                self.assertEqual(report["expired_replies"], 1)
                self.assertEqual(report["refused_count"], 0)
                self.assertNotIn("private diagnostic", str(report))

    def test_clean_practice_only_notebooks(self):
        for name in SOURCES:
            n = build(name)
            for c in n["cells"]:
                if c["cell_type"] == "code":
                    self.assertEqual(c["outputs"], [])
                    self.assertNotIn("GGAInferenceServer", "".join(c["source"]))


if __name__ == "__main__":
    unittest.main()
