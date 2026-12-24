import json
import unittest

from scripts.practice_metrics import summarize_run


class PracticeMetricsTest(unittest.TestCase):
    def setUp(self):
        self.run_data = dict(
            model="Gemma", game="off_line", play_seconds=60, reply_seconds=1.25,
            replies=[0.87, 0.91], frames=[4, 32], refused=[],
        )

    def test_model_time_and_observation_gap_are_separate(self):
        # Synthetic trace with one slow start and nineteen 28-frame gaps.
        self.run_data.update(
            replies=[1.99] + [0.87] * 20,
            frames=[0] + [44 + i * 28 for i in range(20)],
            refused=["private diagnostic"],
        )
        result = summarize_run(**self.run_data)
        self.assertEqual(result["turns"], 21)
        self.assertEqual(result["refused_count"], 1)
        self.assertEqual(result["model_time_s"], dict(median=0.87, p95=0.87, max=1.99))
        self.assertEqual(result["observation_gap_s"], dict(median=1.4, p95=1.4, max=2.2))
        self.assertNotIn("private diagnostic", json.dumps(result, allow_nan=False))

    def test_one_frame_has_no_interval(self):
        self.run_data.update(model="Drex", reply_seconds=0, replies=[0.3], frames=[0])
        result = summarize_run(**self.run_data)
        self.assertIsNone(result["observation_gap_s"])
        self.assertEqual(result["model_time_s"]["median"], 0.3)

    def test_reject_invalid_traces(self):
        for changes in (
            dict(replies=[], frames=[]), dict(frames=[1]), dict(frames=[2, 2]),
            dict(frames=[8, 0]), dict(frames=[-1, 4]), dict(frames=[0, 1.5]),
            dict(replies=[0, float("nan")]), dict(replies=[0, -1]),
            dict(refused=["a", "b", "c"]), dict(refused="x"), dict(model=""),
            dict(play_seconds=0), dict(reply_seconds=float("inf")),
        ):
            with self.subTest(**changes), self.assertRaises(ValueError):
                summarize_run(**(self.run_data | changes))


if __name__ == "__main__":
    unittest.main()
