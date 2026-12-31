import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import bot  # noqa: E402


def q(qtype, **kw):
    return bot.Question(post_id=1, question_id=2, title="t", qtype=qtype, **kw)


class TestForecast(unittest.TestCase):
    def test_binary_default_and_caps(self):
        self.assertEqual(bot.forecast_question(q("binary"))["probability_yes"], 0.5)
        extreme = bot.forecast_question(q("binary"), prior=0.999)
        self.assertLessEqual(extreme["probability_yes"], bot.PROB_MAX)
        self.assertGreater(extreme["probability_yes"], 0.5)

    def test_mc_sums_to_one(self):
        payload = bot.forecast_question(
            q("multiple_choice", options=["A", "B", "C"]))
        self.assertAlmostEqual(
            sum(payload["probability_yes_per_category"]), 1.0, places=6)

    def test_numeric_cdf_monotonic_201(self):
        cdf = bot.forecast_question(q("numeric"))["continuous_cdf"]
        self.assertEqual(len(cdf), 201)
        self.assertTrue(all(b > a for a, b in zip(cdf, cdf[1:])))
        self.assertTrue(all(b - a <= 0.2 for a, b in zip(cdf, cdf[1:])))

    def test_comment_discloses_bot_and_forecast(self):
        question = q("binary")
        text = bot.build_comment(
            question, bot.forecast_question(question), "deterministic fallback")
        self.assertIn("P(yes) = 50.0%", text)
        self.assertIn("automated bot", text)

    def test_parse_post_rejects_unknown_type(self):
        post = {"id": 1, "title": "x",
                "question": {"id": 2, "type": "conditional"}}
        self.assertIsNone(bot.parse_post(post))


if __name__ == "__main__":
    unittest.main()
