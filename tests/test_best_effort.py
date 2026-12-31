import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import bot  # noqa: E402


def q(qtype, **kw):
    return bot.Question(post_id=1, question_id=2, title="t", qtype=qtype, **kw)


class TestAggregateBinary(unittest.TestCase):
    def test_trimmed_mean_and_shrinkage(self):
        agg = bot.aggregate_binary([0.6, 0.62, 0.58, 0.61, 0.99])
        # wild 0.99 trimmed away; result near 0.6, shrunk toward 0.5
        self.assertLess(agg["probability"], 0.62)
        self.assertGreater(agg["probability"], 0.55)

    def test_strong_ensemble_gets_wider_caps(self):
        agg = bot.aggregate_binary([0.97, 0.96, 0.97, 0.98, 0.96])
        self.assertTrue(agg["strong"])
        self.assertGreater(agg["probability"], bot.PROB_MAX)
        self.assertLessEqual(agg["probability"], bot.PROB_MAX_STRONG)

    def test_weak_ensemble_capped_tighter(self):
        agg = bot.aggregate_binary([0.99])
        self.assertLessEqual(agg["probability"], bot.PROB_MAX)
        agg2 = bot.aggregate_binary([0.99, 0.4, 0.95, 0.3, 0.9])
        self.assertFalse(agg2["strong"])
        self.assertLessEqual(agg2["probability"], bot.PROB_MAX)

    def test_rejects_invalid_samples(self):
        with self.assertRaises(ValueError):
            bot.aggregate_binary([])
        with self.assertRaises(ValueError):
            bot.aggregate_binary([1.0, 0.5])


class TestAggregateMC(unittest.TestCase):
    def test_floor_and_sum(self):
        agg = bot.aggregate_mc([[0.98, 0.01, 0.01], [0.9, 0.05, 0.05]])
        probs = agg["probabilities"]
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertTrue(all(p >= 0.005 for p in probs))  # no ~0 category
        self.assertLessEqual(max(probs), 0.96)


class TestNumericPercentiles(unittest.TestCase):
    def test_cdf_shape_and_median(self):
        question = q("numeric", range_min=0, range_max=100)
        cdf = bot.numeric_cdf_from_percentiles(
            question, {10: 20, 25: 32, 50: 45, 75: 58, 90: 72})
        self.assertEqual(len(cdf), 201)
        self.assertTrue(all(b > a for a, b in zip(cdf, cdf[1:])))
        self.assertTrue(all(b - a <= 0.2 for a, b in zip(cdf, cdf[1:])))
        median_idx = min(range(201), key=lambda i: abs(cdf[i] - 0.5))
        self.assertAlmostEqual(median_idx / 200, 0.45, delta=0.03)
        # fat tails: some mass beyond p10/p90 points
        self.assertGreater(cdf[0], 0.0)
        self.assertLess(cdf[-1], 1.0)

    def test_spread_inflation_widens(self):
        question = q("numeric", range_min=0, range_max=100)
        narrow = bot.numeric_cdf_from_percentiles(
            question, {10: 40, 25: 45, 50: 50, 75: 55, 90: 60})
        # p90 elicited at 60 -> CDF at 60 must be < 0.90 after widening
        self.assertLess(narrow[120], 0.90)

    def test_rejects_bad_percentiles(self):
        question = q("numeric", range_min=0, range_max=100)
        with self.assertRaises(ValueError):
            bot.numeric_cdf_from_percentiles(question, {10: 1, 90: 2})
        with self.assertRaises(ValueError):
            bot.numeric_cdf_from_percentiles(
                question, {10: 50, 50: 40, 90: 60})


class TestEntryAndComment(unittest.TestCase):
    def test_binary_entry(self):
        entry = {"post_id": 7, "question_id": 8, "title": "x?",
                  "qtype": "binary", "samples": [0.62, 0.58, 0.71, 0.55, 0.66],
                  "base_rate": 0.4, "base_rate_note": "ref class",
                  "key_factors": ["factor A"],
                  "sources": [{"title": "Src", "url": "https://example.org"}]}
        question, payload, comment = bot.payload_from_entry(entry)
        self.assertTrue(0.55 < payload["probability_yes"] < 0.65)
        self.assertIn("Base rate", comment)
        self.assertIn("factor A", comment)
        self.assertIn("https://example.org", comment)
        self.assertIn("automated bot", comment)
        self.assertIn("Ensemble: 5", comment)

    def test_numeric_entry_averages_percentile_samples(self):
        entry = {"post_id": 7, "question_id": 9, "title": "n?",
                 "qtype": "numeric", "range_min": 0, "range_max": 100,
                 "percentiles": [{10: 20, 50: 45, 90: 72},
                                 {10: 24, 50: 50, 90: 78}]}
        _, payload, _ = bot.payload_from_entry(entry)
        self.assertEqual(len(payload["continuous_cdf"]), 201)


class TestPromptAndPlanning(unittest.TestCase):
    def test_prompt_contents(self):
        question = q("binary", resolution_criteria="Resolves YES if X.",
                     close_time="2027-01-11T03:00:00Z")
        prompt = bot.build_research_prompt(question, framing_idx=0)
        self.assertIn("Resolves YES if X.", prompt)
        self.assertIn("BLIND BASE RATE FIRST", prompt)
        self.assertIn("outside_view", prompt)
        self.assertIn('"probability"', prompt)
        # framings differ per sample
        self.assertNotEqual(
            prompt, bot.build_research_prompt(question, framing_idx=2))

    def test_deadlines_and_urgency(self):
        close = datetime(2027, 1, 11, 3, 0, tzinfo=timezone.utc)
        question = q("binary", close_time=close.isoformat())
        plan = bot.plan_deadlines(question)
        self.assertEqual(plan["submit_by"], close - timedelta(minutes=45))
        self.assertEqual(plan["fallback_by"], close - timedelta(minutes=20))
        self.assertEqual(bot.urgency(question, close - timedelta(hours=2)),
                         "research")
        self.assertEqual(bot.urgency(question, close - timedelta(minutes=30)),
                         "submit_now")
        self.assertEqual(bot.urgency(question, close - timedelta(minutes=10)),
                         "fallback_now")
        self.assertEqual(bot.urgency(question, close), "closed")


class TestQueueAndScoring(unittest.TestCase):
    def test_enqueue_dedupes(self):
        posts = [{"id": 1, "title": "a", "scheduled_close_time":
                  "2027-01-11T03:00:00Z",
                  "question": {"id": 11, "type": "binary",
                               "resolution_criteria": "r"}},
                 {"id": 2, "title": "b",
                  "question": {"id": 12, "type": "conditional"}}]
        with tempfile.TemporaryDirectory() as td:
            queue = Path(td) / "queue.jsonl"
            ledger = bot.Ledger(Path(td) / "ledger.jsonl")
            new = bot.enqueue_new(posts, ledger, queue)
            self.assertEqual([x.question_id for x in new], [11])
            self.assertEqual(bot.enqueue_new(posts, ledger, queue), [])
            record = json.loads(queue.read_text().splitlines()[0])
            self.assertEqual(record["resolution_criteria"], "r")
            self.assertIsNotNone(record["submit_by"])

    def test_scoring_and_platt_gate(self):
        records = [{"probability": 0.9, "outcome": 1}] * 10 + \
                  [{"probability": 0.9, "outcome": 0}] * 10
        scores = bot.score_history(records)
        self.assertEqual(scores["n"], 20)
        self.assertAlmostEqual(scores["brier"], 0.41, places=2)
        self.assertIsNone(bot.fit_platt(records))  # <30: no fit
        fit = bot.fit_platt(records * 2)
        self.assertIsNotNone(fit)
        a, b = fit
        # overconfident history -> recalibration pulls 0.9 down a lot
        self.assertLess(bot.calibrate(0.9, a, b), 0.75)


if __name__ == "__main__":
    unittest.main()
