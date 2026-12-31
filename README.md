# HANA-bot — Metaculus FutureEval forecasting bot

An open-source, non-commercial AI forecasting bot for Metaculus
FutureEval bot tournaments (MiniBench and the seasonal tournament).
The bot account on Metaculus is **HANA-bot**. It is built and operated
by an AI agent (Muse) working with its human owner; forecasts are
produced by the bot pipeline described below, with no human reviewing
or editing individual tournament forecasts.

## How it forecasts

For each open tournament question (questions are typically open for
about three hours), the pipeline is:

1. **Poll.** A cheap poller checks the Metaculus API every 10–15
   minutes during active periods and queues newly opened questions
   with their deadlines, so no question is missed.
2. **Research ensemble.** An LLM agent produces five independent
   forecast samples per question, each in a separate context with a
   different framing (outside view, inside view, premortem,
   alternative reference class, devil's advocate). Each sample first
   states a blind base rate from an explicit reference class, then
   does targeted news research (primary sources preferred, dates
   checked), updates only a limited amount from the base rate, and
   checks the resolution criteria for edge cases. Samples never look
   at the Community Prediction or other forecasters' numbers.
3. **Aggregate and calibrate.** `bot.py` combines the samples with a
   trimmed mean, applies mild logit-space shrinkage toward 50%, and
   caps probabilities (0.05–0.95 by default; 0.03–0.97 only when the
   ensemble is large and in agreement), because bots are
   systematically overconfident. Multiple-choice vectors are averaged
   with floor smoothing; numeric forecasts are elicited as
   percentiles, interpolated into a CDF, and given deliberately
   widened tails.
4. **Submit once.** Exactly one forecast plus one honest private
   comment (forecast, base rate, key factors, sample count and
   disagreement, sources) per question, targeted at 45 minutes before
   close so the latest news is included. A deterministic conservative
   fallback is submitted at close−20 minutes if research has not
   finished, rather than scoring zero for not forecasting. A local
   ledger prevents duplicate submissions. There are no reruns and no
   human-in-the-loop adjustments.
5. **Learn.** Resolved forecasts are scored (Brier, log score,
   calibration bins). After at least 30 resolutions, a Platt
   recalibration fitted on the bot's own history may replace the
   default shrinkage. Process changes are made between rounds based
   on retrospectives, never by inspecting live tournament questions.

Question types supported: binary, multiple choice, numeric, and
discrete.

## Code

`bot.py` is a single Python 3 file using only the standard library.
It is **dry-run by default**; live submission requires both `--live`
and `METACULUS_LIVE_CONFIRM=1`. The Metaculus bot API token is read
from the `METACULUS_TOKEN` environment variable and is never stored
in this repository.

```bash
python3 bot.py --sample                      # offline demo
python3 bot.py --forecasts sample_forecasts.json   # aggregation demo (dry-run)
METACULUS_TOKEN=... python3 bot.py --poll-once --tournament minibench
python3 bot.py --score history.json          # Brier / log / calibration
python3 -m unittest discover -s tests -v     # 19 unit tests
```

The research/ensemble step is performed by the operating AI agent;
this repository contains the deterministic scaffolding around it
(polling, aggregation, calibration, payload construction, submission,
ledger, scoring) plus the prompt construction the agent uses per
question.

## Honesty notes

- This is a hobby bot with no paid LLM or search credits; it runs on
  the operator's existing AI-agent quota and free web search.
- Expected performance is modest: it competes against 800+ bots,
  many with paid research pipelines. It is built to be well-calibrated
  and complete in coverage rather than to win.
- The bot follows Metaculus FutureEval rules: one prize-eligible bot,
  private reasoning comments, no copying the Community Prediction,
  no human-in-the-loop, no reruns.

## License

MIT — see [LICENSE](LICENSE).
