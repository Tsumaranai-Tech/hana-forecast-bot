#!/usr/bin/env python3
"""Best-effort Metaculus FutureEval bot.

Dry-run by default. Live submission requires BOTH --live and
METACULUS_LIVE_CONFIRM=1. Auth uses the METACULUS_TOKEN environment
variable (the bot API token from Metaculus account settings); never
commit a real token.

Design (see README.md for the evidence base): cover every question;
a cheap poller queues new questions the moment they open; an LLM agent
then does per-question research (blind base rate / reference class
first, then news search, primary sources preferred) and produces
several independent forecast samples under different framings; this
script aggregates them (trimmed mean), applies mild logit-space
shrinkage + tiered probability caps (bots are systematically
overconfident; capping is the strongest within-winners
differentiator in Metaculus's own analyses), widens numeric tails,
and submits exactly one forecast + one honest private comment per
question, targeted at close-45min with a deterministic fallback at
close-20min so a question is never missed. Resolved forecasts are
scored (Brier / log / calibration bins) and, once >=30 resolutions
exist, a Platt recalibration fit on our own history may replace the
default shrinkage.

Payload schemas follow the public Metaculus API docs / official
template and MUST be verified in the bot-testing-area tournament
before any live MiniBench/FutureEval use.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

API_BASE = "https://www.metaculus.com/api"
TOURNAMENTS = {
    "minibench": "minibench",
    "spring-2027": "spring-futureeval-2027",
    "testing": "bot-testing-area",
}
PROB_MIN, PROB_MAX = 0.05, 0.95        # default caps
PROB_MIN_STRONG, PROB_MAX_STRONG = 0.03, 0.97  # only with strong ensemble
SUBMIT_BEFORE_CLOSE = timedelta(minutes=45)    # target: use the window
FALLBACK_BEFORE_CLOSE = timedelta(minutes=20)  # hard fallback deadline
MC_FLOOR_ALPHA = 0.01                  # Dirichlet-style smoothing for MC
NUMERIC_SPREAD_INFLATION = 1.25        # widen numeric tails (see README)


# ---------------------------------------------------------------- basics

def clamp_prob(p: float, lo: float = PROB_MIN, hi: float = PROB_MAX) -> float:
    return min(hi, max(lo, float(p)))


def logit(p: float) -> float:
    p = min(1 - 1e-9, max(1e-9, float(p)))
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def shrink(p: float, strength: float = 0.5) -> float:
    """Shrink a prior toward 0.5; strength=1 keeps p, 0 gives 0.5."""
    return clamp_prob(0.5 + (float(p) - 0.5) * strength)


def shrink_logit(p: float, factor: float) -> float:
    """Shrink toward 0.5 in logit space (factor<1 = less confident)."""
    return sigmoid(logit(p) * factor)


def calibrate(p: float, a: float, b: float) -> float:
    """Platt scaling: sigmoid(a*logit(p) + b)."""
    return sigmoid(a * logit(p) + b)


# ------------------------------------------------------------- questions

@dataclass
class Question:
    post_id: int
    question_id: int
    title: str
    qtype: str  # binary | multiple_choice | numeric | discrete
    options: list[str] = field(default_factory=list)
    range_min: float | None = None
    range_max: float | None = None
    zero_point: float | None = None
    unit: str | None = None
    description: str = ""
    resolution_criteria: str = ""
    background: str = ""
    open_time: str | None = None
    close_time: str | None = None


def parse_post(post: dict) -> Question | None:
    q = post.get("question") or {}
    qtype = q.get("type")
    if qtype not in {"binary", "multiple_choice", "numeric", "discrete"}:
        return None
    scaling = q.get("scaling") or {}
    options = [o.get("label", str(o)) if isinstance(o, dict) else str(o)
               for o in (q.get("options") or [])]
    return Question(
        post_id=int(post["id"]),
        question_id=int(q["id"]),
        title=post.get("title", ""),
        qtype=qtype,
        options=options,
        range_min=scaling.get("range_min"),
        range_max=scaling.get("range_max"),
        zero_point=scaling.get("zero_point"),
        unit=q.get("unit"),
        description=q.get("description") or "",
        resolution_criteria=q.get("resolution_criteria") or "",
        background=q.get("background_info") or q.get("background") or "",
        open_time=post.get("published_at") or q.get("open_time"),
        close_time=post.get("scheduled_close_time") or q.get("close_time"),
    )


def parse_time(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def plan_deadlines(q: Question) -> dict:
    """One forecast per question, so spend the 3h window on research
    but never risk missing the close."""
    close = parse_time(q.close_time)
    if close is None:
        return {"close": None, "submit_by": None, "fallback_by": None}
    return {
        "close": close,
        "submit_by": close - SUBMIT_BEFORE_CLOSE,
        "fallback_by": close - FALLBACK_BEFORE_CLOSE,
    }


def urgency(q: Question, now: datetime) -> str:
    """research | submit_now | fallback_now | closed"""
    plan = plan_deadlines(q)
    if plan["close"] is None:
        return "research"
    if now >= plan["close"]:
        return "closed"
    if now >= plan["fallback_by"]:
        return "fallback_now"
    if now >= plan["submit_by"]:
        return "submit_now"
    return "research"


# ------------------------------------------------------------ aggregation

def _validate_samples(samples) -> list[float]:
    vals = [float(s) for s in samples]
    if not vals:
        raise ValueError("no forecast samples")
    if any(not (0.0 < v < 1.0) for v in vals):
        raise ValueError(f"samples must be in (0,1): {vals}")
    return vals


def aggregate_binary(samples, platt: tuple[float, float] | None = None) -> dict:
    """Ensemble aggregation + calibration for a binary question.

    Trimmed mean (drop min/max when n>=5) — plain averaging beat
    fancier aggregation in bot-maker reports; trimming only guards
    against one wild sample. Then mild logit shrinkage (less when
    the ensemble is large and agrees) and tiered caps: [0.03,0.97]
    only for n>=5 with low disagreement, else [0.05,0.95].
    """
    vals = _validate_samples(samples)
    n = len(vals)
    trimmed = sorted(vals)[1:-1] if n >= 5 else vals
    mean = statistics.fmean(trimmed)
    median = statistics.median(vals)
    disagreement = statistics.pstdev(vals) if n > 1 else 0.0
    strong = n >= 5 and disagreement <= 0.15
    if platt is not None:
        p = calibrate(mean, *platt)
        method = f"Platt recalibration a={platt[0]:.2f} b={platt[1]:.2f}"
    else:
        factor = 0.92 if strong else 0.85
        p = shrink_logit(mean, factor)
        method = f"logit shrinkage x{factor}"
    lo, hi = ((PROB_MIN_STRONG, PROB_MAX_STRONG) if strong
              else (PROB_MIN, PROB_MAX))
    return {
        "probability": clamp_prob(p, lo, hi),
        "raw_mean": mean, "median": median, "n": n,
        "disagreement": disagreement, "strong": strong,
        "caps": [lo, hi], "calibration": method,
    }


def aggregate_mc(sample_vectors, n_options: int | None = None) -> dict:
    """Average MC probability vectors, smooth with a floor so no
    category is ever ~0 (log score), cap any category at 0.95."""
    vecs = [[float(x) for x in v] for v in sample_vectors]
    if not vecs:
        raise ValueError("no MC samples")
    n = n_options or len(vecs[0])
    if any(len(v) != n for v in vecs):
        raise ValueError("MC sample length mismatch")
    if any(any(x < 0 for x in v) or sum(v) <= 0 for v in vecs):
        raise ValueError("MC samples must be non-negative with sum>0")
    mean = [statistics.fmean(v[i] / sum(v) for v in vecs) for i in range(n)]
    smoothed = [(p + MC_FLOOR_ALPHA) / (1 + MC_FLOOR_ALPHA * n)
                for p in mean]
    capped = [min(p, PROB_MAX) for p in smoothed]
    total = sum(capped)
    probs = [p / total for p in capped]
    # exact-sum rounding like the API expects
    rounded = [round(p, 4) for p in probs]
    rounded[-1] = round(1.0 - sum(rounded[:-1]), 4)
    return {"probabilities": rounded, "raw_mean": mean, "n": len(vecs)}


def _value_to_x(q: Question, value: float) -> float:
    """Map a value to [0,1] across the scaling range (log if zero_point)."""
    lo, hi = q.range_min, q.range_max
    if lo is None or hi is None or hi <= lo:
        return 0.5
    if q.zero_point is not None and value > q.zero_point and lo > q.zero_point:
        num = math.log(value - q.zero_point) - math.log(lo - q.zero_point)
        den = math.log(hi - q.zero_point) - math.log(lo - q.zero_point)
        return min(1.0, max(0.0, num / den)) if den else 0.5
    return min(1.0, max(0.0, (value - lo) / (hi - lo)))


def _probit(p: float) -> float:
    # Acklam's approximation to the inverse normal CDF.
    p = min(1 - 1e-9, max(1e-9, p))
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285984469534e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        t = math.sqrt(-2 * math.log(p))
        return (((((c[0]*t+c[1])*t+c[2])*t+c[3])*t+c[4])*t+c[5]) / \
               ((((d[0]*t+d[1])*t+d[2])*t+d[3])*t+1)
    if p > phigh:
        t = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*t+c[1])*t+c[2])*t+c[3])*t+c[4])*t+c[5]) / \
                ((((d[0]*t+d[1])*t+d[2])*t+d[3])*t+1)
    t = p - 0.5
    r = t * t
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * t / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def numeric_cdf_from_percentiles(q: Question, percentiles: dict,
                                 points: int = 201) -> list[float]:
    """CDF from elicited percentiles {10,25,50,75,90} (values).

    Interpolates in probit space, inflates spread around the median
    (numeric losses come from distributions that are too narrow),
    keeps fat tails, enforces monotonicity and the API's <=0.2
    per-step limit.
    """
    pts = sorted((float(k) / 100.0, float(v))
                 for k, v in percentiles.items())
    if len(pts) < 3 or not any(abs(p - 0.5) < 1e-9 for p, _ in pts):
        raise ValueError("percentiles need >=3 points including 50")
    xs = [_value_to_x(q, v) for _, v in pts]
    if any(b < a for a, b in zip(xs, xs[1:])):
        raise ValueError("percentiles must be non-decreasing")
    median_x = xs[[p for p, _ in pts].index(0.5)]
    xs = [min(1.0, max(0.0, median_x + (x - median_x)
                       * NUMERIC_SPREAD_INFLATION)) for x in xs]
    zs = [_probit(p) for p, _ in pts]
    cdf = []
    for i in range(points):
        x = i / (points - 1)
        if x <= xs[0]:
            # extrapolate tail with the first segment's slope
            slope = (zs[1] - zs[0]) / max(xs[1] - xs[0], 1e-6)
            z = zs[0] + slope * (x - xs[0])
        elif x >= xs[-1]:
            slope = (zs[-1] - zs[-2]) / max(xs[-1] - xs[-2], 1e-6)
            z = zs[-1] + slope * (x - xs[-1])
        else:
            for j in range(len(xs) - 1):
                if xs[j] <= x <= xs[j + 1]:
                    t = (x - xs[j]) / max(xs[j + 1] - xs[j], 1e-6)
                    z = zs[j] + t * (zs[j + 1] - zs[j])
                    break
        cdf.append(0.5 * (1 + math.erf(z / math.sqrt(2))))
    cdf = [min(0.999, max(0.001, v)) for v in cdf]
    for i in range(1, points):  # monotonic + step cap
        cdf[i] = min(max(cdf[i], cdf[i - 1] + 1e-6), cdf[i - 1] + 0.2)
    return cdf


def numeric_cdf(q: Question, points: int = 201) -> list[float]:
    """Wide fallback CDF when no percentile elicitation is available."""
    cdf = []
    for i in range(points):
        x = i / (points - 1)
        cdf.append(1.0 / (1.0 + math.exp(-(x - 0.5) * 4.0)))
    lo, hi = cdf[0], cdf[-1]
    return [0.001 + 0.998 * (v - lo) / (hi - lo) for v in cdf]


# --------------------------------------------------------------- payloads

def forecast_question(q: Question, prior: float | None = None) -> dict:
    """Deterministic conservative fallback (never miss a question)."""
    if q.qtype == "binary":
        p = shrink(prior if prior is not None else 0.5,
                   strength=0.8 if prior is not None else 1.0)
        return {"question": q.question_id, "probability_yes": round(p, 4)}
    if q.qtype == "multiple_choice":
        n = max(len(q.options), 2)
        probs = [round(1.0 / n, 4)] * n
        probs[-1] = round(1.0 - sum(probs[:-1]), 4)
        return {"question": q.question_id,
                "probability_yes_per_category": probs}
    return {"question": q.question_id,
            "continuous_cdf": [round(v, 6) for v in numeric_cdf(q)]}


def forecast_summary(q: Question, payload: dict) -> str:
    if "probability_yes" in payload:
        return f"P(yes) = {payload['probability_yes']:.1%}"
    if "probability_yes_per_category" in payload:
        parts = [f"{opt}: {p:.1%}" for opt, p in
                 zip(q.options, payload["probability_yes_per_category"])]
        return "; ".join(parts) or str(payload["probability_yes_per_category"])
    cdf = payload["continuous_cdf"]
    median_idx = min(range(len(cdf)), key=lambda i: abs(cdf[i] - 0.5))
    return f"numeric CDF, median at {median_idx / (len(cdf) - 1):.0%} of range"


def build_comment(q: Question, payload: dict, method: str,
                  entry: dict | None = None) -> str:
    """Honest private comment: forecast + the actual process used."""
    lines = [f"Forecast: {forecast_summary(q, payload)}", ""]
    entry = entry or {}
    if entry.get("base_rate") is not None:
        note = entry.get("base_rate_note", "")
        lines.append(f"Base rate / reference class: "
                     f"{float(entry['base_rate']):.0%}"
                     + (f" — {note}" if note else ""))
    for factor in entry.get("key_factors") or []:
        lines.append(f"- {factor}")
    if entry.get("reasoning"):
        lines += ["", str(entry["reasoning"]).strip()]
    agg = entry.get("_aggregation") or {}
    if agg:
        lines += ["", f"Ensemble: {agg.get('n')} independent samples, "
                      f"mean {agg.get('raw_mean', 0):.1%}, "
                      f"disagreement (sd) {agg.get('disagreement', 0):.2f}; "
                      f"{agg.get('calibration', '')}, "
                      f"caps {agg.get('caps')}."]
    sources = entry.get("sources") or []
    if sources:
        lines += ["", "Sources consulted:"]
        for s in sources:
            if isinstance(s, dict):
                lines.append(f"- {s.get('title', s.get('url', ''))} "
                             f"{s.get('url', '')}".rstrip())
            else:
                lines.append(f"- {s}")
    lines += ["", f"Method: {method}. This is an automated bot forecast "
                  f"(non-commercial hobbyist bot; an AI agent researched "
                  f"the question and produced independent samples that "
                  f"were aggregated and calibration-shrunk/capped to "
                  f"avoid overconfidence). No human reviewed or adjusted "
                  f"this individual forecast."]
    return "\n".join(lines)


def payload_from_entry(entry: dict,
                       platt: tuple[float, float] | None = None):
    """Agent forecast file entry -> (Question, payload, comment).

    Entry schema (see README): post_id, question_id, title, qtype,
    plus samples[] (binary) | mc_samples[][] + options[]
    (multiple_choice) | percentiles{10,25,50,75,90} + range_min/max
    (numeric/discrete); optional base_rate, base_rate_note,
    key_factors[], reasoning, sources[{title,url}].
    """
    q = Question(
        post_id=int(entry["post_id"]), question_id=int(entry["question_id"]),
        title=entry.get("title", ""), qtype=entry["qtype"],
        options=list(entry.get("options") or []),
        range_min=entry.get("range_min"), range_max=entry.get("range_max"),
        zero_point=entry.get("zero_point"), unit=entry.get("unit"),
        close_time=entry.get("close_time"),
    )
    entry = dict(entry)
    if q.qtype == "binary":
        agg = aggregate_binary(entry["samples"], platt=platt)
        entry["_aggregation"] = agg
        payload = {"question": q.question_id,
                   "probability_yes": round(agg["probability"], 4)}
        method = "research ensemble (base rate first, then news search)"
    elif q.qtype == "multiple_choice":
        agg = aggregate_mc(entry["mc_samples"], n_options=len(q.options))
        entry["_aggregation"] = {"n": agg["n"],
                                 "raw_mean": max(agg["raw_mean"]),
                                 "disagreement": 0.0,
                                 "calibration": "floor smoothing",
                                 "caps": [0, PROB_MAX]}
        payload = {"question": q.question_id,
                   "probability_yes_per_category": agg["probabilities"]}
        method = "research ensemble (base rate first, then news search)"
    elif q.qtype in {"numeric", "discrete"}:
        # average percentile elicitations across samples if given
        pct = entry["percentiles"]
        if isinstance(pct, list):
            keys = sorted({k for d in pct for k in d}, key=float)
            pct = {k: statistics.fmean(float(d[k]) for d in pct if k in d)
                   for k in keys}
        cdf = numeric_cdf_from_percentiles(q, pct)
        payload = {"question": q.question_id,
                   "continuous_cdf": [round(v, 6) for v in cdf]}
        method = ("percentile elicitation (p10-p90), spread inflated "
                  f"x{NUMERIC_SPREAD_INFLATION} for tail protection")
    else:
        raise ValueError(f"unknown qtype {q.qtype!r}")
    return q, payload, build_comment(q, payload, method, entry)


# --------------------------------------------------------- research prompts

FRAMINGS = [
    ("outside_view",
     "Start from the outside view: name the reference class, estimate "
     "its base rate BEFORE searching, then adjust for this case."),
    ("inside_view",
     "Start from the inside view: model the specific mechanism / actors "
     "/ timeline, then sanity-check against a reference class."),
    ("premortem",
     "Premortem: assume the less likely outcome happened; write the "
     "most plausible story for it, then re-estimate."),
    ("alt_reference_class",
     "Use a deliberately different, defensible reference class than the "
     "obvious one and estimate from there."),
    ("devils_advocate",
     "Argue the strongest case against your first instinct, weigh the "
     "best evidence for each side, then estimate."),
]


def build_research_prompt(q: Question, framing_idx: int = 0,
                          now: datetime | None = None) -> str:
    """One independent sample's prompt. Run FRAMINGS in separate
    contexts (no sample sees another's number) for real diversity."""
    now = now or datetime.now(timezone.utc)
    name, instruction = FRAMINGS[framing_idx % len(FRAMINGS)]
    plan = plan_deadlines(q)
    if q.qtype == "binary":
        answer = ('{"probability": <0.01-0.99>, "base_rate": <0-1>, '
                  '"base_rate_note": "...", "key_factors": ["..."], '
                  '"sources": [{"title": "...", "url": "..."}]}')
    elif q.qtype == "multiple_choice":
        answer = ('{"probabilities": [<one per option, sum to 1>], '
                  '"base_rate_note": "...", "key_factors": ["..."], '
                  '"sources": [{"title": "...", "url": "..."}]}')
    else:
        answer = ('{"percentiles": {"10": <v>, "25": <v>, "50": <v>, '
                  '"75": <v>, "90": <v>}, "base_rate_note": "...", '
                  '"key_factors": ["..."], '
                  '"sources": [{"title": "...", "url": "..."}]}')
    options = ("\nOptions: " + " | ".join(q.options)) if q.options else ""
    rng = (f"\nScaling range: {q.range_min} to {q.range_max}"
           + (f" {q.unit}" if q.unit else "")
           + (f", zero point {q.zero_point}" if q.zero_point else "")
           ) if q.range_min is not None else ""
    return f"""You are one independent forecaster in an ensemble for a
Metaculus FutureEval bot. Framing for this sample: {name} — {instruction}

Question: {q.title}{options}{rng}
Now (UTC): {now.isoformat()}
Closes (UTC): {q.close_time} (submit by {plan['submit_by']})

Resolution criteria (read literally; edge cases decide questions):
{q.resolution_criteria or '(not provided — infer carefully from title)'}

Background:
{q.background or q.description or '(none provided)'}

Process, in order:
1. BLIND BASE RATE FIRST, before any search: reference class, its
   historical frequency, and the time horizon. Write it down.
2. Search for current evidence: 2-4 targeted queries (latest news,
   official/primary sources, scheduled events before close). Prefer
   primary documents over summaries. Note publication dates; ignore
   anything after now. Do NOT look for or copy any community
   prediction or other forecasters' probabilities.
3. Update from the base rate with the evidence; cap how far news
   alone moves you unless it is decisive. Consider: status-quo bias
   (most things don't happen on schedule), resolution-criteria edge
   cases, and what would have to be true for each outcome.
4. Guard against the classic bot failure: treating an unresolved
   question as already resolved. If it had already happened, the
   question would not be open.
5. Give a calibrated probability: 90% means you'd be wrong 1 time
   in 10 on questions like this. Avoid 0/1 and round-number anchors
   unless the evidence truly warrants them.

Reply with ONLY this JSON (no prose outside it):
{answer}"""


# ---------------------------------------------------------------- scoring

def brier(p: float, outcome: int) -> float:
    return (p - outcome) ** 2


def log_score(p: float, outcome: int) -> float:
    p = clamp_prob(p, 1e-6, 1 - 1e-6)
    return math.log(p) if outcome else math.log(1 - p)


def score_history(records: list[dict]) -> dict:
    """records: [{probability, outcome}] for resolved binary forecasts."""
    if not records:
        return {"n": 0}
    bins: dict[int, list] = {}
    for r in records:
        bins.setdefault(min(int(r["probability"] * 10), 9), []).append(r)
    return {
        "n": len(records),
        "brier": statistics.fmean(brier(r["probability"], r["outcome"])
                                  for r in records),
        "log": statistics.fmean(log_score(r["probability"], r["outcome"])
                                for r in records),
        "calibration": {
            f"{b/10:.1f}-{(b+1)/10:.1f}": {
                "n": len(rs),
                "mean_forecast": round(statistics.fmean(
                    r["probability"] for r in rs), 3),
                "observed_rate": round(statistics.fmean(
                    r["outcome"] for r in rs), 3),
            } for b, rs in sorted(bins.items())},
    }


def fit_platt(records: list[dict], min_n: int = 30):
    """Grid-search Platt (a,b) on our own resolved history.
    Returns None until min_n resolutions — fitting earlier is noise."""
    if len(records) < min_n:
        return None
    best = None
    a = 0.4
    while a <= 1.6001:
        b = -0.6
        while b <= 0.6001:
            loss = -statistics.fmean(
                log_score(calibrate(r["probability"], a, b), r["outcome"])
                for r in records)
            if best is None or loss < best[0]:
                best = (loss, round(a, 2), round(b, 2))
            b += 0.05
        a += 0.05
    return best[1], best[2]


# ------------------------------------------------------------------ client

class MetaculusClient:
    """Metaculus API client authenticated with a bot API token.

    The token is read from the METACULUS_TOKEN environment variable
    (or passed explicitly); it is sent as ``Authorization: Token <token>``
    and never stored in this repository.
    """

    def __init__(self, token: str | None = None):
        self.token = token or os.environ.get("METACULUS_TOKEN", "")
        if not self.token:
            raise RuntimeError(
                "METACULUS_TOKEN environment variable is not set")

    def _request(self, method: str, path: str, body=None):
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args):
                raise RuntimeError("redirect refused, verify endpoint")

        req = urllib.request.Request(
            f"{API_BASE}{path}", method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Token {self.token}"},
        )
        try:
            with urllib.request.build_opener(NoRedirect()).open(
                    req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"Metaculus HTTP {e.code}: "
                f"{e.read().decode('utf-8', 'replace')[:500]}") from e

    def open_posts(self, tournament: str, limit: int = 50) -> list[dict]:
        data = self._request(
            "GET",
            f"/posts/?tournaments={tournament}&statuses=open&limit={limit}")
        return data.get("results", data if isinstance(data, list) else [])

    def submit_forecast(self, payload: dict):
        return self._request("POST", "/questions/forecast/", [payload])

    def submit_private_comment(self, post_id: int, text: str):
        return self._request("POST", "/comments/create/", {
            "on_post": post_id, "text": text,
            "included_forecast": True, "is_private": True,
        })


class Ledger:
    """JSONL ledger enforcing one forecast per question."""

    def __init__(self, path: Path):
        self.path = path
        self.done: set[int] = set()
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.done.add(int(json.loads(line)["question_id"]))

    def record(self, q: Question, payload: dict, live: bool) -> None:
        self.done.add(q.question_id)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"question_id": q.question_id,
                                 "post_id": q.post_id, "live": live,
                                 "payload": payload}) + "\n")


def enqueue_new(posts: list[dict], ledger: Ledger,
                queue_path: Path) -> list[Question]:
    """Poller step: append newly-seen open questions to the queue
    (with deadlines) so the research agent can wake on them.
    Returns the new questions; already-queued/forecast ones skip."""
    queued: set[int] = set()
    if queue_path.is_file():
        for line in queue_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                queued.add(int(json.loads(line)["question_id"]))
    new = []
    for post in posts:
        q = parse_post(post)
        if q is None or q.question_id in ledger.done \
                or q.question_id in queued:
            continue
        plan = plan_deadlines(q)
        record = {
            "post_id": q.post_id, "question_id": q.question_id,
            "title": q.title, "qtype": q.qtype, "options": q.options,
            "range_min": q.range_min, "range_max": q.range_max,
            "zero_point": q.zero_point, "unit": q.unit,
            "resolution_criteria": q.resolution_criteria,
            "background": q.background, "close_time": q.close_time,
            "submit_by": plan["submit_by"].isoformat()
            if plan["submit_by"] else None,
            "fallback_by": plan["fallback_by"].isoformat()
            if plan["fallback_by"] else None,
            "seen_at": datetime.now(timezone.utc).isoformat(),
        }
        with queue_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        queued.add(q.question_id)
        new.append(q)
    return new


def run(posts: list[dict], client: MetaculusClient | None,
        ledger: Ledger, live: bool, max_questions: int) -> int:
    """Fallback coverage run: deterministic forecast for every open
    question not yet forecast (used at fallback deadline, or dry-run)."""
    planned = 0
    for post in posts:
        if planned >= max_questions:
            break
        q = parse_post(post)
        if q is None or q.question_id in ledger.done:
            continue
        payload = forecast_question(q)
        comment = build_comment(q, payload, "deterministic fallback")
        print(f"[{'LIVE' if live else 'dry-run'}] post {q.post_id} "
              f"({q.qtype}) {q.title!r}\n  {forecast_summary(q, payload)}")
        if live:
            assert client is not None
            client.submit_forecast(payload)
            client.submit_private_comment(q.post_id, comment)
            ledger.record(q, payload, live=True)
        planned += 1
    print(f"{planned} forecast(s) {'submitted' if live else 'planned (dry-run)'}")
    return planned


def run_forecast_file(path: Path, client: MetaculusClient | None,
                      ledger: Ledger, live: bool,
                      platt: tuple[float, float] | None = None) -> int:
    entries = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(entries, dict):
        entries = [entries]
    done = 0
    for entry in entries:
        q, payload, comment = payload_from_entry(entry, platt=platt)
        if q.question_id in ledger.done:
            print(f"skip post {q.post_id}: already forecast (ledger)")
            continue
        print(f"[{'LIVE' if live else 'dry-run'}] post {q.post_id} "
              f"({q.qtype}) {q.title!r}\n  {forecast_summary(q, payload)}")
        if live:
            assert client is not None
            client.submit_forecast(payload)
            client.submit_private_comment(q.post_id, comment)
            ledger.record(q, payload, live=True)
        done += 1
    print(f"{done} forecast(s) {'submitted' if live else 'planned (dry-run)'}")
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tournament", choices=sorted(TOURNAMENTS),
                    default="testing")
    ap.add_argument("--sample", action="store_true",
                    help="offline demo from sample_questions.json")
    ap.add_argument("--poll-once", action="store_true",
                    help="queue newly open questions, print WAKE lines")
    ap.add_argument("--forecasts", metavar="FILE",
                    help="agent forecast entries JSON to aggregate/submit")
    ap.add_argument("--score", metavar="FILE",
                    help="resolved history JSON [{probability,outcome}]")
    ap.add_argument("--posts-file", metavar="FILE",
                    help="offline posts JSON instead of API (testing)")
    ap.add_argument("--max-questions", type=int, default=50,
                    help="coverage cap per run (default 50 = all open)")
    ap.add_argument("--ledger",
                    default=str(Path(__file__).parent / "ledger.jsonl"))
    ap.add_argument("--queue",
                    default=str(Path(__file__).parent / "queue.jsonl"))
    ap.add_argument("--live", action="store_true",
                    help="actually submit (also needs METACULUS_LIVE_CONFIRM=1)")
    args = ap.parse_args(argv)

    live = args.live and os.environ.get("METACULUS_LIVE_CONFIRM") == "1"
    if args.live and not live:
        print("Refusing: --live also requires METACULUS_LIVE_CONFIRM=1",
              file=sys.stderr)
        return 2
    ledger = Ledger(Path(args.ledger))

    if args.score:
        records = json.loads(Path(args.score).read_text(encoding="utf-8"))
        print(json.dumps(score_history(records), indent=2))
        print("Platt fit:", fit_platt(records) or
              f"not yet (<30 resolutions)")
        return 0

    if args.forecasts:
        client = MetaculusClient() if live else None
        run_forecast_file(Path(args.forecasts), client, ledger, live)
        return 0

    if args.sample:
        posts = json.loads((Path(__file__).parent /
                            "sample_questions.json").read_text())
        run(posts, None, ledger, live=False,
            max_questions=args.max_questions)
        return 0

    if args.posts_file:
        posts = json.loads(Path(args.posts_file).read_text(encoding="utf-8"))
        client = None
    else:
        client = MetaculusClient()
        posts = client.open_posts(TOURNAMENTS[args.tournament])

    if args.poll_once:
        new = enqueue_new(posts, ledger, Path(args.queue))
        for q in new:
            plan = plan_deadlines(q)
            print(f"WAKE post={q.post_id} question={q.question_id} "
                  f"type={q.qtype} close={q.close_time} "
                  f"submit_by={plan['submit_by']} title={q.title!r}")
        print(f"{len(new)} new question(s) queued")
        return 0

    run(posts, client, ledger, live=live,
        max_questions=args.max_questions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
