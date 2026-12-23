"""Agent 7 - Evidence Evaluator.

The verdict itself is rule-based so it is reproducible; the LLM only writes the
plain-English explanation and limitations around it.

    ACCEPTED   significant crude and adjusted, effect not notably attenuated
    WEAKENED   significant both ways, but the effect shrinks notably after adjustment
    CONFOUNDED significant crude, then the effect shrinks notably AND significance is
               lost after adjustment, or the direction reverses
    REJECTED   not significant in the crude analysis; or significant in the opposite
               direction to the one hypothesised; or significance is lost although the
               effect barely shrinks (too uncertain, but not explained by confounders)
"""
from typing import List, Optional

from pydantic import BaseModel, Field

from .. import catalog, llm
from ..models import (ACCEPTED, CONFOUNDED, REJECTED, WEAKENED, Hypothesis, StatsResult, Verdict)


class _Explanation(BaseModel):
    explanation: str = Field(description="3-5 sentence plain-English interpretation for a researcher")
    limitations: List[str] = Field(description="2-4 specific limitations of this analysis")


def _fmt_effect(s: StatsResult, adjusted: bool) -> str:
    e = s.adjusted if adjusted else s.crude
    return f"{e.estimate:.3g} (95% CI {e.ci_low:.3g}–{e.ci_high:.3g}, p={e.p_value:.2g})"


def _sign(s: StatsResult, adjusted: bool) -> int:
    e = s.adjusted if adjusted else s.crude
    null = 1.0 if "Odds" in s.effect_measure else 0.0
    return 1 if e.estimate > null else -1


def judge(h: Hypothesis, s: StatsResult, alpha: float, threshold: float) -> tuple:
    """Return (label, reason)."""
    crude_sig = s.crude.p_value < alpha
    adj = s.adjusted or s.crude
    adj_sig = adj.p_value < alpha
    want = {"positive": 1, "negative": -1}.get(h.direction)

    if not crude_sig:
        if s.adjusted and adj_sig:
            return REJECTED, (f"No crude association (p={s.crude.p_value:.2g}); an association appears only after "
                              f"adjustment (p={adj.p_value:.2g}), which suggests negative confounding and is worth a follow-up.")
        return REJECTED, f"Not significant in the crude analysis (p={s.crude.p_value:.2g} ≥ {alpha})."
    if want and _sign(s, False) != want:
        return REJECTED, f"Significant, but in the opposite direction to the hypothesised {h.direction} association."
    if not s.adjusted:
        return ACCEPTED, "Significant; no confounders were available to adjust for."
    if _sign(s, True) != _sign(s, False):
        return CONFOUNDED, "The direction of the association reverses after adjustment."
    if not adj_sig:
        shrink = s.attenuation
        if shrink is None or shrink >= threshold:
            by = "" if shrink is None else f" and the effect shrinks by {shrink:.0%}"
            return CONFOUNDED, (f"Significant crude (p={s.crude.p_value:.2g}) but not after adjustment "
                                f"(p={adj.p_value:.2g}){by}: the confounders explain a notable part of the association.")
        return REJECTED, (f"Inconclusive: no longer significant after adjustment (p={adj.p_value:.2g}), but the effect changes by "
                          f"only {-shrink:+.0%} (threshold {threshold:.0%}), so confounders do not explain it.")
    if s.attenuation is not None and s.attenuation >= threshold:
        return WEAKENED, (f"Still significant after adjustment (p={adj.p_value:.2g}) but the effect shrinks by "
                          f"{s.attenuation:.0%} (threshold {threshold:.0%}).")
    change = "" if s.attenuation is None else f" (effect changed by {-s.attenuation:+.0%})"
    return ACCEPTED, f"Significant before and after adjustment{change}."


def rejection_kind(h: Hypothesis, s: StatsResult, alpha: float) -> str:
    """Why a hypothesis was REJECTED: 'none', 'late', 'opposite', 'opposite_unclear' or 'uncertain'."""
    adj = s.adjusted or s.crude
    if s.crude.p_value >= alpha:
        return "late" if adj.p_value < alpha else "none"
    want = {"positive": 1, "negative": -1}.get(h.direction)
    if want and _sign(s, False) != want:
        same_way = not s.adjusted or _sign(s, True) == _sign(s, False)
        return "opposite" if adj.p_value < alpha and same_way else "opposite_unclear"
    return "uncertain"


def _top_confounders(s: StatsResult, k: int = 2) -> List[str]:
    """Confounders that explain away the most of the crude effect (positive impact only)."""
    ranked = sorted(s.confounder_impact.items(), key=lambda kv: -kv[1])
    return [f"{catalog.CATALOG[v].label} ({imp:.0%})" for v, imp in ranked[:k] if imp >= 0.05]


def _template(h: Hypothesis, s: StatsResult, label: str, reason: str) -> Verdict:
    ev, ov = catalog.CATALOG[h.exposure], catalog.CATALOG[h.outcome]
    scale = f" ({s.exposure_scale})" if s.exposure_scale.startswith(("per", "vs")) else ""
    text = (f"Among {s.n:,} {h.population.description.lower()}, the crude {s.effect_measure.lower()} for "
            f"{ev.label}{scale} on {ov.label} was {_fmt_effect(s, False)}.")
    if s.adjusted:
        text += f" After adjusting for {', '.join(s.covariates)}, it was {_fmt_effect(s, True)}."
    top = _top_confounders(s)
    if top and label in (CONFOUNDED, WEAKENED):
        text += (f" The confounders that explain away most of the crude effect are {' and '.join(top)} "
                 "(share of the crude effect removed when each is adjusted for alone).")
    text += f" Verdict: {label}. {reason}"
    limits = [
        "Cross-sectional design: exposure and outcome are measured at the same time, so temporality and causation cannot be established.",
        "Residual confounding by unmeasured factors (diet quality, genetics, healthcare access) is possible.",
    ]
    if ev.dietary or ov.dietary:
        limits.append("Diet is measured by a single 24-hour recall, which captures usual intake poorly.")
    if "told" in ov.description or "ever told" in ev.description:
        limits.append("Self-reported diagnoses may be under-reported among people with less access to care.")
    if s.n > 2000 and label == ACCEPTED:
        limits.append("With thousands of participants, small effects reach significance; judge the effect size, not just the p-value.")
    return Verdict(label, reason, text, limits, "rules")


def evaluate(h: Hypothesis, s: StatsResult, alpha: float, threshold: float) -> Verdict:
    label, reason = judge(h, s, alpha, threshold)
    base = _template(h, s, label, reason)
    # the free Gemini tier has a low per-minute limit, so spend it on hypotheses and confounders, not wording
    if not llm.available() or llm.provider() == "gemini":
        return base
    prompt = f"""Interpret this NHANES 2021-2023 result for a researcher. The verdict is already decided
by fixed rules; explain it, do not change it.

Hypothesis: {h.statement}
Population: {h.population.description}; analytic n = {s.n:,}; survey-weighted: {s.weighted}
Primary test: {s.primary_test}, statistic {s.primary_statistic:.3g}, p = {s.primary_p:.2g} (unweighted)
Effect measure: {s.effect_measure} ({s.exposure_scale})
Crude (weighted regression): {_fmt_effect(s, False)}
Adjusted for {', '.join(s.covariates) or 'nothing'}: {_fmt_effect(s, True) if s.adjusted else 'n/a'}
Share of crude effect removed by each confounder alone: {s.confounder_impact}
Outcome by exposure group: {s.descriptives}
Verdict: {label} - {reason}

Write the explanation in plain English (mention effect size and what it means in practice) and list
specific limitations for this exposure/outcome pair."""
    out = llm.structured(prompt, _Explanation, max_tokens=4000)
    if not out:
        return base
    return Verdict(label, reason, out.explanation, out.limitations, "llm")
