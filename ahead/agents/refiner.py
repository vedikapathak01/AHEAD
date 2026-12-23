"""Agent 8 - Hypothesis Refinement.

Reads the verdicts of the round just finished and proposes follow-up
hypotheses (subgroups, alternative exposures, the confounder itself) for the
next round, or decides that exploration can stop.
"""
from typing import List, Sequence, Tuple

from pydantic import BaseModel, Field

from .. import catalog, llm
from ..models import (ACCEPTED, CONFOUNDED, WEAKENED, HypothesisDraft, HypothesisResult, Population)
from .hypothesis_generator import _history_text, draft_from_pair


class _Refinement(BaseModel):
    continue_exploring: bool = Field(description="False if further rounds are unlikely to add insight")
    reasoning: str = Field(description="Two sentences on what the last round showed and why these follow-ups")
    hypotheses: List[HypothesisDraft]


def _subgroups(r: HypothesisResult) -> List[HypothesisDraft]:
    h = r.hypothesis
    if h.population.sex == "all":
        pops = [Population(description=f"Women aged {h.population.min_age}+", min_age=h.population.min_age, max_age=h.population.max_age, sex="female"),
                Population(description=f"Men aged {h.population.min_age}+", min_age=h.population.min_age, max_age=h.population.max_age, sex="male")]
    elif h.population.min_age < 60:
        pops = [Population(description=f"{'Women' if h.population.sex == 'female' else 'Men'} aged 60+", min_age=60, max_age=80, sex=h.population.sex)]
    else:
        return []
    why = f"Follow-up of {h.id} ({r.verdict.label}): does the association differ by subgroup?"
    return [draft_from_pair(h.exposure, h.outcome, h.direction, why, p, h.id) for p in pops]


def standard_follow_ups(results: Sequence[HypothesisResult], n: int) -> Tuple[List[HypothesisDraft], str]:
    drafts: List[HypothesisDraft] = []
    notes = []
    for r in results:
        s = r.stats
        if r.verdict.label in (ACCEPTED, WEAKENED):
            drafts += _subgroups(r)
            notes.append(f"{r.hypothesis.id} held up, so test it within subgroups")
        elif r.verdict.label == CONFOUNDED and s and s.confounder_impact:
            top = max(s.confounder_impact, key=lambda k: s.confounder_impact[k])
            top = "current_smoker" if top == "smoking_status" else top  # a yes/no exposure gives a clearer follow-up
            outcome = r.hypothesis.outcome
            if catalog.CATALOG[top].concept != catalog.CATALOG[outcome].concept:
                drafts.append(draft_from_pair(top, outcome, "any",
                              f"{top} explained most of the confounded association in {r.hypothesis.id}; test it directly.",
                              r.hypothesis.population, r.hypothesis.id))
                notes.append(f"{r.hypothesis.id} was confounded mainly by {top}, so test {top} directly")
    return drafts[:n], "; ".join(notes) + "." if notes else "No verdicts suggested follow-ups."


def refine(question: str, round_results: Sequence[HypothesisResult], history: Sequence[HypothesisResult],
           n: int) -> Tuple[bool, List[HypothesisDraft], str, str]:
    """Return (continue, drafts, reasoning, origin)."""
    if llm.available():
        lines = []
        for r in round_results:
            s = r.stats
            eff = (f"crude {s.crude.estimate:.3g} -> adjusted {s.adjusted.estimate:.3g} ({s.effect_measure}); "
                   f"confounder impact {s.confounder_impact}") if s and s.adjusted else ""
            lines.append(f"- {r.hypothesis.id}: {r.hypothesis.statement} [{r.hypothesis.population.description}] "
                         f"=> {r.verdict.label}. {r.verdict.reason} {eff}")
        prompt = f"""Research question: {question or '(autonomous exploration)'}

Results of the round just completed:
{chr(10).join(lines)}

Everything tested so far:
{_history_text(history)}

Propose up to {n} refined follow-up hypotheses: e.g. subgroups (sex, age bands) for supported
findings, testing the confounder that explained a confounded result, or a better-measured exposure
or outcome. Never repeat a tested exposure/outcome/population combination. Set continue_exploring
to false if the question has been answered well enough.

`exposure` and `outcome` must be exact names from this catalog (outcome binary or continuous):
{catalog.catalog_prompt()}"""
        out = llm.structured(prompt, _Refinement)
        if out and out.continue_exploring and out.hypotheses:
            return True, out.hypotheses[:n], out.reasoning, "llm"
        # The AI may not end the challenge early: fall through to the standard follow-ups
        # (test the confounder itself, or check subgroups) until the round limit is reached.
    drafts, reasoning = standard_follow_ups(round_results, n)
    return bool(drafts), drafts, reasoning, "rules"
