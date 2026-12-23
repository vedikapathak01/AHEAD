"""Agent 4 - Confounder Detector.

Works in three steps:

1. Standard set: age, sex, race, income, education, smoking and BMI, minus anything that measures the
   same thing as the exposure or outcome, or is a known mediator.
2. Data search: every other topic that could come before the exposure is tested in the survey itself.
   It is added if it is linked to BOTH the exposure and the outcome, the definition of a confounder.
3. AI (optional) suggests more. Those go into a separate extra check and never decide the verdict.

Steps 1 and 2 involve no AI, so the same question always gets the same adjustment set.
"""
from typing import List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from .. import catalog, llm, stats
from ..config import MAX_SAMPLE_LOSS
from ..models import ConfounderDecision, Hypothesis, Population

Role = Literal["confounder", "mediator", "collider", "precision", "not_relevant"]


class _Candidate(BaseModel):
    variable: str = Field(description="Exact catalog variable name")
    role: Role = Field(description="Causal role relative to the exposure->outcome relationship")
    rationale: str = Field(description="One short sentence")


class _Assessment(BaseModel):
    candidates: List[_Candidate]


LIFESTYLE = {"activity", "sedentary", "sleep", "caffeine", "alcohol", "diet_sugar", "diet_fiber",
             "diet_sodium", "diet_energy", "depression"}
CARDIOMETABOLIC = {"blood_pressure", "glycemia", "lipids", "cardiovascular", "stroke"}


def _rule_role(var: str, h: Hypothesis) -> tuple:
    """Rule-based role when no LLM is available."""
    exp_c = catalog.CATALOG[h.exposure].concept
    out_c = catalog.CATALOG[h.outcome].concept
    if var == "bmi" and exp_c in LIFESTYLE and out_c in CARDIOMETABOLIC:
        return "mediator", "Lifestyle exposures plausibly affect cardiometabolic outcomes partly through body weight."
    if var == "current_smoker" and exp_c == "depression":
        return "mediator", "Smoking may lie on the path from depression to physical disease."
    return "confounder", "Standard epidemiological adjustment variable."


SEARCH_ALPHA = 0.05
_search_cache = {}


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def search_data(h: Hypothesis, decisions: List[ConfounderDecision], df: pd.DataFrame, weighted: bool = True) -> List[ConfounderDecision]:
    """Look in the survey for confounders of this exact exposure and outcome."""
    ev, ov = catalog.CATALOG[h.exposure], catalog.CATALOG[h.outcome]
    order = catalog.CAUSAL_ORDER
    core = [d.variable for d in decisions if d.included]
    blocked = {catalog.CATALOG[d.variable].concept for d in decisions if not d.included and d.role != "not_relevant"}
    # search among all adults, so subgroups of one idea are adjusted for the same things
    adults = Hypothesis(h.id, h.round, h.statement, h.exposure, h.outcome, Population.adults(), h.direction, "", h.origin)
    key = (len(df), float(df[h.outcome].sum()), h.exposure, h.outcome, tuple(core), weighted)
    if key in _search_cache:
        return [ConfounderDecision(**vars(d)) for d in _search_cache[key]]

    found: List[ConfounderDecision] = []
    eligible = []
    for var in catalog.SEARCH_CANDIDATES:
        v = catalog.CATALOG[var]
        if var not in df.columns or v.concept in (ev.concept, ov.concept) or v.concept in blocked:
            continue
        if order[v.concept] > order[ev.concept] or order[v.concept] >= order[ov.concept]:
            continue  # could be a result of the exposure or the outcome
        if v.dietary and not (ev.dietary or ov.dietary):
            continue  # diet was recorded for fewer people and uses different survey weights
        eligible.append(var)
    full_core = [c for c in core if c in df.columns]
    screened = stats.screen_confounders(df, adults, full_core, eligible, weighted)
    start = stats.complete_cases(df, adults, full_core) if screened else 0
    chosen = list(full_core)
    for var, (px, py) in sorted(screened.items(), key=lambda kv: max(kv[1])):  # strongest pair of links first
        if px < SEARCH_ALPHA and py < SEARCH_ALPHA:
            why = f"Found in the data: linked to both {ev.label} ({_p(px)}) and {ov.label} ({_p(py)})."
            if stats.complete_cases(df, adults, chosen + [var]) >= (1 - MAX_SAMPLE_LOSS) * start:
                chosen.append(var)
                found.append(ConfounderDecision(var, "confounder", True, why, "data"))
            else:
                found.append(ConfounderDecision(var, "too_many_missing", False,
                             why + " Not used because too many people have no answer.", "data"))
        else:
            missing = [x.label for x, p in ((ev, px), (ov, py)) if p >= SEARCH_ALPHA]
            found.append(ConfounderDecision(var, "not_relevant", False,
                         f"Checked in the data: no clear link to {' or '.join(missing)}.", "data"))
    _search_cache[key] = [ConfounderDecision(**vars(d)) for d in found]
    return found


def detect(h: Hypothesis, df: Optional[pd.DataFrame] = None, weighted: bool = True) -> List[ConfounderDecision]:
    exp_c = catalog.CATALOG[h.exposure].concept
    out_c = catalog.CATALOG[h.outcome].concept
    decisions: List[ConfounderDecision] = []
    candidates: List[str] = []

    for var in catalog.DEFAULT_CONFOUNDERS:
        c = catalog.CATALOG[var].concept
        if var in (h.exposure, h.outcome) or c in (exp_c, out_c):
            decisions.append(ConfounderDecision(var, "same_construct", False,
                             f"Measures the same construct as the {'exposure' if c == exp_c else 'outcome'}.", "rule"))
        elif var == "female" and h.population.sex != "all":
            decisions.append(ConfounderDecision(var, "not_relevant", False,
                             "Population is restricted to one sex.", "rule"))
        else:
            candidates.append(var)

    assessment = None
    if llm.available():
        prompt = f"""Hypothesis: {h.statement}
Exposure: {h.exposure} ({catalog.CATALOG[h.exposure].description})
Outcome: {h.outcome} ({catalog.CATALOG[h.outcome].description})
Population: {h.population.description}

Standard candidate adjustment variables: {', '.join(candidates)}

Classify the causal role of every standard candidate. Then add up to 4 more variables from the
catalog that are plausible confounders (common causes of exposure and outcome) for this specific
question. Mark mediators (on the causal path exposure -> outcome) and colliders so they are NOT
adjusted for. Never include {h.exposure} or {h.outcome}, or any variable measuring the same
construct as either of them.

Catalog:
{catalog.catalog_prompt()}"""
        assessment = llm.structured(prompt, _Assessment)

    ai_reason = {c.variable: c.rationale for c in assessment.candidates} if assessment else {}
    for var in candidates:
        role, why = _rule_role(var, h)
        decisions.append(ConfounderDecision(var, role, role == "confounder", ai_reason.get(var) or why, "default"))
    if df is not None:
        decisions += search_data(h, decisions, df, weighted)
        if any(d.variable == "smoking_status" and d.included for d in decisions):
            for d in decisions:  # smoking history already contains current smoking
                if d.variable == "current_smoker" and d.included:
                    d.included, d.role, d.reason = False, "same_construct", "Already covered by smoking history."
    if assessment:
        seen = {d.variable for d in decisions if d.source != "data" or d.included}
        ai = {c.variable: c for c in assessment.candidates}
        for d in decisions:  # the data search left it out, but the AI thinks it matters: use it in the extra check
            c = ai.get(d.variable)
            if d.source == "data" and not d.included and c and c.role == "confounder":
                d.included, d.extra, d.role, d.reason = True, True, "confounder", f"{c.rationale} ({d.reason})"
                seen.add(d.variable)
        for c in assessment.candidates:
            v = catalog.get(c.variable)
            if not v or c.variable in seen or any(d.variable == c.variable for d in decisions) or (c.variable == "female" and h.population.sex != "all"):
                continue
            seen.add(c.variable)
            if c.variable in (h.exposure, h.outcome) or v.concept in (exp_c, out_c):
                decisions.append(ConfounderDecision(c.variable, "same_construct", False,
                                 "Same construct as exposure or outcome.", "rule"))
                continue
            ok = c.role == "confounder"
            decisions.append(ConfounderDecision(c.variable, c.role, ok, c.rationale, "llm", extra=ok))

    order = {True: 0, False: 1}
    decisions.sort(key=lambda d: order[d.included])
    return decisions


def adjustment_set(decisions: List[ConfounderDecision]) -> List[str]:
    """The fixed set that decides the verdict."""
    return [d.variable for d in decisions if d.included and not d.extra]


def extra_set(decisions: List[ConfounderDecision]) -> List[str]:
    """The fixed set plus the AI's suggestions, keeping one version of each thing; [] if the AI added nothing."""
    base, chosen = adjustment_set(decisions), {}
    for var in base + [d.variable for d in decisions if d.extra]:
        concept = var if var == "education" else catalog.CATALOG[var].concept
        # smoking history already contains current smoking and says more; otherwise the standard variable wins
        if concept not in chosen or var == "smoking_status":
            chosen[concept] = var
    out = list(chosen.values())
    return out if set(out) != set(base) else []
