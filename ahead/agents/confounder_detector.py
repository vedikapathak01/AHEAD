"""Agent 4 - Confounder Detector.

Starts from a standard epidemiological adjustment set, removes variables that
cannot be confounders by construction, and (when an LLM is available) asks for
a causal role for each candidate so mediators and colliders are not adjusted
for. Only variables classified as confounders enter the adjusted model.
"""
from typing import List, Literal

from pydantic import BaseModel, Field

from .. import catalog, llm
from ..models import ConfounderDecision, Hypothesis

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


def detect(h: Hypothesis) -> List[ConfounderDecision]:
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

    if assessment:
        seen = {d.variable for d in decisions}
        for c in assessment.candidates:
            v = catalog.get(c.variable)
            if not v or c.variable in seen:
                continue
            seen.add(c.variable)
            if c.variable in (h.exposure, h.outcome) or v.concept in (exp_c, out_c):
                decisions.append(ConfounderDecision(c.variable, "same_construct", False,
                                 "Same construct as exposure or outcome.", "rule"))
                continue
            if c.variable == "female" and h.population.sex != "all":
                continue
            source = "default" if c.variable in candidates else "llm"
            decisions.append(ConfounderDecision(c.variable, c.role, c.role == "confounder", c.rationale, source))
        # standard candidates the LLM skipped are still adjusted for
        for var in candidates:
            if var not in seen:
                decisions.append(ConfounderDecision(var, "confounder", True, "Standard adjustment variable.", "default"))
    else:
        for var in candidates:
            role, why = _rule_role(var, h)
            decisions.append(ConfounderDecision(var, role, role == "confounder", why, "default"))

    order = {True: 0, False: 1}
    decisions.sort(key=lambda d: order[d.included])
    return decisions


def adjustment_set(decisions: List[ConfounderDecision]) -> List[str]:
    return [d.variable for d in decisions if d.included]
