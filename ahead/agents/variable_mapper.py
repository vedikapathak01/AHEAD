"""Agent 3 - NHANES Variable Mapper.

Resolves the exposure and outcome concepts of a draft hypothesis to catalog
variables and checks that the data can support a test. Exact names and keyword
matches are resolved deterministically; the LLM is consulted only for concepts
the keyword matcher cannot place.
"""
from typing import Dict, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from .. import catalog, llm
from ..config import MIN_SAMPLE_SIZE
from ..models import Hypothesis, HypothesisDraft


class _Mapping(BaseModel):
    variable: str = Field(description="Exact catalog variable name, or 'NONE' if nothing fits")
    note: str = Field(description="One sentence on how well the variable captures the concept")


def _resolve(concept: str, outcome: bool) -> Tuple[Optional[str], str]:
    name = concept.strip().lower().replace(" ", "_")
    if name in catalog.CATALOG:
        return name, ""
    hits = catalog.match_concept(concept, outcome_only=outcome)
    if hits:
        return hits[0][2], f"'{concept}' matched to {hits[0][2]} by keyword."
    if llm.available():
        role = "outcome (must be binary or continuous)" if outcome else "exposure"
        res = llm.structured(
            f"Map the {role} concept '{concept}' to the single best variable in this catalog.\n\n"
            f"{catalog.catalog_prompt()}",
            _Mapping, max_tokens=2000)
        if res and res.variable in catalog.CATALOG:
            return res.variable, f"'{concept}' mapped to {res.variable} by LLM: {res.note}"
    return None, f"No NHANES variable found for '{concept}'."


def population_frame(df: pd.DataFrame, h_population) -> pd.DataFrame:
    p = h_population
    d = df[(df["age"] >= p.min_age) & (df["age"] <= p.max_age)]
    if p.sex == "female":
        d = d[d["female"] == 1]
    elif p.sex == "male":
        d = d[d["female"] == 0]
    return d


def map_hypothesis(draft: HypothesisDraft, df: pd.DataFrame, hid: str, round_no: int,
                   origin: str) -> Tuple[Optional[Hypothesis], str]:
    """Return (hypothesis, notes). Hypothesis is None if it cannot be tested."""
    exposure, n1 = _resolve(draft.exposure, outcome=False)
    outcome, n2 = _resolve(draft.outcome, outcome=True)
    notes = " ".join(x for x in (n1, n2) if x)
    if not exposure or not outcome:
        return None, notes
    ev, ov = catalog.CATALOG[exposure], catalog.CATALOG[outcome]
    if not ov.can_be_outcome:
        return None, f"{notes} Outcome {outcome} is categorical; only binary/continuous outcomes are supported.".strip()
    if exposure == outcome or ev.concept == ov.concept:
        return None, f"{notes} Exposure and outcome measure the same construct ({ev.concept}).".strip()

    pop = draft.population
    pop.min_age, pop.max_age = max(pop.min_age, 18), min(pop.max_age, 80)
    # describe the filters really applied: an AI may write "never smokers", which cannot be filtered here
    who = {"all": "Adults", "female": "Women", "male": "Men"}[pop.sex]
    pop.description = f"{who} aged {pop.min_age}" + ("+" if pop.max_age >= 80 else f"-{pop.max_age}")
    sub = population_frame(df, pop)
    n = int(sub[[exposure, outcome]].dropna().shape[0])
    if n < MIN_SAMPLE_SIZE:
        return None, f"{notes} Only {n} participants have both variables in {pop.description}.".strip()

    h = Hypothesis(
        id=hid, round=round_no, statement=draft.statement, exposure=exposure, outcome=outcome,
        population=pop, direction=draft.expected_direction, rationale=draft.rationale,
        origin=origin, parent_id=draft.parent_id or None, exposure_concept=draft.exposure,
        outcome_concept=draft.outcome,
        mapping_notes=f"{notes} {n:,} participants have both variables.".strip(),
    )
    return h, h.mapping_notes


def mapping_table(h: Hypothesis, df: pd.DataFrame) -> Dict[str, dict]:
    sub = population_frame(df, h.population)
    rows = {}
    for role, name in (("Exposure", h.exposure), ("Outcome", h.outcome)):
        v = catalog.CATALOG[name]
        rows[role] = {"variable": name, "label": v.label, "type": v.kind, "NHANES source": v.source,
                      "non-missing": int(sub[name].notna().sum()), "definition": v.description}
    return rows
