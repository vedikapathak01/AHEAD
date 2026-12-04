"""Agent 2 - Hypothesis Generator.

Turns a research question (or nothing, in autonomous exploration mode) into
structured, testable hypotheses grounded in the variable catalog.
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from .. import catalog, llm
from ..models import HypothesisDraft, HypothesisResult, Population


class _HypothesisSet(BaseModel):
    answerable: bool = Field(description="False if the question cannot be studied with these variables")
    reason: str = Field(description="If not answerable: what is missing from the dataset; otherwise ''")
    hypotheses: List[HypothesisDraft] = Field(description="Proposed hypotheses, best first (empty if not answerable)")


# Used when a question names only one variable ("What is associated with diabetes?")
COMMON_EXPOSURES = ["obesity", "current_smoker", "physically_active", "short_sleep", "regular_drinker", "low_income"]
COMMON_OUTCOMES = ["hypertension", "diabetes", "heart_disease", "depression", "obesity"]


class NotAnswerable(Exception):
    """The research question cannot be studied with the NHANES variable catalog."""


# Well-established associations used for autonomous exploration without an LLM.
# The caffeine -> heart disease pair is the classic confounding-by-smoking example.
SEED_HYPOTHESES: List[Tuple[str, str, str, str]] = [
    ("obesity", "hypertension", "positive", "Excess adiposity raises blood pressure via insulin resistance, sympathetic activation and renal sodium retention."),
    ("high_caffeine", "copd", "positive", "Heavy coffee drinkers have more lung disease, but they also smoke more often."),
    ("current_smoker", "copd", "positive", "Tobacco smoke is the leading cause of chronic airway damage."),
    ("diabetes", "heart_disease", "positive", "Hyperglycaemia accelerates atherosclerosis."),
    ("physically_active", "diabetes", "negative", "Exercise improves insulin sensitivity."),
    ("short_sleep", "obesity", "positive", "Short sleep disrupts appetite hormones (leptin, ghrelin)."),
    ("depression", "current_smoker", "positive", "Depression and nicotine dependence share neurobiological pathways."),
    ("sodium_mg", "systolic_bp", "positive", "High sodium intake expands plasma volume and raises blood pressure."),
    ("fiber_g", "hba1c", "negative", "Dietary fibre slows glucose absorption."),
    ("sedentary_min", "obesity", "positive", "Prolonged sitting lowers energy expenditure."),
    ("regular_drinker", "hypertension", "positive", "Regular alcohol intake raises blood pressure."),
    ("waist_cm", "diabetes", "positive", "Central adiposity is a marker of visceral fat and insulin resistance."),
]


def _phrase(name: str) -> str:
    label = catalog.CATALOG[name].label.split(" (")[0]
    words = [w if w.isupper() else w.lower() for w in label.split()]  # keep acronyms like COPD, HDL
    return " ".join(words)


def draft_from_pair(exposure: str, outcome: str, direction: str, rationale: str,
                    population: Optional[Population] = None, parent_id: str = "") -> HypothesisDraft:
    pop = population or Population.adults()
    verb = {"positive": "is associated with higher", "negative": "is associated with lower"}.get(direction, "is associated with")
    where = "" if pop.description == Population.adults().description else f" among {pop.description.lower()}"
    return HypothesisDraft(
        statement=f"{catalog.CATALOG[exposure].label} {verb} {_phrase(outcome)}{where}.",
        exposure=exposure, outcome=outcome, population=pop,
        expected_direction=direction, rationale=rationale, parent_id=parent_id,
    )


def parse_population(text: str) -> Population:
    t = text.lower()
    sex = "all"
    if re.search(r"\b(women|woman|female|females)\b", t):
        sex = "female"
    elif re.search(r"\b(men|man|male|males)\b", t):
        sex = "male"
    lo, hi = 18, 80
    m = re.search(r"(?:aged?|ages)\s*(\d{2})\s*(?:-|to|–)\s*(\d{2})", t)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
    elif re.search(r"\b(older|elderly|seniors?)\b", t):
        lo = 60
    elif re.search(r"\b(young adults?|younger)\b", t):
        hi = 39
    elif re.search(r"\bmiddle[- ]aged\b", t):
        lo, hi = 40, 64
    lo, hi = max(lo, 18), min(hi, 80)
    who = {"all": "Adults", "female": "Women", "male": "Men"}[sex]
    desc = f"{who} aged {lo}+" if hi == 80 else f"{who} aged {lo}-{hi}"
    return Population(description=desc, min_age=lo, max_age=hi, sex=sex)


def _single_variable(name: str, question: str, n: int) -> List[HypothesisDraft]:
    """Question names one variable: test it against common risk factors or outcomes."""
    v, pop = catalog.CATALOG[name], parse_population(question)
    if v.can_be_outcome and name not in COMMON_EXPOSURES:
        pairs = [(e, name) for e in COMMON_EXPOSURES]
    else:
        pairs = [(name, o) for o in COMMON_OUTCOMES]
    drafts = []
    for exp, out in pairs:
        if catalog.CATALOG[exp].concept != catalog.CATALOG[out].concept:
            drafts.append(draft_from_pair(exp, out, "any", f"Screening common factors for {v.label.lower()}.", pop))
    return drafts[:n]


def _rules_from_question(question: str) -> Optional[HypothesisDraft]:
    hits = catalog.match_concept(question)
    if len(hits) < 2:
        return None
    exposure = hits[0][2]
    exp_concept = catalog.CATALOG[exposure].concept
    outcome = next((h[2] for h in hits[1:]
                    if catalog.CATALOG[h[2]].can_be_outcome
                    and catalog.CATALOG[h[2]].concept != exp_concept), None)
    if outcome is None:
        return None
    t = question.lower()
    direction = "any"
    if re.search(r"\b(lower|reduc|decreas|protect|less)", t):
        direction = "negative"
    elif re.search(r"\b(higher|increas|raise|risk|more|worse)", t):
        direction = "positive"
    return draft_from_pair(exposure, outcome, direction, "Derived from the research question.",
                           parse_population(question))


def _history_text(history: Sequence[HypothesisResult]) -> str:
    if not history:
        return "None yet."
    rows = []
    for r in history:
        h = r.hypothesis
        rows.append(f"- {h.exposure} -> {h.outcome} in {h.population.description}: {r.verdict.label}")
    return "\n".join(rows)


def generate(question: str, n: int, history: Sequence[HypothesisResult],
             availability: Dict[str, int]) -> Tuple[List[HypothesisDraft], str, str]:
    """Return (drafts, origin, note). Raises NotAnswerable if the question is outside the data."""
    tested = {(r.hypothesis.exposure, r.hypothesis.outcome) for r in history}

    if llm.available():
        task = (f"Research question: {question}\nPropose up to {n} hypotheses that answer it. "
                "The first must test the question directly; others may probe closely related angles. "
                "If the question's key exposure or outcome is not in the catalog (or no close proxy exists), "
                "set answerable=false, explain what is missing, and return no hypotheses."
                if question.strip() else
                f"No research question was given. Propose {n} diverse, epidemiologically plausible "
                "hypotheses that are worth testing in this dataset.")
        prompt = f"""{task}

Variable catalog (adults 18+, n = non-missing count):
{catalog.catalog_prompt(availability)}

Already tested (do not repeat these exposure/outcome pairs in the same population):
{_history_text(history)}

Rules:
- `exposure` and `outcome` must be exact variable names from the catalog.
- The outcome must be binary or continuous. Exposure and outcome must measure different constructs.
- Population ages must stay within 18-80. Use sex='all' unless the question targets one sex.
- Prefer variables with large n."""
        result = llm.structured(prompt, _HypothesisSet)
        if result and question.strip() and not result.answerable:
            raise NotAnswerable(result.reason)
        if result and result.hypotheses:
            return result.hypotheses[:n], "llm", ""
        note = f"LLM unavailable ({llm.last_error}); used rule-based generator."
    else:
        note = "No API key configured; used rule-based generator."

    if question.strip():
        d = _rules_from_question(question)
        if d:
            return [d], "rules", note
        hits = catalog.match_concept(question)
        if hits:
            return _single_variable(hits[0][2], question, n), "rules", note
        raise NotAnswerable("None of the dataset's variables are mentioned in the question.")

    drafts: List[HypothesisDraft] = []
    for exp, out, direction, why in SEED_HYPOTHESES:
        if (exp, out) not in tested:
            drafts.append(draft_from_pair(exp, out, direction, why))
        if len(drafts) >= n:
            break
    return drafts, "rules", note
