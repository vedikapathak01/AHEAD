"""Agent 2 - Hypothesis Generator.

Turns a research question (or nothing, in autonomous exploration mode) into
structured, testable hypotheses grounded in the variable catalog.
"""
import re
from dataclasses import dataclass, field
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
    elif re.search(r"\b(?:over|above|older than)\s+(\d{2})\b", t):
        lo = int(re.search(r"\b(?:over|above|older than)\s+(\d{2})\b", t).group(1)) + 1
    elif re.search(r"\b(?:under|below|younger than)\s+(\d{2})\b", t):
        hi = int(re.search(r"\b(?:under|below|younger than)\s+(\d{2})\b", t).group(1)) - 1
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


# --- Reading a question without an LLM -------------------------------------------

_AGE_PHRASE = re.compile(r"\b(?:(?:aged?|ages)\s*\d{2}(?:\s*(?:-|to|–)\s*\d{2})?|"
                         r"(?:over|above|under|below|older than|younger than)\s+(?:the\s+age\s+of\s+)?\d{2})\b")
_OPEN = re.compile(r"\b(what|which|factors?|causes of|risk factors?|reasons?|why)\b")
_REVERSED = re.compile(r"\b(?:caused|explained|driven|affected|influenced|increased|reduced|raised|lowered|worsened|triggered)\s+by\b"
                       r"|\b(?:more|less|higher|lower|common|likely|frequent|prevalent|greater|increased|reduced)\b[^,;]*\b(?:in|among|for|with)\b"
                       r"|\bdepends?\s+on\b|\bresults?\s+(?:from|of)\b|\bdue\s+to\b|\bbecause\s+of\b")
_NEGATED = re.compile(r"\b(?:not|no|never|without|less|low|lower|poor|bad|lack\s+of|little|reduced|reducing|quit(?:ting)?|stop(?:ping)?|"
                      r"avoid(?:ing)?|cutting(?:\s+down)?(?:\s+on)?)\s+(?:\w+\s+)?$")
_DOWN = re.compile(r"\b(lower(?:s|ed|ing)?|reduc\w*|decreas\w*|protect\w*|prevent\w*|less|fewer|improv\w*)\b")
_UP = re.compile(r"\b(higher|increas\w*|rais\w*|more|wors\w*|caus\w*|lead\w*|trigger\w*|greater|risk factors?)\b")
_OPPOSITE_WORDS = {"male", "males", "men", "man", "younger", "young"}  # these name the low end of their variable
_STOP = set("""a an the is are was were be been do does did can could will would should may might must has have had having of in on at to
for from by with without and or but if then than as it its this that these those there their they them we us our you your i my me who whom
whose how when where what which why whether not no any some all every each much many more most less least lower lowers higher high low
too very really actually just only also ever never often usually generally commonly regular regularly daily weekly per day days week year
affect affects affecting effect effects impact impacts influence influences increase increases increased increasing decrease decreases
decreased reduce reduces reduced reducing raise raises raised cause causes caused causing lead leads leading prevent prevents preventing
protect protects against improve improves worsen worsens worse better make makes making get gets getting give gives associated association
associate link links linked linking relate relates related relation relationship connection connected correlate correlates correlated
correlation between among across risk risks chance chances likely likelihood probability factor factors reason reasons contribute
contributes develop developing suffer suffering common prevalent prevalence rate rates level levels amount amounts intake consumption
consume consuming eat eating drink drinks drinking drank have take taking use using person people adult adults patient patients individual individuals
population americans american us usa human humans someone anyone group groups health healthy disease diseases condition conditions
problem problems issue issues study research question compare compared versus vs due because result results explain explained explains
driven depend depends time times hour hours minutes over under above below aged age ages old older young younger years men women man woman
male female males females middle elderly senior seniors quit quitting stop stopping avoid avoiding cutting down lack little enough
short long good bad poor great greater frequent frequently symptoms diagnosis status habits habit lifestyle about real true still
know tell show find me please there's what's one two both other others so up out into during while being same different difference
person's happens happen trigger triggers triggered triggering worsened influenced affected influencing reducing""".split())


@dataclass
class Reading:
    """How a typed question was understood by keyword matching."""

    exposure: str = ""
    outcome: str = ""
    direction: str = "any"
    population: Population = field(default_factory=Population.adults)
    topic: str = ""                     # set instead when only one topic was found
    open_question: bool = False         # "What is associated with asthma?"
    unknown: List[str] = field(default_factory=list)
    clear: bool = False                 # exactly two topics and every word understood


def read_question(question: str) -> Reading:
    """Work out what a question asks: cause, outcome, direction, population and any words not recognised."""
    t = _AGE_PHRASE.sub(lambda m: " " * len(m.group()), question.lower())
    out = Reading(population=parse_population(question), open_question=bool(_OPEN.search(t)))
    concept = lambda m: catalog.CATALOG[m[2]].concept
    mentions = catalog.find_mentions(t)
    # "drinking coffee" is about coffee, not alcohol
    mentions = [m for m in mentions if not (m[2] == "regular_drinker" and
                any(n is not m and n[0] > m[1] and not t[m[1]:n[0]].strip() for n in mentions))]

    covered = list(t)
    for s, e, _ in mentions:
        covered[s:e] = " " * (e - s)
    out.unknown = [w for w in dict.fromkeys(re.findall(r"[a-z][a-z'’-]*", "".join(covered))) if w not in _STOP]

    # "women" or "older" describe who to study when the question already has its topics
    topics = [m for m in mentions if concept(m) not in ("sex", "age")]
    if len({concept(m) for m in topics}) >= 2 or (out.open_question and topics):
        mentions = topics
    if not mentions:
        return out
    first = mentions[0]
    second = next((m for m in mentions[1:] if concept(m) != concept(first)), None)
    if second is None:
        out.topic = first[2]
        return out

    between = t[first[1]:second[0]]
    risk_of = re.search(r"\b(?:risk|rates?|chances?|prevalence|likelihood)\s+of\s+(?:\w+\s+)?$", t[:first[0]])
    swap = bool(_REVERSED.search(between)) or bool(risk_of and re.fullmatch(r"\s*(?:in|among|for|with)\s+(?:\w+\s+){0,3}", between))
    # "Are smokers more likely to have COPD?" is already in cause -> outcome order
    if re.search(r"\blikely\s+to\b", between):
        swap = False
    exp, res = (second, first) if swap else (first, second)
    if not catalog.CATALOG[res[2]].can_be_outcome:
        if not catalog.CATALOG[exp[2]].can_be_outcome:
            out.topic = first[2]
            return out
        exp, res = res, exp
    out.exposure, out.outcome = exp[2], res[2]
    out.clear = not out.unknown and len({concept(m) for m in mentions}) == 2

    if concept(exp) == "sex" or concept(res) == "sex":
        out.population = Population.adults()
    elif concept(exp) == "age" or concept(res) == "age":
        p = out.population
        who = {"all": "Adults", "female": "Women", "male": "Men"}[p.sex]
        out.population = Population(description=f"{who} aged 18+", min_age=18, max_age=80, sex=p.sex)

    before = t[:exp[0]]
    negated = _NEGATED.search(before)
    # look for the direction outside the topic names and outside words that only describe the cause
    chars = list(t)
    for s, e, _ in (exp, res):
        chars[s:e] = " " * (e - s)
    if negated:
        chars[negated.start():exp[0]] = " " * (exp[0] - negated.start())
    rest = "".join(chars)
    sign = -1 if _DOWN.search(rest) else 1 if _UP.search(rest) else 0
    if negated:
        sign = -sign
    for s, e, _ in (exp, res):
        if t[s:e] in _OPPOSITE_WORDS:
            sign = -sign
    out.direction = {1: "positive", -1: "negative", 0: "any"}[sign]
    return out


def _rules_from_question(question: str) -> Optional[HypothesisDraft]:
    q = read_question(question)
    if not q.exposure:
        return None
    return draft_from_pair(q.exposure, q.outcome, q.direction, "Derived from the research question.", q.population)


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
                "Questions come from the general public in everyday words, so map them to the closest variable: "
                "a disease of an organ stands in for harm to that organ (lungs -> copd or asthma, heart -> heart_disease), "
                "and 'too much' of something maps to its high-intake variable. "
                "Only if the key exposure or outcome has no reasonable stand-in in the catalog "
                "(e.g. vitamin D, air pollution, Parkinson's), "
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
            drafts = result.hypotheses
            reading = read_question(question) if question.strip() else None
            if reading and reading.clear:  # keep the main test the same on every run; the AI adds related angles
                main = _rules_from_question(question)
                same = lambda d: (d.exposure, d.outcome, d.population.key()) == (main.exposure, main.outcome, main.population.key())
                drafts = [main] + [d for d in drafts if not same(d)]
            return drafts[:n], "llm", ""
        note = f"LLM unavailable ({llm.last_error}); used rule-based generator."
    else:
        note = "No API key configured; used rule-based generator."

    if question.strip():
        d = _rules_from_question(question)
        if d:
            return [d], "rules", note
        q = read_question(question)
        if q.topic and (q.open_question or not q.unknown):
            return _single_variable(q.topic, question, n), "rules", note
        if q.topic:
            raise NotAnswerable(f"We recognised “{catalog.CATALOG[q.topic].label}”, but not “{' '.join(q.unknown)}”.")
        raise NotAnswerable("None of the dataset's variables are mentioned in the question.")

    drafts: List[HypothesisDraft] = []
    for exp, out, direction, why in SEED_HYPOTHESES:
        if (exp, out) not in tested:
            drafts.append(draft_from_pair(exp, out, direction, why))
        if len(drafts) >= n:
            break
    return drafts, "rules", note
