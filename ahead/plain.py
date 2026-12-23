"""Plain-English wording for the web app.

Turns a finished ``HypothesisResult`` into everyday language: a question, a
short answer, and one-line guides to the charts. Every number comes from the
statistics already computed; nothing here changes a result or a verdict.
"""
import math
import re
from typing import Dict, List, NamedTuple, Optional

from . import catalog
from .agents import evidence_evaluator, hypothesis_generator
from .catalog import BINARY, CATEGORICAL, CONTINUOUS
from .models import (ACCEPTED, CONFOUNDED, REJECTED, UNTESTABLE, WEAKENED, Effect, HypothesisResult,
                     StatsResult)


class Words(NamedTuple):
    noun: str           # "high blood pressure"
    having: str = ""    # yes/no variables: the "yes" group; number variables: the "higher" group
    without: str = ""   # the comparison group
    does: str = ""      # yes/no outcomes: "have high blood pressure"


# "{who}" becomes people, women or men.
WORDS: Dict[str, Words] = {
    "age": Words("age", "older {who}", "younger {who}"),
    "female": Words("sex", "women", "men", "are women"),
    "race_ethnicity": Words("race and ethnicity"),
    "education": Words("education level"),
    "income_pir": Words("income", "{who} with higher incomes", "{who} with lower incomes"),
    "low_income": Words("low income", "{who} with low incomes", "{who} with higher incomes", "have a low income"),
    "bmi": Words("BMI", "{who} with a higher BMI", "{who} with a lower BMI"),
    "obesity": Words("obesity", "{who} with obesity", "{who} without obesity", "have obesity"),
    "waist_cm": Words("waist size", "{who} with larger waists", "{who} with smaller waists"),
    "systolic_bp": Words("blood pressure (top number)", "{who} with higher blood pressure", "{who} with lower blood pressure"),
    "diastolic_bp": Words("blood pressure (bottom number)", "{who} with higher blood pressure", "{who} with lower blood pressure"),
    "hypertension": Words("high blood pressure", "{who} with high blood pressure", "{who} without high blood pressure", "have high blood pressure"),
    "diabetes": Words("diabetes", "{who} with diabetes", "{who} without diabetes", "have diabetes"),
    "hba1c": Words("long-term blood sugar", "{who} with higher blood sugar", "{who} with lower blood sugar"),
    "total_cholesterol": Words("total cholesterol", "{who} with higher cholesterol", "{who} with lower cholesterol"),
    "hdl": Words("HDL cholesterol", "{who} with higher HDL cholesterol", "{who} with lower HDL cholesterol"),
    "high_cholesterol": Words("high cholesterol", "{who} with high cholesterol", "{who} without high cholesterol", "have high cholesterol"),
    "smoking_status": Words("smoking history"),
    "current_smoker": Words("smoking", "{who} who smoke", "{who} who don’t smoke", "smoke"),
    "regular_drinker": Words("weekly drinking", "{who} who drink alcohol weekly", "{who} who don’t drink weekly", "drink alcohol weekly"),
    "physically_active": Words("regular exercise", "{who} who exercise enough", "{who} who don’t exercise enough", "exercise enough"),
    "activity_min_week": Words("weekly exercise time", "{who} who exercise more", "{who} who exercise less"),
    "sedentary_min": Words("daily sitting time", "{who} who sit more", "{who} who sit less"),
    "sleep_hours": Words("hours of sleep", "{who} who sleep longer", "{who} who sleep less"),
    "short_sleep": Words("short sleep", "{who} who sleep under 7 hours", "{who} who sleep 7 hours or more", "sleep under 7 hours"),
    "caffeine_mg": Words("caffeine intake", "{who} who have more caffeine", "{who} who have less caffeine"),
    "high_caffeine": Words("high caffeine intake", "{who} who have a lot of caffeine", "{who} who have less caffeine", "have a lot of caffeine"),
    "sugar_g": Words("sugar intake", "{who} who eat more sugar", "{who} who eat less sugar"),
    "fiber_g": Words("fiber intake", "{who} who eat more fiber", "{who} who eat less fiber"),
    "sodium_mg": Words("salt intake", "{who} who eat more salt", "{who} who eat less salt"),
    "energy_kcal": Words("calorie intake", "{who} who eat more calories", "{who} who eat fewer calories"),
    "phq9": Words("depression score", "{who} with more signs of depression", "{who} with fewer signs of depression"),
    "depression": Words("depression", "{who} with signs of depression", "{who} without signs of depression", "have signs of depression"),
    "heart_disease": Words("heart disease", "{who} with heart disease", "{who} without heart disease", "have heart disease"),
    "stroke": Words("stroke", "{who} who have had a stroke", "{who} who haven’t had a stroke", "have had a stroke"),
    "asthma": Words("asthma", "{who} with asthma", "{who} without asthma", "have had asthma"),
    "copd": Words("COPD", "{who} with COPD", "{who} without COPD", "have COPD"),
    "arthritis": Words("arthritis", "{who} with arthritis", "{who} without arthritis", "have arthritis"),
    "cancer": Words("cancer", "{who} who have had cancer", "{who} who haven’t had cancer", "have had cancer"),
}

# label -> (icon, everyday name, what it means)
VERDICT = {
    ACCEPTED: ("✓", "Link found", "The link is still there after a fair comparison."),
    WEAKENED: ("◐", "Weaker link", "The link is still there, but other factors explain part of it."),
    CONFOUNDED: ("⚠", "Explained by other factors", "There seemed to be a link, but it did not hold up in a fair comparison."),
    REJECTED: ("✕", "Not supported", "The data do not back up this idea, or are too uncertain to say."),
    UNTESTABLE: ("–", "Could not be tested", "There was not enough usable data."),
}


def noun(name: str) -> str:
    return WORDS[name].noun


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def join(items: List[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _who(r: HypothesisResult) -> str:
    return {"female": "women", "male": "men"}.get(r.hypothesis.population.sex, "people")


def _ages(r: HypothesisResult) -> str:
    p = r.hypothesis.population
    if p.min_age <= 18 and p.max_age >= 80:
        return ""
    return f" aged {p.min_age} and over" if p.max_age >= 80 else f" aged {p.min_age} to {p.max_age}"


def group(r: HypothesisResult, high: bool = True) -> str:
    w = WORDS[r.hypothesis.exposure]
    return (w.having if high else w.without).format(who=_who(r))


EXTREMES = {"age": ("oldest", "youngest"), "sleep_hours": ("longest-sleeping", "shortest-sleeping"),
            "activity_min_week": ("most active", "least active")}

GLOSSARY = {
    "copd": "COPD is a long-term lung disease that makes it hard to breathe.",
    "hdl": "HDL is often called “good” cholesterol.",
    "hba1c": "Long-term blood sugar is measured with the HbA1c blood test.",
    "bmi": "BMI (body mass index) compares weight with height.",
    "obesity": "Obesity here means a BMI (weight compared with height) of 30 or more.",
    "hypertension": "High blood pressure here means 130/80 or above, or a doctor’s diagnosis.",
    "high_caffeine": "“A lot of caffeine” means 200 mg or more a day, about two cups of coffee.",
    "physically_active": "“Enough exercise” means at least 150 minutes of moderate activity a week.",
    "depression": "Signs of depression come from a short questionnaire (PHQ-9), not a diagnosis.",
    "systolic_bp": "The top number is the pressure when the heart beats.",
    "diastolic_bp": "The bottom number is the pressure between heartbeats.",
}


def _null(s: StatsResult) -> float:
    return 1.0 if "Odds" in s.effect_measure else 0.0


def _kinds(r: HypothesisResult):
    return catalog.CATALOG[r.hypothesis.exposure].kind, catalog.CATALOG[r.hypothesis.outcome].kind


def question(r: HypothesisResult) -> str:
    h = r.hypothesis
    exp_kind, out_kind = _kinds(r)
    out = WORDS[h.outcome]
    ages = _ages(r)
    if h.direction == "any" or exp_kind == CATEGORICAL:
        sex = _who(r)
        where = f" in {sex}{ages}" if sex != "people" or ages else ""
        return f"Is there a link between {noun(h.exposure)} and {out.noun}{where}?"
    where = f" (ages {h.population.min_age}–{h.population.max_age})" if ages and h.population.max_age < 80 else \
        f" (ages {h.population.min_age}+)" if ages else ""
    if out_kind == BINARY:
        verb = re.sub(r"^are ", "be ", out.does)
        return f"Are {group(r)} {'more' if h.direction == 'positive' else 'less'} likely to {verb}{where}?"
    return f"Do {group(r)} have {'higher' if h.direction == 'positive' else 'lower'} {out.noun}{where}?"


def _value(v: float, r: HypothesisResult) -> str:
    ov = catalog.CATALOG[r.hypothesis.outcome]
    if ov.kind == BINARY:
        return f"{v:.1f}%" if v < 10 else f"{v:.0f}%"
    num = f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"
    return num + ("%" if ov.unit == "%" else f" {ov.unit}")


GROUP_NAMES = {"Q1 (lowest)": "Lowest quarter", "Q2": "Second quarter", "Q3": "Third quarter",
               "Q4 (highest)": "Highest quarter"}


def chart_groups(r: HypothesisResult) -> List[dict]:
    """Rows for the group chart, with readable names and ready-made value labels."""
    binary = _kinds(r)[0] == BINARY
    rows = []
    for d in r.stats.descriptives:
        name = cap(group(r, d["group"] == "Yes")) if binary else GROUP_NAMES.get(d["group"], d["group"])
        rows.append({"group": name, "value": d["value"], "label": _value(d["value"], r), "n": d["n"]})
    return rows


def seen(r: HypothesisResult) -> str:
    """What the raw group numbers show."""
    h, rows = r.hypothesis, chart_groups(r)
    exp_kind, out_kind = _kinds(r)
    out = WORDS[h.outcome]
    if len(rows) < 2:
        return ""
    if exp_kind == BINARY:
        b, a = rows[0], rows[-1]
        if out_kind == BINARY:
            return f"{a['label']} of {group(r)} {out.does}, compared with {b['label']} of {group(r, False)}."
        return f"Average {out.noun} is {a['label']} for {group(r)} and {b['label']} for {group(r, False)}."
    if exp_kind == CONTINUOUS:
        a, b = rows[-1], rows[0]
        x = noun(h.exposure)
        if h.exposure in EXTREMES:
            hi, lo = (f"the {e} quarter of {_who(r)}" for e in EXTREMES[h.exposure])
        else:
            hi, lo = (f"the quarter of {_who(r)} with the {e} {x}" for e in ("highest", "lowest"))
        if out_kind == BINARY:
            return f"{a['label']} of {hi} {out.does}, compared with {b['label']} of {lo}."
        return f"Average {out.noun} is {a['label']} in {hi}, and {b['label']} in {lo}."
    a, b = max(rows, key=lambda d: d["value"]), min(rows, key=lambda d: d["value"])
    if out_kind == BINARY:
        return f"The share who {out.does} ranges from {b['label']} ({b['group']}) to {a['label']} ({a['group']})."
    return f"Average {out.noun} ranges from {b['label']} ({b['group']}) to {a['label']} ({a['group']})."


def factors(r: HypothesisResult) -> str:
    """The factors that were actually held equal, without repeats."""
    names: List[str] = []
    for c in r.stats.covariates:
        n = noun(c)
        if n not in names:
            names.append(n)
    return join(names) if names else "nothing else"


def main_factor(r: HypothesisResult) -> Optional[str]:
    """The factor that, on its own, removes most of the first-look link."""
    top = top_factor(r)
    return noun(top) if top else None


def _step(s: StatsResult, exposure: str) -> str:
    m = re.search(r"\(= (\S+) ?(.*)\)$", s.exposure_scale)
    if not m:
        return ""
    amount = float(m.group(1))
    amount = f"{amount:,.0f}" if amount >= 10 else f"{amount:.1f}"
    return f"For each step up in {noun(exposure)} (one step = {f'{amount} {m.group(2)}'.strip()}), "


def size(r: HypothesisResult, e: Optional[Effect] = None) -> str:
    """An effect in words; the adjusted one unless told otherwise."""
    s, h = r.stats, r.hypothesis
    e = e or s.adjusted or s.crude
    exp_kind, _ = _kinds(r)
    ov = catalog.CATALOG[h.outcome]
    if exp_kind == CATEGORICAL:
        return "The groups still differed."
    lead = _step(s, h.exposure) if exp_kind == CONTINUOUS else ""
    versus = "" if lead else f" for {group(r)}"
    if "Odds" in s.effect_measure:
        what = f"the odds of {noun(h.outcome)} were {e.estimate:.1f} times as high" if e.estimate >= 1.95 else \
            f"the odds of {noun(h.outcome)} were {(e.estimate - 1) * 100:.0f}% higher" if e.estimate >= 1 else \
            f"the odds of {noun(h.outcome)} were {(1 - e.estimate) * 100:.0f}% lower"
    else:
        unit = " percentage points" if ov.unit == "%" else f" {ov.unit}"
        what = f"{noun(h.outcome)} was {abs(e.estimate):.2g}{unit} {'higher' if e.estimate > 0 else 'lower'} on average"
    return cap(f"{lead}{what}{versus}.")


def answer(r: HypothesisResult, alpha: float) -> str:
    """One short paragraph: what the fair comparison showed and what that means."""
    s, label, h = r.stats, r.verdict.label, r.hypothesis
    if not s:
        return f"We could not test this. {r.verdict.reason}"
    fair = f"When we compared {_who(r)} who were alike in {factors(r)}, "
    adj_clear = bool(s.adjusted and s.adjusted.p_value < alpha)
    if label == ACCEPTED:
        if not s.adjusted:
            return f"**There is a link.** {size(r)} We had no other factors to account for, so treat this with care."
        text = f"**Yes, there is a link.** {fair}the link was still there. {size(r)}"
    elif label == WEAKENED:
        shrink = f"about {s.attenuation:.0%} smaller" if s.attenuation is not None else "smaller"
        text = f"**There is a link, but it is weaker than it first looks.** {fair}the link became {shrink}. {size(r)}"
    elif label == CONFOUNDED:
        if adj_clear:
            return f"**The first impression was misleading.** {fair}the pattern flipped to the opposite direction."
        text = f"**Probably not a direct link.** {fair}the difference was too small or uncertain to rule out chance."
        top = main_factor(r)
        if top:
            text += f" The biggest reason for the first impression appears to be **{top}**."
        return text
    else:
        kind = evidence_evaluator.rejection_kind(h, s, alpha)
        if kind == "late":
            return (f"**Not clear.** The simple comparison showed no clear link, but one appeared after accounting for "
                    f"{factors(r)}. This is worth a closer look.")
        if kind == "none":
            return "**No clear link.** The difference between the groups is small enough that it could just be chance."
        if kind == "uncertain":
            return (f"**Not certain enough.** {fair}the link stayed about the same size, but became too uncertain to rule out "
                    "chance. Other factors do not seem to explain it, so more data would help.")
        if kind == "opposite":
            return f"**No, it is the opposite.** {actual(r)} {fair}that was still true."
        return (f"**No.** The simple comparison pointed the opposite way: {actual(r)[:1].lower()}{actual(r)[1:]} "
                f"But {fair[:1].lower()}{fair[1:]}even that became unclear.")
    if r.q_value is not None and r.q_value >= alpha:
        text += " We checked several ideas at once, so this one could still be a lucky result."
    return text


def actual(r: HypothesisResult) -> str:
    """The direction the data really point, as a sentence."""
    s, out = r.stats, WORDS[r.hypothesis.outcome]
    up = s.crude.estimate > _null(s)
    if _kinds(r)[0] == CATEGORICAL:
        return "The groups differ."
    if _kinds(r)[1] == BINARY:
        return f"{cap(group(r))} are {'more' if up else 'less'} likely to {re.sub('^are ', 'be ', out.does)}."
    return f"{cap(group(r))} have {'higher' if up else 'lower'} {out.noun}."


def groups_title(r: HypothesisResult) -> str:
    h = r.hypothesis
    if _kinds(r)[1] == BINARY:
        return f"Share who {WORDS[h.outcome].does}"
    return f"Average {noun(h.outcome)}"


def groups_caption(r: HypothesisResult) -> str:
    kind = _kinds(r)[0]
    if kind == CONTINUOUS:
        return f"We sorted everyone by {noun(r.hypothesis.exposure)} and split them into four equal groups. Longer bar = higher."
    return "Each bar is one group of people. Longer bar = higher."


SIMPLE, FAIR = "Simple comparison", "Fair comparison"


def axis_title(r: HypothesisResult) -> str:
    out = WORDS[r.hypothesis.outcome]
    more = f"more likely to {re.sub('^are ', 'be ', out.does)}" if _kinds(r)[1] == BINARY else f"higher {out.noun}"
    versus = f" than {r.stats.exposure_scale[3:]}" if r.stats.exposure_scale.startswith("vs ") else ""
    return f"Further right = {more}{versus}"


def compare_caption(r: HypothesisResult) -> str:
    s = r.stats
    text = "Dot = our best estimate. Line = the range the true value is likely to be in. "
    text += "If the line touches the dashed “no difference” mark, the link could just be chance."
    return text if s.adjusted else text + " No fair comparison was possible here."


def notes(r: HypothesisResult) -> List[str]:
    ev, ov = catalog.CATALOG[r.hypothesis.exposure], catalog.CATALOG[r.hypothesis.outcome]
    out = [f"Based on {r.stats.n:,} {_who(r)}{_ages(r)}."]
    out += [GLOSSARY[v.name] for v in (ev, ov) if v.name in GLOSSARY]
    if ev.dietary or ov.dietary:
        out.append("Food and drink were recorded for one day only, which may not be typical.")
    if any("told" in v.description for v in (ev, ov)):
        out.append("Some conditions are self-reported, so some cases may be missed.")
    return out


def followup(r: HypothesisResult, parent: Optional[HypothesisResult]) -> str:
    """Why this idea was tested."""
    if not parent:
        return ""
    h, p = r.hypothesis, parent.hypothesis
    if (h.exposure, h.outcome) == (p.exposure, p.outcome):
        return f"Follow-up: does the earlier result also hold for {_who(r)}{_ages(r)}?"
    if parent.verdict.label == CONFOUNDED and h.outcome == p.outcome and noun(h.exposure) == main_factor(parent):
        return f"Follow-up: {noun(h.exposure)} seemed to explain the earlier result, so we tested it directly."
    return f"Follow-up to: {question(parent)}"


def step_message(msg: str) -> Optional[str]:
    """Translate a pipeline progress message into a simple status line."""
    for key, text in (("Hypothesis Generator", "Turning your question into ideas we can test…"),
                      ("Confounder Detector", "Looking for other factors that could explain the link…"),
                      ("Analysis Executor", "Comparing groups in the survey data…"),
                      ("Hypothesis Refinement", "Deciding what to check next…")):
        if key in msg:
            return text
    return None


# --- Confounding in three steps ------------------------------------------------

def _big(r: HypothesisResult, e: Effect) -> str:
    """The headline number for a step card, matching the wording of ``size``."""
    if _kinds(r)[0] == CATEGORICAL:
        return "Groups compared"
    if "Odds" in r.stats.effect_measure:
        return f"{e.estimate:.1f}×" if e.estimate >= 1.95 else f"{(e.estimate - 1) * 100:+.0f}%".replace("-", "−")
    unit = catalog.CATALOG[r.hypothesis.outcome].unit
    return f"{e.estimate:+.2g} {'points' if unit == '%' else unit}".replace("-", "−")


def _factor_gap(r: HypothesisResult, factor: str, gap: Optional[tuple]) -> str:
    """How the main factor differs between the two groups, e.g. how many in each group smoke."""
    if not gap:
        return ""
    low, high = gap
    factor = "current_smoker" if factor == "smoking_status" else factor
    v = catalog.CATALOG[factor]
    if _kinds(r)[0] == BINARY:
        a, b = group(r), group(r, False)
    else:
        a, b = "the highest quarter", "the lowest quarter"
    if v.kind == BINARY:
        return f" {high:.0f}% of {a} {WORDS[factor].does}, compared with {low:.0f}% of {b}."
    return f" Average {noun(factor)} is {high:.0f} for {a} and {low:.0f} for {b}."


def top_factor(r: HypothesisResult) -> Optional[str]:
    imp = r.stats.confounder_impact if r.stats else {}
    top = max(imp, key=lambda k: imp[k]) if imp else None
    return top if top and imp[top] >= 0.05 else None


def confounding_steps(r: HypothesisResult, alpha: float, gap: Optional[tuple] = None) -> List[dict]:
    """First look -> what else could explain it -> fair comparison, with one or two lines each."""
    s, label = r.stats, r.verdict.label
    null = _null(s)
    strength = (lambda e: abs(math.log(e.estimate))) if null else (lambda e: abs(e.estimate))
    adj = s.adjusted
    top_strength = max(strength(s.crude), strength(adj) if adj else 0) or 1
    if _kinds(r)[0] == CATEGORICAL:
        unit = f"largest gap, vs {s.exposure_scale[3:]}"
    elif null:
        unit = f"odds of {noun(r.hypothesis.outcome)}"
    else:
        unit = noun(r.hypothesis.outcome)
    clear = s.crude.p_value < alpha
    categorical = _kinds(r)[0] == CATEGORICAL
    first = "" if categorical else size(r, s.crude) + " "
    one = {"title": "Step 1: First look", "number": _big(r, s.crude), "unit": unit,
           "width": strength(s.crude) / top_strength * 100,
           "text": first + ("The groups do differ, so it looks like there is a link." if clear else
                            "That is too uncertain to call a link.")}

    top = top_factor(r)
    if not adj:
        two = {"number": "None", "unit": "no other factors available", "width": 0,
               "text": "There was nothing else in the data that we could account for."}
    elif top and clear:
        share = s.confounder_impact[top]
        two = {"number": f"{min(share, 1):.0%}", "unit": f"of the link explained by {noun(top)}", "width": min(share, 1) * 100,
               "text": f"{cap(noun(top))} is the biggest outside factor we found." + _factor_gap(r, top, gap)}
    else:
        n = len(s.covariates)
        two = {"number": f"{n} checked", "unit": "other factors", "width": 0,
               "text": f"We looked at {factors(r)}. " + ("None of them explained much of the link." if clear else
                                                          "There was no clear link for them to explain.")}
    two["title"] = "Step 2: Other explanations"

    e = adj or s.crude
    if not adj:
        end = "This is the same as the first look, so treat it with care."
    elif label == CONFOUNDED:
        end = "The pattern flipped to the opposite direction." if e.p_value < alpha else \
            "Once those factors are equal, what is left is too uncertain to call a link."
    elif label == WEAKENED:
        end = "The link is still there, but it is smaller than it first looked."
    elif label == ACCEPTED:
        end = "The link is still there, so these factors do not explain it away."
        if top and s.confounder_impact[top] >= 0.15 and strength(e) >= 0.9 * strength(s.crude):
            end = (f"The link is still there. Other factors pull the opposite way to {noun(top)}, "
                   "so the total barely changes.")
    elif clear and evidence_evaluator.rejection_kind(r.hypothesis, s, alpha) == "uncertain":
        end = "The link is about the same size, but now too uncertain to rule out chance."
    elif clear and e.p_value < alpha:
        end = "The pattern is still there, but not in the direction we expected."
    else:
        end = "A link only shows up at this step, so it needs a closer look." if e.p_value < alpha else \
            "There is still no clear link."
    three = {"title": "Step 3: Fair comparison", "number": _big(r, e), "unit": unit,
             "width": strength(e) / top_strength * 100, "text": "Comparing people who are otherwise alike. " + end}
    return [one, two, three]


def search_note(r: HypothesisResult) -> str:
    """What the search for question-specific confounders in the survey turned up."""
    checked = [c for c in r.confounders if c.source == "data"]
    if not checked:
        return ""
    found = [noun(c.variable) for c in checked if c.included and not c.extra]
    topics = f"{len(checked)} more factor{'s' if len(checked) != 1 else ''}"
    h = r.hypothesis
    if not found:
        return f"We also searched the data for {topics}. None was usable and linked to both {noun(h.exposure)} and {noun(h.outcome)}."
    return (f"We also searched the data for {topics} and found {join(found)}, linked to both {noun(h.exposure)} and "
            f"{noun(h.outcome)}. So we accounted for {'it' if len(found) == 1 else 'them'} too.")


def extra_check(r: HypothesisResult, alpha: float) -> str:
    """One or two lines on the extra check with AI-suggested factors. It never changes the verdict."""
    s = r.stats
    if not s or not s.extra or not s.adjusted:
        return ""
    names = join(list(dict.fromkeys(noun(v) for v in s.extra_covariates)))
    before, after = s.adjusted.p_value < alpha, s.extra.p_value < alpha
    figure = "" if _kinds(r)[0] == CATEGORICAL else f" ({_big(r, s.adjusted)} becomes {_big(r, s.extra)})"
    end = ("The link is still clear" if after else "There is still no clear link") if before == after else \
        ("The link becomes unclear, so treat this result with more caution" if before else
         "A link appears, so this deserves a closer look")
    return f"AI also suggested accounting for {names}. {end}{figure}. This is a second opinion and does not decide the result."


# --- Conclusion ------------------------------------------------------------------

def _pop(r: HypothesisResult) -> str:
    who = _who(r)
    return "adults overall" if who == "people" and not _ages(r) else f"{who}{_ages(r)}"


def _pair(rs: List[HypothesisResult], alpha: float) -> str:
    """One sentence on everything we learned about one pair of topics."""
    h = rs[0].hypothesis
    a, b = noun(h.exposure), noun(h.outcome)
    held = [r for r in rs if r.verdict.label in (ACCEPTED, WEAKENED)]
    other = [r for r in rs if r not in held]
    if held and not other:
        text = f"{cap(a)} and {b} are linked. This held for {join([_pop(r) for r in held])}."
        weak = [r for r in held if r.verdict.label == WEAKENED]
        return text + (" Other factors explain part of it." if weak else "")
    if held:
        return (f"{cap(a)} and {b} are linked for {join([_pop(r) for r in held])}, "
                f"but we could not confirm this for {join([_pop(r) for r in other])}.")
    if all(r.verdict.label == UNTESTABLE for r in rs):
        return f"We did not have enough data to test {a} and {b}."
    if any(r.verdict.label == CONFOUNDED for r in rs):
        top = main_factor(next(r for r in rs if r.verdict.label == CONFOUNDED))
        return f"{cap(a)} and {b} looked linked at first, but not after a fair comparison." + \
            (f" The main other factor was {top}." if top else "")
    kinds = {evidence_evaluator.rejection_kind(r.hypothesis, r.stats, alpha): r for r in rs if r.stats}
    if "opposite" in kinds:
        return f"{cap(a)} and {b} are linked, but not in the way we expected. {actual(kinds['opposite'])}"
    if "uncertain" in kinds:
        return f"{cap(a)} and {b} may be linked, but the result is too uncertain to say."
    return f"We could not confirm the expected link between {a} and {b}."


def conclusion(results: List[HypothesisResult], alpha: float = 0.05) -> dict:
    """Wrap up a whole run: headline, one line per pair of topics, meaning and caution."""
    pairs: Dict[tuple, List[HypothesisResult]] = {}
    for r in results:
        pairs.setdefault((r.hypothesis.exposure, r.hypothesis.outcome), []).append(r)
    main = results[0]
    h, label = main.hypothesis, main.verdict.label
    a, b = noun(h.exposure), noun(h.outcome)
    opening = {(r.hypothesis.exposure, r.hypothesis.outcome) for r in results if r.hypothesis.round == h.round}
    top = main_factor(main)
    if len(opening) > 1:
        found = [p for p in opening if any(r.verdict.label in (ACCEPTED, WEAKENED) for r in pairs[p])]
        headline = f"We started with {len(opening)} ideas, and {len(found) or 'none'} of them showed a link that held up."
        meaning = "The links that held up are the ones worth studying further." if found else \
            "Nothing here is strong enough to build on yet."
    elif label == ACCEPTED:
        headline = f"There is a link between {a} and {b}."
        meaning = f"The factors we checked do not explain it away, so {a} is worth studying further." if main.stats.adjusted else \
            "We could not check for other explanations, so this needs more study."
    elif label == WEAKENED:
        headline = f"There is a link between {a} and {b}, but it is weaker than it first looks."
        meaning = "Some of the link comes from other factors" + (f", mainly {top}." if top else ".")
    elif label == CONFOUNDED:
        headline = f"We did not find a reliable direct link between {a} and {b}."
        meaning = (f"The two seem to go together at least partly because of other factors, and {top} stands out most." if top else
                   "The two seem to go together at least partly because of other factors.") + " This is called confounding."
    elif label == UNTESTABLE:
        headline = f"We could not test the link between {a} and {b}."
        meaning = "There was not enough usable data."
    elif evidence_evaluator.rejection_kind(h, main.stats, alpha) == "opposite":
        headline = f"The link runs the other way: {actual(main)[:1].lower()}{actual(main)[1:]}"
        meaning = "The survey does show a clear link, but it is the opposite of what we expected."
    elif evidence_evaluator.rejection_kind(h, main.stats, alpha) == "uncertain":
        headline = f"There may be a link between {a} and {b}, but we cannot be sure."
        meaning = "Other factors barely changed the link, but the result is too uncertain to rule out chance. More data would help."
    else:
        headline = f"The data do not support the expected link between {a} and {b}."
        meaning = "That does not prove there is no link. It means this survey does not show the one we were looking for."
    return {"headline": headline, "points": [_pair(rs, alpha) for rs in pairs.values()], "meaning": meaning,
            "caution": "Keep in mind: a link does not prove that one thing causes the other. The survey looked at each person "
                       "once, so it cannot show which came first."}


def understood(session) -> List[str]:
    """Say what was tested, and what part of the question was not recognised."""
    if not session.question or not session.results:
        return []
    if session.llm_enabled:
        q = None
    else:
        q = hypothesis_generator.read_question(session.question)
    first = [r for r in session.results if r.hypothesis.round == session.results[0].hypothesis.round]
    if q and q.topic:
        lines = [f"You asked about {noun(q.topic)}, so we checked it against: "
                 f"{join([noun(r.hypothesis.exposure if r.hypothesis.outcome == q.topic else r.hypothesis.outcome) for r in first])}."]
    else:
        lines = [f"We tested “{question(first[0])}”"]
    if q and q.unknown:
        lines.append(f"We did not recognise: {', '.join(q.unknown)}. That part was not tested.")
    return lines


# --- Trying to prove the idea wrong ----------------------------------------------

PASS, PARTLY, FAIL, OPEN = "Survived", "Partly", "Failed", "Not needed"


def challenges(r: HypothesisResult, results: List[HypothesisResult], alpha: float) -> List[dict]:
    """Five attempts to knock the idea down. The first three decide the verdict; the last two show how far to trust it."""
    s, h = r.stats, r.hypothesis
    if not s:
        return []
    label, adj = r.verdict.label, s.adjusted
    sign = 1 if s.crude.estimate > _null(s) else -1
    want = {"positive": 1, "negative": -1}.get(h.direction)
    out: List[dict] = []

    def add(doubt: str, status: str, text: str):
        if any(c["status"] == FAIL for c in out):
            status, text = OPEN, "The idea had already failed an earlier check."
        out.append({"doubt": doubt, "status": status, "text": text})

    def chance(p: float) -> str:
        return "less than 0.1%" if p < 0.001 else f"about {p * 100:.2g}%"

    clear = s.crude.p_value < alpha
    add("Is it just chance?", PASS if clear else FAIL,
        f"If there were no link, a gap at least this big would turn up {chance(s.crude.p_value)} of the time. "
        f"Our limit is {alpha * 100:g}%.")
    if want is None:
        add("Does it go the way we expected?", OPEN, "We did not predict a direction for this idea.")
    else:
        add("Does it go the way we expected?", PASS if sign == want else FAIL,
            "The pattern matches our prediction." if sign == want else "The pattern runs the opposite way.")
    top = main_factor(r)
    if not adj:
        add("Is something else behind it?", OPEN, "There were no other factors we could check.")
    elif label == CONFOUNDED:
        add("Is something else behind it?", FAIL, "The link did not hold up once we compared people who are otherwise alike."
            + (f" The main other factor was {top}." if top else ""))
    elif label == WEAKENED:
        add("Is something else behind it?", PARTLY, "The link got smaller in a fair comparison, but did not disappear.")
    elif label == REJECTED and evidence_evaluator.rejection_kind(h, s, alpha) == "uncertain":
        add("Is something else behind it?", FAIL, "Other factors barely changed the link, but it became too uncertain to rely on.")
    else:
        add("Is something else behind it?", PASS, f"The link was still there after accounting for {factors(r)}.")
    if r.q_value is not None:
        lucky = r.q_value >= alpha
        add("Did we just get lucky by testing many ideas?", PARTLY if lucky else PASS,
            "With a stricter limit for testing several ideas, the result is no longer clear." if lucky else
            "The result is still clear with a stricter limit for testing several ideas.")
    same = [x for x in results if x is not r and x.stats
            and (x.hypothesis.exposure, x.hypothesis.outcome) == (h.exposure, h.outcome)]
    held = [x for x in same if x.verdict.label in (ACCEPTED, WEAKENED)]
    if not same:
        add("Does it hold in other groups?", OPEN, "We did not test this idea in separate groups.")
    else:
        missed = [x for x in same if x not in held]
        text = f"It held for {join([_pop(x) for x in held])}." if held else ""
        if missed:
            text += f" We could not confirm it for {join([_pop(x) for x in missed])}."
        add("Does it hold in other groups?", PASS if not missed else PARTLY, text.strip())
    return out


def round_doubt(results: List[HypothesisResult], by_id: Dict[str, HypothesisResult]) -> str:
    """The doubt that led to a follow-up round, based on what happened to the parent ideas."""
    lines: List[str] = []
    for r in results:
        parent = by_id.get(r.hypothesis.parent_id or "")
        if not parent:
            continue
        h, p = r.hypothesis, parent.hypothesis
        link = f"{noun(p.exposure)} and {noun(p.outcome)}"
        if (h.exposure, h.outcome) == (p.exposure, p.outcome) and parent.verdict.label not in (ACCEPTED, WEAKENED):
            line = f"We could not rely on the link between {link}. Does it show up in a particular group?"
        elif (h.exposure, h.outcome) == (p.exposure, p.outcome):
            line = f"The link between {link} held up. Is that true for everyone, or only for some groups?"
        elif parent.verdict.label == CONFOUNDED:
            line = f"The link between {link} fell apart. Is {noun(h.exposure)} the real link instead?"
        else:
            line = f"What else can we learn about {link}?"
        if line not in lines:
            lines.append(line)
    return " ".join(lines)
