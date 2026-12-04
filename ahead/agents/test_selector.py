"""Agent 5 - Statistical Test Selector.

Deterministic by design: a lookup table maps the (exposure type, outcome type)
pair to the primary test and the regression model used for adjustment, so the
choice is reproducible and auditable.
"""
from .. import catalog
from ..catalog import BINARY, CATEGORICAL, CONTINUOUS
from ..models import Hypothesis, TestPlan

# (exposure kind, outcome kind) -> (primary test, model, effect measure)
RULES = {
    (BINARY, CONTINUOUS): ("Welch's independent t-test", "linear", "Mean difference"),
    (CONTINUOUS, CONTINUOUS): ("Pearson correlation", "linear", "β per 1 SD of exposure"),
    (CATEGORICAL, CONTINUOUS): ("One-way ANOVA", "linear", "Mean difference vs reference"),
    (BINARY, BINARY): ("Chi-square test", "logistic", "Odds ratio"),
    (CATEGORICAL, BINARY): ("Chi-square test", "logistic", "Odds ratio vs reference"),
    (CONTINUOUS, BINARY): ("Point-biserial correlation", "logistic", "Odds ratio per 1 SD of exposure"),
}


def select(h: Hypothesis) -> TestPlan:
    ek = catalog.CATALOG[h.exposure].kind
    ok = catalog.CATALOG[h.outcome].kind
    test, model, measure = RULES[(ek, ok)]
    reg = "logistic regression" if model == "logistic" else "linear regression"
    return TestPlan(
        exposure_type=ek, outcome_type=ok, primary_test=test, model=model, effect_measure=measure,
        rationale=f"{ek.capitalize()} exposure vs {ok} outcome → {test} for the crude association; "
                  f"{reg} (crude and confounder-adjusted, same sample) for the effect estimate.",
    )
