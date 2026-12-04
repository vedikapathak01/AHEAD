import os

import numpy as np
import pandas as pd
import pytest

os.environ["AHEAD_DISABLE_LLM"] = "1"  # tests never call the API

from ahead import catalog, stats  # noqa: E402
from ahead.agents import confounder_detector, evidence_evaluator, hypothesis_generator, test_selector, variable_mapper  # noqa: E402
from ahead.data import dataset_ready, load_dataset  # noqa: E402
from ahead.models import (ACCEPTED, CONFOUNDED, REJECTED, WEAKENED, Effect, Hypothesis, Population,  # noqa: E402
                          StatsResult)
from ahead.pipeline import Settings, run  # noqa: E402


def _hyp(exposure, outcome, direction="any", population=None):
    return Hypothesis("H1", 1, "test", exposure, outcome, population or Population.adults(), direction, "", "rules")


def _synthetic(n=6000, seed=0, true_effect=0.0):
    """Smoking drives both caffeine intake and COPD; caffeine has `true_effect` on COPD (log-odds)."""
    rng = np.random.default_rng(seed)
    smoker = rng.binomial(1, 0.25, n)
    caffeine = rng.binomial(1, 0.15 + 0.45 * smoker)
    logit = -3 + 2.0 * smoker + true_effect * caffeine
    copd = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame({
        "age": rng.integers(18, 81, n), "female": rng.binomial(1, 0.5, n).astype(float),
        "current_smoker": smoker.astype(float), "high_caffeine": caffeine.astype(float), "copd": copd.astype(float),
        "WTMEC2YR": rng.uniform(1000, 50000, n), "WTDRD1": rng.uniform(1000, 50000, n),
        "SDMVSTRA": rng.integers(1, 16, n), "SDMVPSU": rng.integers(1, 3, n),
    })


# --- Test selector -----------------------------------------------------------

@pytest.mark.parametrize("exposure,outcome,test,model", [
    ("current_smoker", "hdl", "Welch's independent t-test", "linear"),
    ("bmi", "systolic_bp", "Pearson correlation", "linear"),
    ("obesity", "hypertension", "Chi-square test", "logistic"),
    ("smoking_status", "hdl", "One-way ANOVA", "linear"),
    ("smoking_status", "copd", "Chi-square test", "logistic"),
    ("bmi", "diabetes", "Point-biserial correlation", "logistic"),
])
def test_test_selector(exposure, outcome, test, model):
    plan = test_selector.select(_hyp(exposure, outcome))
    assert (plan.primary_test, plan.model) == (test, model)


# --- Statistics ----------------------------------------------------------------

@pytest.mark.parametrize("weighted", [False, True])
def test_confounded_by_smoking(weighted):
    df = _synthetic()
    h = _hyp("high_caffeine", "copd", "positive")
    s = stats.run(df, h, test_selector.select(h), ["current_smoker"], weighted=weighted)
    assert s.crude.estimate > 1.5 and s.crude.p_value < 0.001
    assert s.adjusted.p_value > 0.05
    assert s.confounder_impact["current_smoker"] > 0.8
    label, _ = evidence_evaluator.judge(h, s, 0.05, 0.3)
    assert label == CONFOUNDED


def test_real_effect_survives_adjustment():
    df = _synthetic(true_effect=1.0)
    h = _hyp("high_caffeine", "copd", "positive")
    s = stats.run(df, h, test_selector.select(h), ["current_smoker"], weighted=False)
    assert 2.0 < s.adjusted.estimate < 3.6  # true OR = e^1 = 2.72
    assert evidence_evaluator.judge(h, s, 0.05, 0.3)[0] in (ACCEPTED, WEAKENED)


def test_benjamini_hochberg():
    from statsmodels.stats.multitest import multipletests
    p = [0.01, 0.04, 0.03, 0.5, 0.0001, 0.2]
    assert stats.benjamini_hochberg(p) == pytest.approx(list(multipletests(p, method="fdr_bh")[1]))


# --- Verdict rules -------------------------------------------------------------

def _result(crude_p, adj_p, crude=2.0, adj=1.9, attenuation=0.05):
    return StatsResult(n=1000, weighted=False, weight_column="none", primary_test="Chi-square test",
                       primary_statistic=1.0, primary_p=crude_p, crude=Effect(crude, crude * .8, crude * 1.2, crude_p),
                       adjusted=Effect(adj, adj * .8, adj * 1.2, adj_p), effect_measure="Odds ratio",
                       exposure_scale="", covariates=["age"], attenuation=attenuation)


@pytest.mark.parametrize("crude_p,adj_p,crude,adj,att,direction,expected", [
    (0.001, 0.002, 2.0, 1.9, 0.07, "positive", ACCEPTED),
    (0.001, 0.010, 2.0, 1.4, 0.51, "positive", WEAKENED),
    (0.001, 0.400, 2.0, 1.1, 0.86, "positive", CONFOUNDED),
    (0.300, 0.400, 1.1, 1.0, 1.00, "positive", REJECTED),
    (0.001, 0.001, 0.5, 0.5, 0.00, "positive", REJECTED),   # significant, wrong direction
    (0.001, 0.001, 2.0, 0.6, 1.70, "any", CONFOUNDED),       # direction reverses
])
def test_verdict_rules(crude_p, adj_p, crude, adj, att, direction, expected):
    h = _hyp("obesity", "hypertension", direction)
    assert evidence_evaluator.judge(h, _result(crude_p, adj_p, crude, adj, att), 0.05, 0.3)[0] == expected


# --- Agents (rule-based mode) --------------------------------------------------

def test_question_parsing():
    d, origin, _ = hypothesis_generator.generate("Is obesity associated with hypertension among women aged 40-64?", 3, [], {})
    assert origin == "rules"
    assert (d[0].exposure, d[0].outcome) == ("obesity", "hypertension")
    assert d[0].population.key() == (40, 64, "female")


def test_out_of_scope_question_is_not_answered_with_unrelated_hypotheses():
    with pytest.raises(hypothesis_generator.NotAnswerable):
        hypothesis_generator.generate("is parkinson dieseas real", 3, [], {})


def test_single_variable_question_screens_common_factors():
    drafts, _, _ = hypothesis_generator.generate("What is associated with diabetes in men?", 3, [], {})
    assert len(drafts) == 3 and all(d.outcome == "diabetes" and d.population.sex == "male" for d in drafts)


def test_confounders_exclude_same_construct_and_mediators():
    dec = {d.variable: d for d in confounder_detector.detect(_hyp("obesity", "hypertension"))}
    assert not dec["bmi"].included and dec["bmi"].role == "same_construct"
    assert dec["age"].included
    dec = {d.variable: d for d in confounder_detector.detect(_hyp("physically_active", "diabetes"))}
    assert dec["bmi"].role == "mediator" and not dec["bmi"].included
    dec = {d.variable: d for d in confounder_detector.detect(_hyp("obesity", "hypertension", population=Population(
        description="Women", min_age=18, max_age=80, sex="female")))}
    assert not dec["female"].included


def test_catalog_integrity():
    for v in catalog.CATALOG.values():
        assert v.kind in (catalog.BINARY, catalog.CONTINUOUS, catalog.CATEGORICAL)
        assert (v.kind == catalog.CATEGORICAL) == bool(v.levels)
    assert all(c in catalog.CATALOG for c in catalog.DEFAULT_CONFOUNDERS)


# --- End-to-end on real NHANES (skipped until the data is built) ---------------

needs_data = pytest.mark.skipif(not dataset_ready(), reason="run `python -m ahead.data` first")


@needs_data
def test_derived_prevalences_are_plausible():
    adults = load_dataset().query("age >= 18")
    assert 0.35 < adults["obesity"].mean() < 0.46
    assert 0.10 < adults["diabetes"].mean() < 0.20
    assert 0.10 < adults["current_smoker"].mean() < 0.20
    assert 0.40 < adults["physically_active"].mean() < 0.65


@needs_data
def test_pipeline_end_to_end():
    session = run(load_dataset(), "Does high caffeine intake increase COPD risk?", Settings(max_rounds=2))
    first = session.results[0]
    assert (first.hypothesis.exposure, first.hypothesis.outcome) == ("high_caffeine", "copd")
    assert first.verdict.label == CONFOUNDED
    # the refiner follows up by testing the main confounder directly
    assert any(r.hypothesis.exposure == "current_smoker" for r in session.results[1:])
    assert all(r.q_value is not None for r in session.results)


@needs_data
def test_seed_hypotheses_map_to_testable_variables():
    df = load_dataset()
    for exp, out, direction, why in hypothesis_generator.SEED_HYPOTHESES:
        h, notes = variable_mapper.map_hypothesis(hypothesis_generator.draft_from_pair(exp, out, direction, why),
                                                  df, "H", 1, "rules")
        assert h is not None, notes


# --- LLM mode with a fake Claude client -----------------------------------------

class _FakeMessages:
    def __init__(self):
        self.calls = []

    def parse(self, **kw):
        from types import SimpleNamespace
        from anthropic.lib._parse._transform import transform_schema
        schema = kw["output_format"]
        transform_schema(schema.model_json_schema())  # must be a valid structured-output schema
        self.calls.append(schema.__name__)
        name = schema.__name__
        pop = {"description": "Adults aged 18+", "min_age": 18, "max_age": 80, "sex": "all"}
        draft = {"statement": "Obesity raises hypertension risk.", "exposure": "obesity", "outcome": "hypertension",
                 "population": pop, "expected_direction": "positive", "rationale": "adiposity", "parent_id": ""}
        canned = {
            "_HypothesisSet": {"answerable": True, "reason": "", "hypotheses": [draft]},
            "_Assessment": {"candidates": [{"variable": "age", "role": "confounder", "rationale": "r"},
                                           {"variable": "diabetes", "role": "mediator", "rationale": "r"},
                                           {"variable": "regular_drinker", "role": "confounder", "rationale": "r"}]},
            "_Explanation": {"explanation": "LLM explanation.", "limitations": ["cross-sectional"]},
            "_Refinement": {"continue_exploring": False, "reasoning": "done", "hypotheses": []},
        }[name]
        return SimpleNamespace(stop_reason="end_turn", parsed_output=schema.model_validate(canned))


@needs_data
def test_pipeline_with_fake_llm(monkeypatch):
    from types import SimpleNamespace
    from ahead import llm
    fake = _FakeMessages()
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "_get_client", lambda: SimpleNamespace(messages=fake))
    session = run(load_dataset(), "obesity and hypertension?", Settings(max_rounds=2))
    r = session.results[0]
    assert r.hypothesis.origin == "llm" and r.verdict.explained_by == "llm"
    roles = {c.variable: (c.role, c.included) for c in r.confounders}
    assert roles["diabetes"] == ("mediator", False)
    assert roles["regular_drinker"] == ("confounder", True)
    assert roles["female"][1]  # standard confounder the LLM skipped is still adjusted for
    assert set(fake.calls) == {"_HypothesisSet", "_Assessment", "_Explanation", "_Refinement"}


@needs_data
def test_pdf_report():
    from ahead.pdf_report import to_pdf
    session = run(load_dataset(), "Does high caffeine intake increase COPD risk?", Settings(max_rounds=2))
    pdf = to_pdf(session)
    assert pdf.startswith(b"%PDF") and len(pdf) > 20_000
    empty = run(load_dataset(), "is parkinson disease real")
    assert to_pdf(empty).startswith(b"%PDF")
