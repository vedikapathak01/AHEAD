import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ["AHEAD_DISABLE_LLM"] = "1"  # tests never call the API

from ahead import catalog, stats  # noqa: E402
from ahead.agents import confounder_detector, evidence_evaluator, hypothesis_generator, test_selector, variable_mapper  # noqa: E402
from ahead.data import dataset_ready, load_dataset  # noqa: E402
from ahead.models import (ACCEPTED, CONFOUNDED, REJECTED, WEAKENED, ConfounderDecision, Effect, Hypothesis, Population,  # noqa: E402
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
    (0.043, 0.051, 2.0, 1.9, 0.07, "positive", REJECTED),   # significance lost but the effect barely moved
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


@pytest.mark.parametrize("question,exposure,outcome,direction", [
    ("Does average sleep affect depression?", "sleep_hours", "depression", "any"),
    ("Is hypertension caused by obesity?", "obesity", "hypertension", "positive"),
    ("Is diabetes more common in smokers?", "current_smoker", "diabetes", "positive"),
    ("What is the risk of stroke in smokers?", "current_smoker", "stroke", "any"),
    ("Does not smoking reduce COPD?", "current_smoker", "copd", "positive"),
    ("Does less sleep increase depression?", "sleep_hours", "depression", "negative"),
    ("Do women who smoke have lower HDL?", "current_smoker", "hdl", "negative"),
    ("Are men more likely to have heart disease?", "female", "heart_disease", "negative"),
    ("Are older adults more likely to have diabetes?", "age", "diabetes", "positive"),
    ("Does poor sleep raise the risk of obesity?", "sleep_hours", "obesity", "negative"),
    ("Does drinking coffee raise blood pressure?", "caffeine_mg", "systolic_bp", "positive"),
    ("Does blood sugar affect stroke?", "diabetes", "stroke", "any"),
    ("Are smokers more likely to have COPD?", "current_smoker", "copd", "positive"),
    ("Does physical activity lower the risk of diabetes in older adults?", "physically_active", "diabetes", "negative"),
])
def test_questions_are_read_correctly(question, exposure, outcome, direction):
    q = hypothesis_generator.read_question(question)
    assert (q.exposure, q.outcome, q.direction) == (exposure, outcome, direction)


@pytest.mark.parametrize("question,topic", [("What increases stroke?", "stroke"), ("What is associated with asthma?", "asthma")])
def test_open_questions_find_one_topic(question, topic):
    q = hypothesis_generator.read_question(question)
    assert (q.topic, q.exposure, q.unknown) == (topic, "", [])


@pytest.mark.parametrize("question", ["Does vitamin D prevent cancer?", "Does stress cause hypertension?",
                                      "Does eating steak raise cholesterol?", "Does marriage reduce depression?"])
def test_unknown_topics_are_not_swapped_for_something_else(question):
    with pytest.raises(hypothesis_generator.NotAnswerable):
        hypothesis_generator.generate(question, 3, [], {})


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


def test_smoking_is_adjusted_for_once():
    from ahead.models import ConfounderDecision
    ds = [ConfounderDecision(v, "confounder", True, "", "x", extra=v in ("smoking_status", "obesity"))
          for v in ("education", "income_pir", "current_smoker", "bmi", "smoking_status", "obesity")]
    assert confounder_detector.adjustment_set(ds) == ["education", "income_pir", "current_smoker", "bmi"]
    assert confounder_detector.extra_set(ds) == ["education", "income_pir", "smoking_status", "bmi"]


def test_catalog_integrity():
    for v in catalog.CATALOG.values():
        assert v.kind in (catalog.BINARY, catalog.CONTINUOUS, catalog.CATEGORICAL)
        assert (v.kind == catalog.CATEGORICAL) == bool(v.levels)
    assert all(c in catalog.CATALOG for c in catalog.DEFAULT_CONFOUNDERS)


# --- Plain-English wording --------------------------------------------------------

def test_every_variable_has_plain_words():
    from ahead import plain
    assert set(plain.WORDS) == set(catalog.CATALOG)
    for name, v in catalog.CATALOG.items():
        w = plain.WORDS[name]
        assert w.noun
        assert v.kind == catalog.CATEGORICAL or (w.having and w.without)
        assert v.kind != catalog.BINARY or w.does


@pytest.mark.parametrize("crude_p,adj_p,crude,adj,att,direction,phrase", [
    (0.001, 0.002, 2.0, 1.9, 0.07, "positive", "Yes, there is a link"),
    (0.001, 0.010, 2.0, 1.4, 0.51, "positive", "weaker than it first looks"),
    (0.001, 0.400, 2.0, 1.1, 0.86, "positive", "Probably not a direct link"),
    (0.001, 0.001, 2.0, 0.6, 1.70, "any", "flipped"),
    (0.300, 0.400, 1.1, 1.0, 1.00, "positive", "No clear link"),
    (0.300, 0.001, 1.1, 1.5, -3.0, "positive", "Not clear"),
    (0.001, 0.001, 0.5, 0.5, 0.00, "positive", "it is the opposite"),
    (0.001, 0.300, 0.5, 0.8, 0.70, "positive", "even that became unclear"),
    (0.043, 0.051, 2.0, 1.9, 0.07, "positive", "Not certain enough"),
])
def test_plain_answer_matches_verdict(crude_p, adj_p, crude, adj, att, direction, phrase):
    from ahead import plain
    from ahead.models import HypothesisResult, Verdict
    h, s = _hyp("obesity", "hypertension", direction), _result(crude_p, adj_p, crude, adj, att)
    label, reason = evidence_evaluator.judge(h, s, 0.05, 0.3)
    r = HypothesisResult(h, [], None, s, Verdict(label, reason, "", [], "rules"))
    assert phrase in plain.answer(r, 0.05)
    assert len(plain.confounding_steps(r, 0.05)) == 3
    assert plain.conclusion([r])["headline"]
    failed = any(c["status"] == plain.FAIL for c in plain.challenges(r, [r], 0.05))
    assert failed == (label in (CONFOUNDED, REJECTED))  # the checks never disagree with the verdict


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


def test_pvalues_use_design_degrees_of_freedom():
    from scipy import stats as sps
    df = _synthetic()
    h = _hyp("high_caffeine", "copd", "positive")
    s = stats.run(df, h, test_selector.select(h), ["current_smoker"], weighted=True)
    b, half = np.log(s.crude.estimate), (np.log(s.crude.ci_high) - np.log(s.crude.ci_low)) / 2
    t15 = sps.t(15)  # 30 sampled areas - 15 strata
    assert s.crude.p_value == pytest.approx(2 * t15.sf(b / (half / t15.ppf(0.975))), rel=1e-6)


@needs_data
@pytest.mark.parametrize("question,phrase", [
    ("Does obesity lower hypertension?", "The link runs the other way: people with obesity are more likely to have high blood pressure"),
    ("Does obesity increase hypertension?", "There is a link between obesity and high blood pressure"),
])
def test_conclusion_direction(question, phrase):
    from ahead import plain
    session = run(load_dataset(), question, Settings(max_rounds=1))
    assert phrase in plain.conclusion(session.results)["headline"]


@needs_data
def test_too_few_cases_gets_no_verdict():
    session = run(load_dataset(), "Does high caffeine intake increase COPD in men under 40?", Settings(max_rounds=1))
    assert session.results[0].verdict.label == "UNTESTABLE"


@needs_data
def test_failed_llm_calls_are_reported(monkeypatch):
    from ahead import llm
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "_ask", lambda *a: None)
    session = run(load_dataset(), "Does obesity increase hypertension?", Settings(max_rounds=1))
    assert not session.llm_enabled and session.llm_failed > 0


@needs_data
def test_conclusion_and_factor_gap():
    from ahead import plain
    df = load_dataset()
    session = run(df, "Does high caffeine intake increase COPD risk?", Settings(max_rounds=2))
    r = session.results[0]
    low, high = stats.factor_gap(df, r.hypothesis, r.stats, "current_smoker")
    assert 0 < low < high < 100  # heavy caffeine users smoke more
    c = plain.conclusion(session.results)
    assert "did not find a reliable direct link" in c["headline"] and "smoking" in c["meaning"]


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


@needs_data
def test_ai_cannot_skip_the_follow_up_rounds(monkeypatch):
    from ahead import llm
    from ahead.agents import refiner
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "_ask", lambda prompt, schema, n: refiner._Refinement(
        continue_exploring=False, reasoning="done", hypotheses=[]) if schema is refiner._Refinement else None)
    session = run(load_dataset(), "Does high caffeine intake increase COPD risk?", Settings(max_rounds=3))
    assert [r.number for r in session.rounds] == [1, 2, 3]
    assert session.rounds[1].results[0].hypothesis.exposure == "current_smoker"


@needs_data
@pytest.mark.parametrize("suggested", [[], ["depression"], ["regular_drinker", "depression", "energy_kcal", "physically_active"]])
def test_ai_suggestions_never_change_the_verdict(monkeypatch, suggested):
    from ahead import llm
    df, question = load_dataset(), "Does high caffeine intake increase COPD risk?"
    plain_run = run(df, question, Settings(max_rounds=1)).results[0]

    def ask(prompt, schema, n):
        if schema is confounder_detector._Assessment:
            # it even tries to remove age from the standard set
            return schema(candidates=[{"variable": v, "role": "confounder", "rationale": "r"} for v in suggested]
                          + [{"variable": "age", "role": "collider", "rationale": "r"}])
        return None
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "_ask", ask)
    r = run(df, question, Settings(max_rounds=1)).results[0]
    assert r.verdict.label == plain_run.verdict.label
    assert (r.stats.n, r.stats.crude, r.stats.adjusted) == (plain_run.stats.n, plain_run.stats.crude, plain_run.stats.adjusted)
    assert bool(r.stats.extra) == bool(suggested)


@needs_data
def test_repeated_ai_ideas_do_not_end_the_run(monkeypatch):
    from ahead import llm
    from ahead.agents import refiner
    repeat = hypothesis_generator.draft_from_pair("high_caffeine", "copd", "positive", "", Population(
        description="Adults who never smoked", min_age=18, max_age=80, sex="all"))
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "_ask", lambda prompt, schema, n: refiner._Refinement(
        continue_exploring=True, reasoning="r", hypotheses=[repeat]) if schema is refiner._Refinement else None)
    session = run(load_dataset(), "Does high caffeine intake increase COPD risk?", Settings(max_rounds=3))
    assert [r.number for r in session.rounds] == [1, 2, 3]
    assert all("never" not in r.hypothesis.population.description for r in session.results)


def test_data_search_finds_a_confounder_outside_the_standard_set():
    """Exercise drives both sleep and diabetes here; nothing in the standard set can explain the link."""
    rng = np.random.default_rng(3)
    df = _synthetic(n=5000, seed=3)
    active = rng.binomial(1, 0.5, len(df)).astype(float)
    df["physically_active"] = active
    df["regular_drinker"] = rng.binomial(1, 0.4, len(df)).astype(float)  # unrelated to both
    df["short_sleep"] = rng.binomial(1, 0.6 - 0.35 * active).astype(float)
    df["diabetes"] = rng.binomial(1, 0.30 - 0.20 * active).astype(float)
    h = _hyp("short_sleep", "diabetes", "positive")
    base = [ConfounderDecision(v, "confounder", True, "", "default") for v in ("age", "female", "current_smoker")]
    found = {d.variable: d for d in confounder_detector.search_data(h, base, df)}
    assert found["physically_active"].included and not found["regular_drinker"].included
    before = stats.run(df, h, test_selector.select(h), ["age", "female", "current_smoker"])
    after = stats.run(df, h, test_selector.select(h), ["age", "female", "current_smoker", "physically_active"])
    assert before.adjusted.p_value < 0.05 < after.adjusted.p_value  # the false link disappears


@needs_data
@pytest.mark.parametrize("exposure,outcome,never", [
    ("current_smoker", "copd", {"systolic_bp", "hba1c"}), ("low_income", "diabetes", {"physically_active", "depression", "smoking_status"}),
    ("obesity", "hypertension", {"hba1c", "diabetes"})])
def test_data_search_never_uses_later_results(exposure, outcome, never):
    df = load_dataset()
    ds = confounder_detector.search_data(_hyp(exposure, outcome), confounder_detector.detect(_hyp(exposure, outcome)), df)
    assert not {d.variable for d in ds} & never


@needs_data
def test_smoking_history_is_found_without_ai():
    df = load_dataset()
    ds = confounder_detector.detect(_hyp("high_caffeine", "copd", "positive"), df)
    by = {d.variable: d for d in ds}
    assert by["smoking_status"].included and by["smoking_status"].source == "data"
    assert not by["current_smoker"].included  # counted once
    assert [d.variable for d in ds] == [d.variable for d in confounder_detector.detect(_hyp("high_caffeine", "copd", "positive"), df)]


# --- Google Gemini (fake server, no network) ----------------------------------------

def _gemini(monkeypatch, handler):
    import httpx
    from ahead import llm
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GOOGLE_API_KEY", "AHEAD_DISABLE_LLM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_gemini_cache", {})
    monkeypatch.setattr(llm, "AI_CACHE_PATH", Path(tempfile.mkdtemp()) / "answers.json")  # never touch the real file
    monkeypatch.setattr(llm, "_gemini_skip", {})
    monkeypatch.setattr(llm, "_gemini_variant", 0)
    calls = []

    def post(url, headers, json, timeout):
        calls.append((url, headers, json))
        status, body = handler(url, json)
        return httpx.Response(status, json=body)
    monkeypatch.setattr(httpx, "post", post)
    return llm, calls


def _answer(obj):
    import json
    return 200, {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}}]}


_SET = {"answerable": True, "reason": "", "hypotheses": [{
    "statement": "Obesity raises hypertension risk.", "exposure": "obesity", "outcome": "hypertension",
    "population": {"description": "Adults aged 18+", "min_age": 18, "max_age": 80, "sex": "all"},
    "expected_direction": "positive", "rationale": "adiposity", "parent_id": ""}]}


def test_gemini_answer_and_cache(monkeypatch):
    llm, calls = _gemini(monkeypatch, lambda url, body: _answer(_SET))
    schema = hypothesis_generator._HypothesisSet
    assert llm.provider() == "gemini"
    assert llm.structured("q", schema).hypotheses[0].exposure == "obesity"
    assert llm.structured("q", schema) and len(calls) == 1  # second answer comes from the cache
    url, headers, body = calls[0]
    assert "test-key" not in url and "$ref" not in str(body)


def test_gemini_moves_to_next_model_at_the_limit(monkeypatch):
    llm, calls = _gemini(monkeypatch, lambda url, body: _answer(_SET) if len(calls) > 1 else (429, {"error": {"message": "quota"}}))
    assert llm.structured("q", hypothesis_generator._HypothesisSet)
    assert calls[0][0] != calls[1][0]


def test_gemini_slow_model_is_skipped(monkeypatch):
    import httpx

    def handler(url, body):
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return _answer(_SET)
    llm, calls = _gemini(monkeypatch, handler)
    schema = hypothesis_generator._HypothesisSet
    assert llm.structured("a", schema) and llm.structured("b", schema)
    slow = calls[0][0]
    assert all(c[0] != slow for c in calls[1:])  # not tried again on the next question


def test_gemini_retries_without_thinking_level(monkeypatch):
    def handler(url, body):
        ok = "thinkingConfig" not in body["generationConfig"]
        return _answer(_SET) if ok else (400, {"error": {"message": "Thinking level is not supported"}})
    llm, calls = _gemini(monkeypatch, handler)
    assert llm.structured("a", hypothesis_generator._HypothesisSet) and len(calls) == 2


def test_gemini_bad_key_fails_once(monkeypatch):
    llm, calls = _gemini(monkeypatch, lambda url, body: (400, {"error": {"message": "API key not valid."}}))
    assert llm.structured("q", hypothesis_generator._HypothesisSet) is None
    assert len(calls) == 1 and "not valid" in llm.last_error


def test_claude_takes_priority(monkeypatch):
    llm, _ = _gemini(monkeypatch, lambda url, body: _answer(_SET))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert llm.provider() == "claude"


@needs_data
def test_pipeline_with_gemini(monkeypatch):
    def handler(url, body):
        props = body["generationConfig"]["responseJsonSchema"]["properties"]
        if "answerable" in props:
            return _answer(_SET)
        if "candidates" in props:
            return _answer({"candidates": [{"variable": "regular_drinker", "role": "confounder", "rationale": "r"}]})
        return _answer({"continue_exploring": False, "reasoning": "done", "hypotheses": []})
    _gemini(monkeypatch, handler)
    from ahead import report
    session = run(load_dataset(), "Is being very heavy bad for blood pressure?", Settings(max_rounds=2))
    r = session.results[0]
    assert session.llm_enabled and session.llm_failed == 0 and session.llm_name == "Google Gemini"
    assert any(c.variable == "regular_drinker" and c.included for c in r.confounders)
    assert "Google Gemini" in report.to_markdown(session)
