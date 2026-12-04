"""Orchestrator / Loop Controller.

Runs the AHEAD pipeline round by round:

    generate -> map -> detect confounders -> select test -> analyse -> judge -> refine

Each round's verdicts are fed back into the refiner, which proposes the next
round's hypotheses. A hard limit on rounds prevents unbounded search, and a
key on (exposure, outcome, population) prevents re-testing.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, List, Optional

import pandas as pd

from . import config, llm, stats
from .agents import confounder_detector, evidence_evaluator, hypothesis_generator, refiner, test_selector, variable_mapper
from .data import availability
from .models import (UNTESTABLE, HypothesisDraft, HypothesisResult, Verdict)


@dataclass
class Settings:
    max_rounds: int = config.MAX_ROUNDS
    hypotheses_per_round: int = config.HYPOTHESES_PER_ROUND
    alpha: float = config.ALPHA
    attenuation_threshold: float = config.ATTENUATION_THRESHOLD
    survey_weighted: bool = True


@dataclass
class Round:
    number: int
    results: List[HypothesisResult]
    generator_origin: str
    notes: List[str] = field(default_factory=list)
    refinement: str = ""


@dataclass
class Session:
    question: str
    settings: Settings
    started: str
    llm_enabled: bool
    model: str
    rounds: List[Round] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    stop_reason: str = ""

    @property
    def results(self) -> List[HypothesisResult]:
        return [r for rnd in self.rounds for r in rnd.results]


def _test(df: pd.DataFrame, draft: HypothesisDraft, hid: str, round_no: int, origin: str,
          settings: Settings, emit) -> Optional[HypothesisResult]:
    h, notes = variable_mapper.map_hypothesis(draft, df, hid, round_no, origin)
    if h is None:
        emit(f"  ✗ {draft.statement} — not testable: {notes}")
        return None
    emit(f"  [{hid}] {h.exposure} → {h.outcome} ({h.population.description})")
    emit("    Confounder Detector: choosing adjustment set")
    conf = confounder_detector.detect(h)
    plan = test_selector.select(h)
    emit(f"    Test Selector: {plan.primary_test} + {plan.model} regression")
    emit("    Analysis Executor: fitting crude and adjusted models")
    try:
        s = stats.run(df, h, plan, confounder_detector.adjustment_set(conf), weighted=settings.survey_weighted)
    except stats.AnalysisError as e:
        emit(f"    Analysis failed: {e}")
        return HypothesisResult(h, conf, plan, None, Verdict(UNTESTABLE, str(e), str(e), [], "rules"))
    emit("    Evidence Evaluator: judging")
    v = evidence_evaluator.evaluate(h, s, settings.alpha, settings.attenuation_threshold)
    emit(f"    → {v.label}")
    return HypothesisResult(h, conf, plan, s, v)


def run(df: pd.DataFrame, question: str, settings: Optional[Settings] = None,
        progress: Optional[Callable[[str], None]] = None) -> Session:
    settings = settings or Settings()
    emit = progress or (lambda msg: None)
    session = Session(question=question.strip(), settings=settings,
                      started=datetime.now().strftime("%Y-%m-%d %H:%M"),
                      llm_enabled=llm.available(), model=config.LLM_MODEL)
    avail = availability(df)
    tested = set()
    counter = 0

    emit("Round 1 — Hypothesis Generator")
    try:
        drafts, origin, note = hypothesis_generator.generate(question, settings.hypotheses_per_round, [], avail)
    except hypothesis_generator.NotAnswerable as e:
        session.stop_reason = f"This question can't be studied with the NHANES variables: {e}"
        emit(session.stop_reason)
        return session
    parent_notes = [note] if note else []

    for round_no in range(1, settings.max_rounds + 1):
        rnd = Round(round_no, [], origin, parent_notes)
        for d in drafts:
            counter += 1
            res = _test(df, d, f"H{counter}", round_no, origin, settings, emit)
            if res is None:
                session.skipped.append(d.statement)
                counter -= 1
                continue
            if res.hypothesis.key() in tested:
                emit(f"    (duplicate of an earlier hypothesis, skipped)")
                counter -= 1
                continue
            tested.add(res.hypothesis.key())
            rnd.results.append(res)
        session.rounds.append(rnd)

        if round_no == settings.max_rounds:
            session.stop_reason = f"Reached the limit of {settings.max_rounds} rounds."
            break
        emit(f"Round {round_no} — Hypothesis Refinement")
        cont, new_drafts, reasoning, origin = refiner.refine(
            question, rnd.results, session.results, settings.hypotheses_per_round)
        rnd.refinement = reasoning
        new_drafts = [d for d in new_drafts if _draft_key(d) not in tested]
        if not cont or not new_drafts:
            session.stop_reason = "Refinement agent found no further hypotheses worth testing." if not new_drafts \
                else "Refinement agent judged the question answered."
            break
        drafts, parent_notes = new_drafts, []
        emit(f"Round {round_no + 1} — testing {len(drafts)} refined hypotheses")

    # multiple-testing correction across the whole session
    tested_results = [r for r in session.results if r.stats]
    qs = stats.benjamini_hochberg([(r.stats.adjusted or r.stats.crude).p_value for r in tested_results])
    for r, q in zip(tested_results, qs):
        r.q_value = q
    emit("Done.")
    return session


def _draft_key(d: HypothesisDraft):
    return (d.exposure, d.outcome) + d.population.key()
