"""Final research report (Markdown) and machine-readable export (JSON)."""
import json
from typing import List

from . import catalog, plain
from .models import HypothesisResult
from .pipeline import Session


def _p(p) -> str:
    if p is None:
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _eff(e) -> str:
    return f"{e.estimate:.3g} ({e.ci_low:.3g} to {e.ci_high:.3g})" if e else "–"


def summary_rows(session: Session) -> List[dict]:
    rows = []
    for r in session.results:
        h, s = r.hypothesis, r.stats
        rows.append({
            "ID": h.id, "Round": h.round, "Exposure": h.exposure, "Outcome": h.outcome,
            "Population": h.population.description, "n": s.n if s else None,
            "Effect measure": s.effect_measure if s else "",
            "Crude": _eff(s.crude) if s else "–", "Adjusted": _eff(s.adjusted) if s else "–",
            "Adjusted p": _p((s.adjusted or s.crude).p_value) if s else "–",
            "q (FDR)": _p(r.q_value), "Verdict": r.verdict.label,
        })
    return rows


def _section(r: HypothesisResult) -> str:
    h, s, v = r.hypothesis, r.stats, r.verdict
    ev, ov = catalog.CATALOG[h.exposure], catalog.CATALOG[h.outcome]
    out = [f"### {h.id}: {h.statement}", "",
           f"**Verdict: {v.label}** — {v.reason}", "",
           f"- Population: {h.population.description}",
           f"- Exposure: `{h.exposure}` — {ev.label} ({ev.source}); {ev.description}",
           f"- Outcome: `{h.outcome}` — {ov.label} ({ov.source}); {ov.description}",
           f"- Expected direction: {h.direction}; rationale: {h.rationale}",
           f"- Proposed by: {h.origin}" + (f" (follow-up of {h.parent_id})" if h.parent_id else ""), ""]
    adj = [c.variable for c in r.confounders if c.included and not c.extra]
    excl = [f"{c.variable} ({c.role})" for c in r.confounders if not c.included]
    out.append(f"**Adjusted for:** {', '.join(adj) or 'none'}" + (f"; **not adjusted:** {', '.join(excl)}" if excl else ""))
    out.append("")
    if s:
        out += [f"**Analysis** (n = {s.n:,}; weights: {s.weight_column}; exposure scale: {s.exposure_scale})", "",
                "| | Estimate (95% CI) | p |", "|---|---|---|",
                f"| {s.primary_test} (unweighted) | statistic = {s.primary_statistic:.3g} | {_p(s.primary_p)} |",
                f"| Crude {s.effect_measure} | {_eff(s.crude)} | {_p(s.crude.p_value)} |"]
        if s.adjusted:
            out.append(f"| Adjusted {s.effect_measure} | {_eff(s.adjusted)} | {_p(s.adjusted.p_value)} |")
        if s.extra:
            out.append(f"| Extra check, also adjusted for {', '.join(s.extra_covariates)} (n = {s.extra_n:,}; not used for the verdict) | {_eff(s.extra)} | {_p(s.extra.p_value)} |")
        out.append("")
        if s.confounder_impact:
            imp = ", ".join(f"{k} {v:+.0%}" for k, v in sorted(s.confounder_impact.items(), key=lambda kv: -abs(kv[1])))
            out += [f"Share of the crude effect removed by each confounder alone: {imp}", ""]
        unit = "%" if ov.kind == "binary" else f" {ov.unit}"
        out += ["Outcome by exposure group: " + "; ".join(f"{d['group']}: {d['value']:.3g}{unit} (n={d['n']})" for d in s.descriptives), ""]
        for w in s.warnings:
            out.append(f"> ⚠ {w}")
    out += ["", f"**Interpretation** ({v.explained_by}): {v.explanation}", "", "**Limitations:**"]
    out += [f"- {l}" for l in v.limitations]
    return "\n".join(out)


def to_markdown(session: Session) -> str:
    st = session.settings
    lines = [
        "# AHEAD Research Report",
        "*AI-powered Hypothesis Exploration and Analysis for Epidemiological Discovery*", "",
        f"- Research question: **{session.question or 'Autonomous exploration'}**",
        f"- Generated: {session.started}",
        f"- Data: NHANES August 2021 – August 2023 (CDC/NCHS)",
        f"- Reasoning engine: {session.llm_name + ' (' + session.model + ')' if session.llm_enabled else 'rule-based agents (no LLM)'}",
        f"- Settings: α = {st.alpha}, attenuation threshold = {st.attenuation_threshold:.0%}, "
        f"survey-weighted = {st.survey_weighted}, max rounds = {st.max_rounds}",
        f"- Stopped because: {session.stop_reason}", "",
        "## Summary of findings", "",
    ]
    rows = summary_rows(session)
    if rows:
        cols = list(rows[0].keys())
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join("" if row[c] is None else str(row[c]) for c in cols) + " |" for row in rows]
    lines += ["", "q (FDR) is the Benjamini–Hochberg adjusted p-value across every hypothesis in this session.", ""]
    for rnd in session.rounds:
        lines += [f"## Round {rnd.number}", ""]
        lines += [f"> {n}" for n in rnd.notes if n]
        for r in rnd.results:
            lines += [_section(r), ""]
        if rnd.refinement:
            lines += [f"**Refinement:** {rnd.refinement}", ""]
    if session.skipped:
        lines += ["## Hypotheses that could not be tested", ""] + [f"- {s}" for s in session.skipped] + [""]
    if session.results:
        c = plain.conclusion(session.results, session.settings.alpha)
        lines += ["## Conclusion", "", f"**{c['headline']}**", ""] + [f"- {p}" for p in c["points"]]
        lines += ["", c["meaning"], "", c["caution"], ""]
    lines += ["## Methods", "",
              "Hypotheses are mapped to derived NHANES variables. For each, the Test Selector picks the crude test from "
              "the exposure/outcome types (t-test, Pearson, ANOVA, chi-square, point-biserial) and a linear or logistic "
              "regression model. Crude and adjusted regressions are fitted on the same complete-case sample with NHANES "
              "sampling weights and cluster-robust standard errors over the stratum × PSU design (t reference "
              "distribution on PSUs minus strata degrees of freedom). Continuous exposures are standardised (per 1 SD). The verdict compares crude and adjusted "
              "results: ACCEPTED (significant before and after), WEAKENED (significant but attenuated beyond the "
              "threshold), CONFOUNDED (effect shrinks beyond the threshold and significance is lost, or the direction reverses), "
              "REJECTED (no crude association, opposite to the hypothesised direction, or inconclusive after adjustment).", "",
              "*Findings are associations in cross-sectional data and should be treated as hypothesis-generating.*"]
    return "\n".join(lines)


def to_json(session: Session) -> str:
    return json.dumps({
        "question": session.question, "started": session.started, "llm_enabled": session.llm_enabled,
        "model": session.model, "settings": session.settings.__dict__, "stop_reason": session.stop_reason,
        "results": [r.to_dict() for r in session.results], "skipped": session.skipped,
    }, indent=2, default=str)
