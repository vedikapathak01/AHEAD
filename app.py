"""AHEAD - Streamlit interface.

    streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from ahead import catalog, config, llm, pdf_report, report, ui
from ahead.agents.variable_mapper import mapping_table
from ahead.data import availability, build_dataset, dataset_ready, load_dataset
from ahead.models import ACCEPTED, CONFOUNDED, HypothesisResult
from ahead.pipeline import Settings, run

st.set_page_config(page_title="AHEAD · Hypothesis Lab", page_icon="🧬", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

EXAMPLES = [
    "Does high caffeine intake increase COPD risk?",
    "Is obesity associated with hypertension among adults?",
    "Is smoking associated with lower HDL cholesterol in women?",
    "What is associated with diabetes?",
    "Does physical activity lower the risk of diabetes in older adults?",
    "Is short sleep associated with obesity?",
]

# --- Sidebar: control deck ---------------------------------------------------
with st.sidebar:
    st.header("Control deck")
    if llm.available():
        st.html(f'<div class="deck-status"><span class="dot on"></span><b>Claude online</b><br>{config.LLM_MODEL} · '
                f'effort {config.LLM_EFFORT}</div>')
    else:
        st.html('<div class="deck-status"><span class="dot off"></span><b>Rule-based agents</b><br>'
                'Add ANTHROPIC_API_KEY to .env to wake up Claude.</div>')
    max_rounds = st.slider("Exploration rounds", 1, 5, config.MAX_ROUNDS)
    per_round = st.slider("Hypotheses per round", 1, 5, config.HYPOTHESES_PER_ROUND)
    alpha = st.select_slider("Significance level α", [0.001, 0.01, 0.05, 0.1], value=config.ALPHA)
    threshold = st.slider("Attenuation for WEAKENED", 0.1, 0.6, config.ATTENUATION_THRESHOLD, 0.05, format="%.2f",
                          help="How much the effect must shrink after adjustment to count as weakened")
    weighted = st.toggle("NHANES survey weights", value=True,
                         help="Sampling weights + cluster-robust SEs over strata × PSU")
    st.divider()
    st.caption("Data: NHANES August 2021 – August 2023 (CDC/NCHS)")

# --- Data ----------------------------------------------------------------------
if not dataset_ready():
    st.html(ui.hero(0, len(catalog.CATALOG), len(config.NHANES_MODULES)))
    st.warning("The NHANES 2021–2023 dataset has not been downloaded yet (≈25 MB from the CDC).")
    if st.button("Download and build dataset", type="primary"):
        with st.status("Preparing NHANES data…", expanded=True) as s:
            build_dataset(progress=st.write)
            s.update(label="Dataset ready", state="complete")
        st.rerun()
    st.stop()


@st.cache_data(show_spinner="Loading NHANES…")
def get_data():
    df = load_dataset()
    return df, availability(df)


df, avail = get_data()
session = st.session_state.get("session")

st.html(ui.hero(len(df), len(catalog.CATALOG), len(config.NHANES_MODULES)))
pipe_slot = st.empty()
pipe_slot.html(ui.pipeline(all_done=bool(session and session.results)))

tab_run, tab_catalog, tab_method = st.tabs(["⚡ Hypothesis lab", "🧪 Variable catalog", "📐 Method"])

# --- Charts --------------------------------------------------------------------

def forest_chart(r: HypothesisResult):
    s = r.stats
    odds = "Odds" in s.effect_measure
    rows = []
    if s.level_effects:  # categorical exposure: one pair of rows per level
        for le in s.level_effects:
            for model, name in (("crude", "Crude"), ("adjusted", "Adjusted")):
                if model in le:
                    rows.append({"row": f"{le['level']} · {name}", "Model": name, "estimate": le[model],
                                 "low": le[f"{model}_ci"][0], "high": le[f"{model}_ci"][1], "p": le[f"{model}_p"]})
    else:
        for name, e in (("Crude", s.crude), ("Adjusted", s.adjusted)):
            if e:
                rows.append({"row": name, "Model": name, "estimate": e.estimate, "low": e.ci_low,
                             "high": e.ci_high, "p": e.p_value})
    data = pd.DataFrame(rows)
    null_value = 1.0 if odds else 0.0
    lo, hi = min(data["low"].min(), null_value), max(data["high"].max(), null_value)
    if odds:
        scale = alt.Scale(type="log", domain=[lo / 1.15, hi * 1.15], nice=False)
    else:
        pad = (hi - lo) * 0.08 or 1
        scale = alt.Scale(domain=[lo - pad, hi + pad], nice=False, zero=False)
    color = alt.Color("Model:N", scale=alt.Scale(domain=["Crude", "Adjusted"], range=[ui.CRUDE, ui.ADJUSTED]),
                      legend=alt.Legend(orient="top", title=None))
    y = alt.Y("row:N", sort=None, title=None, axis=alt.Axis(labelLimit=260))
    tooltip = ["Model", alt.Tooltip("estimate:Q", format=".3g"), alt.Tooltip("low:Q", format=".3g", title="95% CI low"),
               alt.Tooltip("high:Q", format=".3g", title="95% CI high"), alt.Tooltip("p:Q", format=".2g")]
    base = alt.Chart(data).encode(y=y, color=color, tooltip=tooltip)
    x_title = f"{s.effect_measure} ({s.exposure_scale})" if s.exposure_scale.startswith(("per", "vs")) else s.effect_measure
    rules = base.mark_rule(strokeWidth=2).encode(x=alt.X("low:Q", scale=scale, title=x_title), x2="high:Q")
    points = base.mark_point(filled=True, size=110, opacity=1, stroke="#0b0c12", strokeWidth=2).encode(x="estimate:Q")
    null = alt.Chart(data).mark_rule(strokeDash=[4, 4], color="#8d8c99").encode(x=alt.datum(null_value))
    return (null + rules + points).properties(height=alt.Step(36))


def outcome_chart(r: HypothesisResult):
    s, ov = r.stats, catalog.CATALOG[r.hypothesis.outcome]
    title = f"{ov.label} (%)" if ov.kind == "binary" else f"Mean {ov.label} ({ov.unit})"
    data = pd.DataFrame(s.descriptives)
    return alt.Chart(data).mark_bar(color=ui.CRUDE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.6}).encode(
        x=alt.X("group:N", sort=None, title=catalog.CATALOG[r.hypothesis.exposure].label, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=title),
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("value:Q", format=".3g", title=title), "n:Q"],
    ).properties(height=230)


def impact_chart(r: HypothesisResult):
    data = pd.DataFrame([{"confounder": catalog.CATALOG[k].label, "share": v * 100}
                         for k, v in r.stats.confounder_impact.items()]).sort_values("share", ascending=False)
    bars = alt.Chart(data).mark_bar(color=ui.ADJUSTED, cornerRadius=3, height={"band": 0.6}).encode(
        y=alt.Y("confounder:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
        x=alt.X("share:Q", title="% of crude effect removed (alone)"),
        tooltip=[alt.Tooltip("confounder:N"), alt.Tooltip("share:Q", format=".1f", title="% removed")],
    )
    zero = alt.Chart(data).mark_rule(color="#8d8c99").encode(x=alt.datum(0))
    return (bars + zero).properties(height=alt.Step(28))


# --- Result rendering ----------------------------------------------------------

def pdf_bytes(session) -> bytes:
    """Build the PDF once per run (reruns would otherwise rebuild it on every click)."""
    key = ("pdf", id(session))
    if key not in st.session_state:
        st.session_state[key] = pdf_report.to_pdf(session)
    return st.session_state[key]


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def render_result(r: HypothesisResult):
    h, s, v = r.hypothesis, r.stats, r.verdict
    st.html(ui.card(r))
    with st.expander(f"Open the lab notebook · {h.id}"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Variable mapping**")
            st.dataframe(pd.DataFrame(mapping_table(h, df)).T, width="stretch")
        with c2:
            st.markdown("**Confounder detection**")
            st.dataframe(pd.DataFrame([{"variable": c.variable, "role": c.role, "adjusted": "✓" if c.included else "✕",
                                        "reason": c.reason, "source": c.source} for c in r.confounders]),
                         hide_index=True, width="stretch")
        if r.plan:
            st.markdown(f"**Test selection:** {r.plan.rationale}")
        if not s:
            st.error(v.explanation)
            return

        m = st.columns(5)
        m[0].metric("Analytic n", f"{s.n:,}")
        m[1].metric(f"{s.primary_test}", fmt_p(s.primary_p), help=f"Statistic = {s.primary_statistic:.3g} (unweighted)")
        m[2].metric(f"Crude {s.effect_measure.split(' per')[0]}", f"{s.crude.estimate:.3g}",
                    help=f"95% CI {s.crude.ci_low:.3g}–{s.crude.ci_high:.3g}, p = {fmt_p(s.crude.p_value)}")
        if s.adjusted:
            m[3].metric(f"Adjusted {s.effect_measure.split(' per')[0]}", f"{s.adjusted.estimate:.3g}",
                        help=f"95% CI {s.adjusted.ci_low:.3g}–{s.adjusted.ci_high:.3g}, p = {fmt_p(s.adjusted.p_value)}")
            m[4].metric("Adjusted p", fmt_p(s.adjusted.p_value),
                        delta=None if s.attenuation is None or s.crude.p_value >= alpha else f"{-s.attenuation:+.0%} effect change",
                        delta_color="off")
        st.caption(f"Exposure scale: {s.exposure_scale} · weights: {s.weight_column} · "
                   f"FDR q = {fmt_p(r.q_value) if r.q_value is not None else '–'}")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Crude vs adjusted effect (95% CI)**")
            st.altair_chart(forest_chart(r), use_container_width=True)
            if s.confounder_impact:
                st.markdown("**Which confounders move the estimate**")
                st.altair_chart(impact_chart(r), use_container_width=True)
        with g2:
            st.markdown("**Outcome by exposure group**" + (" (survey-weighted)" if s.weighted else ""))
            st.altair_chart(outcome_chart(r), use_container_width=True)

        st.markdown(f"**Interpretation** · _{v.explained_by}_")
        st.write(v.explanation)
        st.markdown("**Limitations**\n" + "\n".join(f"- {l}" for l in v.limitations))
        for w in s.warnings:
            st.warning(w)


with tab_run:
    mode = st.radio("Mode", ["Test my research question", "Autonomous exploration"],
                    horizontal=True, label_visibility="collapsed")
    question = ""
    if mode == "Test my research question":
        pick = st.selectbox("Start from an example", EXAMPLES)
        question = st.text_area("Research question", value=pick, height=80)
    else:
        st.caption("No question: the agents pick what to investigate and follow the evidence round after round.")

    if st.button("⚡ Launch AHEAD", type="primary"):
        settings = Settings(max_rounds, per_round, alpha, threshold, weighted)
        console_slot = st.empty()
        lines = []

        def on_progress(msg: str):
            stage = ui.stage_of(msg)
            if stage is not None:
                pipe_slot.html(ui.pipeline(active=stage))
            lines.append(msg)
            console_slot.html(ui.console(lines[-12:]))

        pipe_slot.html(ui.pipeline(active=0))
        session = run(df, question, settings, progress=on_progress)
        console_slot.empty()
        pipe_slot.html(ui.pipeline(all_done=bool(session.results)))
        st.session_state["session"] = session
        for r in session.results:
            if r.verdict.label == CONFOUNDED:
                st.toast(f"Confounding trap caught in {r.hypothesis.id}!", icon="🪤")
        if any(r.verdict.label == ACCEPTED for r in session.results):
            st.toast("Evidence that survives adjustment found.", icon="🔬")

    if session and not session.results:
        st.warning(f"No hypotheses tested. {session.stop_reason}")
        st.caption("AHEAD can study: " + ", ".join(v.label for v in catalog.CATALOG.values())
                   + ". See the Variable catalog tab for definitions.")
    elif session:
        counts = pd.Series([r.verdict.label for r in session.results]).value_counts().to_dict()
        st.html(ui.section("// 01", "Verdict scoreboard"))
        st.html(ui.scoreboard(counts))
        traps = [r for r in session.results if r.verdict.label == CONFOUNDED and r.stats and r.stats.adjusted]
        if traps:
            st.html(ui.trap_banner(traps[0]))

        st.html(ui.section("// 02", "Discovery tree"))
        st.graphviz_chart(ui.discovery_tree(session.results), width="stretch")
        st.caption(f"How the agents followed the evidence. Stopped: {session.stop_reason}")

        for rnd in session.rounds:
            n_tested = len(rnd.results)
            st.html(ui.section(f"// R{rnd.number}", f"Round {rnd.number} · {n_tested} hypothes{'i' if n_tested == 1 else 'e'}s tested"))
            for note in rnd.notes:
                st.caption(note)
            for r in rnd.results:
                render_result(r)
            if rnd.refinement:
                st.info(f"**Refiner:** {rnd.refinement}")
        if session.skipped:
            with st.expander("Hypotheses that could not be tested"):
                for s_ in session.skipped:
                    st.write(f"- {s_}")

        st.html(ui.section("// 03", "Full results & report"))
        st.dataframe(pd.DataFrame(report.summary_rows(session)), hide_index=True, width="stretch")
        st.caption("q (FDR) = Benjamini–Hochberg across all hypotheses in this run.")
        d1, d2, d3 = st.columns(3)
        d1.download_button("📄 Download PDF report", pdf_bytes(session), file_name="ahead_report.pdf",
                           mime="application/pdf", type="primary")
        d2.download_button("Markdown report (.md)", report.to_markdown(session),
                           file_name="ahead_report.md", mime="text/markdown")
        d3.download_button("Raw results (.json)", report.to_json(session),
                           file_name="ahead_results.json", mime="application/json")

with tab_catalog:
    st.markdown(f"{len(catalog.CATALOG)} analysis-ready variables derived from {len(config.NHANES_MODULES)} NHANES "
                f"2021–2023 modules. Counts are non-missing values among {int((df['age'] >= 18).sum()):,} adults.")
    st.dataframe(pd.DataFrame([{"variable": v.name, "label": v.label, "type": v.kind, "construct": v.concept,
                                "NHANES source": v.source, "n (adults)": avail[v.name], "definition": v.description}
                               for v in catalog.CATALOG.values()]), hide_index=True, width="stretch", height=600)

with tab_method:
    st.markdown("""
**Pipeline.** A research question (or autonomous mode) goes through eight agents. The Hypothesis Generator,
Variable Mapper, Confounder Detector, Evidence Evaluator and Hypothesis Refinement agents use Claude when an
API key is configured and fall back to deterministic rules otherwise. The Test Selector, Analysis Executor and
the verdict itself are always deterministic, so results are reproducible.

**Statistics.** The Test Selector picks a crude test from the variable types: binary vs continuous → Welch
t-test, continuous vs continuous → Pearson, binary vs binary → chi-square, multi-category vs continuous →
ANOVA, continuous vs binary → point-biserial. It also picks a linear or logistic regression model. Crude
and confounder-adjusted regressions are fitted on the **same complete-case sample**, with NHANES sampling weights
(day-1 dietary weights when a dietary variable is involved) and cluster-robust standard errors over the
15 strata × 30 PSUs, using a t reference distribution. Continuous exposures are standardised (effect per 1 SD).

**Confounders.** The detector starts from a standard set (age, sex, race/ethnicity, income, education,
smoking, BMI). It removes anything measuring the same construct as the exposure or outcome, and drops
mediators and colliders, so you never adjust away the effect you are testing.

**Verdicts.**
- ✓ **ACCEPTED**: significant before and after adjustment.
- ◐ **WEAKENED**: still significant, but the effect shrinks by at least the attenuation threshold.
- ⚠ **CONFOUNDED**: significant crude, but significance is lost or the direction reverses after adjustment.
- ✕ **REJECTED**: not significant crude, or significant in the opposite direction to the hypothesis.

**Iteration.** After each round the refiner reads the verdicts and proposes follow-ups: subgroups for
findings that held up, and the main confounder of a confounded finding tested directly. Duplicates are never
re-tested, and a hard round limit prevents unbounded search. The q-values give Benjamini–Hochberg FDR control
across every hypothesis tested in the run.

**Caveat.** NHANES is cross-sectional. Findings are associations and should be treated as hypothesis-generating.
""")
