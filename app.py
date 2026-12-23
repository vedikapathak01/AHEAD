"""AHEAD - Streamlit interface.

    streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from ahead import catalog, config, llm, pdf_report, plain, report, stats, ui
from ahead.agents.variable_mapper import mapping_table
from ahead.data import availability, build_dataset, dataset_ready, load_dataset
from ahead.models import HypothesisResult
from ahead.pipeline import Settings, run

st.set_page_config(page_title="AHEAD", page_icon="🔎", layout="centered")
st.markdown(ui.CSS, unsafe_allow_html=True)

EXAMPLES = {
    "Caffeine and lung disease": "Does high caffeine intake increase COPD risk?",
    "Obesity and blood pressure": "Is obesity associated with hypertension among adults?",
    "Exercise and diabetes": "Does physical activity lower the risk of diabetes in older adults?",
    "Short sleep and obesity": "Is short sleep associated with obesity?",
}

# --- Data ----------------------------------------------------------------------
if not dataset_ready():
    components.html(ui.hero(), height=ui.HERO_HEIGHT)
    st.info("First, we need to download the survey data from the CDC (about 25 MB). You only do this once.")
    if st.button("Download the data", type="primary"):
        with st.status("Getting the data ready…", expanded=True) as status:
            build_dataset(progress=st.write)
            status.update(label="The data is ready", state="complete")
        st.rerun()
    st.stop()


@st.cache_data(show_spinner="Loading the survey data…")
def get_data():
    data = load_dataset()
    return data, availability(data)


df, avail = get_data()
components.html(ui.hero(len(df)), height=ui.HERO_HEIGHT)


# --- Charts --------------------------------------------------------------------

def group_chart(r: HypothesisResult):
    """Average or share of the outcome in each group, with the value written on each bar."""
    data = pd.DataFrame(plain.chart_groups(r))
    top = data["value"].max() or 1
    data["main"] = data.index == len(data) - 1 if len(data) == 2 else True
    base = alt.Chart(data).encode(
        y=alt.Y("group:N", sort=None, title=None, axis=alt.Axis(labelLimit=210, labelFontSize=13, ticks=False, domain=False)),
        x=alt.X("value:Q", axis=None, scale=alt.Scale(domain=[0, top * 1.3])),
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("label:N", title="Value"),
                 alt.Tooltip("n:Q", format=",", title="People")])
    bars = base.mark_bar(cornerRadiusEnd=4, size=22).encode(
        color=alt.condition("datum.main", alt.value(ui.ORANGE), alt.value(ui.DIRTY)))
    labels = base.mark_text(align="left", dx=6, fontSize=13, color=ui.WHITE).encode(text="label:N")
    return (bars + labels).properties(height=alt.Step(38)).configure_view(stroke=None)


def compare_chart(r: HypothesisResult):
    """Estimate and likely range, before and after accounting for other factors."""
    s = r.stats
    odds = "Odds" in s.effect_measure
    rows = []
    if s.level_effects:  # several groups, each compared with the first one
        for le in s.level_effects:
            for key, name in (("crude", plain.SIMPLE), ("adjusted", plain.FAIR)):
                if key in le:
                    rows.append({"row": f"{le['level']} · {name.split()[0].lower()}", "kind": name, "estimate": le[key],
                                 "low": le[f"{key}_ci"][0], "high": le[f"{key}_ci"][1]})
    else:
        for name, e in ((plain.SIMPLE, s.crude), (plain.FAIR, s.adjusted)):
            if e:
                rows.append({"row": name, "kind": name, "estimate": e.estimate, "low": e.ci_low, "high": e.ci_high})
    data = pd.DataFrame(rows)
    data["range"] = [f"{a:.3g} to {b:.3g}" for a, b in zip(data["low"], data["high"])]
    same = 1.0 if odds else 0.0
    lo, hi = min(data["low"].min(), same), max(data["high"].max(), same)
    if odds:
        scale = alt.Scale(type="log", domain=[lo / (hi / lo) ** 0.12, hi * (hi / lo) ** 0.12], nice=False)
    else:
        pad = (hi - lo) * 0.12 or 1
        scale = alt.Scale(domain=[lo - pad, hi + pad], nice=False, zero=False)
    base = alt.Chart(data).encode(
        y=alt.Y("row:N", sort=None, title=None, axis=alt.Axis(labelLimit=230, labelFontSize=13, ticks=False, domain=False)),
        color=alt.Color("kind:N", legend=None,
                        scale=alt.Scale(domain=[plain.SIMPLE, plain.FAIR], range=[ui.BEFORE, ui.AFTER])),
        tooltip=[alt.Tooltip("row:N", title="Comparison"), alt.Tooltip("estimate:Q", format=".3g", title="Best estimate"),
                 alt.Tooltip("range:N", title="Likely range")])
    ranges = base.mark_rule(strokeWidth=3).encode(
        x=alt.X("low:Q", scale=scale, title=plain.axis_title(r),
                axis=alt.Axis(grid=False, labels=False, ticks=False, titleFontWeight="normal", titleColor=ui.MUTED)),
        x2="high:Q")
    dots = base.mark_point(filled=True, size=130, opacity=1, stroke=ui.SURFACE, strokeWidth=2).encode(x="estimate:Q")
    mark = pd.DataFrame([{"x": same, "text": "no difference"}])
    line = alt.Chart(mark).mark_rule(strokeDash=[4, 4], color=ui.MUTED).encode(x=alt.X("x:Q", scale=scale))
    text = alt.Chart(mark).mark_text(baseline="bottom", dy=-4, color=ui.MUTED, fontSize=12).encode(
        x=alt.X("x:Q", scale=scale), y=alt.value(0), text="text:N")
    return (line + text + ranges + dots).properties(height=alt.Step(38)).configure_view(stroke=None)


def factor_chart(r: HypothesisResult):
    data = pd.DataFrame([{"factor": plain.cap(plain.noun(k)), "share": v * 100}
                         for k, v in r.stats.confounder_impact.items()]).sort_values("share", ascending=False)
    data["label"] = [f"{v:.0f}%" for v in data["share"]]
    bars = alt.Chart(data).mark_bar(color=ui.DIRTY, cornerRadiusEnd=4, size=14).encode(
        y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=13, labelOverlap=False)),
        x=alt.X("share:Q", title="How much of the first link it explains (%)", axis=alt.Axis(grid=False)),
        tooltip=[alt.Tooltip("factor:N", title="Factor"), alt.Tooltip("label:N", title="Explains")])
    zero = alt.Chart(pd.DataFrame([{"x": 0}])).mark_rule(color=ui.MUTED).encode(x="x:Q")
    return (bars + zero).properties(height=alt.Step(28)).configure_view(stroke=None)


# --- One result ------------------------------------------------------------------

def fmt_p(p):
    return "–" if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"


def render_details(r: HypothesisResult):
    """Everything a researcher needs to check the result, in standard terms."""
    h, s, v = r.hypothesis, r.stats, r.verdict
    st.markdown(f"**Verdict:** {v.label}. {v.reason}")
    st.markdown(f"**Hypothesis {h.id}:** {h.statement}")
    if s:
        rows = [{"Analysis": f"{s.primary_test} (unweighted)", "Estimate": f"statistic {s.primary_statistic:.3g}",
                 "95% CI": "", "p": fmt_p(s.primary_p)}]
        for name, e in (("Crude", s.crude), ("Adjusted", s.adjusted), ("Extra check", s.extra)):
            if e:
                rows.append({"Analysis": f"{name} {s.effect_measure}", "Estimate": f"{e.estimate:.3g}",
                             "95% CI": f"{e.ci_low:.3g} to {e.ci_high:.3g}", "p": fmt_p(e.p_value)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"n = {s.n:,} · exposure scale: {s.exposure_scale} · weights: {s.weight_column} · "
                   f"FDR q = {fmt_p(r.q_value)}")
        if s.confounder_impact:
            st.markdown("**Which other factors matter most?**")
            st.altair_chart(factor_chart(r), use_container_width=True)
            st.caption("Each factor is tested on its own, so the bars do not add up to 100%. A bar to the left of zero "
                       "means the link got stronger, not weaker, once that factor was accounted for.")
    if r.plan:
        st.markdown(f"**Test selection:** {r.plan.rationale}")
    st.markdown("**Variables used**")
    st.dataframe(pd.DataFrame(mapping_table(h, df)).T, width="stretch")
    st.markdown("**Confounders considered**")
    st.dataframe(pd.DataFrame([{"variable": c.variable, "role": c.role.replace("_", " "),
                                "adjusted for": "extra check" if c.extra else "yes" if c.included else "no", "reason": c.reason}
                               for c in r.confounders]), hide_index=True, width="stretch")
    st.markdown(f"**Full interpretation:** {v.explanation}")
    if v.limitations:
        st.markdown("**Limitations**\n" + "\n".join(f"- {x}" for x in v.limitations))
    for w in (s.warnings if s else []):
        st.warning(w)


def render_result(r: HypothesisResult, parent, alpha: float, heading: bool = True):
    if heading:
        st.html(ui.heading(r))
    elif parent:
        st.caption(plain.followup(r, parent))
    tab_answer, tab_details = st.tabs(["Answer", "Technical details"])
    with tab_answer:
        st.markdown(plain.answer(r, alpha))
        if r.stats:
            st.markdown(f"##### {plain.groups_title(r)}")
            st.markdown(plain.seen(r))
            st.altair_chart(group_chart(r), use_container_width=True)
            st.caption(plain.groups_caption(r))
            st.markdown("##### Confounding check: could something else explain it?")
            top = plain.top_factor(r)
            gap = stats.factor_gap(df, r.hypothesis, r.stats, top) if top else None
            st.html(ui.steps(plain.confounding_steps(r, alpha, gap)))
            st.caption(f"The bars in steps 1 and 3 show how strong the link looks. The fair comparison is between people "
                       f"who are alike in {plain.factors(r)}.")
            search = plain.search_note(r)
            if search:
                st.markdown(f"**Searching for hidden factors:** {search}")
            extra = plain.extra_check(r, alpha)
            if extra:
                st.markdown(f"**Extra check:** {extra}")
            st.altair_chart(compare_chart(r), use_container_width=True)
            st.caption(plain.compare_caption(r))
            st.caption(" ".join(plain.notes(r)))
    with tab_details:
        render_details(r)


def pdf_bytes(session) -> bytes:
    """Build the PDF once per run (reruns would otherwise rebuild it on every click)."""
    key = ("pdf", id(session))
    if key not in st.session_state:
        st.session_state[key] = pdf_report.to_pdf(session)
    return st.session_state[key]


# --- Page ------------------------------------------------------------------------

tab_ask, tab_topics, tab_how = st.tabs(["Ask a question", "Topics you can ask about", "How it works"])


def use_example():
    if st.session_state.example:
        st.session_state.question = EXAMPLES[st.session_state.example]


with tab_ask:
    question = st.text_input("Your question", key="question", placeholder="For example: does short sleep raise the risk of obesity?")
    st.pills("Or try an example", list(EXAMPLES), key="example", on_change=use_example)

    with st.expander("Settings (optional)"):
        max_rounds = st.slider("Rounds of follow-up", 1, 5, config.MAX_ROUNDS,
                               help="After each round, AHEAD uses the results to decide what to check next.")
        per_round = st.slider("Ideas to test in each round", 1, 5, config.HYPOTHESES_PER_ROUND)
        alpha = st.select_slider("Chance of a false alarm we accept", [0.001, 0.01, 0.05, 0.1], value=config.ALPHA,
                                 format_func=lambda a: f"{a:.1%}",
                                 help="Lower is stricter. 5% is the usual choice. (Significance level, α)")
        threshold = st.slider("Call a link “weaker” when it shrinks by at least", 10, 60,
                              round(config.ATTENUATION_THRESHOLD * 100), 5, format="%d%%",
                              help="How much the link must shrink in the fair comparison. (Attenuation threshold)") / 100
        weighted = st.toggle("Make results represent the whole US population", value=True,
                             help="Uses the NHANES survey weights. Recommended.")

    b1, b2, _ = st.columns([1.1, 1.4, 2])
    ask = b1.button("Get answer", type="primary", width="stretch")
    explore = b2.button("Explore without a question", width="stretch", help="AHEAD picks its own ideas to test.")

    if ask and not question.strip():
        st.warning("Type a question or pick an example first.")
    elif ask or explore:
        slot = st.empty()
        slot.html(ui.searching("Reading your question…"))

        def on_progress(msg: str):
            text = plain.step_message(msg)
            if text:
                slot.html(ui.searching(text))

        st.session_state["session"] = run(df, "" if explore else question,
                                          Settings(max_rounds, per_round, alpha, threshold, weighted),
                                          progress=on_progress)
        slot.empty()

    session = st.session_state.get("session")
    if session and session.llm_failed:
        st.warning(f"{session.llm_name} could not answer {session.llm_failed} step(s), so built-in rules were used for those. "
                   "If this keeps happening, check your API key and usage limits.")
        st.caption(session.llm_error[:300])
    elif session and session.question and not session.llm_enabled:
        st.caption("No AI is connected, so questions are read by matching keywords. Simple wording works best.")
    if session and not session.results:
        st.warning("We could not answer this with the survey data. Try a question about one of the topics in the "
                   "“Topics you can ask about” tab.")
        st.caption(session.stop_reason)
    elif session:
        results = session.results
        by_id = {r.hypothesis.id: r for r in results}
        used_alpha = session.settings.alpha
        st.divider()
        st.caption(f"Results for: {session.question or 'ideas chosen by AHEAD'}")
        understood = plain.understood(session)
        if understood:
            st.markdown("**How we understood your question:** " + " ".join(understood))
        first, rest = results[0], results[1:]
        render_result(first, None, used_alpha)

        st.markdown("#### Trying to prove ourselves wrong")
        st.markdown("We don’t accept an idea because it looks right. We raise every doubt we can and see if the idea survives.")
        st.html(ui.trial(plain.challenges(first, results, used_alpha)))
        st.caption("The first three checks decide the result. The last two show how far to trust it.")

        if rest:
            st.markdown("#### Each round questions the one before")
            st.html(ui.counts(results))
            for rnd in session.rounds:
                if not rnd.results:
                    continue
                st.html(ui.round_title(rnd.number, plain.round_doubt(rnd.results, by_id) or
                                       ("This is where we started." if rnd.number == 1 else "")))
                for r in rnd.results:
                    icon, name, _ = plain.VERDICT[r.verdict.label]
                    if r is first:
                        st.html(f"{ui.badge(r.verdict.label)} &nbsp;{ui.esc(plain.question(r))} "
                                f'<span style="color:{ui.MUTED}">(full result above)</span>')
                        continue
                    with st.expander(f"{icon} **{name}** · {plain.question(r)}"):
                        render_result(r, by_id.get(r.hypothesis.parent_id), used_alpha, heading=False)
                        if r.stats:
                            st.markdown("##### Trying to prove it wrong")
                            st.html(ui.trial(plain.challenges(r, results, used_alpha)))
        if session.skipped:
            with st.expander("Ideas we could not test"):
                st.markdown("\n".join(f"- {x}" for x in session.skipped))

        st.html(ui.conclusion(plain.conclusion(results, used_alpha)))
        d1, d2, _ = st.columns([1.3, 1.1, 1.6])
        d1.download_button("Download report (PDF)", pdf_bytes(session), file_name="ahead_report.pdf",
                           mime="application/pdf", type="primary", width="stretch")
        with d2.popover("Other formats", width="stretch"):
            st.download_button("Text report (.md)", report.to_markdown(session), file_name="ahead_report.md",
                               mime="text/markdown")
            st.download_button("Raw results (.json)", report.to_json(session), file_name="ahead_results.json",
                               mime="application/json")

with tab_topics:
    st.markdown("Ask about a link between any two of these. For example: *does **sleep** affect **blood pressure**?*")
    st.dataframe(pd.DataFrame([{"Topic": plain.cap(plain.noun(v.name)), "What it measures": v.description,
                                "Adults with data": avail[v.name], "Survey code": v.source}
                               for v in catalog.CATALOG.values()]), hide_index=True, width="stretch", height=560)

with tab_how:
    st.markdown("### What happens to your question")
    st.markdown("""
1. **Suggest ideas.** Your question becomes one or more ideas we can test.
2. **Find the data.** We match each idea to the right survey answers and measurements.
3. **Look for other explanations.** Coffee drinkers may also smoke more, for example. We start with seven common factors, then search
   the data for others that are linked to both things in your question.
4. **Pick a test.** We choose the right statistical test for the type of data.
5. **Compare twice.** First a simple comparison, then a fair one between people who are alike in those other factors.
6. **Give a result.** Fixed rules decide the result, so the same data always gives the same answer.
7. **Follow up.** We use what we learned to choose what to check next.
""")
    st.markdown("### What the results mean")
    for label in (plain.ACCEPTED, plain.WEAKENED, plain.CONFOUNDED, plain.REJECTED):
        st.html(f"{ui.badge(label)} &nbsp;{plain.VERDICT[label][2]} "
                f'<span style="color:{ui.MUTED};font-size:.85rem">In reports: {label}</span>')
    st.markdown("### Where the data comes from")
    st.markdown(f"NHANES is a national health survey run by the CDC. We use the August 2021 to August 2023 survey, "
                f"which covers {len(df):,} people. AHEAD studies only the {int((df['age'] >= 18).sum()):,} adults among them.")
    st.caption(f"Ideas are written by {llm.name()} ({llm.model()})." if llm.available() else
               "Ideas currently come from built-in rules. To use AI for free, add a GEMINI_API_KEY to the .env file.")
    with st.expander("Statistical methods, for researchers"):
        st.markdown("""
**Tests.** Binary vs continuous: Welch t-test. Continuous vs continuous: Pearson. Binary vs binary: chi-square.
Multi-category vs continuous: ANOVA. Continuous vs binary: point-biserial. Effects come from linear or logistic regression.

**Models.** Crude and confounder-adjusted regressions use the **same complete-case sample**, with NHANES sampling weights
(day-1 dietary weights when a dietary variable is involved) and cluster-robust standard errors over the stratum × PSU
clusters. P-values and intervals use a t distribution with PSUs minus strata (usually 15) degrees of freedom. Continuous exposures are standardised (effect per 1 SD).

**Confounders.** The standard set is age, sex, race/ethnicity, income, education, smoking and BMI. Variables measuring the
same construct as the exposure or outcome are removed, and known mediators are not adjusted for. AHEAD then searches the
survey for others: each topic that could come before the exposure is added if it is linked (p < 0.05) to both the exposure
and the outcome, given the standard set, and costs at most 10% of the sample. These two steps decide the verdict and use no AI. Confounders suggested by AI are added in a separate extra check that never changes the verdict.

**Verdicts.**
- **ACCEPTED**: significant before and after adjustment.
- **WEAKENED**: still significant, but the effect shrinks by at least the attenuation threshold.
- **CONFOUNDED**: significant crude, but after adjustment the effect shrinks by at least the threshold and significance is
  lost, or the direction reverses.
- **REJECTED**: not significant crude; or significant in the opposite direction to the hypothesis; or no longer significant
  after adjustment although the effect barely shrank (inconclusive).

**Multiple testing.** Benjamini–Hochberg q-values are calculated across every hypothesis in a run.

**Caveat.** NHANES is cross-sectional, so findings are associations and should be treated as hypothesis-generating.
""")
