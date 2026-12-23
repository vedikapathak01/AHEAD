"""PDF research report (fpdf2 + matplotlib).

Uses the DejaVu fonts bundled with matplotlib so symbols like ≥, →, ✓ and ⚠ render.
"""
import io
import os
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fpdf import FPDF  # noqa: E402
from fpdf.fonts import FontFace  # noqa: E402

from . import catalog, plain  # noqa: E402
from .models import ACCEPTED, CONFOUNDED, REJECTED, UNTESTABLE, WEAKENED, HypothesisResult  # noqa: E402
from .pipeline import Session  # noqa: E402
from .report import summary_rows  # noqa: E402

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
INK = (24, 24, 32)
MUTED = (100, 100, 115)
RULE = (225, 225, 232)
VIOLET = (110, 84, 230)
CRUDE, ADJUSTED = "#2a78d6", "#eb6834"  # light-mode categorical slots 1-2
VERDICT = {  # colour, icon, short meaning
    ACCEPTED: ((12, 140, 12), "✓", "Significant before and after adjustment"),
    WEAKENED: ((196, 132, 0), "◐", "Significant, but notably attenuated by adjustment"),
    CONFOUNDED: ((208, 59, 59), "⚠", "Shrinks notably and is no longer significant after adjustment"),
    REJECTED: ((110, 110, 118), "✕", "Not significant, opposite direction, or inconclusive"),
    UNTESTABLE: ((110, 110, 118), "–", "Could not be analysed"),
}


def _p(p) -> str:
    if p is None:
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _eff(e) -> str:
    return f"{e.estimate:.3g} ({e.ci_low:.3g} to {e.ci_high:.3g})" if e else "–"


class _PDF(FPDF):
    def __init__(self, question: str):
        super().__init__(format="A4")
        self.question = question
        self.add_font("dejavu", "", os.path.join(FONT_DIR, "DejaVuSans.ttf"))
        self.add_font("dejavu", "B", os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"))
        self.add_font("dejavu", "I", os.path.join(FONT_DIR, "DejaVuSans-Oblique.ttf"))
        self.add_font("mono", "", os.path.join(FONT_DIR, "DejaVuSansMono.ttf"))
        self.set_auto_page_break(True, margin=18)
        self.set_margins(16, 16, 16)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("dejavu", "B", 8)
        self.set_text_color(*VIOLET)
        self.cell(0, 5, "AHEAD", new_x="LMARGIN", new_y="TOP")
        self.set_font("dejavu", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, self.question[:90], align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*RULE)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(5)

    def footer(self):
        self.set_y(-12)
        self.set_font("dejavu", "", 7.5)
        self.set_text_color(*MUTED)
        self.cell(0, 5, "AI-powered Hypothesis Exploration and Analysis for Epidemiological Discovery · NHANES 2021–2023",
                  new_x="LMARGIN", new_y="TOP")
        self.cell(0, 5, f"{self.page_no()} / {{nb}}", align="R")

    # helpers -----------------------------------------------------------
    def h2(self, text: str):
        self.ln(3)
        self.set_font("dejavu", "B", 14)
        self.set_text_color(*INK)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*VIOLET)
        self.set_line_width(0.6)
        self.line(self.l_margin, self.get_y(), self.l_margin + 18, self.get_y())
        self.set_line_width(0.2)
        self.ln(3)

    def para(self, text: str, size: float = 9.5, style: str = "", color=INK, h: float = 4.8):
        self.set_font("dejavu", style, size)
        self.set_text_color(*color)
        self.multi_cell(0, h, text, align="L", new_x="LMARGIN", new_y="NEXT")

    def kv(self, key: str, value: str):
        self.set_font("dejavu", "B", 9)
        self.set_text_color(*MUTED)
        self.cell(34, 5, key)
        self.set_font("dejavu", "", 9)
        self.set_text_color(*INK)
        self.multi_cell(0, 5, value, align="L", new_x="LMARGIN", new_y="NEXT")

    def pill(self, label: str, x: float = None, y: float = None):
        color, icon, _ = VERDICT[label]
        text = f"{icon} {label}"
        self.set_font("dejavu", "B", 8.5)
        w = self.get_string_width(text) + 6
        if x is not None:
            self.set_xy(x, y)
        self.set_fill_color(*color)
        self.set_text_color(255, 255, 255)
        self.cell(w, 6, text, align="C", fill=True)
        self.set_text_color(*INK)


def _forest_png(r: HypothesisResult) -> bytes:
    s = r.stats
    odds = "Odds" in s.effect_measure
    rows = [("Crude", s.crude, CRUDE)] + ([("Adjusted", s.adjusted, ADJUSTED)] if s.adjusted else [])
    fig, ax = plt.subplots(figsize=(6.4, 0.55 + 0.42 * len(rows)), dpi=200)
    for i, (name, e, color) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([e.ci_low, e.ci_high], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter([e.estimate], [y], s=60, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{e.estimate:.3g}", (e.estimate, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color="#202028")
    null = 1.0 if odds else 0.0
    ax.axvline(null, color="#9a9aa5", lw=1, ls=(0, (3, 3)))
    if odds:
        ax.set_xscale("log")
        lo = min(null, *[e.ci_low for _, e, _ in rows]) / 1.15
        hi = max(null, *[e.ci_high for _, e, _ in rows]) * 1.15
        ax.set_xlim(lo, hi)
        ticks = [t for t in [0.1, 0.2, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 5, 8, 10, 20] if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _, _ in reversed(rows)], fontsize=8.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis="x", labelsize=8, colors="#55555f")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8d0")
    ax.set_xlabel(f"{s.effect_measure} (95% CI)", fontsize=8, color="#55555f")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _hypothesis(pdf: _PDF, r: HypothesisResult):
    h, s, v = r.hypothesis, r.stats, r.verdict
    ev, ov = catalog.CATALOG[h.exposure], catalog.CATALOG[h.outcome]
    if pdf.get_y() > pdf.h - 90:
        pdf.add_page()
    pdf.ln(2)
    color = VERDICT[v.label][0]
    top = pdf.get_y()
    pdf.set_fill_color(*color)
    pdf.rect(pdf.l_margin - 4, top, 1.4, 16, style="F")
    pdf.set_font("mono", "", 8)
    pdf.set_text_color(*MUTED)
    lineage = f" · follow-up of {h.parent_id}" if h.parent_id else ""
    pdf.cell(0, 4.5, f"{h.id} · ROUND {h.round} · PROPOSED BY {h.origin.upper()}{lineage}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("dejavu", "B", 12.5)
    pdf.set_text_color(*INK)
    pdf.multi_cell(pdf.epw - 42, 6, f"{ev.label} → {ov.label}", align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.pill(v.label, x=pdf.w - pdf.r_margin - 36, y=top + 3)
    pdf.set_xy(pdf.l_margin, max(pdf.get_y(), top + 11))
    pdf.para(f"{h.statement}  ·  {h.population.description}", size=9, color=MUTED)
    pdf.ln(1)
    pdf.para(f"Verdict: {v.reason}", size=9.5, style="B")
    pdf.ln(1.5)

    pdf.kv("Exposure", f"{h.exposure}: {ev.description} [{ev.source}]")
    pdf.kv("Outcome", f"{h.outcome}: {ov.description} [{ov.source}]")
    adj = [c.variable for c in r.confounders if c.included and not c.extra]
    excl = [f"{c.variable} ({c.role.replace('_', ' ')})" for c in r.confounders if not c.included]
    pdf.kv("Adjusted for", ", ".join(adj) or "none")
    if excl:
        pdf.kv("Not adjusted", ", ".join(excl))
    if r.plan:
        pdf.kv("Test", f"{r.plan.primary_test} + {r.plan.model} regression")
    if not s:
        pdf.para(v.explanation, size=9)
        return
    pdf.kv("Sample", f"n = {s.n:,}; weights: {s.weight_column}; exposure scale: {s.exposure_scale}")
    pdf.ln(2)

    pdf.set_font("dejavu", "", 8.5)
    pdf.set_draw_color(*RULE)
    pdf.set_fill_color(255, 255, 255)
    head = FontFace(emphasis="BOLD", color=MUTED, fill_color=(244, 244, 248))
    with pdf.table(col_widths=(52, 70, 22), text_align=("LEFT", "LEFT", "RIGHT"), headings_style=head,
                   line_height=5.2, borders_layout="HORIZONTAL_LINES", width=150) as t:
        t.row(["Analysis", "Estimate (95% CI)", "p"])
        t.row([f"{s.primary_test} (unweighted)", f"statistic = {s.primary_statistic:.3g}", _p(s.primary_p)])
        t.row([f"Crude {s.effect_measure}", _eff(s.crude), _p(s.crude.p_value)])
        if s.adjusted:
            t.row([f"Adjusted {s.effect_measure}", _eff(s.adjusted), _p(s.adjusted.p_value)])
        if s.extra:
            t.row([f"Extra check (+ {', '.join(s.extra_covariates)})", _eff(s.extra), _p(s.extra.p_value)])
        t.row(["FDR q-value (whole run)", "", _p(r.q_value)])
    pdf.ln(2)
    if pdf.get_y() > pdf.h - 55:
        pdf.add_page()
    pdf.image(io.BytesIO(_forest_png(r)), w=128, x=pdf.l_margin)
    pdf.ln(1)

    if s.confounder_impact:
        imp = ", ".join(f"{catalog.CATALOG[k].label} {val:+.0%}"
                        for k, val in sorted(s.confounder_impact.items(), key=lambda kv: -kv[1]))
        pdf.para(f"Share of the crude effect removed by each confounder alone: {imp}", size=8.5, color=MUTED)
    unit = "%" if ov.kind == "binary" else f" {ov.unit}"
    groups = "; ".join(f"{d['group']}: {d['value']:.3g}{unit} (n={d['n']})" for d in s.descriptives)
    pdf.para(f"{ov.label} by exposure group: {groups}", size=8.5, color=MUTED)
    pdf.ln(1.5)
    pdf.para(f"Interpretation ({v.explained_by})", size=9.5, style="B")
    pdf.para(v.explanation, size=9)
    pdf.ln(1)
    pdf.para("Limitations", size=9.5, style="B")
    for lim in v.limitations:
        pdf.para(f"•  {lim}", size=8.8, color=(60, 60, 70))
    for w in s.warnings:
        pdf.para(f"⚠  {w}", size=8.5, color=(160, 60, 30))
    pdf.ln(3)
    pdf.set_draw_color(*RULE)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())


def to_pdf(session: Session) -> bytes:
    pdf = _PDF(session.question or "Autonomous exploration")
    pdf.alias_nb_pages()
    pdf.add_page()

    # cover band
    pdf.set_fill_color(18, 16, 32)
    pdf.rect(0, 0, pdf.w, 62, style="F")
    pdf.set_fill_color(*VIOLET)
    pdf.rect(0, 62, pdf.w, 1.6, style="F")
    pdf.set_xy(16, 14)
    pdf.set_font("mono", "", 8)
    pdf.set_text_color(46, 230, 255)
    pdf.cell(0, 5, "NHANES 2021–2023 · MULTI-AGENT HYPOTHESIS LAB · RESEARCH REPORT", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("dejavu", "B", 34)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 16, "AHEAD", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("dejavu", "", 10)
    pdf.set_text_color(200, 198, 220)
    pdf.cell(0, 6, "AI-powered Hypothesis Exploration and Analysis for Epidemiological Discovery",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(72)

    pdf.set_font("dejavu", "B", 8)
    pdf.set_text_color(*MUTED)
    pdf.cell(0, 5, "RESEARCH QUESTION", new_x="LMARGIN", new_y="NEXT")
    pdf.para(session.question or "Autonomous exploration (no question given)", size=15, style="B", h=7.5)
    pdf.ln(3)
    st = session.settings
    pdf.kv("Generated", session.started)
    pdf.kv("Data", "NHANES August 2021 – August 2023 (CDC/NCHS), adults 18+")
    pdf.kv("Reasoning", f"{session.llm_name} ({session.model})" if session.llm_enabled else "Rule-based agents (no LLM)")
    pdf.kv("Settings", f"α = {st.alpha} · attenuation threshold {st.attenuation_threshold:.0%} · "
                       f"survey-weighted: {'yes' if st.survey_weighted else 'no'} · max rounds {st.max_rounds}")
    pdf.kv("Stopped", session.stop_reason)

    results = session.results
    if not results:
        pdf.h2("No hypotheses tested")
        pdf.para(session.stop_reason)
        return bytes(pdf.output())

    # verdict tiles
    pdf.h2("Verdict summary")
    counts = {label: sum(r.verdict.label == label for r in results) for label in (ACCEPTED, WEAKENED, CONFOUNDED, REJECTED)}
    gap, tile_w, y = 3.5, (pdf.epw - 3 * 3.5) / 4, pdf.get_y()
    for i, (label, n) in enumerate(counts.items()):
        color, icon, meaning = VERDICT[label]
        x = pdf.l_margin + i * (tile_w + gap)
        pdf.set_fill_color(248, 248, 251)
        pdf.set_draw_color(*RULE)
        pdf.rect(x, y, tile_w, 30, style="DF")
        pdf.set_fill_color(*color)
        pdf.rect(x, y, tile_w, 1.6, style="F")
        pdf.set_xy(x + 3, y + 3.5)
        pdf.set_font("dejavu", "B", 7.5)
        pdf.set_text_color(*color)
        pdf.cell(tile_w - 6, 4, f"{icon} {label}")
        pdf.set_xy(x + 3, y + 8)
        pdf.set_font("dejavu", "B", 20)
        pdf.set_text_color(*INK)
        pdf.cell(tile_w - 6, 9, str(n))
        pdf.set_xy(x + 3, y + 18)
        pdf.set_font("dejavu", "", 6.8)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(tile_w - 6, 3.2, meaning, align="L")
    pdf.set_y(y + 34)

    traps = [r for r in results if r.verdict.label == CONFOUNDED and r.stats and r.stats.adjusted]
    if traps:
        r = traps[0]
        s = r.stats
        culprit = max(s.confounder_impact, key=s.confounder_impact.get) if s.confounder_impact else None
        pdf.set_fill_color(253, 238, 238)
        pdf.set_draw_color(208, 59, 59)
        y0 = pdf.get_y()
        text = (f"{catalog.CATALOG[r.hypothesis.exposure].label} → {catalog.CATALOG[r.hypothesis.outcome].label} looked "
                f"real (crude {s.effect_measure.lower()} {s.crude.estimate:.3g}, p = {s.crude.p_value:.2g}) but fell to "
                f"{s.adjusted.estimate:.3g} (p = {s.adjusted.p_value:.2g}) after adjustment"
                + (f"; the biggest culprit was {catalog.CATALOG[culprit].label.lower()}." if culprit else "."))
        pdf.set_x(pdf.l_margin + 4)
        pdf.set_font("dejavu", "B", 9)
        pdf.set_text_color(176, 40, 40)
        pdf.cell(0, 6, f"⚠ CONFOUNDING TRAP CAUGHT · {r.hypothesis.id}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin + 4)
        pdf.set_font("dejavu", "", 9)
        pdf.set_text_color(*INK)
        pdf.multi_cell(pdf.epw - 8, 4.8, text, align="L", new_x="LMARGIN", new_y="NEXT")
        y1 = pdf.get_y() + 2
        pdf.rect(pdf.l_margin, y0 - 1.5, pdf.epw, y1 - y0 + 1.5, style="D")
        pdf.set_y(y1 + 2)

    pdf.h2("All findings")
    pdf.set_font("dejavu", "", 7.4)
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(*RULE)
    head = FontFace(emphasis="BOLD", color=MUTED, fill_color=(244, 244, 248))
    rows: List[dict] = summary_rows(session)
    with pdf.table(col_widths=(7, 25, 17, 23, 10, 29, 29, 12, 25), headings_style=head, line_height=4.4,
                   borders_layout="HORIZONTAL_LINES", text_align="LEFT") as t:
        t.row(["ID", "Exposure", "Outcome", "Population", "n", "Crude", "Adjusted", "q", "Verdict"])
        for row in rows:
            cells = t.row()
            for key in ("ID", "Exposure", "Outcome", "Population", "n", "Crude", "Adjusted", "q (FDR)"):
                cells.cell("" if row[key] is None else str(row[key]))
            color = VERDICT[row["Verdict"]][0]
            cells.cell(row["Verdict"], style=FontFace(emphasis="BOLD", color=color))
    pdf.para("Effects are odds ratios for binary outcomes and mean differences / β for continuous outcomes. "
             "q = Benjamini–Hochberg FDR across all hypotheses in this run.", size=7.5, color=MUTED, h=4)

    for rnd in session.rounds:
        pdf.add_page()
        pdf.h2(f"Round {rnd.number}")
        for note in rnd.notes:
            if note:
                pdf.para(note, size=8.5, style="I", color=MUTED)
        for r in rnd.results:
            _hypothesis(pdf, r)
        if rnd.refinement:
            pdf.ln(1)
            pdf.para(f"Refinement agent: {rnd.refinement}", size=9, style="I", color=VIOLET)

    if session.skipped:
        pdf.h2("Hypotheses that could not be tested")
        for s_ in session.skipped:
            pdf.para(f"•  {s_}", size=9)

    pdf.add_page()
    c = plain.conclusion(results, session.settings.alpha)
    pdf.h2("Conclusion")
    pdf.para(c["headline"], size=12, style="B", h=6)
    pdf.ln(1.5)
    for point in c["points"]:
        pdf.para(f"•  {point}")
    pdf.ln(1.5)
    pdf.para(c["meaning"])
    pdf.ln(1.5)
    pdf.para(c["caution"], size=9, color=MUTED)
    pdf.ln(3)
    pdf.h2("Methods")
    pdf.para(
        "Each hypothesis is mapped to derived NHANES 2021–2023 variables. The Test Selector picks the crude test "
        "from the exposure and outcome types (Welch t-test, Pearson, ANOVA, chi-square or point-biserial) and a "
        "linear or logistic regression. Crude and confounder-adjusted regressions are fitted on the same complete-case "
        "sample with NHANES sampling weights (day-1 dietary weights when a dietary variable is involved) and "
        "cluster-robust standard errors over the 15 strata × 30 PSUs, with a t reference distribution on the survey design degrees of freedom (PSUs minus strata). Continuous "
        "exposures are standardised (effect per 1 SD).")
    pdf.ln(2)
    pdf.para(
        "Confounders start from a standard set (age, sex, race/ethnicity, income, education, smoking, BMI). The survey is "
        "then searched for further factors linked to both the exposure and the outcome. Variables "
        "measuring the same construct as the exposure or outcome are removed, and mediators and colliders are not "
        "adjusted for. Confounder impact is the share of the crude effect removed when each confounder is added alone.")
    pdf.ln(2)
    for label in (ACCEPTED, WEAKENED, CONFOUNDED, REJECTED):
        pdf.pill(label)
        pdf.set_font("dejavu", "", 9)
        pdf.set_text_color(*INK)
        pdf.cell(0, 6, "   " + VERDICT[label][2], new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)
    pdf.ln(2)
    pdf.para("NHANES is cross-sectional: every finding is an association, not a causal effect, and should be "
             "treated as hypothesis-generating.", size=9, style="I", color=MUTED)
    return bytes(pdf.output())
