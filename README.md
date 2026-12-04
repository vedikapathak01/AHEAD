# AHEAD

**AI-powered Hypothesis Exploration and Analysis for Epidemiological Discovery**

AHEAD turns a research question into testable hypotheses, maps them to NHANES 2021–2023 variables,
picks the right statistical test, adjusts for confounders, and judges every hypothesis. It then
refines the hypotheses over several rounds.

BE Major Project, Department of Computer Engineering, Ramrao Adik Institute of Technology.
Team: Veer Singh Saini, Vedika Pathak, Pranav Deshmukh. Guide: Ms. Smitha Raveendran.

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m ahead.data                # downloads 16 NHANES modules (~25 MB) and builds the dataset
streamlit run app.py                # web app
python run_ahead.py "Is obesity associated with hypertension among adults?"   # command line
python run_ahead.py --rounds 3      # autonomous exploration (no question)
pytest                              # 23 tests
```

**Claude (optional).** Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`. The generator,
mapper, confounder detector, evaluator and refiner then use Claude (`claude-opus-5-5`). Without a key
every agent falls back to deterministic rules, so the whole system still runs end to end.

## Pipeline

| # | Agent | File | How it works |
|---|---|---|---|
| 1 | Research input | `app.py`, `run_ahead.py` | A question, or empty for autonomous exploration |
| 2 | Hypothesis Generator | `ahead/agents/hypothesis_generator.py` | Claude proposes structured hypotheses grounded in the variable catalog. Fallback: keyword parsing plus a seed library of known associations |
| 3 | NHANES Variable Mapper | `ahead/agents/variable_mapper.py` | Resolves concepts to catalog variables (exact name, then keywords, then Claude) and checks the sample size |
| 4 | Confounder Detector | `ahead/agents/confounder_detector.py` | Starts from a standard set (age, sex, race, income, education, smoking, BMI). Removes same-construct variables. Claude labels mediators and colliders so they are not adjusted for |
| 5 | Statistical Test Selector | `ahead/agents/test_selector.py` | Deterministic lookup table: variable types → test + regression model |
| 6 | Analysis Executor | `ahead/stats.py` | Crude test plus crude and adjusted regressions on the same sample, with survey weights and cluster-robust SEs |
| 7 | Evidence Evaluator | `ahead/agents/evidence_evaluator.py` | Rule-based verdict (reproducible). Claude writes the explanation |
| 8 | Hypothesis Refinement | `ahead/agents/refiner.py` | Proposes follow-ups: subgroups for findings that held up, and the main confounder of a confounded result |
| – | Orchestrator / Loop Controller | `ahead/pipeline.py` | Runs the rounds, removes duplicates, enforces the round limit, applies FDR correction |
| – | Data layer | `ahead/data.py`, `ahead/catalog.py` | Downloads, merges and derives 39 analysis variables |
| – | Report | `ahead/report.py`, `ahead/pdf_report.py` | PDF report with charts, plus Markdown and JSON export |

### Test selection

| Exposure × Outcome | Crude test | Model | Effect |
|---|---|---|---|
| Binary × Continuous | Welch t-test | Linear | Mean difference |
| Continuous × Continuous | Pearson correlation | Linear | β per 1 SD |
| Categorical × Continuous | One-way ANOVA | Linear | Mean difference vs reference |
| Binary × Binary | Chi-square | Logistic | Odds ratio |
| Categorical × Binary | Chi-square | Logistic | OR vs reference |
| Continuous × Binary | Point-biserial | Logistic | OR per 1 SD |

### Verdicts

- **ACCEPTED**: significant before and after adjustment.
- **WEAKENED**: still significant, but the effect shrinks by ≥ 30% (adjustable).
- **CONFOUNDED**: significant crude, but significance is lost (or the direction reverses) after adjustment.
- **REJECTED**: not significant crude, or significant in the opposite direction to the hypothesis.

## Example: the confounding trap on real data

`python run_ahead.py "Does high caffeine intake increase COPD risk?"` (full PDF report in [examples/caffeine_copd_report.pdf](examples/caffeine_copd_report.pdf)):

| ID | Hypothesis | Crude OR | Adjusted OR | Verdict |
|---|---|---|---|---|
| H1 | High caffeine → COPD | 1.48 (1.09–1.99), p = 0.013 | 1.18 (0.84–1.66), p = 0.32 | CONFOUNDED |
| H2 | Current smoking → COPD | 3.88 (2.87–5.25) | 3.76 (2.64–5.36) | ACCEPTED |
| H3 | Smoking → COPD, women | 5.71 | 4.93 | ACCEPTED |
| H4 | Smoking → COPD, men | 2.76 | 2.68 | ACCEPTED |

Heavy coffee drinkers report more COPD, but they also smoke more. Smoking is the single confounder
that explains away the most of the crude effect (32%), so the refiner tests smoking directly in round 2.
A p-value-only system would have accepted H1.

## Statistical notes

- **Data:** NHANES August 2021 – August 2023. Analyses are restricted to adults aged 18+.
- **Weights:** MEC exam weights (`WTMEC2YR`), or day-1 dietary weights (`WTDRD1`) when a dietary variable is involved.
- **Variance:** cluster-robust (sandwich) standard errors over the 30 stratum × PSU clusters, with a t
  reference distribution. This approximates NHANES's Taylor-linearised design-based variance.
- **Same sample:** crude and adjusted models use the same complete cases, so a change in the estimate
  reflects confounding rather than a change of sample.
- **Confounder impact:** the share of the crude effect removed when each confounder is added on its own.
- **Multiple testing:** Benjamini–Hochberg q-values across every hypothesis in a run.
- **Variable definitions:** hypertension = mean BP ≥ 130/80 (ACC/AHA 2017) or diagnosed; diabetes =
  diagnosed or HbA1c ≥ 6.5%; see the *Variable catalog* tab or `ahead/catalog.py` for all 39.
- **Limitation:** NHANES is cross-sectional, so every finding is an association, not a causal effect.

## Project layout

```
ahead/
  config.py  catalog.py  data.py  models.py  llm.py  stats.py  pipeline.py  report.py
  agents/    hypothesis_generator.py  variable_mapper.py  confounder_detector.py
             test_selector.py  evidence_evaluator.py  refiner.py
app.py  run_ahead.py  tests/  examples/
```
