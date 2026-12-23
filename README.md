# AHEAD

**AI-powered Hypothesis Exploration and Analysis for Epidemiological Discovery**

AHEAD turns a research question into testable hypotheses, maps them to NHANES 2021–2023 variables,
picks the right statistical test, adjusts for confounders, and judges every hypothesis. It then
refines the hypotheses over several rounds.

**Why it matters.** Many links in health data look real but are caused by a hidden third factor (a confounder).
Most tools report whether two things are linked. AHEAD also asks whether that link can be trusted.

## What it does

- Reads a question in everyday words, shows how it understood it, and says so when a topic is not in the data.
- Compares groups twice: a simple comparison, then a fair one between people who are otherwise alike.
- Searches the survey for confounders that fit the question, without needing AI.
- Tries to prove each idea wrong with five checks: chance, direction, other explanations, luck from testing many
  ideas, and whether it holds in other groups.
- Uses each round's results to choose what to test next, then ends with a plain-English conclusion.
- Exports a PDF, Markdown or JSON report.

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
pytest                              # 81 tests
```

**AI (optional).** Copy `.env.example` to `.env` and set one key. `GEMINI_API_KEY` uses Google Gemini's free
tier; `ANTHROPIC_API_KEY` uses Claude (paid) and takes priority. The AI then helps read questions, propose hypotheses
and choose confounders. Without a key, or if a call fails, the agents use deterministic rules. Verdicts are always rule-based.

## Pipeline

| # | Agent | File | How it works |
|---|---|---|---|
| 1 | Research input | `app.py`, `run_ahead.py` | A question, or empty for autonomous exploration |
| 2 | Hypothesis Generator | `ahead/agents/hypothesis_generator.py` | Gemini or Claude proposes hypotheses grounded in the variable catalog. A clearly worded question is always tested the same way first. Without AI: whole-word keyword reading plus a seed library of known associations |
| 3 | NHANES Variable Mapper | `ahead/agents/variable_mapper.py` | Resolves concepts to catalog variables (exact name, then keywords, then AI) and checks the sample size |
| 4 | Confounder Detector | `ahead/agents/confounder_detector.py` | (1) A standard set (age, sex, race, income, education, smoking, BMI) minus same-construct variables and known mediators. (2) A search of the survey for topics linked to both the exposure and the outcome, respecting causal order. These decide the verdict. (3) AI suggestions go into a separate extra check |
| 5 | Statistical Test Selector | `ahead/agents/test_selector.py` | Deterministic lookup table: variable types → test + regression model |
| 6 | Analysis Executor | `ahead/stats.py` | Crude test plus crude and adjusted regressions on the same sample, with survey weights and cluster-robust SEs |
| 7 | Evidence Evaluator | `ahead/agents/evidence_evaluator.py` | Rule-based verdict (reproducible). With a Claude key, Claude also writes the technical interpretation |
| 8 | Hypothesis Refinement | `ahead/agents/refiner.py` | Proposes follow-ups: subgroups for findings that held up, and the main confounder of a confounded result. If the AI stops early or repeats itself, these standard follow-ups are used |
| – | Orchestrator / Loop Controller | `ahead/pipeline.py` | Runs the rounds, removes duplicates, enforces the round limit, applies FDR correction |
| – | Data layer | `ahead/data.py`, `ahead/catalog.py` | Downloads, merges and derives 39 analysis variables |
| – | Web app wording | `ahead/plain.py`, `ahead/ui.py` | Turns results into plain-English questions, answers and chart captions. Never changes a verdict |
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
- **CONFOUNDED**: significant crude, but after adjustment the effect shrinks by ≥ 30% and significance is lost, or the direction reverses.
- **REJECTED**: not significant crude; significant in the opposite direction; or no longer significant after adjustment although the effect barely shrank (inconclusive).

The shrinkage is measured on the model scale (log odds for yes/no outcomes). The 30% threshold and the 5%
significance level are our defaults and can be changed in the app. A yes/no outcome needs at least 20 people both
with and without it; otherwise no verdict is given.

## Example: the confounding trap on real data

`python run_ahead.py "Does high caffeine intake increase COPD risk?"` (full PDF report in [examples/caffeine_copd_report.pdf](examples/caffeine_copd_report.pdf)):

| ID | Hypothesis | Crude OR | Adjusted OR | Verdict |
|---|---|---|---|---|
| H1 | High caffeine → COPD | 1.48 (1.08–2.02), p = 0.018 | 1.13 (0.79–1.60), p = 0.48 | CONFOUNDED |
| H2 | Current smoking → COPD | 3.88 (2.83–5.32) | 3.76 (2.60–5.44) | ACCEPTED |
| H3 | Smoking → COPD, women | 5.71 (3.72–8.77) | 4.93 (2.87–8.46) | ACCEPTED |
| H4 | Smoking → COPD, men | 2.76 (1.75–4.36) | 2.68 (1.70–4.24) | ACCEPTED |

High caffeine users report more COPD, but they also smoke more. Smoking history, which AHEAD finds in the
data by itself, is the single confounder that explains away the most of the crude effect (67%), so the refiner tests smoking directly in round 2.
A p-value-only system would have accepted H1.

## How often does confounding mislead?

We ran AHEAD's analysis on all 348 pairs of its lifestyle, body, income and mental health measures with its health
outcomes (adults 18+, default settings, no AI):

| Result | Links |
|---|---|
| Looked real at first (p < 0.05) | 189 |
| Explained by other factors (CONFOUNDED) | 51 (27%) |
| Notably weaker after adjustment (WEAKENED) | 24 (13%) |

Many of these measures overlap, so the links are not independent. "Confounded" means a link was no longer clear
after adjustment, not that it was proven false.

## Statistical notes

- **Data:** NHANES August 2021 – August 2023. Analyses are restricted to adults aged 18+.
- **Weights:** MEC exam weights (`WTMEC2YR`), or day-1 dietary weights (`WTDRD1`) when a dietary variable is involved.
- **Variance:** cluster-robust (sandwich) standard errors over the 30 stratum × PSU clusters, with a t
  reference distribution on PSUs − strata (usually 15) degrees of freedom. This approximates NHANES's Taylor-linearised design-based variance.
- **Same sample:** crude and adjusted models use the same complete cases, so a change in the estimate
  reflects confounding rather than a change of sample.
- **Confounder impact:** the share of the crude effect removed when each confounder is added on its own.
- **Multiple testing:** Benjamini–Hochberg q-values across every hypothesis in a run.
- **Variable definitions:** hypertension = mean BP ≥ 130/80 (ACC/AHA 2017) or diagnosed; diabetes =
  diagnosed or HbA1c ≥ 6.5%; see the *Topics you can ask about* tab or `ahead/catalog.py` for all 39.

## Limitations

- NHANES is cross-sectional, so every finding is an association, not a causal effect.
- The confounder search covers 11 extra topics and relies on a causal order we set by hand (`CAUSAL_ORDER` in
  `ahead/catalog.py`). It cannot find anything the survey did not measure.
- Adjusted analyses use complete cases. Education is recorded from age 20, so 18-19 year olds usually drop out, and
  results may not represent people with missing answers.
- Differences between subgroups are described, not formally tested.
- Results are not compared with published studies.

## Project layout

```
app.py                 web app (Streamlit)
run_ahead.py           command line
ahead/
  config.py            settings and thresholds
  catalog.py           39 variables, causal order, keyword matching
  data.py              NHANES download and variable derivation
  models.py            shared data structures
  llm.py               Gemini and Claude, with fallback to rules
  stats.py             tests, regressions, confounder screening
  pipeline.py          runs the rounds
  plain.py  ui.py      plain-English wording and visual design
  report.py  pdf_report.py
  agents/              hypothesis_generator, variable_mapper, confounder_detector,
                       test_selector, evidence_evaluator, refiner
tests/  examples/
```

Never commit `.env`: it holds your API key and is ignored by Git.
