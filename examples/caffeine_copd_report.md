# AHEAD Research Report
*AI-powered Hypothesis Exploration and Analysis for Epidemiological Discovery*

- Research question: **Does high caffeine intake increase COPD risk?**
- Generated: 2026-12-23 19:17
- Data: NHANES August 2021 – August 2023 (CDC/NCHS)
- Reasoning engine: rule-based agents (no LLM)
- Settings: α = 0.05, attenuation threshold = 30%, survey-weighted = True, max rounds = 3
- Stopped because: Reached the limit of 3 rounds.

## Summary of findings

| ID | Round | Exposure | Outcome | Population | n | Effect measure | Crude | Adjusted | Adjusted p | q (FDR) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H1 | 1 | high_caffeine | copd | Adults aged 18+ | 4189 | Odds ratio | 1.48 (1.08 to 2.02) | 1.13 (0.794 to 1.6) | 0.478 | 0.478 | CONFOUNDED |
| H2 | 2 | current_smoker | copd | Adults aged 18+ | 5177 | Odds ratio | 3.88 (2.83 to 5.32) | 3.76 (2.6 to 5.44) | <0.001 | <0.001 | ACCEPTED |
| H3 | 3 | current_smoker | copd | Women aged 18+ | 2862 | Odds ratio | 5.71 (3.72 to 8.77) | 4.93 (2.87 to 8.46) | <0.001 | <0.001 | ACCEPTED |
| H4 | 3 | current_smoker | copd | Men aged 18+ | 2315 | Odds ratio | 2.76 (1.75 to 4.36) | 2.68 (1.7 to 4.24) | <0.001 | <0.001 | ACCEPTED |

q (FDR) is the Benjamini–Hochberg adjusted p-value across every hypothesis in this session.

## Round 1

> No API key configured; used rule-based generator.
### H1: High caffeine (≥ 200 mg/day) is associated with higher COPD.

**Verdict: CONFOUNDED** — Significant crude (p=0.018) but not after adjustment (p=0.48) and the effect shrinks by 69%: the confounders explain a notable part of the association.

- Population: Adults aged 18+
- Exposure: `high_caffeine` — High caffeine (≥ 200 mg/day) (DR1TOT_L.DR1TCAFF); 1 = 200 mg/day or more caffeine (about two cups of coffee).
- Outcome: `copd` — COPD (MCQ_L.MCQ160P); 1 = ever told of COPD, emphysema or chronic bronchitis.
- Expected direction: positive; rationale: Derived from the research question.
- Proposed by: rules

**Adjusted for:** age, female, race_ethnicity, income_pir, education, bmi, smoking_status; **not adjusted:** current_smoker (same_construct), fiber_g (not_relevant), regular_drinker (not_relevant), sedentary_min (not_relevant), physically_active (not_relevant), sleep_hours (not_relevant), sodium_mg (not_relevant), energy_kcal (not_relevant), depression (not_relevant), sugar_g (not_relevant)

**Analysis** (n = 4,189; weights: WTDRD1; exposure scale: High caffeine (≥ 200 mg/day): yes vs no)

| | Estimate (95% CI) | p |
|---|---|---|
| Chi-square test (unweighted) | statistic = 9.93 | 0.002 |
| Crude Odds ratio | 1.48 (1.08 to 2.02) | 0.018 |
| Adjusted Odds ratio | 1.13 (0.794 to 1.6) | 0.478 |

Share of the crude effect removed by each confounder alone: smoking_status +67%, income_pir -35%, race_ethnicity +31%, age +30%, education -27%, female -11%, bmi -2%

Outcome by exposure group: No: 5.09% (n=3028); Yes: 7.33% (n=1161)


**Interpretation** (rules): Among 4,189 adults aged 18+, the crude odds ratio for High caffeine (≥ 200 mg/day) on COPD was 1.48 (95% CI 1.08–2.02, p=0.018). After adjusting for age, female, race_ethnicity, income_pir, education, bmi, smoking_status, it was 1.13 (95% CI 0.794–1.6, p=0.48). The confounders that explain away most of the crude effect are Smoking status (67%) and Race/ethnicity (31%) (share of the crude effect removed when each is adjusted for alone). Verdict: CONFOUNDED. Significant crude (p=0.018) but not after adjustment (p=0.48) and the effect shrinks by 69%: the confounders explain a notable part of the association.

**Limitations:**
- Cross-sectional design: exposure and outcome are measured at the same time, so temporality and causation cannot be established.
- Residual confounding by unmeasured factors (diet quality, genetics, healthcare access) is possible.
- Diet is measured by a single 24-hour recall, which captures usual intake poorly.
- Self-reported diagnoses may be under-reported among people with less access to care.

**Refinement:** H1 was confounded mainly by current_smoker, so test current_smoker directly.

## Round 2

### H2: Current smoker is associated with COPD.

**Verdict: ACCEPTED** — Significant before and after adjustment (effect changed by -2%).

- Population: Adults aged 18+
- Exposure: `current_smoker` — Current smoker (SMQ_L.SMQ040); 1 = smokes cigarettes every day or some days.
- Outcome: `copd` — COPD (MCQ_L.MCQ160P); 1 = ever told of COPD, emphysema or chronic bronchitis.
- Expected direction: any; rationale: current_smoker explained most of the confounded association in H1; test it directly.
- Proposed by: rules (follow-up of H1)

**Adjusted for:** age, female, race_ethnicity, income_pir, education, bmi; **not adjusted:** current_smoker (same_construct), regular_drinker (too_many_missing), depression (too_many_missing), physically_active (not_relevant), sedentary_min (not_relevant), sleep_hours (not_relevant)

**Analysis** (n = 5,177; weights: WTMEC2YR; exposure scale: Current smoker: yes vs no)

| | Estimate (95% CI) | p |
|---|---|---|
| Chi-square test (unweighted) | statistic = 130 | <0.001 |
| Crude Odds ratio | 3.88 (2.83 to 5.32) | <0.001 |
| Adjusted Odds ratio | 3.76 (2.6 to 5.44) | <0.001 |

Share of the crude effect removed by each confounder alone: education +20%, age -14%, income_pir +13%, bmi -5%, race_ethnicity +4%, female -4%

Outcome by exposure group: No: 4.25% (n=4377); Yes: 14.7% (n=800)


**Interpretation** (rules): Among 5,177 adults aged 18+, the crude odds ratio for Current smoker on COPD was 3.88 (95% CI 2.83–5.32, p=1.5e-07). After adjusting for age, female, race_ethnicity, income_pir, education, bmi, it was 3.76 (95% CI 2.6–5.44, p=1.5e-06). Verdict: ACCEPTED. Significant before and after adjustment (effect changed by -2%).

**Limitations:**
- Cross-sectional design: exposure and outcome are measured at the same time, so temporality and causation cannot be established.
- Residual confounding by unmeasured factors (diet quality, genetics, healthcare access) is possible.
- Self-reported diagnoses may be under-reported among people with less access to care.
- With thousands of participants, small effects reach significance; judge the effect size, not just the p-value.

**Refinement:** H2 held up, so test it within subgroups.

## Round 3

### H3: Current smoker is associated with COPD among women aged 18+.

**Verdict: ACCEPTED** — Significant before and after adjustment (effect changed by -9%).

- Population: Women aged 18+
- Exposure: `current_smoker` — Current smoker (SMQ_L.SMQ040); 1 = smokes cigarettes every day or some days.
- Outcome: `copd` — COPD (MCQ_L.MCQ160P); 1 = ever told of COPD, emphysema or chronic bronchitis.
- Expected direction: any; rationale: Follow-up of H2 (ACCEPTED): does the association differ by subgroup?
- Proposed by: rules (follow-up of H2)

**Adjusted for:** age, race_ethnicity, income_pir, education, bmi; **not adjusted:** female (not_relevant), current_smoker (same_construct), regular_drinker (too_many_missing), depression (too_many_missing), sedentary_min (not_relevant), physically_active (not_relevant), sleep_hours (not_relevant)

**Analysis** (n = 2,862; weights: WTMEC2YR; exposure scale: Current smoker: yes vs no)

| | Estimate (95% CI) | p |
|---|---|---|
| Chi-square test (unweighted) | statistic = 120 | <0.001 |
| Crude Odds ratio | 5.71 (3.72 to 8.77) | <0.001 |
| Adjusted Odds ratio | 4.93 (2.87 to 8.46) | <0.001 |

Share of the crude effect removed by each confounder alone: education +15%, income_pir +7%, race_ethnicity +5%, age -4%, bmi -1%

Outcome by exposure group: No: 4.5% (n=2495); Yes: 21.2% (n=367)


**Interpretation** (rules): Among 2,862 women aged 18+, the crude odds ratio for Current smoker on COPD was 5.71 (95% CI 3.72–8.77, p=3.2e-07). After adjusting for age, race_ethnicity, income_pir, education, bmi, it was 4.93 (95% CI 2.87–8.46, p=1.5e-05). Verdict: ACCEPTED. Significant before and after adjustment (effect changed by -9%).

**Limitations:**
- Cross-sectional design: exposure and outcome are measured at the same time, so temporality and causation cannot be established.
- Residual confounding by unmeasured factors (diet quality, genetics, healthcare access) is possible.
- Self-reported diagnoses may be under-reported among people with less access to care.
- With thousands of participants, small effects reach significance; judge the effect size, not just the p-value.

### H4: Current smoker is associated with COPD among men aged 18+.

**Verdict: ACCEPTED** — Significant before and after adjustment (effect changed by -3%).

- Population: Men aged 18+
- Exposure: `current_smoker` — Current smoker (SMQ_L.SMQ040); 1 = smokes cigarettes every day or some days.
- Outcome: `copd` — COPD (MCQ_L.MCQ160P); 1 = ever told of COPD, emphysema or chronic bronchitis.
- Expected direction: any; rationale: Follow-up of H2 (ACCEPTED): does the association differ by subgroup?
- Proposed by: rules (follow-up of H2)

**Adjusted for:** age, race_ethnicity, income_pir, education, bmi; **not adjusted:** female (not_relevant), current_smoker (same_construct), regular_drinker (too_many_missing), depression (too_many_missing), sedentary_min (not_relevant), physically_active (not_relevant), sleep_hours (not_relevant)

**Analysis** (n = 2,315; weights: WTMEC2YR; exposure scale: Current smoker: yes vs no)

| | Estimate (95% CI) | p |
|---|---|---|
| Chi-square test (unweighted) | statistic = 28.4 | <0.001 |
| Crude Odds ratio | 2.76 (1.75 to 4.36) | <0.001 |
| Adjusted Odds ratio | 2.68 (1.7 to 4.24) | <0.001 |

Share of the crude effect removed by each confounder alone: age -28%, education +27%, income_pir +22%, bmi -7%, race_ethnicity +4%

Outcome by exposure group: No: 3.97% (n=1882); Yes: 10.3% (n=433)


**Interpretation** (rules): Among 2,315 men aged 18+, the crude odds ratio for Current smoker on COPD was 2.76 (95% CI 1.75–4.36, p=0.00025). After adjusting for age, race_ethnicity, income_pir, education, bmi, it was 2.68 (95% CI 1.7–4.24, p=0.00035). Verdict: ACCEPTED. Significant before and after adjustment (effect changed by -3%).

**Limitations:**
- Cross-sectional design: exposure and outcome are measured at the same time, so temporality and causation cannot be established.
- Residual confounding by unmeasured factors (diet quality, genetics, healthcare access) is possible.
- Self-reported diagnoses may be under-reported among people with less access to care.
- With thousands of participants, small effects reach significance; judge the effect size, not just the p-value.

## Conclusion

**We did not find a reliable direct link between high caffeine intake and COPD.**

- High caffeine intake and COPD looked linked at first, but not after a fair comparison. The main other factor was smoking history.
- Smoking and COPD are linked. This held for adults overall, women and men.

The two seem to go together at least partly because of other factors, and smoking history stands out most. This is called confounding.

Keep in mind: a link does not prove that one thing causes the other. The survey looked at each person once, so it cannot show which came first.

## Methods

Hypotheses are mapped to derived NHANES variables. For each, the Test Selector picks the crude test from the exposure/outcome types (t-test, Pearson, ANOVA, chi-square, point-biserial) and a linear or logistic regression model. Crude and adjusted regressions are fitted on the same complete-case sample with NHANES sampling weights and cluster-robust standard errors over the stratum × PSU design (t reference distribution on PSUs minus strata degrees of freedom). Continuous exposures are standardised (per 1 SD). The verdict compares crude and adjusted results: ACCEPTED (significant before and after), WEAKENED (significant but attenuated beyond the threshold), CONFOUNDED (effect shrinks beyond the threshold and significance is lost, or the direction reverses), REJECTED (no crude association, opposite to the hypothesised direction, or inconclusive after adjustment).

*Findings are associations in cross-sectional data and should be treated as hypothesis-generating.*