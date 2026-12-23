"""Agent 6 - Analysis Executor.

Runs every hypothesis twice on the same complete-case sample:

* crude: the Test Selector's primary test plus an unadjusted regression
* adjusted: the same regression with the confounder set added

With survey weighting on, regressions use NHANES sampling weights (MEC exam
weights, or day-1 dietary weights when a dietary variable is involved) and
cluster-robust standard errors over the stratum x PSU design, a sandwich
approximation of NHANES's Taylor-linearised variance.
"""
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

from . import catalog
from .agents.variable_mapper import population_frame
from .catalog import BINARY, CATEGORICAL, CONTINUOUS
from .config import MIN_EVENTS, MIN_SAMPLE_SIZE
from .models import Effect, Hypothesis, StatsResult, TestPlan


class AnalysisError(Exception):
    pass


def _weighted_mean(y: pd.Series, w: Optional[pd.Series]) -> float:
    if w is None:
        return float(y.mean())
    return float(np.average(y, weights=w))


def _design(d: pd.DataFrame, exposure_cols: pd.DataFrame, covariates: List[str]) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Build a design matrix; returns it with a map covariate -> its columns."""
    parts = [exposure_cols]
    groups: Dict[str, List[str]] = {}
    for c in covariates:
        if catalog.CATALOG[c].kind == CATEGORICAL:
            col = d[c].cat.remove_unused_categories()
            dummies = pd.get_dummies(col, prefix=c, drop_first=True, dtype=float)
            parts.append(dummies)
            groups[c] = list(dummies.columns)
        else:
            parts.append(d[[c]].astype(float))
            groups[c] = [c]
    X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
    return X, groups


def _fit(y, X, model: str, weights, clusters):
    family = sm.families.Binomial() if model == "logistic" else sm.families.Gaussian()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        glm = sm.GLM(y, X, family=family, var_weights=weights)
        if clusters is not None:
            res = glm.fit(cov_type="cluster", cov_kwds={"groups": clusters}, use_t=True)
        else:
            res = glm.fit()
    msgs = sorted({str(w.message).split("\n")[0] for w in caught
                   if "converge" in str(w.message).lower() or "separation" in str(w.message).lower()})
    return res, msgs


def design_df(strata: pd.Series, clusters: np.ndarray) -> int:
    """NHANES degrees of freedom: sampled areas (PSUs) minus strata, e.g. 30 - 15 = 15."""
    return max(int(len(np.unique(clusters)) - strata.nunique()), 1)


def _effect(res, terms: List[str], model: str, term: str, ddf: Optional[int] = None) -> Effect:
    """Estimate, 95% CI and p-value. ``ddf`` is the survey design df; None means an unweighted analysis."""
    b, se = float(res.params[term]), float(res.bse[term])
    dist = sps.t(ddf) if ddf else sps.norm
    margin = dist.ppf(0.975) * se
    lo, hi = b - margin, b + margin
    if len(terms) == 1:
        p = float(2 * dist.sf(abs(b / se))) if se > 0 else float("nan")
    else:  # joint Wald test of all exposure dummies
        beta = res.params[terms].to_numpy()
        cov = res.cov_params().loc[terms, terms].to_numpy()
        q, wald = len(terms), float(beta @ np.linalg.pinv(cov) @ beta)
        if ddf and ddf >= q:  # design-adjusted F test, the usual choice for survey data
            p = float(sps.f.sf(wald * (ddf - q + 1) / (ddf * q), q, ddf - q + 1))
        else:
            p = float(sps.chi2.sf(wald, q))
    if not np.isfinite([b, se, p]).all():
        raise AnalysisError("The model could not produce a reliable estimate for this group.")
    if model == "logistic":
        return Effect(float(np.exp(b)), float(np.exp(lo)), float(np.exp(hi)), p, term)
    return Effect(b, float(lo), float(hi), p, term)


def _primary_test(plan: TestPlan, x: pd.Series, y: pd.Series) -> Tuple[float, float]:
    test = plan.primary_test
    if test.startswith("Welch"):
        r = sps.ttest_ind(y[x == 1], y[x == 0], equal_var=False)
        return float(r.statistic), float(r.pvalue)
    if test.startswith("Pearson"):
        r = sps.pearsonr(x, y)
        return float(r[0]), float(r[1])
    if test.startswith("One-way"):
        groups = [y[x == lvl] for lvl in x.cat.categories if (x == lvl).sum() > 1]
        r = sps.f_oneway(*groups)
        return float(r.statistic), float(r.pvalue)
    if test.startswith("Chi"):
        table = pd.crosstab(x, y)
        chi2, p, _, _ = sps.chi2_contingency(table)
        return float(chi2), float(p)
    if test.startswith("Point"):
        r = sps.pointbiserialr(y, x)
        return float(r[0]), float(r[1])
    raise AnalysisError(f"Unknown test {test}")


def _descriptives(x: pd.Series, y: pd.Series, w, exp_kind: str, out_kind: str) -> List[dict]:
    if exp_kind == CONTINUOUS:
        groups = pd.qcut(x.rank(method="first"), 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    elif exp_kind == BINARY:
        groups = x.map({0.0: "No", 1.0: "Yes"})
    else:
        groups = x.cat.remove_unused_categories()
    rows = []
    for g in (groups.cat.categories if hasattr(groups, "cat") else ["No", "Yes"]):
        mask = groups == g
        if mask.sum() == 0:
            continue
        ww = w[mask] if w is not None else None
        val = _weighted_mean(y[mask], ww)
        rows.append({"group": str(g), "n": int(mask.sum()),
                     "value": val * 100 if out_kind == BINARY else val})
    return rows


def run(df: pd.DataFrame, h: Hypothesis, plan: TestPlan, covariates: List[str],
        weighted: bool = True, impact: bool = True) -> StatsResult:
    ev, ov = catalog.CATALOG[h.exposure], catalog.CATALOG[h.outcome]
    uses_diet = any(catalog.CATALOG[v].dietary for v in [h.exposure, h.outcome] + covariates)
    weight_col = "WTDRD1" if uses_diet else "WTMEC2YR"

    d = population_frame(df, h.population)
    cols = [h.exposure, h.outcome] + covariates
    d = d.dropna(subset=cols + (["SDMVSTRA", "SDMVPSU", weight_col] if weighted else []))
    if weighted:
        d = d[d[weight_col] > 0]
    result_warnings: List[str] = []

    # drop covariates with no variation in this sample
    kept = []
    for c in covariates:
        if d[c].nunique() > 1:
            kept.append(c)
        else:
            result_warnings.append(f"Dropped {c}: constant in this population.")
    covariates = kept

    n = len(d)
    if n < MIN_SAMPLE_SIZE:
        raise AnalysisError(f"Only {n} complete cases after applying the adjustment set (minimum {MIN_SAMPLE_SIZE}).")

    y = d[h.outcome].astype(float)
    if ov.kind == BINARY and y.nunique() < 2:
        raise AnalysisError("Outcome has no variation in this population.")
    if ov.kind == BINARY and min(y.sum(), n - y.sum()) < MIN_EVENTS:
        raise AnalysisError(f"Only {int(min(y.sum(), n - y.sum()))} people in one of the outcome groups "
                            f"(minimum {MIN_EVENTS}), which is too few for a reliable result.")

    # exposure coding
    if ev.kind == CONTINUOUS:
        x_raw = d[h.exposure].astype(float)
        sd = float(x_raw.std())
        if sd == 0:
            raise AnalysisError("Exposure has no variation.")
        exp_cols = ((x_raw - x_raw.mean()) / sd).to_frame("exposure")
        scale = f"per 1 SD (= {sd:.3g} {ev.unit})".replace(" )", ")")
    elif ev.kind == BINARY:
        x_raw = d[h.exposure].astype(float)
        if x_raw.nunique() < 2:
            raise AnalysisError("Exposure has no variation in this population.")
        exp_cols = x_raw.to_frame("exposure")
        scale = f"{ev.label}: yes vs no"
    else:
        x_raw = d[h.exposure].cat.remove_unused_categories()
        exp_cols = pd.get_dummies(x_raw, prefix="exposure", drop_first=True, dtype=float)
        scale = f"vs {x_raw.cat.categories[0]}"
    exp_terms = list(exp_cols.columns)

    w = d[weight_col] / d[weight_col].mean() if weighted else None
    clusters = pd.factorize(d["SDMVSTRA"].astype(int).astype(str) + "-" + d["SDMVPSU"].astype(int).astype(str))[0] if weighted else None

    ddf = design_df(d["SDMVSTRA"], clusters) if weighted else None

    stat, p_primary = _primary_test(plan, x_raw, y)

    X_crude = sm.add_constant(exp_cols, has_constant="add")
    crude_res, msgs = _fit(y, X_crude, plan.model, w, clusters)
    result_warnings += msgs

    # for categorical exposures report the level with the largest crude effect
    main_term = max(exp_terms, key=lambda t: abs(crude_res.params[t]))
    crude = _effect(crude_res, exp_terms, plan.model, main_term, ddf)

    adjusted, attenuation, level_effects, impacts = None, None, [], {}
    if covariates:
        X_adj, groups = _design(d, exp_cols, covariates)
        adj_res, msgs = _fit(y, X_adj, plan.model, w, clusters)
        result_warnings += msgs
        adjusted = _effect(adj_res, exp_terms, plan.model, main_term, ddf)
        b0, b1 = crude_res.params[main_term], adj_res.params[main_term]
        attenuation = float(1 - b1 / b0) if b0 != 0 else None

        if impact:
            for c in covariates:
                X_one, _ = _design(d, exp_cols, [c])
                one_res, _ = _fit(y, X_one, plan.model, w, clusters)
                impacts[c] = float(1 - one_res.params[main_term] / b0) if b0 != 0 else 0.0
    else:
        adj_res = None

    if len(exp_terms) > 1:
        for t in exp_terms:
            row = {"level": t.replace("exposure_", "")}
            for label, res in (("crude", crude_res), ("adjusted", adj_res)):
                if res is not None:
                    e = _effect(res, [t], plan.model, t, ddf)
                    row.update({f"{label}": e.estimate, f"{label}_ci": (e.ci_low, e.ci_high), f"{label}_p": e.p_value})
            level_effects.append(row)

    return StatsResult(
        n=n, weighted=weighted, weight_column=weight_col if weighted else "none",
        primary_test=plan.primary_test, primary_statistic=stat, primary_p=p_primary,
        crude=crude, adjusted=adjusted, effect_measure=plan.effect_measure, exposure_scale=scale,
        covariates=covariates, attenuation=attenuation, confounder_impact=impacts,
        descriptives=_descriptives(x_raw, y, w, ev.kind, ov.kind), level_effects=level_effects,
        warnings=result_warnings,
    )


def screen_confounders(df: pd.DataFrame, h: Hypothesis, core: List[str], candidates: List[str],
                       weighted: bool = True) -> Dict[str, Tuple[float, float]]:
    """For each candidate: (p-value of its link with the exposure, p-value of its link with the outcome).

    Both links are measured with the standard confounders already accounted for, so a candidate only counts
    if it adds something new. Whether the exposure-outcome link is significant plays no part in the search.
    """
    ev, ov = catalog.CATALOG[h.exposure], catalog.CATALOG[h.outcome]
    weight_col = "WTDRD1" if any(catalog.CATALOG[v].dietary for v in [h.exposure, h.outcome] + core) else "WTMEC2YR"
    base = population_frame(df, h.population)
    out: Dict[str, Tuple[float, float]] = {}
    for cand in candidates:
        cols = [h.exposure, h.outcome, cand] + core
        d = base.dropna(subset=cols + (["SDMVSTRA", "SDMVPSU", weight_col] if weighted else []))
        if weighted:
            d = d[d[weight_col] > 0]
        if len(d) < MIN_SAMPLE_SIZE:
            continue
        # smoking history = having smoked in the past, on top of current smoking in the standard set
        z = (d[cand] == "Former").astype(float) if cand == "smoking_status" else d[cand].astype(float)
        y = d[h.outcome].astype(float)
        if z.std() == 0 or y.std() == 0:
            continue
        binary_z = z.nunique() == 2
        w = d[weight_col] / d[weight_col].mean() if weighted else None
        clusters = pd.factorize(d["SDMVSTRA"].astype(int).astype(str) + "-" + d["SDMVPSU"].astype(int).astype(str))[0] if weighted else None
        ddf = design_df(d["SDMVSTRA"], clusters) if weighted else None
        if ev.kind == CATEGORICAL:
            x = pd.get_dummies(d[h.exposure].cat.remove_unused_categories(), prefix="exposure", drop_first=True, dtype=float)
        else:
            x = d[h.exposure].astype(float)
            x = ((x - x.mean()) / x.std() if ev.kind == CONTINUOUS else x).to_frame("exposure")
        kept = [c for c in core if d[c].nunique() > 1]
        try:
            X, _ = _design(d, x, kept)
            r1, _ = _fit(z if binary_z else (z - z.mean()) / z.std(), X, "logistic" if binary_z else "linear", w, clusters)
            p_exposure = _effect(r1, list(x.columns), "linear", x.columns[0], ddf).p_value
            Xz = X.assign(candidate=z if binary_z else (z - z.mean()) / z.std())
            r2, _ = _fit(y, Xz, "logistic" if ov.kind == BINARY else "linear", w, clusters)
            p_outcome = _effect(r2, ["candidate"], "linear", "candidate", ddf).p_value
        except (AnalysisError, np.linalg.LinAlgError, ValueError):
            continue
        out[cand] = (p_exposure, p_outcome)
    return out


def complete_cases(df: pd.DataFrame, h: Hypothesis, covariates: List[str]) -> int:
    """People with an answer for the exposure, the outcome and every covariate."""
    d = population_frame(df, h.population)
    diet = any(catalog.CATALOG[v].dietary for v in [h.exposure, h.outcome] + covariates)
    d = d[d["WTDRD1" if diet else "WTMEC2YR"] > 0]
    return int(d[[h.exposure, h.outcome] + covariates].notna().all(axis=1).sum())


def factor_gap(df: pd.DataFrame, h: Hypothesis, s: StatsResult, factor: str) -> Optional[Tuple[float, float]]:
    """Weighted level of ``factor`` in the low and high exposure groups, on the sample that was analysed.

    Shows why a factor can confound a link. Only for yes/no factors, age and BMI, whose values read naturally.
    """
    factor = "current_smoker" if factor == "smoking_status" else factor  # "19% smoke" reads naturally
    fv, ev = catalog.CATALOG[factor], catalog.CATALOG[h.exposure]
    if ev.kind == CATEGORICAL or not (fv.kind == BINARY or factor in ("age", "bmi")):
        return None
    d = population_frame(df, h.population)
    cols = list(dict.fromkeys([h.exposure, h.outcome, factor] + s.covariates))
    d = d.dropna(subset=cols + (["SDMVSTRA", "SDMVPSU", s.weight_column] if s.weighted else []))
    if s.weighted:
        d = d[d[s.weight_column] > 0]
    rows = _descriptives(d[h.exposure].astype(float), d[factor].astype(float),
                         d[s.weight_column] if s.weighted else None, ev.kind, fv.kind)
    return (rows[0]["value"], rows[-1]["value"]) if len(rows) > 1 else None


def benjamini_hochberg(pvalues: List[float]) -> List[float]:
    p = np.asarray(pvalues, dtype=float)
    if len(p) == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()
