"""Catalog of analysis-ready variables derived from NHANES 2021-2023.

The catalog grounds every agent: the hypothesis generator only proposes
relationships between variables listed here, the mapper resolves free-text
concepts to these names, and the confounder detector picks adjustment sets
from them. ``concept`` groups variables that measure the same construct so a
variable is never used to adjust for itself (e.g. BMI when testing obesity).
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

BINARY = "binary"
CONTINUOUS = "continuous"
CATEGORICAL = "categorical"


@dataclass(frozen=True)
class Variable:
    name: str
    label: str
    kind: str
    concept: str
    source: str  # NHANES module + variable codes
    description: str
    unit: str = ""
    aliases: Tuple[str, ...] = ()
    levels: Tuple[str, ...] = ()  # categorical levels, first one is the reference
    dietary: bool = False  # uses dietary-recall weights

    @property
    def can_be_outcome(self) -> bool:
        return self.kind in (BINARY, CONTINUOUS)


_VARS: List[Variable] = [
    # --- Demographics -------------------------------------------------------
    Variable("age", "Age", CONTINUOUS, "age", "DEMO_L.RIDAGEYR",
             "Age in years at screening (top-coded at 80).", "years",
             ("age", "older", "aging", "elderly", "younger", "young")),
    Variable("female", "Female sex", BINARY, "sex", "DEMO_L.RIAGENDR",
             "1 = female, 0 = male.", "",
             ("sex", "gender", "female", "women", "woman", "male", "men", "man")),
    Variable("race_ethnicity", "Race/ethnicity", CATEGORICAL, "race", "DEMO_L.RIDRETH3",
             "Self-reported race and Hispanic origin.", "",
             ("race", "ethnicity", "ethnic", "hispanic", "black", "asian"),
             ("Non-Hispanic White", "Mexican American", "Other Hispanic",
              "Non-Hispanic Black", "Non-Hispanic Asian", "Other/Multiracial")),
    Variable("education", "Education level", CATEGORICAL, "socioeconomic", "DEMO_L.DMDEDUC2",
             "Highest education completed (adults 20+).", "",
             ("education", "schooling", "college", "degree"),
             ("College graduate", "Some college", "High school/GED", "Less than high school")),
    Variable("income_pir", "Income-to-poverty ratio", CONTINUOUS, "socioeconomic", "DEMO_L.INDFMPIR",
             "Family income divided by the federal poverty threshold (0-5).", "ratio",
             ("income", "poverty", "wealth", "socioeconomic", "ses")),
    Variable("low_income", "Low income (PIR < 1.3)", BINARY, "socioeconomic", "DEMO_L.INDFMPIR",
             "1 = family income below 130% of the poverty line.", "",
             ("low income", "poor people", "poor families", "poverty")),
    # --- Body measures ------------------------------------------------------
    Variable("bmi", "Body mass index", CONTINUOUS, "adiposity", "BMX_L.BMXBMI",
             "Measured BMI.", "kg/m²", ("bmi", "body mass", "weight")),
    Variable("obesity", "Obesity (BMI ≥ 30)", BINARY, "adiposity", "BMX_L.BMXBMI",
             "1 = BMI of 30 kg/m² or more.", "", ("obesity", "obese", "overweight")),
    Variable("waist_cm", "Waist circumference", CONTINUOUS, "adiposity", "BMX_L.BMXWAIST",
             "Measured waist circumference.", "cm", ("waist", "abdominal", "central obesity")),
    # --- Blood pressure -----------------------------------------------------
    Variable("systolic_bp", "Systolic blood pressure", CONTINUOUS, "blood_pressure",
             "BPXO_L.BPXOSY1-3", "Mean of up to three oscillometric systolic readings.", "mmHg",
             ("systolic", "blood pressure", "sbp")),
    Variable("diastolic_bp", "Diastolic blood pressure", CONTINUOUS, "blood_pressure",
             "BPXO_L.BPXODI1-3", "Mean of up to three oscillometric diastolic readings.", "mmHg",
             ("diastolic", "dbp")),
    Variable("hypertension", "Hypertension", BINARY, "blood_pressure",
             "BPXO_L + BPQ_L.BPQ020",
             "1 = mean BP ≥ 130/80 mmHg (ACC/AHA 2017) or ever told by a doctor of high blood pressure.",
             "", ("hypertension", "high blood pressure", "high bp", "hypertensive")),
    # --- Metabolic ----------------------------------------------------------
    Variable("diabetes", "Diabetes", BINARY, "glycemia", "DIQ_L.DIQ010 + GHB_L.LBXGH",
             "1 = doctor-diagnosed diabetes or HbA1c ≥ 6.5%.", "",
             ("diabetes", "diabetic", "blood sugar")),
    Variable("hba1c", "HbA1c", CONTINUOUS, "glycemia", "GHB_L.LBXGH",
             "Glycohemoglobin.", "%", ("hba1c", "a1c", "glycohemoglobin", "glycated")),
    Variable("total_cholesterol", "Total cholesterol", CONTINUOUS, "lipids", "TCHOL_L.LBXTC",
             "Serum total cholesterol.", "mg/dL", ("cholesterol", "lipid")),
    Variable("hdl", "HDL cholesterol", CONTINUOUS, "lipids", "HDL_L.LBDHDD",
             "Serum HDL cholesterol.", "mg/dL", ("hdl", "good cholesterol")),
    Variable("high_cholesterol", "High cholesterol (told by doctor)", BINARY, "lipids", "BPQ_L.BPQ080",
             "1 = ever told by a doctor of high cholesterol.", "",
             ("high cholesterol", "hypercholesterolemia", "hyperlipidemia")),
    # --- Smoking ------------------------------------------------------------
    Variable("smoking_status", "Smoking status", CATEGORICAL, "smoking", "SMQ_L.SMQ020/SMQ040",
             "Never (<100 cigarettes in life), former, or current smoker.", "",
             ("smoking status", "smoker", "tobacco"), ("Never", "Former", "Current")),
    Variable("current_smoker", "Current smoker", BINARY, "smoking", "SMQ_L.SMQ040",
             "1 = smokes cigarettes every day or some days.", "",
             ("smoking", "smoke", "smoker", "cigarette", "tobacco")),
    # --- Lifestyle ----------------------------------------------------------
    Variable("regular_drinker", "Weekly alcohol use", BINARY, "alcohol", "ALQ_L.ALQ111/ALQ121",
             "1 = drank alcohol at least once a week in the past 12 months.", "",
             ("alcohol", "drinking", "drinker", "beer", "wine")),
    Variable("physically_active", "Meets activity guideline", BINARY, "activity", "PAQ_L.PAD790-820",
             "1 = ≥150 min/week moderate-equivalent leisure activity (vigorous counted double).", "",
             ("physical activity", "exercise", "active", "sedentary lifestyle", "fitness")),
    Variable("activity_min_week", "Leisure activity", CONTINUOUS, "activity", "PAQ_L.PAD790-820",
             "Moderate-equivalent leisure-time activity, capped at 3000.", "min/week",
             ("activity minutes", "exercise minutes")),
    Variable("sedentary_min", "Sedentary time", CONTINUOUS, "sedentary", "PAQ_L.PAD680",
             "Minutes sitting on a typical day.", "min/day", ("sitting", "sedentary", "screen time")),
    Variable("sleep_hours", "Sleep duration", CONTINUOUS, "sleep", "SLQ_L.SLD012/SLD013",
             "Average nightly sleep (weekdays and weekends weighted 5:2).", "hours",
             ("sleep", "sleep duration")),
    Variable("short_sleep", "Short sleep (< 7 h)", BINARY, "sleep", "SLQ_L.SLD012/SLD013",
             "1 = average sleep under 7 hours.", "", ("short sleep", "insufficient sleep", "sleep deprivation")),
    # --- Diet (day-1 24h recall) --------------------------------------------
    Variable("caffeine_mg", "Caffeine intake", CONTINUOUS, "caffeine", "DR1TOT_L.DR1TCAFF",
             "Caffeine from the day-1 dietary recall.", "mg/day",
             ("caffeine", "coffee", "tea", "energy drink"), dietary=True),
    Variable("high_caffeine", "High caffeine (≥ 200 mg/day)", BINARY, "caffeine", "DR1TOT_L.DR1TCAFF",
             "1 = 200 mg/day or more caffeine (about two cups of coffee).", "",
             ("coffee drinker", "high caffeine", "coffee consumption"), dietary=True),
    Variable("sugar_g", "Total sugars", CONTINUOUS, "diet_sugar", "DR1TOT_L.DR1TSUGR",
             "Total sugars from the day-1 dietary recall.", "g/day", ("sugar", "sugary", "sweets"), dietary=True),
    Variable("fiber_g", "Dietary fiber", CONTINUOUS, "diet_fiber", "DR1TOT_L.DR1TFIBE",
             "Dietary fiber from the day-1 dietary recall.", "g/day", ("fiber", "fibre", "whole grain"), dietary=True),
    Variable("sodium_mg", "Sodium intake", CONTINUOUS, "diet_sodium", "DR1TOT_L.DR1TSODI",
             "Sodium from the day-1 dietary recall.", "mg/day", ("sodium", "salt"), dietary=True),
    Variable("energy_kcal", "Energy intake", CONTINUOUS, "diet_energy", "DR1TOT_L.DR1TKCAL",
             "Total energy from the day-1 dietary recall.", "kcal/day", ("calories", "energy intake"), dietary=True),
    # --- Mental health ------------------------------------------------------
    Variable("phq9", "PHQ-9 depression score", CONTINUOUS, "depression", "DPQ_L.DPQ010-090",
             "Sum of the nine PHQ-9 items (0-27).", "points", ("phq", "depressive symptoms")),
    Variable("depression", "Depression (PHQ-9 ≥ 10)", BINARY, "depression", "DPQ_L.DPQ010-090",
             "1 = PHQ-9 score of 10 or more (moderate or worse).", "",
             ("depression", "depressed", "mental health")),
    # --- Medical conditions -------------------------------------------------
    Variable("heart_disease", "Heart disease", BINARY, "cardiovascular", "MCQ_L.MCQ160B/C/D/E",
             "1 = ever told of heart failure, coronary heart disease, angina or heart attack.", "",
             ("heart disease", "cardiovascular", "coronary", "heart attack", "cardiac", "cvd")),
    Variable("stroke", "Stroke", BINARY, "stroke", "MCQ_L.MCQ160F",
             "1 = ever told of a stroke.", "", ("stroke",)),
    Variable("asthma", "Asthma", BINARY, "respiratory", "MCQ_L.MCQ010",
             "1 = ever told of asthma.", "", ("asthma",)),
    Variable("copd", "COPD", BINARY, "respiratory", "MCQ_L.MCQ160P",
             "1 = ever told of COPD, emphysema or chronic bronchitis.", "",
             ("copd", "emphysema", "bronchitis", "lung disease", "lung function")),
    Variable("arthritis", "Arthritis", BINARY, "arthritis", "MCQ_L.MCQ160A",
             "1 = ever told of arthritis.", "", ("arthritis",)),
    Variable("cancer", "Cancer (any)", BINARY, "cancer", "MCQ_L.MCQ220",
             "1 = ever told of cancer or a malignancy.", "", ("cancer", "malignancy", "tumor")),
]

CATALOG: Dict[str, Variable] = {v.name: v for v in _VARS}

# Standard epidemiological adjustment set used before any LLM refinement.
DEFAULT_CONFOUNDERS = ["age", "female", "race_ethnicity", "income_pir", "education", "current_smoker", "bmi"]


# Rough causal order. A confounder must come before (or alongside) the exposure and before the outcome;
# anything later could be a result of the exposure, and adjusting for it would hide a real effect.
CAUSAL_ORDER = {"age": 0, "sex": 0, "race": 0, "socioeconomic": 1,
                "smoking": 2, "alcohol": 2, "activity": 2, "sedentary": 2, "sleep": 2, "caffeine": 2, "diet_sugar": 2,
                "diet_fiber": 2, "diet_sodium": 2, "diet_energy": 2, "depression": 2,
                "adiposity": 3, "blood_pressure": 4, "glycemia": 4, "lipids": 4,
                "cardiovascular": 5, "stroke": 5, "respiratory": 5, "arthritis": 5, "cancer": 5}

# One variable per topic that the data search considers on top of the standard set
SEARCH_CANDIDATES = ["smoking_status", "regular_drinker", "physically_active", "sedentary_min", "sleep_hours", "depression",
                     "caffeine_mg", "sugar_g", "fiber_g", "sodium_mg", "energy_kcal"]


def get(name: str) -> Optional[Variable]:
    return CATALOG.get(name)


def catalog_prompt(available_n: Optional[Dict[str, int]] = None) -> str:
    """Render the catalog as compact text for LLM prompts."""
    lines = []
    for v in _VARS:
        extra = f"; levels: {', '.join(v.levels)}" if v.levels else ""
        unit = f" [{v.unit}]" if v.unit else ""
        n = f"; n={available_n[v.name]}" if available_n and v.name in available_n else ""
        lines.append(f"- {v.name} ({v.kind}{unit}): {v.description}{extra}{n}")
    return "\n".join(lines)


def find_mentions(text: str, outcome_only: bool = False) -> List[Tuple[int, int, str]]:
    """Find catalog variables named in ``text`` as whole words: (start, end, name), in reading order.

    Matching whole words stops "increases" from matching "ses" or "steak" from matching "tea". When one
    mention sits inside a longer one ("sugar" in "blood sugar"), only the longer one counts.
    """
    t = text.lower()
    found = []
    for v in _VARS:
        if outcome_only and not v.can_be_outcome:
            continue
        best = None
        for alias in (v.name.replace("_", " "),) + v.aliases:
            m = re.search(rf"(?<![a-z0-9]){re.escape(alias.lower())}(?:s|es|d|ed|ing)?(?![a-z0-9])", t)
            if m and (best is None or (m.start(), -m.end()) < (best[0], -best[1])):
                best = (m.start(), m.end())
        if best:
            found.append((best[0], best[1], v.name))
    found = [f for f in found
             if not any(g[0] <= f[0] and f[1] <= g[1] and g[1] - g[0] > f[1] - f[0] for g in found)]
    return sorted(found, key=lambda f: (f[0], -f[1], f[2]))


def match_concept(text: str, outcome_only: bool = False) -> List[Tuple[int, int, str]]:
    """Like ``find_mentions`` but as (position, -match_length, name), best match first."""
    return [(s, s - e, name) for s, e, name in find_mentions(text, outcome_only)]
