"""NHANES 2021-2023 data layer: download, merge, and derive analysis variables.

Run ``python -m ahead.data`` to download the raw files and build the dataset.
"""
import urllib.request
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from . import catalog
from .config import NHANES_BASE_URL, NHANES_MODULES, PROCESSED_PATH, RAW_DIR

DESIGN_COLUMNS = ["SEQN", "WTMEC2YR", "WTDRD1", "SDMVSTRA", "SDMVPSU"]


def download_raw(progress: Optional[Callable[[str], None]] = None, force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for module in NHANES_MODULES:
        path = RAW_DIR / f"{module}.xpt"
        if path.exists() and not force:
            continue
        if progress:
            progress(f"Downloading {module}.xpt")
        urllib.request.urlretrieve(f"{NHANES_BASE_URL}/{module}.xpt", path)


def _read(module: str) -> pd.DataFrame:
    df = pd.read_sas(RAW_DIR / f"{module}.xpt", format="xport")
    for col in df.columns:
        if df[col].dtype == object:  # xport character columns come back as bytes
            df[col] = df[col].map(lambda x: x.decode() if isinstance(x, bytes) else x)
        else:  # xport stores 0 as ~5.4e-79; snap those back to exact zero
            df.loc[df[col].abs() < 1e-30, col] = 0.0
    return df


def _clean(s: pd.Series, missing=(7, 9, 77, 99, 777, 999, 7777, 9999)) -> pd.Series:
    """Replace NHANES 'refused' / 'don't know' codes with NaN."""
    return s.where(~s.isin(missing))


def _yes(s: pd.Series) -> pd.Series:
    """Map a 1=yes / 2=no question to 1.0 / 0.0 / NaN."""
    s = _clean(s)
    return s.map({1: 1.0, 2: 0.0})


def _any_yes(df: pd.DataFrame, cols) -> pd.Series:
    answers = pd.concat([_yes(df[c]) for c in cols], axis=1)
    out = answers.max(axis=1)  # 1 if any yes, 0 if all answered no
    return out.where(answers.notna().any(axis=1))


def _weekly_minutes(freq: pd.Series, unit: pd.Series, minutes: pd.Series) -> pd.Series:
    per_week = {"D": 7.0, "W": 1.0, "M": 12 / 52, "Y": 1 / 52}
    f = _clean(freq, missing=(7777, 9999))
    m = _clean(minutes, missing=(7777, 9999))
    weekly = f * unit.map(per_week) * m
    # frequency 0 means no activity even when unit/minutes are blank
    return weekly.where(f != 0, 0.0)


def derive(raw: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge NHANES modules and derive the catalog variables."""
    df = raw["DEMO_L"]
    for module, frame in raw.items():
        if module != "DEMO_L":
            drop = [c for c in frame.columns if c != "SEQN" and c in df.columns]
            df = df.merge(frame.drop(columns=drop), on="SEQN", how="left")

    out = pd.DataFrame({"SEQN": df["SEQN"]})
    for c in DESIGN_COLUMNS[1:]:
        out[c] = df[c]

    # Demographics
    out["age"] = df["RIDAGEYR"]
    out["female"] = df["RIAGENDR"].map({1: 0.0, 2: 1.0})
    race = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
            4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other/Multiracial"}
    out["race_ethnicity"] = df["RIDRETH3"].map(race)
    edu = {1: "Less than high school", 2: "Less than high school", 3: "High school/GED",
           4: "Some college", 5: "College graduate"}
    out["education"] = _clean(df["DMDEDUC2"]).map(edu)
    out["income_pir"] = df["INDFMPIR"]
    out["low_income"] = (df["INDFMPIR"] < 1.3).astype(float).where(df["INDFMPIR"].notna())

    # Body measures
    out["bmi"] = df["BMXBMI"]
    out["obesity"] = (df["BMXBMI"] >= 30).astype(float).where(df["BMXBMI"].notna())
    out["waist_cm"] = df["BMXWAIST"]

    # Blood pressure
    out["systolic_bp"] = df[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)
    out["diastolic_bp"] = df[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
    told_htn = _yes(df["BPQ020"])
    measured_htn = ((out["systolic_bp"] >= 130) | (out["diastolic_bp"] >= 80)).astype(float)
    measured_htn = measured_htn.where(out["systolic_bp"].notna() & out["diastolic_bp"].notna())
    htn = pd.concat([measured_htn, told_htn], axis=1)
    out["hypertension"] = htn.max(axis=1).where(htn.notna().any(axis=1))
    # someone who was only told "no" but has no measurement is not reliably classified
    out.loc[measured_htn.isna() & (told_htn == 0), "hypertension"] = np.nan

    # Metabolic
    out["hba1c"] = df["LBXGH"]
    told_dm = _clean(df["DIQ010"]).map({1: 1.0, 2: 0.0, 3: 0.0})
    a1c_dm = (df["LBXGH"] >= 6.5).astype(float).where(df["LBXGH"].notna())
    dm = pd.concat([told_dm, a1c_dm], axis=1)
    out["diabetes"] = dm.max(axis=1).where(dm.notna().any(axis=1))
    out["total_cholesterol"] = df["LBXTC"]
    out["hdl"] = df["LBDHDD"]
    out["high_cholesterol"] = _yes(df["BPQ080"])

    # Smoking
    ever = _yes(df["SMQ020"])
    now = _clean(df["SMQ040"])
    status = pd.Series(np.nan, index=df.index, dtype=object)
    status[ever == 0] = "Never"
    status[(ever == 1) & (now == 3)] = "Former"
    status[(ever == 1) & now.isin([1, 2])] = "Current"
    out["smoking_status"] = status
    out["current_smoker"] = status.map({"Never": 0.0, "Former": 0.0, "Current": 1.0})

    # Alcohol: ALQ121 0 = never in past year, 1..5 = weekly or more often
    alq = _clean(df["ALQ121"], missing=(77, 99))
    regular = alq.between(1, 5).astype(float).where(alq.notna())
    regular[_yes(df["ALQ111"]) == 0] = 0.0  # never drank
    out["regular_drinker"] = regular

    # Physical activity (moderate + 2 x vigorous leisure minutes per week)
    moderate = _weekly_minutes(df["PAD790Q"], df["PAD790U"], df["PAD800"])
    vigorous = _weekly_minutes(df["PAD810Q"], df["PAD810U"], df["PAD820"])
    activity = (moderate + 2 * vigorous).clip(upper=3000)
    out["activity_min_week"] = activity
    out["physically_active"] = (activity >= 150).astype(float).where(activity.notna())
    out["sedentary_min"] = _clean(df["PAD680"], missing=(7777, 9999))

    # Sleep
    sleep = (5 * df["SLD012"] + 2 * df["SLD013"]) / 7
    out["sleep_hours"] = sleep
    out["short_sleep"] = (sleep < 7).astype(float).where(sleep.notna())

    # Diet
    out["caffeine_mg"] = df["DR1TCAFF"]
    out["high_caffeine"] = (df["DR1TCAFF"] >= 200).astype(float).where(df["DR1TCAFF"].notna())
    out["sugar_g"] = df["DR1TSUGR"]
    out["fiber_g"] = df["DR1TFIBE"]
    out["sodium_mg"] = df["DR1TSODI"]
    out["energy_kcal"] = df["DR1TKCAL"]

    # Depression (PHQ-9): require all nine items
    items = pd.concat([_clean(df[f"DPQ0{i}0"], missing=(7, 9)) for i in range(1, 10)], axis=1)
    phq = items.sum(axis=1, min_count=9)
    out["phq9"] = phq
    out["depression"] = (phq >= 10).astype(float).where(phq.notna())

    # Medical conditions
    out["heart_disease"] = _any_yes(df, ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"])
    out["stroke"] = _yes(df["MCQ160F"])
    out["asthma"] = _yes(df["MCQ010"])
    out["copd"] = _yes(df["MCQ160P"])
    out["arthritis"] = _yes(df["MCQ160A"])
    out["cancer"] = _yes(df["MCQ220"])

    for v in catalog.CATALOG.values():
        if v.kind == catalog.CATEGORICAL:
            out[v.name] = pd.Categorical(out[v.name], categories=list(v.levels))
    return out


def build_dataset(progress: Optional[Callable[[str], None]] = None) -> pd.DataFrame:
    download_raw(progress)
    if progress:
        progress("Merging modules and deriving variables")
    raw = {m: _read(m) for m in NHANES_MODULES}
    df = derive(raw)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(PROCESSED_PATH)
    return df


def load_dataset(progress: Optional[Callable[[str], None]] = None) -> pd.DataFrame:
    if PROCESSED_PATH.exists():
        return pd.read_pickle(PROCESSED_PATH)
    return build_dataset(progress)


def dataset_ready() -> bool:
    return PROCESSED_PATH.exists()


def availability(df: pd.DataFrame, adults_only: bool = True) -> Dict[str, int]:
    """Non-missing counts per catalog variable (adults 18+ by default)."""
    d = df[df["age"] >= 18] if adults_only else df
    return {name: int(d[name].notna().sum()) for name in catalog.CATALOG}


if __name__ == "__main__":
    data = build_dataset(progress=print)
    adults = data[data["age"] >= 18]
    print(f"\nBuilt {len(data):,} participants ({len(adults):,} adults) -> {PROCESSED_PATH}")
    summary = []
    for name, v in catalog.CATALOG.items():
        col = adults[name]
        if v.kind == catalog.BINARY:
            stat = f"{col.mean() * 100:5.1f}%"
        elif v.kind == catalog.CONTINUOUS:
            stat = f"mean {col.mean():8.2f}"
        else:
            stat = ", ".join(f"{k}: {c}" for k, c in col.value_counts().items())
        summary.append(f"  {name:20s} n={col.notna().sum():5d}  {stat}")
    print("\n".join(summary))
