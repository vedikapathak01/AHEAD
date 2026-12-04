"""Central configuration for AHEAD."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_PATH = ROOT / "data" / "processed" / "nhanes_2021_2023.pkl"

# NHANES August 2021 - August 2023 cycle (suffix _L)
NHANES_BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles"
NHANES_MODULES = [
    "DEMO_L",   # demographics, survey design, weights
    "BMX_L",    # body measures
    "BPXO_L",   # oscillometric blood pressure
    "BPQ_L",    # blood pressure / cholesterol questionnaire
    "DIQ_L",    # diabetes
    "GHB_L",    # glycohemoglobin
    "TCHOL_L",  # total cholesterol
    "HDL_L",    # HDL cholesterol
    "SMQ_L",    # smoking
    "ALQ_L",    # alcohol
    "PAQ_L",    # physical activity
    "SLQ_L",    # sleep
    "DPQ_L",    # depression screener (PHQ-9)
    "MCQ_L",    # medical conditions
    "INQ_L",    # income
    "DR1TOT_L", # dietary recall day 1 totals
]

# LLM
LLM_MODEL = os.getenv("AHEAD_MODEL", "claude-opus-5-5")
LLM_EFFORT = os.getenv("AHEAD_EFFORT", "medium")

# Statistics defaults
ALPHA = 0.05
ATTENUATION_THRESHOLD = 0.30  # effect shrinking by >=30% after adjustment => WEAKENED
MIN_SAMPLE_SIZE = 100
MAX_ROUNDS = 3
HYPOTHESES_PER_ROUND = 3
