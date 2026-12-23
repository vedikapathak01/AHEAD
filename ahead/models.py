"""Shared data structures passed between agents."""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

Direction = Literal["positive", "negative", "any"]
Sex = Literal["all", "male", "female"]

ACCEPTED = "ACCEPTED"
WEAKENED = "WEAKENED"
CONFOUNDED = "CONFOUNDED"
REJECTED = "REJECTED"
UNTESTABLE = "UNTESTABLE"


class Population(BaseModel):
    """Study population as a filter on NHANES participants."""

    description: str = Field(description="Short description, e.g. 'Adults aged 18-80'. Only age and sex can be filtered, nothing else")
    min_age: int = Field(description="Minimum age in years (NHANES adults start at 18)")
    max_age: int = Field(description="Maximum age in years (NHANES top-codes age at 80)")
    sex: Sex = Field(description="Restrict to one sex, or 'all'")

    @classmethod
    def adults(cls) -> "Population":
        return cls(description="Adults aged 18+", min_age=18, max_age=80, sex="all")

    def key(self):
        return (self.min_age, self.max_age, self.sex)


class HypothesisDraft(BaseModel):
    """A hypothesis as proposed by the generator, in natural-language concepts."""

    statement: str = Field(description="One-sentence testable hypothesis")
    exposure: str = Field(description="Exposure / independent variable concept, e.g. 'obesity'")
    outcome: str = Field(description="Outcome / dependent variable concept, e.g. 'hypertension'")
    population: Population
    expected_direction: Direction = Field(description="Expected sign of the association")
    rationale: str = Field(description="Biological or epidemiological reasoning, one or two sentences")
    parent_id: str = Field(description="ID of the earlier hypothesis this one follows up (e.g. 'H1'), or '' if new")


@dataclass
class Hypothesis:
    """A hypothesis grounded in catalog variables, ready to test."""

    id: str
    round: int
    statement: str
    exposure: str  # catalog variable name
    outcome: str   # catalog variable name
    population: Population
    direction: str
    rationale: str
    origin: str  # "llm", "rules", "user"
    parent_id: Optional[str] = None
    exposure_concept: str = ""
    outcome_concept: str = ""
    mapping_notes: str = ""

    def key(self):
        return (self.exposure, self.outcome) + self.population.key()


@dataclass
class ConfounderDecision:
    variable: str
    role: str  # confounder / mediator / collider / precision / not_relevant / same_construct
    included: bool
    reason: str
    source: str  # "default", "llm", "rule"
    extra: bool = False  # suggested by the AI: used in the extra check, never for the verdict


@dataclass
class TestPlan:
    exposure_type: str
    outcome_type: str
    primary_test: str
    model: str  # "linear" or "logistic"
    effect_measure: str
    rationale: str


@dataclass
class Effect:
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    term: str = ""


@dataclass
class StatsResult:
    n: int
    weighted: bool
    weight_column: str
    primary_test: str
    primary_statistic: float
    primary_p: float
    crude: Effect
    adjusted: Optional[Effect]
    effect_measure: str
    exposure_scale: str  # e.g. "per 1 SD (= 4.2 kg/m²)"
    covariates: List[str]
    attenuation: Optional[float]  # 1 - adjusted/crude on the model scale
    confounder_impact: Dict[str, float] = field(default_factory=dict)
    descriptives: List[dict] = field(default_factory=list)
    level_effects: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # Extra check with AI-suggested confounders. Shown to the reader; the verdict never uses it.
    extra: Optional[Effect] = None
    extra_covariates: List[str] = field(default_factory=list)
    extra_n: int = 0


@dataclass
class Verdict:
    label: str
    reason: str
    explanation: str
    limitations: List[str]
    explained_by: str  # "llm" or "rules"


@dataclass
class HypothesisResult:
    hypothesis: Hypothesis
    confounders: List[ConfounderDecision]
    plan: Optional[TestPlan]
    stats: Optional[StatsResult]
    verdict: Verdict
    q_value: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hypothesis"]["population"] = self.hypothesis.population.model_dump()
        return d
