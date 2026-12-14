"""Shared constants, paths, and experiment conventions for the churn project.

All values follow the agreed decisions (D1-D10) documented in `docs/plan.md`
and `docs/pattern_mining_approach.md`.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "clean_data.csv"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
RESULTS_DIR = PROJECT_ROOT / "results"


# ---------------------------------------------------------------------------
# Reference dataset counts (docs/plan.md Sections 3 & 4)
# ---------------------------------------------------------------------------
EXPECTED_RAW_ROWS = 7043
EXPECTED_ANALYSIS_ROWS = 7032
EXPECTED_CHURN_COUNT = 1869
EXPECTED_TRAIN_ROWS = 4922
EXPECTED_TEST_ROWS = 2110


# ---------------------------------------------------------------------------
# Reproducibility & data splitting (D4, D6)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5


# ---------------------------------------------------------------------------
# Column groups (D5, D10, docs/problem_definition.md Section 2.2)
# ---------------------------------------------------------------------------
ID_COL = "customerID"
TARGET_COL = "Churn"
POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"

DEMOGRAPHIC_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
]

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CORE_SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
]

CONTRACT_BILLING_COLS = [
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

TMS_COLS = [
    "tenure",
    "MonthlyCharges",
    "n_addon",
]

AUTOPAY_METHODS = [
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]

STRUCTURAL_NO_SERVICE_VALUES = {
    "No internet service",
    "No phone service",
}

MINING_EXCLUDE_COLS = [
    ID_COL,
    "TotalCharges",
]


# ---------------------------------------------------------------------------
# Discretization thresholds (D8, docs/pattern_mining_approach.md Section 3.1)
# ---------------------------------------------------------------------------
TENURE_BINS = [0, 6, 12, 24, 48, 72]
TENURE_LABELS = ["0-6", "7-12", "13-24", "25-48", "49-72"]

MONTHLY_CHARGES_QUANTILES = (1 / 3, 2 / 3)
MONTHLY_CHARGES_LABELS = ["low", "mid", "high"]

ADDON_BINS = [-1, 0, 2, 6]
ADDON_LABELS = ["0", "1-2", "3+"]

EARLY_CHURN_MAX_TENURE = 12


# ---------------------------------------------------------------------------
# Pattern mining parameters (D9) & modeling evaluation targets (D7)
# ---------------------------------------------------------------------------
MIN_SUPPORT = 0.03
MAX_ITEMSET_LEN = 4
MIN_CONFIDENCE = 0.50
MIN_LIFT = 1.50
MIN_IMPROVEMENT = 0.02
HOLDOUT_MIN_MATCH = 30
RETENTION_MIN_CONFIDENCE = 0.97

SUBGROUP_DEPTH = 3
SUBGROUP_TOP_K = 20
CONTRAST_MIN_GROWTH_RATE = 3.0

PRIMARY_METRIC = "pr_auc"
LIFT_TOP_FRACTION = 0.20
TARGET_MIN_RECALL = 0.75
TARGET_MIN_LIFT_AT_20 = 2.0
