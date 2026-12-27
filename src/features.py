"""Feature engineering, canonical data splitting, and transaction helpers.

Provides leak-free analysis dataset loading (tenure > 0), stratified 70/30
train/test splitting, T-M-S features, train-fitted discretization, transaction
matrix construction for pattern mining, and rule-to-feature encoding for RQ4.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src import config
    from src.data_loader import load_clean_data
except ImportError:
    import config
    from data_loader import load_clean_data


def load_analysis_data(
    path: str | Path | None = None,
    validate: bool = True,
) -> pd.DataFrame:
    """Load cleaned data and filter to the official analysis set (tenure > 0).

    Per decision D3, the 11 tenure=0 records are excluded from analysis,
    pattern mining, and modeling, leaving 7,032 customers (1,869 churned).
    """
    df = load_clean_data(path)
    analysis_df = df[df["tenure"] > 0].reset_index(drop=True)

    if validate:
        assert len(analysis_df) == config.EXPECTED_ANALYSIS_ROWS, (
            f"Expected {config.EXPECTED_ANALYSIS_ROWS} rows, got {len(analysis_df)}"
        )
        churn_count = int((analysis_df[config.TARGET_COL] == config.POSITIVE_LABEL).sum())
        assert churn_count == config.EXPECTED_CHURN_COUNT, (
            f"Expected {config.EXPECTED_CHURN_COUNT} churn rows, got {churn_count}"
        )

    return analysis_df


def add_tms_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add T-M-S service count (`n_addon`) and derived `auto_pay` indicator."""
    out = df.copy()
    out["n_addon"] = (out[config.ADDON_COLS] == config.POSITIVE_LABEL).sum(axis=1).astype(int)
    out["auto_pay"] = np.where(
        out["PaymentMethod"].isin(config.AUTOPAY_METHODS),
        config.POSITIVE_LABEL,
        config.NEGATIVE_LABEL,
    )
    return out


def get_train_test_split(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform stratified 70/30 train/test split and verify zero ID overlap."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[config.TARGET_COL],
        random_state=random_state,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if config.ID_COL in df.columns:
        overlap = set(train_df[config.ID_COL]) & set(test_df[config.ID_COL])
        assert not overlap, f"Train/test customerID overlap detected: {len(overlap)}"

    return train_df, test_df


def split_features_target(
    df: pd.DataFrame,
    drop_total_charges: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictor matrix X (dropping customerID/target) and binary y."""
    drop_cols = [config.TARGET_COL, config.ID_COL]
    if drop_total_charges:
        drop_cols.append("TotalCharges")

    existing_drop = [col for col in drop_cols if col in df.columns]
    X = df.drop(columns=existing_drop).copy()
    y = (df[config.TARGET_COL] == config.POSITIVE_LABEL).astype(int)
    return X, y


class FeatureDiscretizer:
    """Discretize tenure, MonthlyCharges, and n_addon without data leakage.

    MonthlyCharges tertile thresholds are learned solely from `train_df` in
    `fit()` and reused unchanged in `transform()`.
    """

    def __init__(self) -> None:
        self.mc_edges_: list[float] | None = None
        self.mc_cut_points_: tuple[float, float] | None = None

    def fit(self, train_df: pd.DataFrame) -> FeatureDiscretizer:
        """Learn MonthlyCharges tertile cut points from training data only."""
        q_low, q_high = np.quantile(
            train_df["MonthlyCharges"].to_numpy(dtype=float),
            config.MONTHLY_CHARGES_QUANTILES,
        )
        self.mc_cut_points_ = (float(q_low), float(q_high))
        self.mc_edges_ = [-np.inf, float(q_low), float(q_high), np.inf]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply business bins for tenure/n_addon and fitted tertiles for MonthlyCharges."""
        if self.mc_edges_ is None:
            raise RuntimeError("FeatureDiscretizer must be fitted before calling transform().")

        out = df if ("n_addon" in df.columns and "auto_pay" in df.columns) else add_tms_features(df)
        if out is df:
            out = df.copy()

        out["tenure_bin"] = pd.cut(
            out["tenure"],
            bins=config.TENURE_BINS,
            labels=config.TENURE_LABELS,
            right=True,
            include_lowest=True,
        )
        out["mc_bin"] = pd.cut(
            out["MonthlyCharges"],
            bins=self.mc_edges_,
            labels=config.MONTHLY_CHARGES_LABELS,
            right=True,
        )
        out["addon_bin"] = pd.cut(
            out["n_addon"],
            bins=config.ADDON_BINS,
            labels=config.ADDON_LABELS,
            right=True,
        )
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return discretized training DataFrame."""
        return self.fit(train_df).transform(train_df)


def build_transaction_matrix(
    df: pd.DataFrame,
    discretizer: FeatureDiscretizer,
    include_target: bool = True,
) -> pd.DataFrame:
    """Convert customer records into a boolean one-hot transaction matrix.

    Excludes `customerID`, `TotalCharges`, raw numeric columns replaced by bins,
    and structural non-applicable values ('No internet service', 'No phone service').
    """
    transformed = discretizer.transform(df)
    transformed["SeniorCitizen"] = transformed["SeniorCitizen"].map(
        {0: config.NEGATIVE_LABEL, 1: config.POSITIVE_LABEL}
    )

    excluded = set(config.MINING_EXCLUDE_COLS) | set(config.TMS_COLS) | {config.TARGET_COL}
    feature_cols = [col for col in transformed.columns if col not in excluded]

    items: dict[str, np.ndarray] = {}
    for col in feature_cols:
        series_str = transformed[col].astype(str)
        if isinstance(transformed[col].dtype, pd.CategoricalDtype):
            values = [str(v) for v in transformed[col].cat.categories]
        else:
            values = sorted(series_str.unique().tolist())

        arr = series_str.to_numpy()
        for val in values:
            if val in config.STRUCTURAL_NO_SERVICE_VALUES or val == "nan":
                continue
            items[f"{col}={val}"] = arr == val

    if include_target:
        target_arr = transformed[config.TARGET_COL].astype(str).to_numpy()
        for label in (config.POSITIVE_LABEL, config.NEGATIVE_LABEL):
            items[f"{config.TARGET_COL}={label}"] = target_arr == label

    return pd.DataFrame(items, index=transformed.index, dtype=bool)


def rules_to_features(
    transaction_df: pd.DataFrame,
    rules: pd.DataFrame | Iterable[Iterable[str]],
    prefix: str = "rule_",
) -> pd.DataFrame:
    """Encode association rule antecedents as binary (0/1) int8 features.

    Raises ValueError if any antecedent references the target column to
    prevent accidental label leakage during RQ4 modeling experiments.
    """
    if isinstance(rules, pd.DataFrame):
        if "antecedents" not in rules.columns:
            raise ValueError("DataFrame `rules` must contain an 'antecedents' column.")
        rule_iter = rules["antecedents"].tolist()
    else:
        rule_iter = list(rules)

    if not rule_iter:
        return pd.DataFrame(index=transaction_df.index)

    target_prefix = f"{config.TARGET_COL}="
    encoded: dict[str, np.ndarray] = {}

    for idx, antecedent in enumerate(rule_iter):
        items = list(antecedent)
        if not items:
            raise ValueError(f"Rule at index {idx} has an empty antecedent.")

        leaked = [item for item in items if str(item).startswith(target_prefix)]
        if leaked:
            raise ValueError(
                f"Target leakage detected in rule {idx}: {leaked}"
            )

        missing = [item for item in items if item not in transaction_df.columns]
        if missing:
            raise KeyError(
                f"Items in rule {idx} not found in transaction matrix: {missing}"
            )

        encoded[f"{prefix}{idx}"] = transaction_df[items].all(axis=1).to_numpy(dtype=np.int8)

    return pd.DataFrame(encoded, index=transaction_df.index)


if __name__ == "__main__":
    analysis_df = load_analysis_data()
    enriched_df = add_tms_features(analysis_df)
    train_df, test_df = get_train_test_split(enriched_df)

    discretizer = FeatureDiscretizer().fit(train_df)
    T_train = build_transaction_matrix(train_df, discretizer)
    T_test = build_transaction_matrix(test_df, discretizer)

    print(f"Analysis shape : {analysis_df.shape} (churn={(analysis_df[config.TARGET_COL] == config.POSITIVE_LABEL).mean():.2%})")
    print(f"Train shape    : {train_df.shape} (churn={(train_df[config.TARGET_COL] == config.POSITIVE_LABEL).mean():.2%})")
    print(f"Test shape     : {test_df.shape} (churn={(test_df[config.TARGET_COL] == config.POSITIVE_LABEL).mean():.2%})")
    print(f"MC cut points  : {discretizer.mc_cut_points_}")
    print(f"Transaction dim: train={T_train.shape}, test={T_test.shape}")
