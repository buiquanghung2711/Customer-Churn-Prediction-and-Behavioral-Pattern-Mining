"""Modeling, leak-free CV pipelines, evaluation metrics, and RQ4 rule experiments.

Implements the modeling workflow defined in `docs/plan.md` (D4, D6, D7, D10)
and `docs/problem_definition.md` (RQ4, RQ5). All preprocessing, scaling,
encoding, SMOTE oversampling, and RQ4 rule mining run strictly inside CV folds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:
    from src import config, features
except ImportError:
    import config
    import features


_METRIC_KEYS = (
    "pr_auc",
    "roc_auc",
    "recall",
    "precision",
    "f1",
    "lift_at_20",
    "capture_at_20",
)


# ---------------------------------------------------------------------------
# 1. Evaluation metrics (D7)
# ---------------------------------------------------------------------------
def compute_lift_at_k(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    top_fraction: float = config.LIFT_TOP_FRACTION,
) -> tuple[float, float]:
    """Compute (Lift@k, Capture@k) for the top `top_fraction` highest-risk predictions."""
    if not 0 < top_fraction <= 1:
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")

    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    n_total = len(y_arr)
    if n_total == 0:
        raise ValueError("y_true must not be empty.")

    total_positives = int(y_arr.sum())
    if total_positives == 0:
        return 0.0, 0.0

    k = max(1, int(round(n_total * top_fraction)))
    top_idx = np.argsort(p_arr)[::-1][:k]
    top_positives = int(y_arr[top_idx].sum())

    base_rate = total_positives / n_total
    top_rate = top_positives / k
    lift = float(top_rate / base_rate)
    capture = float(top_positives / total_positives)
    return lift, capture


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_prob: Sequence[float] | np.ndarray | pd.Series,
    threshold: float = 0.5,
    top_fraction: float = config.LIFT_TOP_FRACTION,
) -> dict[str, float]:
    """Evaluate probabilistic churn predictions with D7 primary and secondary metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    y_pred = (p_arr >= threshold).astype(int)

    lift_at_k, capture_at_k = compute_lift_at_k(y_arr, p_arr, top_fraction=top_fraction)

    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_arr, p_arr)),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "lift_at_20": lift_at_k,
        "capture_at_20": capture_at_k,
    }


# ---------------------------------------------------------------------------
# 2. Preprocessing (leak-free ColumnTransformer)
# ---------------------------------------------------------------------------
def _is_binary_numeric(series: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(series):
        return False
    unique_vals = set(series.dropna().unique().tolist())
    return unique_vals.issubset({0, 1})


def identify_column_groups(
    X: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """Split columns of `X` into (continuous, binary_passthrough, categorical).

    Keeps `SeniorCitizen` and `rule_*` indicators in `binary_cols` so they are
    passed through unchanged instead of being standardized as continuous values.
    """
    continuous_candidates = set(config.NUMERIC_COLS) | {"n_addon"}

    continuous_cols: list[str] = []
    binary_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in X.columns:
        if col in continuous_candidates:
            continuous_cols.append(col)
        elif (
            col == "SeniorCitizen"
            or col.startswith("rule_")
            or pd.api.types.is_bool_dtype(X[col])
            or _is_binary_numeric(X[col])
        ):
            binary_cols.append(col)
        else:
            categorical_cols.append(col)

    return continuous_cols, binary_cols, categorical_cols


def build_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer tailored to the columns present in `X`."""
    continuous_cols, binary_cols, categorical_cols = identify_column_groups(X)

    transformers: list[tuple[str, Any, list[str]]] = []
    if continuous_cols:
        num_step: Any = StandardScaler() if scale_numeric else "passthrough"
        transformers.append(("num", num_step, continuous_cols))
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            )
        )

    if not transformers:
        raise ValueError("Input DataFrame `X` contains no usable feature columns.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# 3. Model registry & leak-free ImbPipeline
# ---------------------------------------------------------------------------
def compute_pos_weight(y: Sequence[int] | np.ndarray | pd.Series) -> float:
    """Compute negative-to-positive class ratio for `scale_pos_weight`."""
    y_arr = np.asarray(y, dtype=int)
    positives = int((y_arr == 1).sum())
    negatives = int((y_arr == 0).sum())
    if positives == 0:
        raise ValueError("Cannot compute pos_weight with zero positive samples.")
    return float(negatives / positives)


def get_model_registry(
    imbalance_strategy: str = "class_weight",
    pos_weight: float = 1.0,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Return baseline and tree-ensemble estimators configured for the given strategy.

    `imbalance_strategy` must be one of {'none', 'class_weight', 'smote'}.
    Class weighting is intentionally disabled under 'smote' to prevent
    double-weighting after synthetic oversampling inside each CV fold.
    """
    valid_strategies = {"none", "class_weight", "smote"}
    if imbalance_strategy not in valid_strategies:
        raise ValueError(
            f"imbalance_strategy must be one of {valid_strategies}, got {imbalance_strategy!r}"
        )

    use_weights = imbalance_strategy == "class_weight"
    class_weight = "balanced" if use_weights else None
    xgb_pos_weight = float(pos_weight) if use_weights else 1.0
    lgbm_pos_weight = float(pos_weight) if use_weights else 1.0

    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight=class_weight,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=xgb_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=lgbm_pos_weight,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def get_param_grids() -> dict[str, dict[str, list[Any]]]:
    """Return hyperparameter search spaces prefixed with `model__` for pipeline tuning."""
    return {
        "logistic_regression": {
            "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        },
        "decision_tree": {
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__min_samples_leaf": [10, 20, 40, 60],
        },
        "random_forest": {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [6, 8, 10, 14, None],
            "model__min_samples_leaf": [2, 5, 10, 20],
            "model__max_features": ["sqrt", "log2", 0.5],
        },
        "xgboost": {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1, 3, 5],
        },
        "lightgbm": {
            "model__n_estimators": [150, 250, 400],
            "model__num_leaves": [15, 31, 63],
            "model__max_depth": [-1, 4, 6, 8],
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__min_child_samples": [10, 20, 40],
            "model__subsample": [0.7, 0.85, 1.0],
        },
    }


def build_model_pipeline(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    use_smote: bool = False,
    scale_numeric: bool = True,
    random_state: int = config.RANDOM_STATE,
) -> ImbPipeline:
    """Build an imblearn Pipeline with preprocessing and optional in-fold SMOTE."""
    steps: list[tuple[str, Any]] = [
        ("preprocessor", build_preprocessor(X, scale_numeric=scale_numeric)),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("model", clone(estimator)))
    return ImbPipeline(steps=steps)


# ---------------------------------------------------------------------------
# 4. Stratified 5-Fold CV, threshold optimization & tuning
# ---------------------------------------------------------------------------
def _summarize_fold_metrics(fold_df: pd.DataFrame) -> dict[str, float]:
    summary: dict[str, float] = {}
    for metric in _METRIC_KEYS:
        summary[f"{metric}_mean"] = float(fold_df[metric].mean())
        summary[f"{metric}_std"] = float(fold_df[metric].std(ddof=1))
    return summary


def cross_validate_model(
    pipeline: ImbPipeline,
    X_train: pd.DataFrame,
    y_train: Sequence[int] | np.ndarray | pd.Series,
    n_splits: int = config.CV_FOLDS,
    threshold: float = 0.5,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Run Stratified K-Fold CV on training data and collect OOF probabilities."""
    y_series = pd.Series(np.asarray(y_train, dtype=int), index=X_train.index)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_probs = np.zeros(len(X_train), dtype=float)
    fold_records: list[dict[str, float | int]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_series), start=1):
        X_tr, y_tr = X_train.iloc[tr_idx], y_series.iloc[tr_idx]
        X_val, y_val = X_train.iloc[val_idx], y_series.iloc[val_idx]

        fold_pipe = clone(pipeline)
        fold_pipe.fit(X_tr, y_tr)
        val_probs = fold_pipe.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = val_probs

        metrics = evaluate_predictions(y_val, val_probs, threshold=threshold)
        fold_records.append({"fold": fold_idx, **metrics})

    fold_df = pd.DataFrame(fold_records)
    oof_metrics = evaluate_predictions(y_series, oof_probs, threshold=threshold)
    summary = _summarize_fold_metrics(fold_df)

    return {
        "oof_probs": oof_probs,
        "fold_metrics": fold_df,
        "oof_metrics": oof_metrics,
        "summary": summary,
    }


def find_optimal_threshold(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    oof_probs: Sequence[float] | np.ndarray | pd.Series,
    strategy: str = "min_recall",
    min_recall: float = config.TARGET_MIN_RECALL,
    grid_step: float = 0.01,
) -> tuple[float, dict[str, float]]:
    """Select decision threshold strictly from training OOF probabilities."""
    valid_strategies = {"min_recall", "max_f1"}
    if strategy not in valid_strategies:
        raise ValueError(f"strategy must be one of {valid_strategies}, got {strategy!r}")

    thresholds = np.round(np.arange(0.10, 0.9001, grid_step), 4)
    candidates = [evaluate_predictions(y_true, oof_probs, threshold=float(t)) for t in thresholds]

    if strategy == "min_recall":
        feasible = [c for c in candidates if c["recall"] >= min_recall]
        if feasible:
            best = max(feasible, key=lambda c: (c["f1"], c["threshold"]))
        else:
            best = max(candidates, key=lambda c: (c["recall"], c["f1"], c["threshold"]))
    else:
        best = max(candidates, key=lambda c: (c["f1"], c["recall"], c["threshold"]))

    return float(best["threshold"]), best


def compare_models_cv(
    X_train: pd.DataFrame,
    y_train: Sequence[int] | np.ndarray | pd.Series,
    strategies: Sequence[str] = ("none", "class_weight", "smote"),
    model_names: Sequence[str] | None = None,
    scale_numeric: bool = True,
    threshold_strategy: str = "min_recall",
    min_recall: float = config.TARGET_MIN_RECALL,
    n_splits: int = config.CV_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    """Benchmark models across imbalance strategies using Stratified 5-Fold CV."""
    y_arr = np.asarray(y_train, dtype=int)
    pos_weight = compute_pos_weight(y_arr)

    rows: list[dict[str, Any]] = []
    details: dict[tuple[str, str], dict[str, Any]] = {}

    for strategy in strategies:
        registry = get_model_registry(
            imbalance_strategy=strategy,
            pos_weight=pos_weight,
            random_state=random_state,
        )
        selected = list(registry.keys()) if model_names is None else list(model_names)
        use_smote = strategy == "smote"

        for name in selected:
            if name not in registry:
                raise KeyError(f"Unknown model name {name!r}; expected one of {list(registry)}")

            pipe = build_model_pipeline(
                registry[name],
                X_train,
                use_smote=use_smote,
                scale_numeric=scale_numeric,
                random_state=random_state,
            )
            cv_res = cross_validate_model(
                pipe,
                X_train,
                y_arr,
                n_splits=n_splits,
                threshold=0.5,
                random_state=random_state,
            )
            opt_thr, opt_metrics = find_optimal_threshold(
                y_arr,
                cv_res["oof_probs"],
                strategy=threshold_strategy,
                min_recall=min_recall,
            )
            cv_res["optimal_threshold"] = opt_thr
            cv_res["optimal_oof_metrics"] = opt_metrics
            details[(name, strategy)] = cv_res

            rows.append({
                "model": name,
                "strategy": strategy,
                **cv_res["summary"],
                "opt_threshold": opt_thr,
                "opt_recall": opt_metrics["recall"],
                "opt_precision": opt_metrics["precision"],
                "opt_f1": opt_metrics["f1"],
                "oof_pr_auc": cv_res["oof_metrics"]["pr_auc"],
                "oof_lift_at_20": cv_res["oof_metrics"]["lift_at_20"],
            })

    summary_df = (
        pd.DataFrame(rows)
        .sort_values("pr_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, details


def tune_model(
    pipeline: ImbPipeline,
    param_distributions: dict[str, Sequence[Any]],
    X_train: pd.DataFrame,
    y_train: Sequence[int] | np.ndarray | pd.Series,
    n_iter: int = 20,
    n_splits: int = config.CV_FOLDS,
    scoring: str = "average_precision",
    random_state: int = config.RANDOM_STATE,
    n_jobs: int = -1,
) -> RandomizedSearchCV:
    """Tune a leak-free ImbPipeline using Stratified K-Fold CV optimized for PR-AUC."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=clone(pipeline),
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=skf,
        refit=True,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    search.fit(X_train, np.asarray(y_train, dtype=int))
    return search


# ---------------------------------------------------------------------------
# 5. Final test evaluation, persistence & high-risk customer export
# ---------------------------------------------------------------------------
def fit_and_evaluate_test(
    pipeline: ImbPipeline,
    X_train: pd.DataFrame,
    y_train: Sequence[int] | np.ndarray | pd.Series,
    X_test: pd.DataFrame,
    y_test: Sequence[int] | np.ndarray | pd.Series,
    threshold: float,
) -> tuple[ImbPipeline, dict[str, float], np.ndarray]:
    """Fit pipeline on full training split and evaluate once on held-out test split."""
    fitted = clone(pipeline)
    fitted.fit(X_train, np.asarray(y_train, dtype=int))
    test_probs = fitted.predict_proba(X_test)[:, 1]
    metrics = evaluate_predictions(y_test, test_probs, threshold=threshold)
    return fitted, metrics, test_probs


def get_feature_names(fitted_pipeline: ImbPipeline) -> list[str]:
    """Extract transformed feature names from a fitted pipeline for SHAP interpretation."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    return [str(name) for name in preprocessor.get_feature_names_out()]


def save_model(
    pipeline: ImbPipeline,
    name: str,
    models_dir: str | Path = config.MODELS_DIR,
) -> Path:
    """Persist a fitted pipeline to `<models_dir>/<name>.joblib`."""
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = name if name.endswith(".joblib") else f"{name}.joblib"
    output_path = target_dir / filename
    joblib.dump(pipeline, output_path)
    return output_path


def load_model(
    name: str,
    models_dir: str | Path = config.MODELS_DIR,
) -> ImbPipeline:
    """Load a persisted pipeline from `<models_dir>/<name>.joblib`."""
    filename = name if name.endswith(".joblib") else f"{name}.joblib"
    model_path = Path(models_dir) / filename
    return joblib.load(model_path)


def export_high_risk_customers(
    test_df: pd.DataFrame,
    test_probs: Sequence[float] | np.ndarray | pd.Series,
    threshold: float,
    top_fraction: float = config.LIFT_TOP_FRACTION,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Rank test customers by predicted churn probability and assign risk tiers."""
    if not 0 < top_fraction <= 1:
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")

    probs = np.asarray(test_probs, dtype=float)
    if len(probs) != len(test_df):
        raise ValueError(
            f"Length mismatch: len(test_df)={len(test_df)} vs len(test_probs)={len(probs)}"
        )

    ranked = test_df.copy()
    ranked["churn_prob"] = probs
    ranked["pred_churn"] = np.where(probs >= threshold, config.POSITIVE_LABEL, config.NEGATIVE_LABEL)
    ranked = ranked.sort_values("churn_prob", ascending=False).reset_index(drop=True)
    ranked["risk_rank"] = np.arange(1, len(ranked) + 1)

    top_k = max(1, int(round(len(ranked) * top_fraction)))
    ranked["risk_tier"] = np.where(
        ranked["risk_rank"] <= top_k,
        "Top 20% High Risk",
        np.where(ranked["pred_churn"] == config.POSITIVE_LABEL, "Medium Risk", "Low Risk"),
    )

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        ranked.to_csv(out_file, index=False)

    return ranked


# ---------------------------------------------------------------------------
# 6. RQ4 experiment runner: in-fold rule mining + classification CV
# ---------------------------------------------------------------------------
def cross_validate_with_rules(
    estimator_factory: BaseEstimator | Callable[[], BaseEstimator],
    train_df: pd.DataFrame,
    mine_rules_fn: Callable[[pd.DataFrame], pd.DataFrame | Sequence[Sequence[str]]] | None,
    top_k: int = 20,
    mode: str = "combined",
    use_smote: bool = False,
    scale_numeric: bool = True,
    drop_total_charges: bool = False,
    n_splits: int = config.CV_FOLDS,
    threshold: float = 0.5,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Run Stratified K-Fold CV for RQ4 with rule mining strictly inside each train fold.

    Supports `mode` in {'raw', 'combined', 'rules_only'}.
    """
    valid_modes = {"raw", "combined", "rules_only"}
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {valid_modes}, got {mode!r}")
    if mode != "raw" and mine_rules_fn is None:
        raise ValueError(f"mine_rules_fn is required when mode={mode!r}")

    y_all = (train_df[config.TARGET_COL] == config.POSITIVE_LABEL).to_numpy(dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_probs = np.zeros(len(train_df), dtype=float)
    fold_records: list[dict[str, float | int]] = []
    fold_rule_counts: list[int] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(train_df, y_all), start=1):
        fold_tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        fold_val_df = train_df.iloc[val_idx].reset_index(drop=True)

        X_raw_tr, y_fold_tr = features.split_features_target(
            fold_tr_df, drop_total_charges=drop_total_charges
        )
        X_raw_val, y_fold_val = features.split_features_target(
            fold_val_df, drop_total_charges=drop_total_charges
        )

        if mode == "raw":
            X_fold_tr, X_fold_val = X_raw_tr, X_raw_val
            n_rules = 0
        else:
            disc = features.FeatureDiscretizer().fit(fold_tr_df)
            T_fold_tr = features.build_transaction_matrix(fold_tr_df, disc, include_target=True)
            T_fold_val = features.build_transaction_matrix(fold_val_df, disc, include_target=True)

            raw_rules = mine_rules_fn(T_fold_tr)
            if isinstance(raw_rules, pd.DataFrame):
                top_rules: Any = raw_rules.head(top_k)
                n_rules = len(top_rules)
            else:
                top_rules = list(raw_rules)[:top_k]
                n_rules = len(top_rules)

            R_tr = features.rules_to_features(T_fold_tr, top_rules)
            R_val = features.rules_to_features(T_fold_val, top_rules)

            if mode == "rules_only":
                if R_tr.empty:
                    raise ValueError(f"No rules generated in fold {fold_idx} for mode='rules_only'.")
                X_fold_tr, X_fold_val = R_tr, R_val
            else:
                X_fold_tr = pd.concat([X_raw_tr, R_tr], axis=1)
                X_fold_val = pd.concat([X_raw_val, R_val], axis=1)

        fold_rule_counts.append(n_rules)
        est = estimator_factory() if callable(estimator_factory) else clone(estimator_factory)
        fold_pipe = build_model_pipeline(
            est,
            X_fold_tr,
            use_smote=use_smote,
            scale_numeric=scale_numeric,
            random_state=random_state,
        )
        fold_pipe.fit(X_fold_tr, y_fold_tr)
        val_probs = fold_pipe.predict_proba(X_fold_val)[:, 1]
        oof_probs[val_idx] = val_probs

        metrics = evaluate_predictions(y_fold_val, val_probs, threshold=threshold)
        fold_records.append({"fold": fold_idx, "n_rules": n_rules, **metrics})

    fold_df = pd.DataFrame(fold_records)
    oof_metrics = evaluate_predictions(y_all, oof_probs, threshold=threshold)
    summary = _summarize_fold_metrics(fold_df)

    return {
        "mode": mode,
        "oof_probs": oof_probs,
        "fold_metrics": fold_df,
        "oof_metrics": oof_metrics,
        "summary": summary,
        "fold_rule_counts": fold_rule_counts,
    }


if __name__ == "__main__":
    df = features.add_tms_features(features.load_analysis_data())
    train_df, test_df = features.get_train_test_split(df)
    X_train, y_train = features.split_features_target(train_df)

    summary_df, _ = compare_models_cv(
        X_train,
        y_train,
        strategies=("class_weight",),
    )
    cols = ["model", "strategy", "pr_auc_mean", "roc_auc_mean", "opt_threshold", "opt_recall", "opt_f1", "oof_lift_at_20"]
    print(summary_df[cols].to_string(index=False))
