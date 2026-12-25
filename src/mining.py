"""Behavioral pattern mining for churn (K2).

Implements the pipeline described in `docs/pattern_mining_approach.md`:

    B2  FP-Growth frequent itemsets on the TRAIN transaction matrix
    B3  Class association rules  X -> Churn=Yes  (and X -> Churn=No)
    B4a Minimum-improvement pruning (delta = config.MIN_IMPROVEMENT)
    B4b One-sided Fisher exact test with Bonferroni correction
    B5  Holdout validation on the TEST transaction matrix
    B7  Contrast (emerging) patterns, subgroup discovery, sensitivity check,
        and greedy selection of non-overlapping behavioral segments

Transaction matrices come from `src.features.build_transaction_matrix`
(train-fitted discretizer, structural "No ... service" items removed), so this
module never sees raw numeric columns and never fits anything on test data.

Public entry point for RQ4 (modeling, Hưng):

    rules = mine_churn_rules(T_train_fold)          # mine inside each CV fold
    X_rules = rules_to_features(T_any, rules)       # from src.features
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from scipy.stats import fisher_exact

try:
    from src import config
    from src.features import (
        FeatureDiscretizer,
        add_tms_features,
        build_transaction_matrix,
        get_train_test_split,
        load_analysis_data,
    )
except ImportError:
    import config
    from features import (
        FeatureDiscretizer,
        add_tms_features,
        build_transaction_matrix,
        get_train_test_split,
        load_analysis_data,
    )


CHURN_YES = f"{config.TARGET_COL}={config.POSITIVE_LABEL}"
CHURN_NO = f"{config.TARGET_COL}={config.NEGATIVE_LABEL}"
TARGET_ITEMS = (CHURN_YES, CHURN_NO)

# Family-wise significance level before Bonferroni correction (B4b).
# Proposed for src/config.py as FISHER_ALPHA.
FISHER_ALPHA = 0.05

RULE_COLUMNS = [
    "rule",
    "n_items",
    "antecedents",
    "consequent",
    "n_customers",
    "n_target",
    "support",
    "coverage",
    "confidence",
    "lift",
    "leverage",
    "improvement",
    "p_value",
]


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def prepare_mining_data(
    discretizer: FeatureDiscretizer | None = None,
) -> dict[str, object]:
    """Load the analysis set, split 70/30 and build train/test transactions.

    Uses the canonical split from `src.features` so rows match the modeling
    experiments exactly (4,922 train / 2,110 test).
    """
    df = add_tms_features(load_analysis_data())
    train_df, test_df = get_train_test_split(df)

    assert len(train_df) == config.EXPECTED_TRAIN_ROWS
    assert len(test_df) == config.EXPECTED_TEST_ROWS

    discretizer = discretizer or FeatureDiscretizer()
    discretizer.fit(train_df)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "discretizer": discretizer,
        "T_train": build_transaction_matrix(train_df, discretizer),
        "T_test": build_transaction_matrix(test_df, discretizer),
    }


def feature_items(T: pd.DataFrame) -> list[str]:
    """Return the item columns that describe customers (target items removed)."""
    return [c for c in T.columns if c not in TARGET_ITEMS]


# ---------------------------------------------------------------------------
# B2 - frequent itemsets
# ---------------------------------------------------------------------------
def mine_frequent_itemsets(
    T: pd.DataFrame,
    min_support: float = config.MIN_SUPPORT,
    max_len: int = config.MAX_ITEMSET_LEN,
) -> pd.DataFrame:
    """Run FP-Growth and return itemsets as frozensets with their support."""
    itemsets = fpgrowth(T, min_support=min_support, use_colnames=True, max_len=max_len)
    itemsets["itemsets"] = itemsets["itemsets"].apply(frozenset)
    return itemsets.reset_index(drop=True)


def _support_lookup(itemsets: pd.DataFrame) -> dict[frozenset, float]:
    return dict(zip(itemsets["itemsets"], itemsets["support"]))


# ---------------------------------------------------------------------------
# B3 - class association rules
# ---------------------------------------------------------------------------
def generate_class_rules(
    itemsets: pd.DataFrame,
    target: str = CHURN_YES,
    n_rows: int | None = None,
    min_confidence: float = config.MIN_CONFIDENCE,
    min_lift: float = config.MIN_LIFT,
) -> pd.DataFrame:
    """Build rules X -> target from itemsets that contain the target item.

    Every rule is read straight from the itemset table: support(X u target)
    and support(X) are both frequent because X u target is frequent.
    """
    supp = _support_lookup(itemsets)
    target_key = frozenset([target])
    if target_key not in supp:
        raise ValueError(f"Target item {target!r} is not frequent; lower min_support.")
    base_rate = supp[target_key]

    records = []
    for items, s_xy in supp.items():
        if target not in items or len(items) < 2:
            continue
        antecedent = items - target_key
        if any(t in antecedent for t in TARGET_ITEMS):
            continue
        s_x = supp[antecedent]
        confidence = s_xy / s_x
        lift = confidence / base_rate
        if confidence < min_confidence or lift < min_lift:
            continue
        records.append(
            {
                "antecedents": antecedent,
                "consequent": target,
                "n_items": len(antecedent),
                "support": s_xy,
                "coverage": s_x,
                "confidence": confidence,
                "lift": lift,
                "leverage": s_xy - s_x * base_rate,
            }
        )

    rules = pd.DataFrame(records)
    if rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    if n_rows is not None:
        # n_customers = customers matching the antecedent (group size);
        # n_target = those of them who also have the target label.
        rules["n_customers"] = np.rint(rules["coverage"] * n_rows).astype(int)
        rules["n_target"] = np.rint(rules["support"] * n_rows).astype(int)
    rules["rule"] = rules["antecedents"].apply(format_itemset)
    rules.attrs["base_rate"] = base_rate
    return rules.sort_values(["lift", "support"], ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# B4a - minimum improvement
# ---------------------------------------------------------------------------
def min_improvement_filter(
    rules: pd.DataFrame,
    itemsets: pd.DataFrame,
    delta: float = config.MIN_IMPROVEMENT,
) -> pd.DataFrame:
    """Keep a rule only if it beats every more general rule by at least delta.

    "More general" means any proper subset of the antecedent, including the
    empty set (whose confidence is the base rate). Bayardo et al. (2000).
    """
    if rules.empty:
        return rules
    supp = _support_lookup(itemsets)
    target = rules["consequent"].iloc[0]
    target_key = frozenset([target])
    base_rate = supp[target_key]

    def best_general_confidence(antecedent: frozenset) -> float:
        best = base_rate
        items = sorted(antecedent)
        for k in range(1, len(items)):
            for subset in combinations(items, k):
                s = frozenset(subset)
                best = max(best, supp[s | target_key] / supp[s])
        return best

    out = rules.copy()
    out["improvement"] = out["confidence"] - out["antecedents"].apply(best_general_confidence)
    out = out[out["improvement"] >= delta]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# B4b - Fisher exact test with Bonferroni correction
# ---------------------------------------------------------------------------
def covers(T: pd.DataFrame, antecedent: Iterable[str]) -> np.ndarray:
    """Boolean mask of rows that contain every item of the antecedent."""
    return T[list(antecedent)].all(axis=1).to_numpy()


def fisher_filter(
    rules: pd.DataFrame,
    T: pd.DataFrame,
    alpha: float = FISHER_ALPHA,
) -> pd.DataFrame:
    """One-sided Fisher exact test per rule, Bonferroni-corrected.

    H1: the target rate inside the antecedent group is higher than outside it.
    """
    if rules.empty:
        return rules
    target = rules["consequent"].iloc[0]
    y = T[target].to_numpy()

    p_values = []
    for antecedent in rules["antecedents"]:
        m = covers(T, antecedent)
        table = [
            [int((m & y).sum()), int((m & ~y).sum())],
            [int((~m & y).sum()), int((~m & ~y).sum())],
        ]
        p_values.append(fisher_exact(table, alternative="greater")[1])

    out = rules.copy()
    out["p_value"] = p_values
    out.attrs["bonferroni_alpha"] = alpha / len(out)
    out = out[out["p_value"] < alpha / len(out)]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# B5 - holdout validation
# ---------------------------------------------------------------------------
def holdout_check(
    rules: pd.DataFrame,
    T_test: pd.DataFrame,
    min_confidence: float = config.MIN_CONFIDENCE,
    min_match: int = config.HOLDOUT_MIN_MATCH,
) -> pd.DataFrame:
    """Re-measure each rule on the test set and flag the ones that still hold.

    A rule holds when it covers at least `min_match` test customers and its
    test confidence is still at least `min_confidence`.
    """
    if rules.empty:
        return rules
    target = rules["consequent"].iloc[0]
    y = T_test[target].to_numpy()
    base_rate = y.mean()

    n_match, conf, lift = [], [], []
    for antecedent in rules["antecedents"]:
        m = covers(T_test, antecedent)
        n = int(m.sum())
        c = float(y[m].mean()) if n else np.nan
        n_match.append(n)
        conf.append(c)
        lift.append(c / base_rate if n else np.nan)

    out = rules.copy()
    out["test_n_customers"] = n_match
    out["test_confidence"] = conf
    out["test_lift"] = lift
    out["holds_on_test"] = (out["test_n_customers"] >= min_match) & (
        out["test_confidence"] >= min_confidence
    )
    return out


# ---------------------------------------------------------------------------
# Full rule pipeline (B2-B5) and the RQ4 entry point
# ---------------------------------------------------------------------------
def run_rule_pipeline(
    T_train: pd.DataFrame,
    T_test: pd.DataFrame | None = None,
    target: str = CHURN_YES,
    min_confidence: float | None = None,
    min_lift: float | None = None,
    itemsets: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run B2-B5 for one target and return (rules, funnel).

    `funnel` counts how many rules survive each step, for the report.
    Defaults: Churn=Yes uses MIN_CONFIDENCE / MIN_LIFT; Churn=No uses
    RETENTION_MIN_CONFIDENCE and no lift floor.
    """
    if min_confidence is None:
        min_confidence = (
            config.MIN_CONFIDENCE if target == CHURN_YES else config.RETENTION_MIN_CONFIDENCE
        )
    if min_lift is None:
        min_lift = config.MIN_LIFT if target == CHURN_YES else 1.0

    if itemsets is None:
        itemsets = mine_frequent_itemsets(T_train)

    funnel = [("Frequent itemsets", len(itemsets))]
    rules = generate_class_rules(
        itemsets, target, n_rows=len(T_train),
        min_confidence=min_confidence, min_lift=min_lift,
    )
    funnel.append(("Rules after confidence / lift", len(rules)))
    rules = min_improvement_filter(rules, itemsets)
    funnel.append(("After minimum improvement", len(rules)))
    rules = fisher_filter(rules, T_train)
    funnel.append(("After Fisher + Bonferroni", len(rules)))

    if T_test is not None:
        rules = holdout_check(rules, T_test, min_confidence=min_confidence)
        funnel.append(("Holds on test set", int(rules["holds_on_test"].sum()) if len(rules) else 0))

    funnel_df = pd.DataFrame(funnel, columns=["step", "count"])
    funnel_df.insert(0, "target", target)
    return rules, funnel_df


def mine_churn_rules(
    T_train: pd.DataFrame,
    top_k: int | None = None,
) -> pd.DataFrame:
    """Mine Churn=Yes rules from a training (fold) matrix only - for RQ4.

    Call this INSIDE each CV fold so rules never see validation rows, then
    encode them with `src.features.rules_to_features`. Returns rules sorted by
    lift; `top_k` keeps only the strongest ones.
    """
    rules, _ = run_rule_pipeline(T_train, T_test=None, target=CHURN_YES)
    return rules.head(top_k) if top_k else rules


# ---------------------------------------------------------------------------
# B7 - contrast (emerging) patterns
# ---------------------------------------------------------------------------
def mine_contrast_patterns(
    T: pd.DataFrame,
    target: str = CHURN_YES,
    min_support: float = config.MIN_SUPPORT,
    min_growth: float = config.CONTRAST_MIN_GROWTH_RATE,
    max_len: int = config.MAX_ITEMSET_LEN - 1,
) -> pd.DataFrame:
    """Minimal emerging patterns of the `target` group versus the other group.

    growth_rate = support(X | target group) / support(X | other group).
    A pattern is kept only if no proper subset already reaches `min_growth`
    (minimal patterns, Dong & Li 1999), which removes most redundant variants.
    """
    items = feature_items(T)
    in_group = T[target].to_numpy()
    G, O = T.loc[in_group, items], T.loc[~in_group, items]

    itemsets = mine_frequent_itemsets(G, min_support=min_support, max_len=max_len)
    other_support = {
        s: float(O[list(s)].all(axis=1).mean()) for s in itemsets["itemsets"]
    }

    records = []
    for s, sup_g in zip(itemsets["itemsets"], itemsets["support"]):
        sup_o = other_support[s]
        growth = np.inf if sup_o == 0 else sup_g / sup_o
        records.append((s, len(s), sup_g, sup_o, growth))
    cand = pd.DataFrame(
        records, columns=["itemset", "n_items", "support_target", "support_other", "growth_rate"]
    )
    cand = cand[cand["growth_rate"] >= min_growth].sort_values("n_items")

    accepted: list[frozenset] = []
    for s in cand["itemset"]:
        if not any(a < s for a in accepted):
            accepted.append(s)

    out = cand[cand["itemset"].isin(accepted)].copy()
    out.insert(0, "pattern", out["itemset"].apply(format_itemset))
    out.insert(1, "target_group", target)
    return out.sort_values("growth_rate", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# B7 - subgroup discovery (pysubgroup, WRAcc, beam search)
# ---------------------------------------------------------------------------
def run_subgroup_discovery(
    T_train: pd.DataFrame,
    T_test: pd.DataFrame | None = None,
    target: str = CHURN_YES,
    depth: int = config.SUBGROUP_DEPTH,
    top_k: int = config.SUBGROUP_TOP_K,
    beam_width: int = 50,
) -> pd.DataFrame:
    """Find the top-k subgroups by WRAcc = P(X) * (P(target|X) - P(target))."""
    import pysubgroup as ps

    items = feature_items(T_train)
    data = T_train[items + [target]]
    search_space = [ps.EqualitySelector(col, True) for col in items]
    task = ps.SubgroupDiscoveryTask(
        data,
        ps.BinaryTarget(target, True),
        search_space,
        result_set_size=top_k,
        depth=depth,
        qf=ps.WRAccQF(),
    )
    result = ps.BeamSearch(beam_width=beam_width).execute(task)

    base_train = T_train[target].mean()
    records = []
    for quality, description, *_ in result.results:
        antecedent = frozenset(sel.attribute_name for sel in description.selectors)
        m = covers(T_train, antecedent)
        rate = float(T_train.loc[m, target].mean())
        row = {
            "subgroup": format_itemset(antecedent),
            "antecedents": antecedent,
            "n_items": len(antecedent),
            "n_customers": int(m.sum()),
            "coverage": float(m.mean()),
            "target_rate": rate,
            "lift": rate / base_train,
            "wracc": float(quality),
        }
        if T_test is not None:
            mt = covers(T_test, antecedent)
            row["test_n_customers"] = int(mt.sum())
            row["test_target_rate"] = float(T_test.loc[mt, target].mean()) if mt.any() else np.nan
        records.append(row)

    return pd.DataFrame(records).sort_values("wracc", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# B7 - sensitivity to the discretization
# ---------------------------------------------------------------------------
class QuartileTenureDiscretizer(FeatureDiscretizer):
    """Alternative binning: tenure by train quartiles instead of business bins."""

    def fit(self, train_df: pd.DataFrame) -> QuartileTenureDiscretizer:
        super().fit(train_df)
        q = np.quantile(train_df["tenure"].to_numpy(dtype=float), [0.25, 0.5, 0.75])
        self.tenure_edges_ = [-np.inf, *map(float, q), np.inf]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = super().transform(df)
        out["tenure_bin"] = pd.cut(
            out["tenure"], bins=self.tenure_edges_, labels=["Q1", "Q2", "Q3", "Q4"], right=True
        )
        return out


def sensitivity_check(
    rules: pd.DataFrame,
    T_train: pd.DataFrame,
    rules_alt: pd.DataFrame,
    T_train_alt: pd.DataFrame,
    min_jaccard: float = 0.7,
) -> pd.DataFrame:
    """Match each rule to its closest alternative-binning rule by customers covered.

    Item names differ between binnings, so rules are compared through the set
    of train customers they cover (Jaccard). A rule is stable when an
    alternative rule covers mostly the same customers (>= min_jaccard).
    """
    alt_masks = [covers(T_train_alt, a) for a in rules_alt["antecedents"]]
    best_j, best_rule, best_conf = [], [], []
    for antecedent in rules["antecedents"]:
        m = covers(T_train, antecedent)
        scores = [(m & a).sum() / (m | a).sum() for a in alt_masks] or [0.0]
        i = int(np.argmax(scores))
        best_j.append(float(scores[i]))
        best_rule.append(rules_alt["rule"].iloc[i] if alt_masks else None)
        best_conf.append(float(rules_alt["confidence"].iloc[i]) if alt_masks else np.nan)

    out = rules[["rule", "support", "confidence", "lift"]].copy()
    out["alt_best_rule"] = best_rule
    out["alt_confidence"] = best_conf
    out["jaccard"] = best_j
    out["stable"] = out["jaccard"] >= min_jaccard
    return out


# ---------------------------------------------------------------------------
# Segments - greedy selection of non-overlapping rules
# ---------------------------------------------------------------------------
def select_segments(
    rules: pd.DataFrame,
    T: pd.DataFrame,
    k: int = 6,
    max_overlap: float = 0.5,
    sort_by: str = "lift",
) -> pd.DataFrame:
    """Pick up to k rules whose customer groups overlap little.

    Rules are visited from strongest to weakest; a rule is skipped if more
    than `max_overlap` of the smaller group is already in a chosen group
    (overlap coefficient |A n B| / min(|A|, |B|)). This also rejects a rule
    that is just a narrower variant of a chosen one. The result is the
    shortlist the team names and profiles as segments.
    """
    chosen, masks = [], []
    for antecedent in rules.sort_values(sort_by, ascending=False)["antecedents"]:
        m = covers(T, antecedent)
        if all((m & p).sum() / min(m.sum(), p.sum()) <= max_overlap for p in masks):
            chosen.append(antecedent)
            masks.append(m)
        if len(chosen) == k:
            break
    out = rules.set_index("antecedents").loc[chosen].reset_index()
    out.insert(0, "segment", [f"S{i + 1}" for i in range(len(out))])
    return out


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def format_itemset(items: Iterable[str]) -> str:
    """Stable, human-readable antecedent: items sorted and joined by ' & '."""
    return " & ".join(sorted(items))


def parse_itemset(text: str) -> frozenset:
    """Inverse of `format_itemset` - used when reading rules back from CSV."""
    return frozenset(s.strip() for s in str(text).split(" & ") if s.strip())


def save_rules(rules: pd.DataFrame, path: str | Path) -> Path:
    """Write rules to CSV with antecedents as text (no frozenset objects)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = rules.copy()
    for col in ("antecedents", "itemset"):
        if col in out.columns:
            out = out.drop(columns=col)
    out.to_csv(path, index=False)
    return path


def load_rules(path: str | Path, column: str = "rule") -> list[frozenset]:
    """Read a rules CSV and return antecedents ready for `rules_to_features`."""
    return [parse_itemset(t) for t in pd.read_csv(path)[column]]


if __name__ == "__main__":
    data = prepare_mining_data()
    T_train, T_test = data["T_train"], data["T_test"]
    itemsets = mine_frequent_itemsets(T_train)

    churn_rules, churn_funnel = run_rule_pipeline(T_train, T_test, CHURN_YES, itemsets=itemsets)
    ret_rules, ret_funnel = run_rule_pipeline(T_train, T_test, CHURN_NO, itemsets=itemsets)

    print(pd.concat([churn_funnel, ret_funnel]).to_string(index=False))
    print()
    cols = ["rule", "n_customers", "support", "confidence", "lift", "test_confidence"]
    print(churn_rules[cols].head(10).to_string(index=False))
