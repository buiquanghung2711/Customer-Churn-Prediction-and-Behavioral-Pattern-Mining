"""Reusable visualizations for the services, contract, billing and numerical EDA."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PALETTE = {"No": "#4C7892", "Yes": "#C96F68"}
CUSTOMER_COLOR = "#456F85"
CHURN_COLOR = "#C96F68"


def _save(fig, save_path=None, dpi=160):
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return fig


def _base_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#D8E0E5",
        "axes.labelcolor": "#263746",
        "text.color": "#263746",
        "grid.color": "#E9EEF1",
        "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans",
    })


def plot_churn_rate(stats, feature, save_path=None, ax=None):
    """Plot churn rate by category for one feature."""
    subset = stats.loc[stats["Feature"].eq(feature)].copy()
    if subset.empty:
        raise ValueError(f"No rows found for feature: {feature}")
    own_ax = ax is None
    if own_ax:
        _base_style()
        fig, ax = plt.subplots(figsize=(9, 5.5))
    else:
        fig = ax.figure
    sns.barplot(data=subset, x="Category", y="ChurnRate",
                color=CHURN_COLOR, errorbar=None, ax=ax)
    ax.set(title=f"Customer Churn Rate by {feature}",
           xlabel=feature, ylabel="Churn rate (%)")
    ax.set_ylim(0, max(5, subset["ChurnRate"].max() * 1.18))
    ax.tick_params(axis="x", rotation=18)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=10)
    sns.despine(ax=ax)
    if own_ax:
        fig.tight_layout()
        _save(fig, save_path)
    return ax


def plot_customer_distribution(stats, feature, save_path=None, ax=None):
    """Plot customer counts by category for one feature."""
    subset = stats.loc[stats["Feature"].eq(feature)].copy()
    if subset.empty:
        raise ValueError(f"No rows found for feature: {feature}")
    own_ax = ax is None
    if own_ax:
        _base_style()
        fig, ax = plt.subplots(figsize=(9, 5.5))
    else:
        fig = ax.figure
    sns.barplot(data=subset, x="Category", y="Customers",
                color=CUSTOMER_COLOR, errorbar=None, ax=ax)
    ax.set(title=f"Customer Distribution by {feature}",
           xlabel=feature, ylabel="Number of customers")
    ax.tick_params(axis="x", rotation=18)
    for container in ax.containers:
        ax.bar_label(container, fmt="%,.0f", padding=3, fontsize=10)
    sns.despine(ax=ax)
    if own_ax:
        fig.tight_layout()
        _save(fig, save_path)
    return ax


def plot_feature_grouped_churn(stats, features, save_path=None,
                               title="Customer Churn Rate by Add-on Services"):
    """Compare churn rates for No/Yes subscription groups across features."""
    subset = stats.loc[
        stats["Feature"].isin(features) & stats["Category"].isin(["No", "Yes"])
    ].copy()
    if subset.empty:
        raise ValueError("No No/Yes comparison rows available.")
    _base_style()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=subset, x="Feature", y="ChurnRate", hue="Category",
                hue_order=["No", "Yes"], palette=PALETTE,
                errorbar=None, ax=ax)
    ax.set(title=title, xlabel="", ylabel="Churn rate (%)")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(title="Service subscription", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=2, fontsize=8)
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, save_path)
    return ax


def plot_numeric_distributions(df, columns, save_path=None):
    """Plot density-normalized histograms split by churn."""
    _base_style()
    fig, axes = plt.subplots(1, len(columns), figsize=(6 * len(columns), 4.5))
    if len(columns) == 1:
        axes = [axes]
    for ax, column in zip(axes, columns):
        sns.histplot(data=df, x=column, hue="Churn", stat="density",
                     common_norm=False, bins=30, element="step",
                     fill=True, alpha=0.22, palette=PALETTE, ax=ax)
        ax.set(title=f"Distribution of {column} by Churn", ylabel="Density")
    fig.tight_layout()
    _save(fig, save_path)
    return axes


def plot_numeric_boxplots(df, columns, save_dir=None):
    """Create one boxplot per numeric variable, split by churn."""
    _base_style()
    axes = []
    for column in columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=df, x="Churn", y=column, order=["No", "Yes"],
                    palette=PALETTE, width=0.55, ax=ax)
        ax.set(title=f"{column} Comparison by Churn",
               xlabel="Churn", ylabel=column)
        sns.despine(ax=ax)
        fig.tight_layout()
        path = Path(save_dir) / f"{column.lower()}_by_churn_boxplot.png" if save_dir else None
        _save(fig, path)
        axes.append(ax)
    return axes


def plot_tenure_group_churn(tenure_stats, save_path=None):
    """Plot churn rate across predefined tenure groups."""
    _base_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(data=tenure_stats, x="TenureGroup", y="ChurnRate",
                color=CHURN_COLOR, errorbar=None, ax=ax)
    ax.set(title="Customer Churn Rate by Tenure Group",
           xlabel="Tenure group (months)", ylabel="Churn rate (%)")
    ax.set_ylim(0, tenure_stats["ChurnRate"].max() * 1.18)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)
    sns.despine(ax=ax)
    fig.tight_layout()
    _save(fig, save_path)
    return ax
