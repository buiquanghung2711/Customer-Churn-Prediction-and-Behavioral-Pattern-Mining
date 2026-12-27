
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

try:
    from src import config
except ImportError:
    import config


COLORS = {
    "churn": "#D95F59",
    "retained": "#3986A8",
    "primary": "#376B8C",
    "secondary": "#83A9B8",
    "accent": "#E6A45B",
    "neutral": "#AAB4BE",
    "background": "#FFFFFF",
    "text": "#263746",
}

PALETTE = [COLORS["retained"], COLORS["churn"]]

DPI = 300
FIGSIZE = (10, 6)


def set_plot_style():
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=1.0,
    )

    plt.rcParams.update({
        "figure.figsize": FIGSIZE,
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelcolor": COLORS["text"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": COLORS["text"],
        "axes.edgecolor": "#D9E0E5",
        "grid.color": "#E9EDF0",
        "grid.alpha": 0.8,
        "figure.facecolor": COLORS["background"],
        "axes.facecolor": COLORS["background"],
    })


def save_figure(fig, filename, output_dir=None):
    output_dir = Path(output_dir or config.FIGURES_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / filename

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    return path


def add_bar_labels(ax, fmt="{:.1f}%", padding=3):
    for container in ax.containers:
        labels = []

        for bar in container:
            height = bar.get_height()

            if not np.isfinite(height):
                labels.append("")
            else:
                labels.append(fmt.format(height))

        ax.bar_label(
            container,
            labels=labels,
            padding=padding,
            fontsize=9,
        )


def plot_churn_rate(
    data,
    feature,
    ax=None,
    order=None,
    title=None,
    ylabel="Churn rate (%)",
):
    if ax is None:
        fig, ax = plt.subplots(figsize=FIGSIZE)
    else:
        fig = ax.figure

    churn_rate = (
        data.groupby(feature, observed=True)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .rename("ChurnRate")
        .reset_index()
    )

    if order is not None:
        churn_rate[feature] = churn_rate[feature].astype(str)
        churn_rate = (
            churn_rate.set_index(feature)
            .reindex(order)
            .dropna()
            .reset_index()
        )

    sns.barplot(
        data=churn_rate,
        x=feature,
        y="ChurnRate",
        color=COLORS["churn"],
        ax=ax,
    )

    ax.set_title(title or f"Churn Rate by {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)

    add_bar_labels(ax)

    sns.despine(ax=ax)
    fig.tight_layout()

    return fig, ax


def plot_numeric_distribution(
    data,
    feature,
    hue="Churn",
    title=None,
    xlabel=None,
    ax=None,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=FIGSIZE)
    else:
        fig = ax.figure

    sns.histplot(
        data=data,
        x=feature,
        hue=hue,
        stat="density",
        common_norm=False,
        element="step",
        fill=True,
        alpha=0.20,
        palette={
            "No": COLORS["retained"],
            "Yes": COLORS["churn"],
        },
        ax=ax,
    )

    ax.set_title(title or f"Distribution of {feature} by Churn")
    ax.set_xlabel(xlabel or feature)
    ax.set_ylabel("Density")

    sns.despine(ax=ax)
    fig.tight_layout()

    return fig, ax


def plot_boxplot(
    data,
    feature,
    hue="Churn",
    title=None,
    ax=None,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=FIGSIZE)
    else:
        fig = ax.figure

    sns.boxplot(
        data=data,
        x=hue,
        y=feature,
        hue=hue,
        palette={
            "No": COLORS["retained"],
            "Yes": COLORS["churn"],
        },
        legend=False,
        ax=ax,
    )

    ax.set_title(title or f"{feature} by Churn")
    ax.set_xlabel("Churn")
    ax.set_ylabel(feature)

    sns.despine(ax=ax)
    fig.tight_layout()

    return fig, ax


set_plot_style()
