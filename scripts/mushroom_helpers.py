from __future__ import annotations

from pathlib import Path
from typing import Any
import io
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


def load_data(
    csv_path: Path,
    data_url: str,
    csv_inside_zip: str,
    target_column: str,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Download the dataset if needed, then return features X and numeric target y."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(data_url, timeout=60).read()))
        with archive.open(csv_inside_zip) as f:
            pd.read_csv(f, sep=";").to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path)
    y = df[target_column].map({"e": 0, "p": 1}).astype("int64")
    X = df[feature_columns].copy()
    return X, y


def evaluate_on_test(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    positive_label: int,
) -> dict[str, Any]:
    """Compute final test metrics and confusion matrix for one fitted pipeline."""
    y_pred = estimator.predict(X_test)

    metrics_df = pd.DataFrame([{
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_poisonous": precision_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
        "recall_poisonous": recall_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
        "f1_poisonous": f1_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
    }])

    confusion_df = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=[0, 1]),
        index=["actual_edible", "actual_poisonous"],
        columns=["pred_edible", "pred_poisonous"],
    )

    return {"metrics_df": metrics_df, "confusion_df": confusion_df}


def plot_cv_f1_by_hyperparams(
    cv_results_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    """Errorbar plot of mean test F1 per hyperparameter combination."""
    param_columns = [c for c in cv_results_df.columns if c.startswith("param_model__")]

    def short_label(row: pd.Series) -> str:
        parts = []
        for column in param_columns:
            value = row[column]
            if pd.isna(value):
                value_str = "None"
            elif isinstance(value, float) and float(value).is_integer():
                value_str = str(int(value))
            else:
                value_str = str(value)
            parts.append(f"{column.replace('param_model__', '')}={value_str}")
        return "\n".join(parts)

    plot_df = cv_results_df.copy()
    plot_df["combo_label"] = plot_df.apply(short_label, axis=1)
    plot_df = plot_df.sort_values(by="mean_test_f1_poisonous", ascending=False).reset_index(drop=True)

    x = np.arange(len(plot_df))
    means = plot_df["mean_test_f1_poisonous"].to_numpy()
    stds = plot_df["std_test_f1_poisonous"].to_numpy()
    best_mask = (plot_df["rank_test_f1_poisonous"] == plot_df["rank_test_f1_poisonous"].min()).to_numpy()

    fig, ax = plt.subplots(figsize=(max(9, 0.7 * len(plot_df) + 4), 6))
    ax.plot(x, means, color="#4c78a8", linestyle="--", alpha=0.5, zorder=1)
    ax.errorbar(
        x[~best_mask],
        means[~best_mask],
        yerr=stds[~best_mask],
        fmt="o",
        markersize=9,
        color="#4c78a8",
        ecolor="#4c78a8",
        elinewidth=1.3,
        capsize=4,
        zorder=2,
        label="Kombination (mean +/- std over 5 folds)",
    )
    ax.scatter(
        x[best_mask],
        means[best_mask],
        marker="*",
        s=350,
        color="gold",
        edgecolors="#d62728",
        linewidths=1.5,
        zorder=4,
        label=f"Bedste (F1={float(means[best_mask][0]):.5f})",
    )

    for xi, yi in zip(x, means):
        ax.annotate(
            f"{yi:.5f}",
            xy=(xi, yi),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color="#333333",
        )

    span = max(float((means + stds).max() - (means - stds).min()), 1e-5)
    ax.set_ylim(
        max(0.0, float((means - stds).min()) - 0.25 * span),
        min(1.0005, float((means + stds).max()) + 0.25 * span),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["combo_label"], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Hyperparameter-kombination (sorteret efter F1)")
    ax.set_ylabel("Gennemsnitlig F1 (poisonous) over 5 folds")
    ax.set_title(f"CV F1 pr. hyperparameter-kombination - {model_name} (zoomet y-akse)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_permutation_importance(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    output_path: Path,
    positive_label: int,
    random_state: int,
    n_repeats: int = 2,
    top_n: int = 10,
    sample_size: int = 3000,
) -> pd.DataFrame:
    """Plot feature importance as mean F1 drop after shuffling each original feature."""
    if len(X_test) > sample_size:
        X_importance = X_test.sample(n=sample_size, random_state=random_state)
        y_importance = y_test.loc[X_importance.index]
    else:
        X_importance = X_test
        y_importance = y_test

    scorer = make_scorer(f1_score, pos_label=positive_label, zero_division=0)
    result = permutation_importance(
        estimator,
        X_importance,
        y_importance,
        scoring=scorer,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    importance_df = (
        pd.DataFrame({
            "feature": X_importance.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        })
        .sort_values(by="importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    plot_df = importance_df.head(top_n).sort_values(by="importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.45 * len(plot_df) + 1.5)))
    ax.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        color="#4c78a8",
        ecolor="#555555",
        capsize=3,
    )
    ax.set_xlabel("Mean F1 drop after shuffling feature")
    ax.set_title(f"Top permutation importances - {model_name} (n={len(X_importance)})")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return importance_df


def save_artifacts(
    model_name: str,
    estimator: Pipeline,
    cv_results_df: pd.DataFrame,
    evaluation: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    results_dir: Path,
    figures_dir: Path,
    positive_label: int,
    random_state: int,
) -> None:
    """Persist CV results, final test metrics, and diagnostic plots."""
    cv_results_df.to_csv(results_dir / f"{model_name}_cv_results.csv", index=False)
    evaluation["metrics_df"].to_csv(results_dir / f"{model_name}_test_metrics.csv", index=False)
    evaluation["confusion_df"].to_csv(results_dir / f"{model_name}_confusion_matrix.csv")
    plot_cv_f1_by_hyperparams(
        cv_results_df,
        model_name,
        figures_dir / f"{model_name}_cv_f1_by_hyperparams.png",
    )
    importance_df = plot_permutation_importance(
        estimator,
        X_test,
        y_test,
        model_name,
        figures_dir / f"{model_name}_permutation_importance.png",
        positive_label,
        random_state,
    )
    importance_df.to_csv(results_dir / f"{model_name}_permutation_importance.csv", index=False)
