"""
evaluation.py - AutoLab plots and explanations (matplotlib + seaborn)

Every plot_* function RETURNS a matplotlib Figure (it never calls plt.show()).
This is what lets the Tkinter UI embed them with FigureCanvasTkAgg, and lets
the report code save them with save_figure().

Figures are built with matplotlib.figure.Figure directly (not pyplot), so there
is no global state and no backend conflict with Tkinter.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold, learning_curve

try:
    from src.models import OVERFIT_GAP, WEAK_SCORE
except ModuleNotFoundError:
    from models import OVERFIT_GAP, WEAK_SCORE

sns.set_theme(style="whitegrid")


def _new_figure(width=6.5, height=4.5, **kwargs):
    return Figure(figsize=(width, height), constrained_layout=True, **kwargs)


def save_figure(fig, path, dpi=150):
    """Save a figure to disk (e.g. reports/figures/confusion_matrix.png)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


# ---- 1. EDA plots (Data tab) ------------------------------------------------
def plot_target_distribution(y, task, title="Target distribution"):
    """Class balance for classification, histogram for regression."""
    fig = _new_figure(6, 4)
    ax = fig.add_subplot(111)
    if task == "classification":
        counts = y.astype(str).value_counts()
        sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#4C78A8")
        ax.set_ylabel("Count")
        for i, v in enumerate(counts.values):
            ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    else:
        sns.histplot(y, kde=True, ax=ax, color="#4C78A8")
        ax.set_ylabel("Frequency")
    ax.set_xlabel(y.name or "target")
    ax.set_title(title)
    return fig


def plot_correlation_heatmap(df, max_cols=20, title="Correlation heatmap"):
    """Heatmap of numeric columns (largest-variance columns if there are too many)."""
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return None
    if numeric.shape[1] > max_cols:
        numeric = numeric[numeric.var().nlargest(max_cols).index]
    corr = numeric.corr()
    fig = _new_figure(7, 5.5)
    ax = fig.add_subplot(111)
    annotate = corr.shape[0] <= 12
    sns.heatmap(corr, annot=annotate, fmt=".2f", cmap="coolwarm", center=0,
                square=False, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(title)
    return fig


# ---- 2. Model comparison ----------------------------------------------------
def plot_leaderboard(result):
    """Grouped bars per model: cross-validation score vs test score (best model first)."""
    lb = result["leaderboard"]
    if result["task"] == "classification":
        cv_col, test_col, label = "CV F1", "F1", "F1 score (weighted)"
    else:
        cv_col, test_col, label = "CV R2", "R2", "R\u00b2 score"

    x = np.arange(len(lb))
    w = 0.38
    cv_vals = lb[cv_col].fillna(0).to_numpy()
    test_vals = lb[test_col].to_numpy()

    fig = _new_figure(max(6.5, 1.4 * len(lb) + 2), 4.2)
    ax = fig.add_subplot(111)
    ax.bar(x - w / 2, cv_vals, w, label="Cross-validation", color="#4C78A8")
    ax.bar(x + w / 2, test_vals, w, label="Test set", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(lb["Model"], rotation=15, ha="right")
    ax.set_ylabel(label)
    ax.set_title("Model comparison (best model on the left)")

    baseline = result.get("baseline")
    all_vals = np.concatenate([cv_vals, test_vals])
    if baseline:
        ax.axhline(baseline["score"], color="gray", linestyle="--", linewidth=1.5,
                   label=f"Baseline: {baseline['name']} ({baseline['score']:.3f})")
        all_vals = np.append(all_vals, baseline["score"])
    ax.set_ylim(min(0, all_vals.min() * 1.2), max(1.0, all_vals.max()) * 1.12)
    for xi, v in zip(x - w / 2, cv_vals):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    for xi, v in zip(x + w / 2, test_vals):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    return fig


# ---- 3. Classification plots ------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion matrix"):
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n = len(class_names)
    size = min(4.5 + 0.35 * n, 9)
    fig = _new_figure(size, size * 0.85)
    ax = fig.add_subplot(111)
    sns.heatmap(cm, annot=n <= 15, fmt="d", cmap="Blues", ax=ax,
                xticklabels=class_names, yticklabels=class_names, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    return fig


def classification_report_text(y_true, y_pred, class_names):
    """Per-class precision / recall / F1 as plain text (for a Text widget)."""
    return classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0,
    )


# ---- 4. Regression plots ----------------------------------------------------
def plot_predicted_vs_actual(y_true, y_pred, title="Predicted vs actual"):
    fig = _new_figure(5.5, 5)
    ax = fig.add_subplot(111)
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolor="white", linewidth=0.5, color="#4C78A8")
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_residuals(y_true, y_pred, title="Residual analysis"):
    """Left: residuals vs predicted (should look random). Right: residual histogram."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig = Figure(figsize=(9, 4), constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.scatter(y_pred, residuals, alpha=0.6, edgecolor="white", linewidth=0.5, color="#4C78A8")
    ax1.axhline(0, color="r", linestyle="--")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Residual (actual - predicted)")
    ax1.set_title("Residuals vs predicted")
    sns.histplot(residuals, kde=True, ax=ax2, color="#4C78A8")
    ax2.set_xlabel("Residual")
    ax2.set_title("Residual distribution")
    fig.suptitle(title)
    return fig


# ---- 5. Feature importance --------------------------------------------------
def _encoded_feature_names(prep):
    names = prep.get_feature_names_out()
    return [n.split("__", 1)[-1] for n in names]


def get_feature_importance(pipeline, X_test, y_test, task, top_n=15, random_state=42):
    """
    Returns (DataFrame[Feature, Importance], method_description).
    Uses the model's own importances when it has them (trees, linear models),
    otherwise falls back to permutation importance, which works for ANY model.
    """
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]

    try:
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
            method = "Tree importance (impurity decrease)"
        elif hasattr(model, "coef_"):
            coef = np.abs(np.asarray(model.coef_))
            values = coef.mean(axis=0) if coef.ndim > 1 else coef
            method = "Absolute coefficient size (features are scaled)"
        else:
            raise AttributeError
        names = _encoded_feature_names(prep)
        if len(names) != len(values):
            raise ValueError("feature count mismatch")
    except (AttributeError, ValueError):
        scoring = "f1_weighted" if task == "classification" else "r2"
        perm = permutation_importance(pipeline, X_test, y_test, n_repeats=5,
                                      scoring=scoring, random_state=random_state)
        values, names = perm.importances_mean, list(X_test.columns)
        method = "Permutation importance (score drop when a column is shuffled)"

    df = (pd.DataFrame({"Feature": names, "Importance": values})
          .sort_values("Importance", ascending=False)
          .head(top_n).reset_index(drop=True))
    return df, method


def plot_feature_importance(importance_df, method, title="Feature importance"):
    fig = _new_figure(7, 0.9 + 0.35 * len(importance_df))
    ax = fig.add_subplot(111)
    sns.barplot(data=importance_df, x="Importance", y="Feature", ax=ax, color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel(f"Importance\n({method})", fontsize=8)
    ax.set_ylabel("")
    return fig


# ---- 6. Learning curve (is the model overfitting?) --------------------------
def compute_learning_curve(pipeline, X_train, y_train, task, folds=5):
    """
    Train/validation score as the training set grows (5 sizes, cross-validated).
    Returns a dict, or None when there is too little data for cross-validation.
    """
    y = np.asarray(y_train)
    if task == "classification":
        n_splits = min(folds, int(np.bincount(y.astype(int)).min()))
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=42) if n_splits >= 2 else None
        scoring, metric = "f1_weighted", "F1 (weighted)"
    else:
        n_splits = min(folds, len(y) // 2)
        cv = KFold(n_splits, shuffle=True, random_state=42) if n_splits >= 2 else None
        scoring, metric = "r2", "R\u00b2"
    if cv is None:
        return None

    sizes, train_scores, val_scores = learning_curve(
        pipeline, X_train, y_train, cv=cv, scoring=scoring,
        train_sizes=np.linspace(0.2, 1.0, 5), shuffle=True, random_state=42, n_jobs=1)
    return {
        "sizes": sizes, "metric": metric,
        "train_mean": np.nanmean(train_scores, axis=1), "train_std": np.nanstd(train_scores, axis=1),
        "val_mean": np.nanmean(val_scores, axis=1), "val_std": np.nanstd(val_scores, axis=1),
    }


def plot_learning_curve(lc, title="Learning curve"):
    fig = _new_figure(7, 4.5)
    ax = fig.add_subplot(111)
    for key, label, color in (("train", "Training score", "#4C78A8"),
                              ("val", "Validation score (cross-validation)", "#F58518")):
        mean, std = lc[f"{key}_mean"], lc[f"{key}_std"]
        ax.plot(lc["sizes"], mean, "o-", color=color, label=label)
        ax.fill_between(lc["sizes"], mean - std, mean + std, alpha=0.15, color=color)
    ax.set_xlabel("Number of training examples")
    ax.set_ylabel(lc["metric"])
    ax.set_title(title)
    ax.legend(loc="best")
    return fig


def describe_learning_curve(lc):
    """Plain-English reading of the learning curve."""
    train, val = lc["train_mean"][-1], lc["val_mean"][-1]
    gap = train - val
    text = f"At full size: training {train:.3f} vs validation {val:.3f} (gap {gap:.3f}).  "
    if gap > OVERFIT_GAP:
        text += ("Overfitting risk: the model fits the training data much better than unseen data. "
                 "Try a simpler model or stronger regularization.")
    elif val < WEAK_SCORE:
        text += "Weak fit (underfitting): both scores are low. Try a more flexible model or better features."
    elif gap > OVERFIT_GAP / 2:
        text += ("Mild overfitting: training is noticeably higher than validation. "
                 "Acceptable, but limiting model complexity (for example max_depth) may help.")
    else:
        text += "Healthy fit: training and validation scores are close and reasonably high."
    if len(lc["val_mean"]) > 1 and lc["val_mean"][-1] - lc["val_mean"][-2] > 0.01:
        text += " The validation curve is still rising, so more data would likely help."
    return text


# ---- Quick self-test: run `python src\evaluation.py` ------------------------
if __name__ == "__main__":
    import os
    import tempfile

    from sklearn.datasets import load_breast_cancer, load_diabetes
    try:
        from src.preprocessing import prepare_data
        from src.models import train_all_models
    except ModuleNotFoundError:
        from preprocessing import prepare_data
        from models import train_all_models

    out_dir = tempfile.mkdtemp(prefix="autolab_figs_")
    print("Saving test figures to:", out_dir)

    # Classification
    data = prepare_data(load_breast_cancer(as_frame=True).frame, target="target")
    res = train_all_models(data, mode="fast")
    best = res["best_name"]
    pipe, y_pred = res["models"][best], res["predictions"][best]

    figs = {
        "target_dist": plot_target_distribution(
            data["y_train"].map(lambda i: data["class_names"][i]), "classification"),
        "corr": plot_correlation_heatmap(data["X_train"]),
        "leaderboard_cls": plot_leaderboard(res),
        "confusion": plot_confusion_matrix(data["y_test"], y_pred, data["class_names"],
                                           f"Confusion matrix - {best}"),
    }
    imp, method = get_feature_importance(pipe, data["X_test"], data["y_test"], "classification")
    figs["importance_cls"] = plot_feature_importance(imp, method, f"Feature importance - {best}")
    print("\nClassification report:\n",
          classification_report_text(data["y_test"], y_pred, data["class_names"]))

    # Check the permutation fallback on a model with no native importances
    knn_imp, knn_method = get_feature_importance(
        res["models"]["KNN"], data["X_test"], data["y_test"], "classification", top_n=5)
    print("KNN fallback ->", knn_method, "| top feature:", knn_imp.loc[0, "Feature"])

    # Regression
    data = prepare_data(load_diabetes(as_frame=True).frame, target="target")
    res = train_all_models(data, mode="fast")
    best = res["best_name"]
    y_pred = res["predictions"][best]
    figs["leaderboard_reg"] = plot_leaderboard(res)
    figs["pred_vs_actual"] = plot_predicted_vs_actual(data["y_test"], y_pred, f"Predicted vs actual - {best}")
    figs["residuals"] = plot_residuals(data["y_test"], y_pred, f"Residuals - {best}")
    imp, method = get_feature_importance(res["models"][best], data["X_test"], data["y_test"], "regression")
    figs["importance_reg"] = plot_feature_importance(imp, method)

    # Learning curve on the regression model, then on a classifier
    lc_reg = compute_learning_curve(res["models"][best], data["X_train"], data["y_train"], "regression")
    figs["learning_curve_reg"] = plot_learning_curve(lc_reg, f"Learning curve - {best}")
    print("Learning curve (regression):", describe_learning_curve(lc_reg))
    data_c = prepare_data(load_breast_cancer(as_frame=True).frame, target="target")
    res_c = train_all_models(data_c, mode="fast")
    best_c = res_c["best_name"]
    lc_c = compute_learning_curve(res_c["models"]["Decision Tree"], data_c["X_train"], data_c["y_train"], "classification")
    figs["learning_curve_cls"] = plot_learning_curve(lc_c, "Learning curve - Decision Tree")
    print("Learning curve (Decision Tree):", describe_learning_curve(lc_c))

    for name, fig in figs.items():
        if fig is None:
            raise RuntimeError(f"{name} returned no figure")
        save_figure(fig, os.path.join(out_dir, f"{name}.png"))
    print(f"\n{len(figs)} figures saved. All tests passed.")