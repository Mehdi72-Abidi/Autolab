"""
models.py - AutoLab model training, tuning and ranking (Labs 2-6, 8, 9)

Takes the dict returned by preprocessing.prepare_data() and, for every model:
  1. wraps [preprocessor + model] in ONE Pipeline (no data leakage in CV)
  2. tunes hyperparameters with GridSearchCV (Fast or Thorough mode)
  3. scores the best pipeline on the held-out test set
Models are ranked by cross-validation score (not test score), so the test set
is never used to choose the winner.
"""

import pickle
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42
MODES = {"fast": 3, "thorough": 5}     # mode -> number of CV folds
MAX_SVM_ROWS = 10000                   # SVM training time grows ~quadratically
OVERFIT_GAP = 0.10                     # train score this far above CV score = overfitting risk
WEAK_SCORE = 0.50                      # CV score below this = weak fit / underfitting


# ---- 1. Model zoo + hyperparameter grids ------------------------------------
def _model_zoo(task, mode, n_train):
    """Return {name: (estimator, param_grid)}. Grid keys use the 'model__' prefix."""
    fast = mode == "fast"
    max_k = max(1, int(n_train * 0.6))          # k must not exceed fold size
    ks = [k for k in ([3, 5, 7] if fast else [3, 5, 7, 9, 11, 15]) if k <= max_k] or [1]
    knn_grid = {"model__n_neighbors": ks}
    if not fast:
        knn_grid["model__weights"] = ["uniform", "distance"]

    if task == "classification":
        return {
            "Logistic Regression": (
                LogisticRegression(max_iter=2000),
                {"model__C": [0.1, 1, 10] if fast else [0.01, 0.1, 1, 10, 100]},
            ),
            "KNN": (KNeighborsClassifier(), knn_grid),
            "Naive Bayes": (
                GaussianNB(),
                {} if fast else {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
            ),
            "Decision Tree": (
                DecisionTreeClassifier(random_state=RANDOM_STATE),
                {"model__max_depth": [3, 5, 10, None]} if fast else {
                    "model__criterion": ["gini", "entropy"],
                    "model__max_depth": [3, 5, 7, 10, None],
                    "model__min_samples_split": [2, 5, 10],
                },
            ),
            "Random Forest": (
                RandomForestClassifier(random_state=RANDOM_STATE),
                {"model__n_estimators": [100], "model__max_depth": [None, 10]} if fast else {
                    "model__n_estimators": [100, 200],
                    "model__max_depth": [None, 10, 20],
                    "model__min_samples_split": [2, 5],
                },
            ),
            "SVM": (
                SVC(),
                {"model__C": [1, 10], "model__kernel": ["rbf", "linear"]} if fast else {
                    "model__C": [0.1, 1, 10],
                    "model__kernel": ["linear", "rbf", "poly"],
                    "model__gamma": ["scale", "auto"],
                },
            ),
        }

    return {
        "Linear Regression": (LinearRegression(), {}),
        "KNN": (KNeighborsRegressor(), knn_grid),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"model__max_depth": [3, 5, 10, None]} if fast else {
                "model__max_depth": [3, 5, 7, 10, None],
                "model__min_samples_split": [2, 5, 10],
            },
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE),
            {"model__n_estimators": [100], "model__max_depth": [None, 10]} if fast else {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
            },
        ),
        "SVR": (
            SVR(),
            {"model__C": [1, 10], "model__kernel": ["rbf", "linear"]} if fast else {
                "model__C": [0.1, 1, 10],
                "model__kernel": ["linear", "rbf", "poly"],
                "model__epsilon": [0.1, 0.2],
            },
        ),
    }


# ---- 2. Metrics -------------------------------------------------------------
def compute_metrics(task, y_true, y_pred):
    """Test-set metrics. Weighted averaging handles multiclass and imbalance."""
    if task == "classification":
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
    }


def fit_check(train_score, cv_score):
    """
    Rule-of-thumb diagnosis from the train and cross-validation scores.
    (Heuristic thresholds: OVERFIT_GAP and WEAK_SCORE. Always read it with the plots.)
    """
    if np.isnan(train_score) or np.isnan(cv_score):
        return "n/a"
    if train_score - cv_score > OVERFIT_GAP:
        return "Overfitting risk"
    if cv_score < WEAK_SCORE:
        return "Weak fit"
    return "OK"


# ---- 3. Training ------------------------------------------------------------
def train_all_models(data, mode="fast", progress_callback=None):
    """
    Train, tune and score every model for the detected task.

    data: dict from preprocessing.prepare_data()
    mode: 'fast' (3-fold, small grids) or 'thorough' (5-fold, larger grids)
    progress_callback(i, total, model_name): optional, lets the UI update a progress bar

    Returns dict: leaderboard (DataFrame), models (name -> fitted Pipeline),
                  predictions (name -> test predictions), best_name,
                  skipped (list of (name, reason)), task, mode
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")

    task = data["task"]
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    n_train = len(y_train)

    scoring = "f1_weighted" if task == "classification" else "r2"
    cv_label = "CV F1" if task == "classification" else "CV R2"

    # Choose a CV splitter that is valid for the data size
    if task == "classification":
        n_splits = min(MODES[mode], int(np.bincount(y_train).min()))
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE) if n_splits >= 2 else None
    else:
        n_splits = min(MODES[mode], n_train // 2)
        cv = KFold(n_splits, shuffle=True, random_state=RANDOM_STATE) if n_splits >= 2 else None

    zoo = _model_zoo(task, mode, n_train)
    rows, fitted, predictions, skipped = [], {}, {}, []
    total = len(zoo)

    for i, (name, (estimator, grid)) in enumerate(zoo.items(), start=1):
        if progress_callback:
            progress_callback(i, total, name)

        if name in ("SVM", "SVR") and n_train > MAX_SVM_ROWS:
            skipped.append((name, f"skipped: more than {MAX_SVM_ROWS} training rows (too slow)"))
            continue

        pipe = Pipeline([("prep", clone(data["preprocessor"])), ("model", estimator)])
        start = time.time()
        try:
            if cv is not None:
                search = GridSearchCV(pipe, grid, cv=cv, scoring=scoring,
                                      n_jobs=1, error_score="raise")
                search.fit(X_train, y_train)
                best, cv_score = search.best_estimator_, search.best_score_
                params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            else:   # too little data for CV: fit directly
                best, cv_score, params = pipe.fit(X_train, y_train), np.nan, {}

            y_pred = best.predict(X_test)
            metrics = compute_metrics(task, y_test, y_pred)
            train_pred = best.predict(X_train)
            train_score = (f1_score(y_train, train_pred, average="weighted", zero_division=0)
                           if task == "classification" else r2_score(y_train, train_pred))
        except Exception as e:
            skipped.append((name, f"failed: {e}"))
            continue

        fitted[name] = best
        predictions[name] = y_pred
        rows.append({"Model": name, cv_label: cv_score,
                     "Train score": train_score,
                     "Gap (train-CV)": train_score - cv_score,
                     "Fit check": fit_check(train_score, cv_score), **metrics,
                     "Time (s)": round(time.time() - start, 2), "Best params": params})

    if not rows:
        raise RuntimeError("All models failed. Check the dataset and target column.")

    # Baseline: what "guessing" scores. A real model must clearly beat this.
    if task == "classification":
        dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        base_name, metric = "always predicts the most common class", "F1"
    else:
        dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
        base_name, metric = "always predicts the average", "R2"
    base_metrics = compute_metrics(task, y_test, dummy.predict(X_test))
    baseline = {"name": base_name, "metric": metric, "score": float(base_metrics[metric])}

    leaderboard = pd.DataFrame(rows).sort_values(cv_label, ascending=False, na_position="last")
    leaderboard.insert(0, "Rank", range(1, len(leaderboard) + 1))
    leaderboard = leaderboard.reset_index(drop=True)

    return {
        "leaderboard": leaderboard, "models": fitted, "predictions": predictions,
        "best_name": leaderboard.loc[0, "Model"], "skipped": skipped,
        "baseline": baseline, "task": task, "mode": mode,
    }


# ---- 4. Saving, loading, predicting on a new row ----------------------------
def make_bundle(result, data, model_name=None):
    """Everything needed to use a trained pipeline later (saving or live prediction)."""
    model_name = model_name or result["best_name"]
    return {
        "model_name": model_name,
        "pipeline": result["models"][model_name],
        "task": result["task"],
        "label_encoder": data["label_encoder"],
        "class_names": data["class_names"],
        "feature_columns": list(data["X_train"].columns),
        "numeric_cols": data["numeric_cols"],
        "categorical_cols": data["categorical_cols"],
    }


def save_model(path, result, data, model_name=None):
    """Save a trained pipeline plus everything needed to use it later (pickle)."""
    with open(path, "wb") as f:
        pickle.dump(make_bundle(result, data, model_name), f)


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_row(bundle, row):
    """
    Predict for one new record. `row` is a dict {column: value}; values may be
    strings straight from UI entry boxes. Empty values are treated as missing.
    Returns {'prediction': ..., 'probabilities': {class: p} or None}.
    """
    X = pd.DataFrame([row], columns=bundle["feature_columns"]).replace("", np.nan)
    for col in bundle["numeric_cols"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    pipe = bundle["pipeline"]
    raw = pipe.predict(X)[0]

    if bundle["task"] == "regression":
        return {"prediction": float(raw), "probabilities": None}

    label = str(bundle["label_encoder"].inverse_transform([int(raw)])[0])
    probs = None
    if hasattr(pipe, "predict_proba"):
        p = pipe.predict_proba(X)[0]
        probs = {c: float(v) for c, v in zip(bundle["class_names"], p)}
    return {"prediction": label, "probabilities": probs}


# ---- Quick self-test: run `python src\models.py` ----------------------------
if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer, load_diabetes
    try:
        from src.preprocessing import prepare_data
    except ModuleNotFoundError:
        from preprocessing import prepare_data

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    print("=== Classification (Breast Cancer, fast mode) ===")
    df = load_breast_cancer(as_frame=True).frame
    data = prepare_data(df, target="target")
    res = train_all_models(data, mode="fast",
                           progress_callback=lambda i, t, n: print(f"  [{i}/{t}] {n}"))
    print(res["leaderboard"].drop(columns=["Best params"]).round(3).to_string(index=False))
    print("Best:", res["best_name"], "| skipped:", res["skipped"])
    print("Baseline:", res["baseline"])
    assert "Fit check" in res["leaderboard"].columns

    save_model("test_model.pkl", res, data)
    bundle = load_model("test_model.pkl")
    sample = data["X_test"].iloc[0].to_dict()
    print("Predict on one row:", predict_row(bundle, sample))

    print("\n=== Regression (Diabetes, fast mode) ===")
    data = prepare_data(load_diabetes(as_frame=True).frame, target="target")
    res = train_all_models(data, mode="fast")
    print(res["leaderboard"].drop(columns=["Best params"]).round(3).to_string(index=False))
    print("\nAll tests passed.")