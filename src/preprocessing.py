"""
preprocessing.py - AutoLab preprocessing engine (Lab 1)

Pipeline: load CSV -> clean target -> drop useless columns -> detect task
          -> build ColumnTransformer (impute, one-hot encode, scale) -> split.

The preprocessor is returned UNFITTED so models.py can wrap it in a Pipeline.
This way, cross-validation fits the scaler/imputer only on training folds
(no data leakage) and the same steps are applied to new data at predict time.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# ---- Tunable thresholds -----------------------------------------------------
MISSING_THRESHOLD = 0.50      # drop columns with more than 50% missing values
MAX_CLASSES = 15              # numeric target with <= this many values -> classification
MAX_CATEGORIES = 30           # text columns with more unique values are dropped (IDs, names)
MIN_ROWS = 20                 # minimum rows needed to train anything useful


class PreprocessingError(Exception):
    """Raised with a user-friendly message so the UI can show it in a dialog."""


# ---- 1. Loading -------------------------------------------------------------
def load_csv(path):
    """Read a CSV file and return a DataFrame, or raise a readable error."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise PreprocessingError(f"File not found: {path}")
    except pd.errors.EmptyDataError:
        raise PreprocessingError("The CSV file is empty.")
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(path, encoding="latin-1")
        except Exception:
            raise PreprocessingError("Could not read the file. Is it a valid CSV?")
    except Exception as e:
        raise PreprocessingError(f"Could not read the file: {e}")

    if df.shape[1] < 2:
        raise PreprocessingError("The CSV needs at least 2 columns (features + target).")
    return df


# ---- 2. Task detection ------------------------------------------------------
def detect_task(y, max_classes=MAX_CLASSES):
    """Return 'classification' or 'regression' based on the target column."""
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    n_unique = y.nunique()
    is_integer_valued = np.allclose(y.dropna() % 1, 0)
    if is_integer_valued and n_unique <= max_classes:
        return "classification"
    return "regression"


# ---- 3. Column cleaning -----------------------------------------------------
def _coerce_numeric_text(X):
    """Convert text columns that are really numbers (e.g. '12', '3.5') to numeric."""
    X = X.copy()
    for col in X.select_dtypes(include=["object", "string"]).columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        non_null = X[col].notna().sum()
        if non_null > 0 and converted.notna().sum() / non_null >= 0.9:
            X[col] = converted
    return X


def drop_useless_columns(X):
    """
    Remove columns that would hurt or confuse a model.
    Returns (cleaned_X, dropped) where dropped is a list of (column, reason).
    """
    X = _coerce_numeric_text(X)
    dropped = []
    n = len(X)

    for col in list(X.columns):
        s = X[col]
        n_unique = s.nunique(dropna=True)

        if pd.api.types.is_datetime64_any_dtype(s):
            reason = "datetime column (not supported in v1)"
        elif s.isna().mean() > MISSING_THRESHOLD:
            reason = f"more than {int(MISSING_THRESHOLD * 100)}% missing"
        elif n_unique <= 1:
            reason = "constant column (no information)"
        elif not pd.api.types.is_numeric_dtype(s) and (
            n_unique > MAX_CATEGORIES or n_unique / n > 0.5
        ):
            reason = "high-cardinality text (looks like an ID or name)"
        elif pd.api.types.is_integer_dtype(s) and n_unique == n and s.is_monotonic_increasing:
            reason = "looks like a row ID"
        else:
            continue

        dropped.append((col, reason))

    return X.drop(columns=[c for c, _ in dropped]), dropped


# ---- 4. Preprocessor --------------------------------------------------------
def build_preprocessor(X):
    """
    Build an UNFITTED ColumnTransformer:
      numeric     -> median imputation -> StandardScaler
      categorical -> most-frequent imputation -> OneHotEncoder
    """
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols


def get_feature_names(fitted_preprocessor):
    """Feature names after encoding (needs a FITTED preprocessor)."""
    names = fitted_preprocessor.get_feature_names_out()
    return [n.split("__", 1)[-1] for n in names]


# ---- 5. Main entry point ----------------------------------------------------
def prepare_data(df, target, test_size=0.2, random_state=42):
    """
    Full preprocessing flow. Returns a dict with:
      X_train, X_test, y_train, y_test, preprocessor (unfitted), task,
      label_encoder (classification only), class_names, numeric_cols,
      categorical_cols, dropped, n_rows_removed
    """
    if target not in df.columns:
        raise PreprocessingError(f"Target column '{target}' not found.")

    df = df.drop_duplicates().copy()

    # Rows with a missing target cannot be used for training
    before = len(df)
    df = df.dropna(subset=[target])
    n_rows_removed = before - len(df)

    if len(df) < MIN_ROWS:
        raise PreprocessingError(
            f"Only {len(df)} usable rows. At least {MIN_ROWS} are needed."
        )

    y_raw = df[target]
    X = df.drop(columns=[target])

    task = detect_task(y_raw)
    X, dropped = drop_useless_columns(X)

    if X.shape[1] == 0:
        raise PreprocessingError("No usable feature columns left after cleaning.")

    # Encode classification labels as integers 0..k-1
    label_encoder, class_names = None, None
    if task == "classification":
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y_raw), index=y_raw.index)
        class_names = [str(c) for c in label_encoder.classes_]
        if len(class_names) < 2:
            raise PreprocessingError("The target has only one class; nothing to learn.")
    else:
        y = y_raw.astype(float)

    # Stratify only when every class has at least 2 samples
    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(X)

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "preprocessor": preprocessor,
        "task": task,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "dropped": dropped,
        "n_rows_removed": n_rows_removed,
    }


# ---- Quick self-test: run `python src\preprocessing.py` ---------------------
if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer

    print("=== Test 1: Breast Cancer (clean, classification) ===")
    data = load_breast_cancer(as_frame=True)
    res = prepare_data(data.frame, target="target")
    print("Task:", res["task"], "| classes:", res["class_names"])
    print("Train/test:", res["X_train"].shape, res["X_test"].shape)

    print("\n=== Test 2: Messy Titanic-style data ===")
    rng = np.random.default_rng(0)
    n = 200
    messy = pd.DataFrame({
        "PassengerId": range(1, n + 1),
        "Name": [f"Person {i}" for i in range(n)],
        "Age": np.where(rng.random(n) < 0.2, np.nan, rng.integers(1, 80, n)),
        "Fare": rng.random(n) * 100,
        "Sex": rng.choice(["male", "female"], n),
        "Cabin": np.where(rng.random(n) < 0.8, None, "C85"),
        "Survived": rng.integers(0, 2, n),
    })
    res = prepare_data(messy, target="Survived")
    print("Task:", res["task"])
    print("Dropped:", res["dropped"])
    pre = res["preprocessor"].fit(res["X_train"])
    print("Features after encoding:", get_feature_names(pre))
    print("Transformed shape:", pre.transform(res["X_test"]).shape)

    print("\n=== Test 3: Regression target ===")
    from sklearn.datasets import load_diabetes
    res = prepare_data(load_diabetes(as_frame=True).frame, target="target")
    print("Task:", res["task"])
    print("\nAll tests passed.")