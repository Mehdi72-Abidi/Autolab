"""
clustering.py - AutoLab unsupervised learning (Labs 10 and 11)

K-Means (elbow method + silhouette score) and Hierarchical Agglomerative
Clustering (dendrogram), on ANY uploaded CSV. It reuses the Lab 1 cleaning code
from preprocessing.py, so categorical columns, missing values and IDs are handled
automatically. Clustering is unsupervised, so there is no train/test split.

Like evaluation.py, every plot_* function returns a matplotlib Figure.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score,
    silhouette_score,
)

try:
    from src.preprocessing import (
        PreprocessingError, build_preprocessor, drop_useless_columns, get_feature_names,
    )
except ModuleNotFoundError:
    from preprocessing import (
        PreprocessingError, build_preprocessor, drop_useless_columns, get_feature_names,
    )

sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
MAX_HIER_ROWS = 2000      # hierarchical clustering memory/time grows with n^2
SILHOUETTE_SAMPLE = 5000  # silhouette is O(n^2): score a sample on big data
MIN_ROWS = 10


def _new_figure(width=6.5, height=4.5):
    return Figure(figsize=(width, height), constrained_layout=True)


def _sample_idx(n, cap, seed=RANDOM_STATE):
    """All row positions if n <= cap, otherwise a sorted random sample of `cap` rows."""
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


# ---- 1. Data preparation ----------------------------------------------------
def prepare_clustering_data(df, target=None):
    """
    Clean and scale a DataFrame for clustering.
    `target` (optional) is a label column that is EXCLUDED from the features and
    kept only to compare the clusters against the true labels afterwards.

    Returns dict: X (scaled ndarray), feature_names, df_clean (readable, unscaled),
                  numeric_cols, categorical_cols, dropped, y_true
    """
    work = df.copy()
    y_true = None
    if target is not None and target in work.columns:
        y_true = pd.factorize(work[target])[0]
        work = work.drop(columns=[target])

    if len(work) < MIN_ROWS:
        raise PreprocessingError(f"Only {len(work)} rows. At least {MIN_ROWS} are needed.")

    clean, dropped = drop_useless_columns(work)
    if clean.shape[1] == 0:
        raise PreprocessingError("No usable columns left for clustering after cleaning.")

    prep, numeric_cols, categorical_cols = build_preprocessor(clean)
    X = prep.fit_transform(clean)

    return {
        "X": X,
        "feature_names": get_feature_names(prep),
        "df_clean": clean.reset_index(drop=True),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "dropped": dropped,
        "y_true": y_true,
    }


# ---- 2. Choosing K (elbow + silhouette) -------------------------------------
def _silhouette(X, labels):
    if len(set(labels)) < 2:
        return np.nan
    n = len(X)
    size = None if n <= SILHOUETTE_SAMPLE else SILHOUETTE_SAMPLE
    return float(silhouette_score(X, labels, sample_size=size, random_state=RANDOM_STATE))


def elbow_analysis(X, k_min=2, k_max=10):
    """Fit K-Means for each K. Returns DataFrame[K, Inertia, Silhouette]."""
    k_max = min(k_max, len(X) - 1)
    if k_max < k_min:
        raise PreprocessingError("Not enough rows to try different numbers of clusters.")
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({"K": k, "Inertia": km.inertia_, "Silhouette": _silhouette(X, km.labels_)})
    return pd.DataFrame(rows)


def find_elbow(ks, inertias):
    """
    Elbow = the K where the inertia curve bends the most, i.e. the largest second
    difference (the biggest drop in improvement from adding one more cluster).
    This is a heuristic: always check it against the plot and the silhouette score.
    """
    ks, inertias = np.asarray(ks, int), np.asarray(inertias, float)
    if len(ks) < 3:
        return int(ks[0])
    second_diff = inertias[:-2] - 2 * inertias[1:-1] + inertias[2:]
    return int(ks[1:-1][int(np.argmax(second_diff))])


def suggest_k(elbow_df):
    """Return {'elbow': K from the elbow method, 'silhouette': K with best silhouette}."""
    return {
        "elbow": find_elbow(elbow_df["K"], elbow_df["Inertia"]),
        "silhouette": int(elbow_df.loc[elbow_df["Silhouette"].idxmax(), "K"]),
    }


def plot_elbow(elbow_df, suggestion=None):
    """Left: inertia (elbow method). Right: silhouette score. Marks suggested K."""
    fig = Figure(figsize=(9, 4), constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)

    ax1.plot(elbow_df["K"], elbow_df["Inertia"], "o-", color="#4C78A8")
    ax1.set_xlabel("Number of clusters (K)")
    ax1.set_ylabel("Inertia (within-cluster sum of squares)")
    ax1.set_title("Elbow method")

    ax2.plot(elbow_df["K"], elbow_df["Silhouette"], "o-", color="#F58518")
    ax2.set_xlabel("Number of clusters (K)")
    ax2.set_ylabel("Silhouette score (higher is better)")
    ax2.set_title("Silhouette score")

    if suggestion:
        ax1.axvline(suggestion["elbow"], color="r", linestyle="--",
                    label=f"Elbow: K={suggestion['elbow']}")
        ax2.axvline(suggestion["silhouette"], color="r", linestyle="--",
                    label=f"Best: K={suggestion['silhouette']}")
        ax1.legend()
        ax2.legend()
    for ax in (ax1, ax2):
        ax.set_xticks(elbow_df["K"])
    return fig


# ---- 3. Clustering algorithms -----------------------------------------------
def _cluster_metrics(X, labels):
    """Internal quality metrics (no true labels needed)."""
    n_clusters = len(set(labels))
    if n_clusters < 2:
        return {"Silhouette": np.nan, "Davies-Bouldin": np.nan}
    return {
        "Silhouette": _silhouette(X, labels),
        "Davies-Bouldin": float(davies_bouldin_score(X, labels)),   # lower is better
    }


def run_kmeans(X, k):
    """K-Means with K-Means++ initialisation. Returns a result dict."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE).fit(X)
    metrics = {"Inertia": float(km.inertia_), **_cluster_metrics(X, km.labels_)}
    return {"algorithm": "K-Means", "k": k, "labels": km.labels_,
            "idx": np.arange(len(X)), "metrics": metrics, "sampled": False}


def run_hierarchical(X, k, linkage_method="ward"):
    """
    Agglomerative (bottom-up) clustering. linkage_method: ward, single, complete,
    average. Datasets larger than MAX_HIER_ROWS are randomly sampled.
    """
    idx = _sample_idx(len(X), MAX_HIER_ROWS)
    Xs = X[idx]
    labels = AgglomerativeClustering(n_clusters=k, linkage=linkage_method).fit_predict(Xs)
    return {"algorithm": f"Hierarchical ({linkage_method})", "k": k, "labels": labels,
            "idx": idx, "metrics": _cluster_metrics(Xs, labels),
            "sampled": len(idx) < len(X)}


# ---- 4. Dendrogram ----------------------------------------------------------
def plot_dendrogram(X, linkage_method="ward", k=None, max_leaves=30):
    """
    Dendrogram of the merge hierarchy (truncated to the last `max_leaves` merges
    so it stays readable). If k is given, draws the cut line that gives k clusters.
    """
    idx = _sample_idx(len(X), MAX_HIER_ROWS)
    Xs = X[idx]
    Z = linkage(Xs, method=linkage_method)

    fig = _new_figure(9, 5)
    ax = fig.add_subplot(111)
    dendrogram(Z, truncate_mode="lastp", p=min(max_leaves, len(Xs)), ax=ax,
               leaf_rotation=90, show_leaf_counts=True, color_threshold=None)
    ax.set_xlabel("Cluster size (number of points in the merged branch)")
    ax.set_ylabel("Merge distance")
    title = f"Dendrogram ({linkage_method} linkage)"
    if len(idx) < len(X):
        title += f" - random sample of {len(idx)} rows"
    ax.set_title(title)

    n = len(Xs)
    if k is not None and 2 <= k < n:
        cut = (Z[n - k - 1, 2] + Z[n - k, 2]) / 2
        ax.axhline(cut, color="r", linestyle="--", label=f"Cut for K={k}")
        ax.legend()
    return fig


# ---- 5. Visualising and interpreting clusters -------------------------------
def numeric_columns(df_clean):
    return df_clean.select_dtypes(include="number").columns.tolist()


def plot_clusters_2d(result, df_clean, feat_x=None, feat_y=None, title=None):
    """
    Scatter plot of the clusters on two chosen numeric features (original,
    unscaled values). Defaults to the first two numeric columns. Cluster means
    are marked with black X's. Returns None if there are fewer than 2 numeric columns.
    """
    cols = numeric_columns(df_clean)
    if len(cols) < 2:
        return None
    feat_x = feat_x or cols[0]
    feat_y = feat_y or cols[1]

    data = df_clean.iloc[result["idx"]][[feat_x, feat_y]].copy()
    data["Cluster"] = result["labels"]

    fig = _new_figure(6.5, 5)
    ax = fig.add_subplot(111)
    sns.scatterplot(data=data, x=feat_x, y=feat_y, hue="Cluster", palette="deep",
                    s=45, edgecolor="white", linewidth=0.4, ax=ax)
    centers = data.groupby("Cluster")[[feat_x, feat_y]].mean()
    ax.scatter(centers[feat_x], centers[feat_y], marker="X", s=180, c="black",
               edgecolor="white", linewidth=1.2, label="Cluster mean", zorder=5)
    ax.set_title(title or f"{result['algorithm']} - K={result['k']}")
    ax.legend(title="Cluster", fontsize=8)
    return fig


def cluster_profile(result, df_clean):
    """
    Describe each cluster: size, share of data, mean of every numeric column and
    the most common value of every text column. This is how clusters get names
    like 'high income, low spending'.
    """
    sub = df_clean.iloc[result["idx"]].copy()
    sub["Cluster"] = result["labels"]
    g = sub.groupby("Cluster")

    size = g.size().rename("Size")
    profile = pd.concat([size, (size / size.sum() * 100).round(1).rename("Share (%)")], axis=1)

    num = [c for c in sub.select_dtypes(include="number").columns if c != "Cluster"]
    if num:
        profile = profile.join(g[num].mean().round(2))
    cat = [c for c in sub.columns if c not in num and c != "Cluster"]
    if cat:
        modes = g[cat].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
        profile = profile.join(modes.add_suffix(" (most common)"))
    return profile


def plot_profile_heatmap(profile, max_cols=12):
    """Heatmap of cluster means. Colour = how high/low vs other clusters; numbers = real means."""
    num_cols = [c for c in profile.columns
                if c not in ("Size", "Share (%)") and pd.api.types.is_numeric_dtype(profile[c])]
    num_cols = num_cols[:max_cols]
    if not num_cols:
        return None
    raw = profile[num_cols]
    z = (raw - raw.mean()) / raw.std(ddof=0).replace(0, 1)

    fig = _new_figure(1.5 + 0.9 * len(num_cols), 1.5 + 0.7 * len(raw))
    ax = fig.add_subplot(111)
    sns.heatmap(z, annot=raw.values, fmt=".3g", cmap="coolwarm", center=0,
                cbar=False, ax=ax, linewidths=0.5)
    ax.set_ylabel("Cluster")
    ax.set_title("Cluster profiles (colour = relative level, number = mean)")
    ax.tick_params(axis="x", rotation=30)
    return fig


def compare_with_labels(result, y_true):
    """
    If the dataset has true labels (e.g. Iris species), measure agreement with the
    clusters. ARI: 1 = perfect, ~0 = random. NMI: 1 = perfect, 0 = independent.
    """
    if y_true is None:
        return None
    y = np.asarray(y_true)[result["idx"]]
    return {
        "Adjusted Rand Index": float(adjusted_rand_score(y, result["labels"])),
        "Normalized Mutual Info": float(normalized_mutual_info_score(y, result["labels"])),
    }


# ---- Quick self-test: run `python src\clustering.py` ------------------------
if __name__ == "__main__":
    import os
    import tempfile

    from sklearn.datasets import load_iris, make_blobs
    from evaluation import save_figure
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    out_dir = tempfile.mkdtemp(prefix="autolab_cluster_figs_")
    print("Saving test figures to:", out_dir)

    print("\n=== Test 1: Iris (labels kept only for comparison) ===")
    iris = load_iris(as_frame=True).frame
    cd = prepare_clustering_data(iris, target="target")
    X = cd["X"]
    elbow = elbow_analysis(X)
    sug = suggest_k(elbow)
    print(elbow.round(3).to_string(index=False))
    print("Suggested K:", sug)

    km = run_kmeans(X, 3)
    hc = run_hierarchical(X, 3, "ward")
    print("K-Means      :", {k: round(v, 3) for k, v in km["metrics"].items()},
          {k: round(v, 3) for k, v in compare_with_labels(km, cd["y_true"]).items()})
    print("Hierarchical :", {k: round(v, 3) for k, v in hc["metrics"].items()},
          {k: round(v, 3) for k, v in compare_with_labels(hc, cd["y_true"]).items()})
    print(cluster_profile(km, cd["df_clean"]))

    figs = {
        "elbow": plot_elbow(elbow, sug),
        "dendrogram": plot_dendrogram(X, "ward", k=3),
        "kmeans_2d": plot_clusters_2d(km, cd["df_clean"]),
        "hier_2d": plot_clusters_2d(hc, cd["df_clean"]),
        "profile": plot_profile_heatmap(cluster_profile(km, cd["df_clean"])),
    }

    print("\n=== Test 2: Mall-style messy data (ID + text column + missing values) ===")
    pts, _ = make_blobs(n_samples=300, centers=5, n_features=2, cluster_std=1.2, random_state=1)
    rng = np.random.default_rng(0)
    mall = pd.DataFrame({
        "CustomerID": range(1, 301),
        "Gender": rng.choice(["Male", "Female"], 300),
        "Annual Income": pts[:, 0] * 8 + 60,
        "Spending Score": pts[:, 1] * 8 + 50,
    })
    mall.loc[rng.choice(300, 15, replace=False), "Annual Income"] = np.nan
    cd2 = prepare_clustering_data(mall)
    print("Dropped:", cd2["dropped"], "| features:", cd2["feature_names"])
    elbow2 = elbow_analysis(cd2["X"])
    print("Suggested K:", suggest_k(elbow2))
    km2 = run_kmeans(cd2["X"], suggest_k(elbow2)["silhouette"])
    print(cluster_profile(km2, cd2["df_clean"]).head())
    figs["mall_2d"] = plot_clusters_2d(km2, cd2["df_clean"], "Annual Income", "Spending Score")

    print("\n=== Test 3: Large data uses sampling for hierarchical ===")
    big = pd.DataFrame(np.random.default_rng(1).normal(size=(5000, 4)), columns=list("abcd"))
    cd3 = prepare_clustering_data(big)
    hc3 = run_hierarchical(cd3["X"], 4)
    print("Rows used:", len(hc3["idx"]), "| sampled:", hc3["sampled"])

    for name, fig in figs.items():
        if fig is None:
            raise RuntimeError(f"{name} returned no figure")
        save_figure(fig, os.path.join(out_dir, f"{name}.png"))
    print(f"\n{len(figs)} figures saved. All tests passed.")