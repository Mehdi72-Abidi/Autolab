"""clustering_tab.py - Tab 5: K-Means and hierarchical clustering (Labs 10 and 11)."""

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from src.clustering import (
    cluster_profile, compare_with_labels, elbow_analysis, numeric_columns,
    plot_clusters_2d, plot_dendrogram, plot_elbow, plot_profile_heatmap,
    prepare_clustering_data, run_hierarchical, run_kmeans, suggest_k,
)
from src.preprocessing import PreprocessingError
from ui.tasks import BackgroundTask
from ui.widgets import DataTable, PlotFrame

NONE = "(none)"
ALGORITHMS = {                       # name -> linkage (None means K-Means)
    "K-Means": None,
    "Hierarchical - ward": "ward",
    "Hierarchical - complete": "complete",
    "Hierarchical - average": "average",
    "Hierarchical - single": "single",
}
HINT = "Open a CSV on the Data tab, then click 'Analyze K' or 'Run clustering'."


def _num(value):
    return "n/a" if value is None or np.isnan(value) else f"{value:.3f}"


class ClusteringTab(ttk.Frame):
    def __init__(self, master, state, root):
        super().__init__(master, padding=10)
        self.state, self.root = state, root
        self.label_var = tk.StringVar(value=NONE)
        self.use_text_var = tk.BooleanVar(value=True)
        self.algo_var = tk.StringVar(value="K-Means")
        self.k_var = tk.StringVar(value="3")
        self.fx_var, self.fy_var = tk.StringVar(), tk.StringVar()
        self.info_var = tk.StringVar(value=HINT)
        self.cd, self._cd_key, self.result = None, None, None
        self._build()
        state.subscribe("data_loaded", self.on_data_loaded)
        state.subscribe("data_prepared", self.on_data_prepared)

    # ---- layout -------------------------------------------------------------
    def _build(self):
        row1 = ttk.Frame(self)
        row1.pack(fill="x")
        ttk.Label(row1, text="Label column (optional, only to compare):").pack(side="left")
        self.label_box = ttk.Combobox(row1, textvariable=self.label_var, state="readonly",
                                      width=20, values=[NONE])
        self.label_box.pack(side="left", padx=8)
        ttk.Checkbutton(row1, text="Use text columns", variable=self.use_text_var).pack(side="left", padx=8)
        self.analyze_btn = ttk.Button(row1, text="Analyze K (elbow)", command=self.analyze)
        self.analyze_btn.pack(side="left", padx=8)

        row2 = ttk.Frame(self)
        row2.pack(fill="x", pady=(8, 4))
        ttk.Label(row2, text="Algorithm:").pack(side="left")
        ttk.Combobox(row2, textvariable=self.algo_var, state="readonly", width=24,
                     values=list(ALGORITHMS)).pack(side="left", padx=8)
        ttk.Label(row2, text="K:").pack(side="left")
        ttk.Spinbox(row2, from_=2, to=15, textvariable=self.k_var, width=5).pack(side="left", padx=(4, 12))
        ttk.Button(row2, text="Run clustering", style="Accent.TButton",
                   command=self.run).pack(side="left")
        ttk.Label(row2, text="Plot X:").pack(side="left", padx=(20, 4))
        self.fx_box = ttk.Combobox(row2, textvariable=self.fx_var, state="readonly", width=16)
        self.fx_box.pack(side="left")
        ttk.Label(row2, text="Y:").pack(side="left", padx=(8, 4))
        self.fy_box = ttk.Combobox(row2, textvariable=self.fy_var, state="readonly", width=16)
        self.fy_box.pack(side="left")
        self.fx_box.bind("<<ComboboxSelected>>", lambda _e: self._render_scatter())
        self.fy_box.bind("<<ComboboxSelected>>", lambda _e: self._render_scatter())

        ttk.Label(self, textvariable=self.info_var, style="Hint.TLabel",
                  justify="left").pack(anchor="w", pady=(2, 6))

        self.inner = ttk.Notebook(self)
        self.inner.pack(fill="both", expand=True)
        self.elbow_plot = PlotFrame(self.inner, "Click 'Analyze K (elbow)' to see the elbow and silhouette plots.")
        self.scatter_plot = PlotFrame(self.inner, "Click 'Run clustering' to see the clusters.")
        self.dend_plot = PlotFrame(self.inner, "Click 'Run clustering' to see the dendrogram.")
        profile = ttk.Frame(self.inner)
        self.profile_table = DataTable(profile, height=6)
        self.profile_table.pack(fill="x", pady=(6, 6))
        self.heat_plot = PlotFrame(profile, "Click 'Run clustering' to see the cluster profiles.")
        self.heat_plot.pack(fill="both", expand=True)
        self.inner.add(self.elbow_plot, text="Elbow / silhouette")
        self.inner.add(self.scatter_plot, text="Clusters")
        self.inner.add(self.dend_plot, text="Dendrogram")
        self.inner.add(profile, text="Cluster profiles")

    # ---- reacting to other tabs ---------------------------------------------
    def on_data_loaded(self):
        self.cd, self._cd_key, self.result = None, None, None
        self.label_box.configure(values=[NONE] + list(self.state.df.columns))
        self.label_var.set(NONE)
        self.fx_box.configure(values=[])
        self.fy_box.configure(values=[])
        self.fx_var.set("")
        self.fy_var.set("")
        for plot, text in ((self.elbow_plot, "Click 'Analyze K (elbow)'."),
                           (self.scatter_plot, "Click 'Run clustering'."),
                           (self.dend_plot, "Click 'Run clustering'."),
                           (self.heat_plot, "Click 'Run clustering'.")):
            plot.clear(text)
        self.profile_table.clear()
        self.info_var.set("Data loaded. " + HINT)

    def on_data_prepared(self):
        # a classification target makes a handy label for comparing clusters with
        if self.state.data and self.state.data["task"] == "classification":
            self.label_var.set(self.state.target)

    # ---- data preparation ---------------------------------------------------
    def _label(self):
        label = self.label_var.get()
        return None if label in ("", NONE) else label

    def _ensure_data(self):
        df = self.state.df
        if df is None:
            messagebox.showinfo("Open a CSV first", "Open a CSV file on the Data tab.")
            return False
        label = self._label()
        key = (id(df), label, self.use_text_var.get())
        if self.cd is not None and key == self._cd_key:
            return True

        work = df
        if not self.use_text_var.get():
            keep = df.select_dtypes(include="number").columns.tolist()
            if label and label not in keep:
                keep.append(label)
            work = df[keep]
        try:
            self.cd = prepare_clustering_data(work, target=label)
        except PreprocessingError as e:
            messagebox.showerror("Cannot cluster this data", str(e))
            return False
        self._cd_key, self.result = key, None
        cols = numeric_columns(self.cd["df_clean"])
        self.fx_box.configure(values=cols)
        self.fy_box.configure(values=cols)
        if len(cols) >= 2:
            self.fx_var.set(cols[0])
            self.fy_var.set(cols[1])
        return True

    # ---- elbow analysis -----------------------------------------------------
    def analyze(self):
        if not self._ensure_data():
            return
        X = self.cd["X"]
        self.analyze_btn.state(["disabled"])
        self.info_var.set("Trying K = 2 to 10 ...")
        BackgroundTask(self.root, lambda _progress: elbow_analysis(X),
                       self._on_elbow, self._on_error)

    def _on_elbow(self, elbow_df):
        self.analyze_btn.state(["!disabled"])
        suggestion = suggest_k(elbow_df)
        self.elbow_plot.show(plot_elbow(elbow_df, suggestion))
        self.k_var.set(str(suggestion["elbow"]))
        self.info_var.set(
            f"Elbow method suggests K={suggestion['elbow']}; best silhouette is at K={suggestion['silhouette']}. "
            f"K set to {suggestion['elbow']} - change it if you prefer, then click 'Run clustering'.")
        self.inner.select(self.elbow_plot)

    def _on_error(self, exc):
        self.analyze_btn.state(["!disabled"])
        self.info_var.set("Analysis failed.")
        messagebox.showerror("Analysis failed", f"{type(exc).__name__}: {exc}")

    # ---- clustering ---------------------------------------------------------
    def run(self):
        if not self._ensure_data():
            return
        X = self.cd["X"]
        try:
            k = int(self.k_var.get())
        except ValueError:
            messagebox.showerror("Invalid K", "K must be a whole number.")
            return
        if not 2 <= k < len(X):
            messagebox.showerror("Invalid K", f"K must be between 2 and {len(X) - 1}.")
            return

        linkage = ALGORITHMS[self.algo_var.get()]
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            result = run_kmeans(X, k) if linkage is None else run_hierarchical(X, k, linkage)
        except Exception as e:
            messagebox.showerror("Clustering failed", f"{type(e).__name__}: {e}")
            return
        finally:
            self.root.config(cursor="")

        self.result = result
        self._render_scatter()
        profile = cluster_profile(result, self.cd["df_clean"])
        self.profile_table.set_dataframe(profile.reset_index())
        self.heat_plot.show(plot_profile_heatmap(profile))
        self.dend_plot.show(plot_dendrogram(X, linkage or "ward", k=k))
        self.info_var.set(self._summary(result, k))
        self.inner.select(self.scatter_plot)

    def _render_scatter(self):
        if self.result is None or self.cd is None:
            return
        fig = plot_clusters_2d(self.result, self.cd["df_clean"], self.fx_var.get() or None,
                               self.fy_var.get() or None)
        if fig is None:
            self.scatter_plot.clear("Need at least 2 numeric columns to draw the cluster scatter plot.")
        else:
            self.scatter_plot.show(fig)

    def _summary(self, result, k):
        parts = [f"{result['algorithm']}, K={k}"]
        parts += [f"{name}: {_num(value)}" for name, value in result["metrics"].items()]
        compared = compare_with_labels(result, self.cd["y_true"])
        if compared:
            parts += [f"{name}: {_num(value)}" for name, value in compared.items()]
        text = "   |   ".join(parts)
        if result["sampled"]:
            text += f"\nHierarchical clustering used a random sample of {len(result['idx'])} rows (it is slow on big data)."
        text += "\nSilhouette: higher is better.  Davies-Bouldin: lower is better.  ARI/NMI: 1 = perfect match with the label column."
        return text
