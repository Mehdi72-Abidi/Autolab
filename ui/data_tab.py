"""data_tab.py - Tab 1: open a CSV, pick the target, run preprocessing (Lab 1), explore."""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from src.evaluation import plot_correlation_heatmap, plot_target_distribution
from src.preprocessing import PreprocessingError, load_csv, prepare_data
from ui.widgets import DataTable, PlotFrame, ReadOnlyText


class DataTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master, padding=10)
        self.state = state
        self.file_var = tk.StringVar(value="No file loaded")
        self.target_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self._build()

    # ---- layout -------------------------------------------------------------
    def _build(self):
        row1 = ttk.Frame(self)
        row1.pack(fill="x")
        ttk.Button(row1, text="Open CSV...", style="Accent.TButton",
                   command=self.open_csv).pack(side="left")
        ttk.Label(row1, textvariable=self.file_var, style="Hint.TLabel").pack(side="left", padx=12)

        row2 = ttk.Frame(self)
        row2.pack(fill="x", pady=(10, 8))
        ttk.Label(row2, text="Target column:").pack(side="left")
        self.target_box = ttk.Combobox(row2, textvariable=self.target_var, state="readonly", width=28)
        self.target_box.pack(side="left", padx=8)
        self.prepare_btn = ttk.Button(row2, text="Prepare data", style="Accent.TButton",
                                      command=self.prepare, state="disabled")
        self.prepare_btn.pack(side="left")
        ttk.Label(row2, textvariable=self.info_var, style="Title.TLabel").pack(side="left", padx=16)

        panes = ttk.PanedWindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True)

        left = ttk.Frame(panes)
        ttk.Label(left, text="Data preview (first 500 rows)", style="Title.TLabel").pack(anchor="w")
        self.table = DataTable(left, height=10)
        self.table.pack(fill="both", expand=True, pady=(4, 8))
        ttk.Label(left, text="Preprocessing summary", style="Title.TLabel").pack(anchor="w")
        self.summary = ReadOnlyText(left, height=11)
        self.summary.pack(fill="both", expand=True, pady=(4, 0))
        panes.add(left, weight=1)

        right = ttk.Frame(panes)
        buttons = ttk.Frame(right)
        buttons.pack(fill="x")
        self.dist_btn = ttk.Button(buttons, text="Target distribution",
                                   command=self.show_distribution, state="disabled")
        self.dist_btn.pack(side="left")
        self.corr_btn = ttk.Button(buttons, text="Correlation heatmap",
                                   command=self.show_heatmap, state="disabled")
        self.corr_btn.pack(side="left", padx=6)
        self.plot = PlotFrame(right, "Open a CSV file to start.")
        self.plot.pack(fill="both", expand=True, pady=(6, 0))
        panes.add(right, weight=1)

    # ---- actions ------------------------------------------------------------
    def open_csv(self):
        path = filedialog.askopenfilename(
            title="Open CSV file",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            df = load_csv(path)
        except PreprocessingError as e:
            messagebox.showerror("Could not open file", str(e))
            return

        s = self.state
        s.path, s.df, s.target, s.data, s.result = path, df, None, None, None
        self.file_var.set(os.path.basename(path))
        self.info_var.set(f"{len(df)} rows x {df.shape[1]} columns")
        self.target_box.configure(values=list(df.columns))
        self.target_var.set(df.columns[-1])          # most datasets keep the target last
        self.prepare_btn.state(["!disabled"])
        self.corr_btn.state(["!disabled"])
        self.dist_btn.state(["disabled"])
        self.table.set_dataframe(df)
        self.summary.set_text("Choose the target column, then click 'Prepare data'.")
        self.show_heatmap()
        s.emit("data_loaded")

    def prepare(self):
        s = self.state
        if s.df is None:
            return
        target = self.target_var.get()
        try:
            data = prepare_data(s.df, target)
        except PreprocessingError as e:
            messagebox.showerror("Cannot prepare data", str(e))
            return
        except Exception as e:
            messagebox.showerror("Unexpected error", f"{type(e).__name__}: {e}")
            return

        s.target, s.data, s.result = target, data, None
        self.info_var.set(f"Task: {data['task']}")
        self.dist_btn.state(["!disabled"])
        self.summary.set_text(self._summary_text(data))
        self.show_distribution()
        s.emit("data_prepared")

    def show_distribution(self):
        s = self.state
        if s.data is None:
            return
        y = s.df[s.target].dropna()
        self.plot.show(plot_target_distribution(y, s.data["task"], f"Target: {s.target}"))

    def show_heatmap(self):
        if self.state.df is None:
            return
        fig = plot_correlation_heatmap(self.state.df)
        if fig is None:
            self.plot.clear("Fewer than 2 numeric columns - no correlation heatmap.")
        else:
            self.plot.show(fig)

    # ---- helpers ------------------------------------------------------------
    def _summary_text(self, d):
        s = self.state
        lines = [
            f"Target column : {s.target}",
            f"Task detected : {d['task']}",
        ]
        if d["class_names"]:
            lines.append(f"Classes       : {', '.join(d['class_names'][:10])}"
                         + (" ..." if len(d["class_names"]) > 10 else ""))
        lines += [
            f"Train / test  : {len(d['X_train'])} / {len(d['X_test'])} rows (80/20 split)",
            f"Rows removed  : {d['n_rows_removed']} (missing target)",
            "",
            f"Numeric features ({len(d['numeric_cols'])}): {', '.join(d['numeric_cols']) or '-'}",
            f"Text features    ({len(d['categorical_cols'])}): {', '.join(d['categorical_cols']) or '-'}",
            "",
            "Dropped columns:",
        ]
        lines += [f"  - {c}: {why}" for c, why in d["dropped"]] or ["  (none)"]
        missing = s.df.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        lines += ["", "Missing values (imputed automatically):"]
        lines += [f"  - {c}: {n}" for c, n in missing.head(10).items()] or ["  (none)"]
        return "\n".join(lines)
