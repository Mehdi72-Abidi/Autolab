"""predict_tab.py - Tab 4: predict for one new record with any trained model."""

import random
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import pandas as pd

from src.models import make_bundle, predict_row
from ui.widgets import ReadOnlyText, ScrollableFrame

FIELD_COLUMNS = 3          # how many label+input pairs fit side by side
IDLE_TEXT = "Train the models first, then enter values here."


def _fmt(value):
    return f"{value:.6g}"


class PredictTab(ttk.Frame):
    def __init__(self, master, state):
        super().__init__(master, padding=10)
        self.state = state
        self.model_var = tk.StringVar()
        self.result_var = tk.StringVar(value=IDLE_TEXT)
        self._vars, self._numeric, self._cat_maps = {}, set(), {}
        self._defaults, self._widgets = {}, []
        self._build()
        state.subscribe("models_trained", self.refresh)
        state.subscribe("data_loaded", self.clear)
        state.subscribe("data_prepared", self.clear)

    # ---- layout -------------------------------------------------------------
    def _build(self):
        row = ttk.Frame(self)
        row.pack(fill="x")
        ttk.Label(row, text="Model:").pack(side="left")
        self.model_box = ttk.Combobox(row, textvariable=self.model_var, state="readonly", width=26)
        self.model_box.pack(side="left", padx=8)
        self.predict_btn = ttk.Button(row, text="Predict", style="Accent.TButton",
                                      command=self.predict, state="disabled")
        self.predict_btn.pack(side="left", padx=(8, 4))
        self.random_btn = ttk.Button(row, text="Random test row", command=self.random_row,
                                     state="disabled")
        self.random_btn.pack(side="left", padx=4)
        self.reset_btn = ttk.Button(row, text="Reset to typical values", command=self.reset,
                                    state="disabled")
        self.reset_btn.pack(side="left", padx=4)

        ttk.Label(self, textvariable=self.result_var, style="Title.TLabel").pack(anchor="w", pady=(12, 4))
        self.details = ReadOnlyText(self, height=5)
        self.details.pack(fill="x")

        ttk.Label(self, text="Input values (empty numeric fields are treated as missing)",
                  style="Hint.TLabel").pack(anchor="w", pady=(10, 2))
        self.form = ScrollableFrame(self)
        self.form.pack(fill="both", expand=True)

    # ---- state changes ------------------------------------------------------
    def _destroy_form(self):
        for widget in self._widgets:
            widget.destroy()
        self._widgets = []
        self._vars, self._numeric, self._cat_maps, self._defaults = {}, set(), {}, {}

    def clear(self):
        self._destroy_form()
        for button in (self.predict_btn, self.random_btn, self.reset_btn):
            button.state(["disabled"])
        self.model_box.configure(values=[])
        self.model_var.set("")
        self.result_var.set(IDLE_TEXT)
        self.details.set_text("")

    def refresh(self):
        result, data = self.state.result, self.state.data
        self.model_box.configure(values=list(result["leaderboard"]["Model"]))
        self.model_var.set(result["best_name"])
        self._build_form(data)
        for button in (self.predict_btn, self.random_btn, self.reset_btn):
            button.state(["!disabled"])
        self.result_var.set("Fill in the values and click Predict.")
        self.details.set_text("")

    def _build_form(self, data):
        self._destroy_form()
        X = data["X_train"]
        numeric = set(data["numeric_cols"])
        inner = self.form.inner

        for i, col in enumerate(X.columns):
            r, c = divmod(i, FIELD_COLUMNS)
            series = X[col]
            if col in numeric:
                self._numeric.add(col)
                default = _fmt(series.median())
                label = f"{col}  [{_fmt(series.min())} .. {_fmt(series.max())}]"
                var = tk.StringVar(value=default)
                widget = ttk.Entry(inner, textvariable=var, width=16)
            else:
                values = sorted(series.dropna().unique(), key=str)
                self._cat_maps[col] = {str(v): v for v in values}
                default = str(series.mode().iloc[0]) if not series.mode().empty else ""
                label = col
                var = tk.StringVar(value=default)
                widget = ttk.Combobox(inner, textvariable=var, values=[str(v) for v in values],
                                      state="readonly", width=18)
            text = ttk.Label(inner, text=label)
            text.grid(row=r, column=2 * c, sticky="e", padx=(10, 4), pady=4)
            widget.grid(row=r, column=2 * c + 1, sticky="w", padx=(0, 14), pady=4)
            self._widgets += [text, widget]
            self._vars[col] = var
            self._defaults[col] = default

    # ---- actions ------------------------------------------------------------
    def reset(self):
        for col, var in self._vars.items():
            var.set(self._defaults[col])
        self.result_var.set("Values reset. Click Predict.")
        self.details.set_text("")

    def random_row(self):
        data = self.state.data
        if data is None:
            return
        i = random.randrange(len(data["X_test"]))
        row = data["X_test"].iloc[i]
        for col, var in self._vars.items():
            value = row[col]
            if col in self._numeric:
                var.set("" if pd.isna(value) else _fmt(value))
            else:
                var.set(str(value) if pd.notna(value) else self._defaults[col])
        y = data["y_test"].iloc[i]
        actual = data["class_names"][int(y)] if data["task"] == "classification" else _fmt(y)
        self._run(actual=actual)

    def predict(self):
        self._run(actual=None)

    def _collect_row(self):
        row = {}
        for col, var in self._vars.items():
            text = var.get().strip()
            if col in self._numeric:
                if text:
                    try:
                        row[col] = float(text)
                    except ValueError:
                        messagebox.showerror("Invalid value", f"'{col}' must be a number (got '{text}').")
                        return None
                else:
                    row[col] = np.nan
            else:
                row[col] = self._cat_maps[col].get(text, np.nan) if text else np.nan
        return row

    def _run(self, actual):
        s = self.state
        if s.result is None:
            return
        row = self._collect_row()
        if row is None:
            return
        name = self.model_var.get()
        try:
            out = predict_row(make_bundle(s.result, s.data, name), row)
        except Exception as e:
            messagebox.showerror("Prediction failed", f"{type(e).__name__}: {e}")
            return

        suffix = f"      (actual: {actual})" if actual is not None else ""
        if s.result["task"] == "classification":
            self.result_var.set(f"{s.target}: {out['prediction']}{suffix}")
            if out["probabilities"]:
                lines = [f"{cls:<22} {p * 100:5.1f}%  {'#' * int(round(p * 30))}"
                         for cls, p in sorted(out["probabilities"].items(), key=lambda kv: -kv[1])]
                self.details.set_text(f"Model: {name}\nClass probabilities:\n" + "\n".join(lines))
            else:
                self.details.set_text(f"Model: {name}\n{name} does not provide class probabilities.")
        else:
            self.result_var.set(f"Predicted {s.target}: {_fmt(out['prediction'])}{suffix}")
            self.details.set_text(f"Model: {name}")
