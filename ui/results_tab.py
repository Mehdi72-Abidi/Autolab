"""results_tab.py - Tab 3: inspect one model in detail and save it."""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from src.evaluation import (
    classification_report_text, compute_learning_curve, describe_learning_curve,
    get_feature_importance, plot_confusion_matrix, plot_feature_importance,
    plot_learning_curve, plot_predicted_vs_actual, plot_residuals,
)
from src.models import save_model
from ui.tasks import BackgroundTask
from ui.widgets import PlotFrame, ReadOnlyText


class ResultsTab(ttk.Frame):
    def __init__(self, master, state, root):
        super().__init__(master, padding=10)
        self.state, self.root = state, root
        self.model_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self._tab_widgets = []
        self._build()
        state.subscribe("models_trained", self.refresh)
        state.subscribe("data_loaded", self.clear)
        state.subscribe("data_prepared", self.clear)

    def _build(self):
        row = ttk.Frame(self)
        row.pack(fill="x")
        ttk.Label(row, text="Model:").pack(side="left")
        self.model_box = ttk.Combobox(row, textvariable=self.model_var, state="readonly", width=26)
        self.model_box.pack(side="left", padx=8)
        self.model_box.bind("<<ComboboxSelected>>", lambda _e: self.render())
        self.save_btn = ttk.Button(row, text="Save model...", command=self.save, state="disabled")
        self.save_btn.pack(side="left", padx=8)

        ttk.Label(self, textvariable=self.info_var, style="Hint.TLabel",
                  justify="left").pack(anchor="w", pady=(8, 6))
        self.inner = ttk.Notebook(self)
        self.inner.pack(fill="both", expand=True)
        self.clear()

    def clear(self):
        self._reset_tabs()
        self.model_box.configure(values=[])
        self.model_var.set("")
        self.save_btn.state(["disabled"])
        self.info_var.set("Train the models on the Models tab to see detailed results.")

    def _reset_tabs(self):
        for tab in self.inner.tabs():
            self.inner.forget(tab)
        for widget in self._tab_widgets:
            widget.destroy()
        self._tab_widgets = []

    def _add_tab(self, widget, title):
        self.inner.add(widget, text=title)
        self._tab_widgets.append(widget)

    def refresh(self):
        result = self.state.result
        names = list(result["leaderboard"]["Model"])      # ranked, best first
        self.model_box.configure(values=names)
        self.model_var.set(result["best_name"])
        self.save_btn.state(["!disabled"])
        self.render()

    def render(self):
        s = self.state
        if s.result is None:
            return
        name = self.model_var.get()
        result, data = s.result, s.data
        task = result["task"]
        y_test, y_pred = data["y_test"], result["predictions"][name]

        lb = result["leaderboard"]
        row = lb[lb["Model"] == name].iloc[0]
        skip = ("Rank", "Model", "Best params", "Time (s)", "Fit check")
        metrics = "   ".join(f"{c}: {row[c]:.3f}" for c in lb.columns
                             if c not in skip and pd.notna(row[c]))
        params = ", ".join(f"{k}={v}" for k, v in row["Best params"].items()) or "defaults"
        self.info_var.set(f"{name}  |  {metrics}\nFit check: {row['Fit check']}   |   "
                          f"Best parameters: {params}")

        self._reset_tabs()
        if task == "classification":
            plot = PlotFrame(self.inner)
            plot.show(plot_confusion_matrix(y_test, y_pred, data["class_names"],
                                            f"Confusion matrix - {name}"))
            self._add_tab(plot, "Confusion matrix")
            report = ReadOnlyText(self.inner)
            report.set_text(classification_report_text(y_test, y_pred, data["class_names"]))
            self._add_tab(report, "Classification report")
        else:
            plot = PlotFrame(self.inner)
            plot.show(plot_predicted_vs_actual(y_test, y_pred, f"Predicted vs actual - {name}"))
            self._add_tab(plot, "Predicted vs actual")
            resid = PlotFrame(self.inner)
            resid.show(plot_residuals(y_test, y_pred, f"Residuals - {name}"))
            self._add_tab(resid, "Residuals")

        importance = PlotFrame(self.inner, "Computing...")
        try:
            df, method = get_feature_importance(result["models"][name], data["X_test"],
                                                y_test, task)
            importance.show(plot_feature_importance(df, method, f"Feature importance - {name}"))
        except Exception as e:
            importance.clear(f"Feature importance not available: {e}")
        self._add_tab(importance, "Feature importance")

        # Learning curve is computed on demand (it re-trains the model several times)
        frame = ttk.Frame(self.inner)
        top = ttk.Frame(frame)
        top.pack(fill="x", pady=(6, 4))
        button = ttk.Button(top, text="Compute learning curve")
        button.pack(side="left")
        note = ttk.Label(top, text="Shows if the model is overfitting (takes a few seconds).",
                         style="Hint.TLabel", wraplength=850, justify="left")
        note.pack(side="left", padx=10)
        curve = PlotFrame(frame, "Click 'Compute learning curve'.")
        curve.pack(fill="both", expand=True)
        button.configure(command=lambda: self._learning_curve(name, button, note, curve))
        self._add_tab(frame, "Learning curve")

    def _learning_curve(self, name, button, note, curve):
        s = self.state
        pipe, task, data = s.result["models"][name], s.result["task"], s.data
        button.state(["disabled"])
        note.configure(text="Computing...")

        def work(_progress):
            return compute_learning_curve(pipe, data["X_train"], data["y_train"], task)

        def done(lc):
            try:
                button.state(["!disabled"])
                if lc is None:
                    note.configure(text="Not enough data for cross-validation.")
                    return
                note.configure(text=describe_learning_curve(lc))
                curve.show(plot_learning_curve(lc, f"Learning curve - {name}"))
            except tk.TclError:
                pass        # the model was switched while this was running

        def failed(exc):
            try:
                button.state(["!disabled"])
                note.configure(text=f"Could not compute: {type(exc).__name__}: {exc}")
            except tk.TclError:
                pass

        BackgroundTask(self.root, work, done, failed)

    def save(self):
        s = self.state
        name = self.model_var.get()
        if s.result is None or not name:
            return
        path = filedialog.asksaveasfilename(
            title="Save trained model", defaultextension=".pkl",
            initialfile=f"autolab_{name.replace(' ', '_').lower()}.pkl",
            filetypes=[("Pickle model", "*.pkl")])
        if not path:
            return
        try:
            save_model(path, s.result, s.data, name)
        except Exception as e:
            messagebox.showerror("Could not save model", f"{type(e).__name__}: {e}")
            return
        messagebox.showinfo("Model saved", f"Saved {name} to:\n{path}")