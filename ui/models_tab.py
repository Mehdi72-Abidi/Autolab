"""models_tab.py - Tab 2: train, tune and rank all models (Labs 2-6, 8, 9)."""

import tkinter as tk
from tkinter import messagebox, ttk

from src.evaluation import plot_leaderboard
from src.models import train_all_models
from ui.tasks import BackgroundTask
from ui.widgets import DataTable, PlotFrame


class ModelsTab(ttk.Frame):
    def __init__(self, master, state, root):
        super().__init__(master, padding=10)
        self.state, self.root = state, root
        self.mode_var = tk.StringVar(value="fast")
        self.status_var = tk.StringVar(value="Prepare your data on the Data tab first.")
        self._build()
        state.subscribe("data_loaded", self.clear)
        state.subscribe("data_prepared", self.clear)

    def _build(self):
        row = ttk.Frame(self)
        row.pack(fill="x")
        ttk.Label(row, text="Tuning mode:").pack(side="left")
        ttk.Radiobutton(row, text="Fast (3-fold CV, small grids)", variable=self.mode_var,
                        value="fast").pack(side="left", padx=(8, 4))
        ttk.Radiobutton(row, text="Thorough (5-fold CV, large grids)", variable=self.mode_var,
                        value="thorough").pack(side="left", padx=4)
        self.train_btn = ttk.Button(row, text="Train all models", style="Accent.TButton",
                                    command=self.train)
        self.train_btn.pack(side="left", padx=16)

        self.progress = ttk.Progressbar(self, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(10, 2))
        ttk.Label(self, textvariable=self.status_var, style="Hint.TLabel").pack(anchor="w")

        ttk.Label(self, text="Leaderboard (ranked by cross-validation score)",
                  style="Title.TLabel").pack(anchor="w", pady=(10, 0))
        self.table = DataTable(self, height=7)
        self.table.pack(fill="x", pady=(4, 8))
        self.plot = PlotFrame(self, "Train the models to see the comparison chart.")
        self.plot.pack(fill="both", expand=True)

    def clear(self):
        self.table.clear()
        self.plot.clear("Train the models to see the comparison chart.")
        self.progress["value"] = 0
        self.status_var.set("Ready to train." if self.state.data is not None
                            else "Prepare your data on the Data tab first.")

    def train(self):
        data = self.state.data
        if data is None:
            messagebox.showinfo("Prepare data first",
                                "Open a CSV and click 'Prepare data' on the Data tab.")
            return
        mode = self.mode_var.get()
        self.train_btn.state(["disabled"])
        self.progress["value"] = 0
        self.status_var.set("Starting...")

        def work(progress):
            return train_all_models(data, mode=mode, progress_callback=progress)

        BackgroundTask(self.root, work, self._on_done, self._on_error, self._on_progress)

    def _on_progress(self, i, total, name):
        self.progress["value"] = (i - 1) / total * 100
        self.status_var.set(f"Training {name} ({i}/{total})...")

    def _on_done(self, result):
        self.state.result = result
        self.train_btn.state(["!disabled"])
        self.progress["value"] = 100
        lb = result["leaderboard"]
        base = result["baseline"]
        msg = (f"Done. Best model: {result['best_name']}   |   "
               f"Baseline ({base['name']}): {base['metric']} {base['score']:.3f}")
        if result["skipped"]:
            msg += "   |   Skipped: " + "; ".join(f"{n} ({why})" for n, why in result["skipped"])
        self.status_var.set(msg)
        self.table.set_dataframe(lb)
        self.plot.show(plot_leaderboard(result))
        self.state.emit("models_trained")

    def _on_error(self, exc):
        self.train_btn.state(["!disabled"])
        self.status_var.set("Training failed.")
        messagebox.showerror("Training failed", f"{type(exc).__name__}: {exc}")