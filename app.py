"""
app.py - AutoLab entry point.

"""

import matplotlib
matplotlib.use("TkAgg")      # must be set before anything imports pyplot

import tkinter as tk
from tkinter import ttk

from ui.clustering_tab import ClusteringTab
from ui.data_tab import DataTab
from ui.models_tab import ModelsTab
from ui.predict_tab import PredictTab
from ui.results_tab import ResultsTab
from ui.state import AppState
from ui.theme import apply_theme

APP_TITLE = "AutoLab - Automated Machine Learning Workbench"


def build_app(root):
    """Create the shared state and all tabs inside `root`. Returns (state, tabs)."""
    apply_theme(root)
    state = AppState()

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=8, pady=8)

    tabs = {
        "data": DataTab(notebook, state),
        "models": ModelsTab(notebook, state, root),
        "results": ResultsTab(notebook, state, root),
        "predict": PredictTab(notebook, state),
        "clustering": ClusteringTab(notebook, state, root),
    }
    notebook.add(tabs["data"], text="1. Data")
    notebook.add(tabs["models"], text="2. Models")
    notebook.add(tabs["results"], text="3. Results")
    notebook.add(tabs["predict"], text="4. Predict")
    notebook.add(tabs["clustering"], text="5. Clustering")
    return state, tabs


def main():
    try:    # sharper text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    root.title(APP_TITLE)
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(1250, int(screen_w * 0.94)), min(780, int(screen_h * 0.86))
    root.geometry(f"{w}x{h}+{(screen_w - w) // 2}+{max(0, (screen_h - h) // 2 - 20)}")
    root.minsize(min(1000, w), min(600, h))
    build_app(root)
    root.mainloop()


if __name__ == "__main__":
    main()