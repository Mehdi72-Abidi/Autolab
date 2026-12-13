"""widgets.py - reusable widgets: embedded matplotlib plot, data table, read-only text."""

import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


class PlotFrame(ttk.Frame):
    """Shows a matplotlib Figure (from evaluation.py / clustering.py) with a save/zoom toolbar."""

    def __init__(self, master, placeholder="Nothing to show yet."):
        super().__init__(master)
        self._canvas = None
        self._toolbar = None
        self._placeholder = ttk.Label(self, text=placeholder, style="Hint.TLabel", anchor="center")
        self._placeholder.pack(fill="both", expand=True)

    def clear(self, message=None):
        if self._toolbar is not None:
            self._toolbar.destroy()
            self._toolbar = None
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
            self._canvas = None
        if message:
            self._placeholder.configure(text=message)
        self._placeholder.pack(fill="both", expand=True)

    def show(self, fig):
        if fig is None:
            self.clear("No plot available for this data.")
            return
        self.clear()
        self._placeholder.pack_forget()
        self._canvas = FigureCanvasTkAgg(fig, master=self)
        self._toolbar = NavigationToolbar2Tk(self._canvas, self, pack_toolbar=False)
        self._toolbar.update()
        self._toolbar.pack(side="bottom", fill="x")
        self._canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self._canvas.draw()


def _format_cell(value):
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{value:.4g}"
    return str(value)


class DataTable(ttk.Frame):
    """A scrollable table for a pandas DataFrame (ttk.Treeview)."""

    def __init__(self, master, height=10):
        super().__init__(master)
        self.tree = ttk.Treeview(self, show="headings", height=height)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def clear(self):
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = ()

    def set_dataframe(self, df, max_rows=500):
        self.clear()
        ids = [f"c{i}" for i in range(len(df.columns))]
        self.tree["columns"] = ids
        shown = df.head(max_rows)
        for cid, name in zip(ids, df.columns):
            sample = [_format_cell(v) for v in shown[name].head(50)]
            width = 10 * max([len(str(name))] + [len(s) for s in sample]) + 30
            self.tree.heading(cid, text=str(name))
            self.tree.column(cid, width=max(70, min(width, 320)), stretch=False, anchor="w")
        for row in shown.itertuples(index=False):
            self.tree.insert("", "end", values=[_format_cell(v) for v in row])


class ReadOnlyText(ttk.Frame):
    """A scrollable, read-only text box with a monospace font."""

    def __init__(self, master, height=8):
        super().__init__(master)
        self.text = tk.Text(self, height=height, wrap="word", font=("Consolas", 10),
                            relief="flat", borderwidth=1, padx=8, pady=6, state="disabled")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def set_text(self, content):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", content)
        self.text.configure(state="disabled")


class ScrollableFrame(ttk.Frame):
    """A frame that scrolls vertically. Put child widgets in `.inner`."""

    def __init__(self, master):
        super().__init__(master)
        background = ttk.Style().lookup("TFrame", "background") or "#dcdad5"
        self.canvas = tk.Canvas(self, highlightthickness=0, background=background)
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self._window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>",
                        lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self._window, width=e.width))
        self.canvas.configure(yscrollcommand=scroll.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        # mouse wheel scrolls only while the pointer is over this frame
        self.canvas.bind("<Enter>", lambda _e: self.canvas.bind_all("<MouseWheel>", self._on_wheel))
        self.canvas.bind("<Leave>", lambda _e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_wheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")