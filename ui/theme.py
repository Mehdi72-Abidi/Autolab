"""theme.py - one place for fonts, colours and ttk styles."""

from tkinter import ttk

ACCENT = "#2F6FEB"
ACCENT_DARK = "#1F57C7"
ACCENT_DISABLED = "#9DB8F0"
FONT = "Segoe UI"


def apply_theme(root):
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    style.configure(".", font=(FONT, 10))
    style.configure("TNotebook.Tab", padding=(18, 8), font=(FONT, 10, "bold"))
    style.configure("Treeview", rowheight=24)
    style.configure("Treeview.Heading", font=(FONT, 10, "bold"))
    style.configure("Accent.TButton", background=ACCENT, foreground="white",
                    padding=(14, 6), font=(FONT, 10, "bold"))
    style.map("Accent.TButton",
              background=[("disabled", ACCENT_DISABLED), ("active", ACCENT_DARK)],
              foreground=[("disabled", "white")])
    style.configure("Title.TLabel", font=(FONT, 12, "bold"))
    style.configure("Hint.TLabel", foreground="#666666")
