"""
state.py - shared application state for the Tkinter UI.

Every tab receives the same AppState object. Tabs never call each other
directly: they read/write the state and announce changes with emit(), and other
tabs react through subscribe(). This keeps the tabs independent of each other.

Events: "data_loaded" (new CSV opened), "data_prepared" (preprocessing done),
        "models_trained" (leaderboard ready).
"""


class AppState:
    def __init__(self):
        self.df = None        # raw DataFrame from the CSV
        self.path = None      # path of the loaded CSV
        self.target = None    # chosen target column
        self.data = None      # dict from preprocessing.prepare_data()
        self.result = None    # dict from models.train_all_models()
        self._subscribers = {}

    def subscribe(self, event, callback):
        self._subscribers.setdefault(event, []).append(callback)

    def emit(self, event):
        for callback in self._subscribers.get(event, []):
            callback()
