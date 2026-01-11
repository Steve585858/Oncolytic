# plot.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

class plot:
    def __init__(self, control_file, treated_file, virus_file):
        self.control_file = control_file
        self.treated_file = treated_file
        self.virus_file = virus_file

    # ---------------------------------------------------------
    # Load data
    # ---------------------------------------------------------
    def load_data(self):
        self.time_control, self.tumor_control = np.loadtxt(self.control_file, unpack=True)
        self.time_treated, self.tumor_treated = np.loadtxt(self.treated_file, unpack=True)
        self.time_virus, self.virus_load = np.loadtxt(self.virus_file, unpack=True)

        self.time_control = self._clean_time(self.time_control)
        self.time_treated = self._clean_time(self.time_treated)
        self.time_virus = self._clean_time(self.time_virus)

    # ---------------------------------------------------------
    # Clean time arrays
    # ---------------------------------------------------------
    def _clean_time(self, arr):
        arr = np.array(arr, dtype=float)
        arr = arr[np.isfinite(arr)]
        arr = arr.reshape(-1)
        arr = np.unique(arr)
        arr = np.sort(arr)

        if np.any(np.diff(arr) <= 0):
            raise ValueError("Time array is not strictly increasing.")

        return arr

    # ---------------------------------------------------------
    # Evaluate model
    # ---------------------------------------------------------
    def _eval_model(self, model, x):
        if callable(model):
            return np.asarray(model(x)).reshape(-1)

        model = np.asarray(model).reshape(-1)
        if model.shape[0] != x.shape[0]:
            raise ValueError("Model length does not match data length.")
        return model

    # ---------------------------------------------------------
    # Plot Figure 2
    # ---------------------------------------------------------
    def plot_figure2(self, model_control=None, model_treated=None, model_virus=None):
        fig, axes = plt.subplots(3, 1, figsize=(8, 12))

        # -------------------------
        # Panel A — Control
        # -------------------------
        ax = axes[0]
        ax.scatter(self.time_control, self.tumor_control, color='black', label="Experiment")

        if model_control is not None:
            y = self._eval_model(model_control, self.time_control)
            ax.plot(self.time_control, y, color='red', lw=2, label="Model")

        ax.set_ylabel("Tumor volume (mm³)")
        ax.set_title("Control Tumors")
        ax.set_yscale("log")
        ax.set_yticks([1e2, 1e3])
        ax.get_yaxis().set_major_formatter(ScalarFormatter())
        ax.grid(True)
        ax.legend()

        # -------------------------
        # Panel B — Treated
        # -------------------------
        ax = axes[1]
        ax.scatter(self.time_treated, self.tumor_treated, color='black', label="Experiment")

        if model_treated is not None:
            y = self._eval_model(model_treated, self.time_treated)
            ax.plot(self.time_treated, y, color='red', lw=2, label="Model")

        ax.set_ylabel("Tumor volume (mm³)")
        ax.set_title("Treated Tumors")
        ax.set_yscale("log")
        ax.grid(True)
        ax.legend()

        # -------------------------
        # Panel C — Virus
        # -------------------------
        ax = axes[2]
        ax.scatter(self.time_virus, self.virus_load, color='black', label="Experiment")

        if model_virus is not None:
            y = self._eval_model(model_virus, self.time_virus)
            ax.plot(self.time_virus, y, color='blue', lw=2, label="Model")

        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Viral load (TCID₅₀/ml)")
        ax.set_title("Viral Load in Tumor")
        ax.set_yscale("log")
        ax.grid(True)
        ax.legend()

        plt.tight_layout()
        plt.show()