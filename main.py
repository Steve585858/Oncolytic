# main.py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from simulator import simulator
from plot import plot


class main:
    def __init__(self):
        pass

    # ---------------------------------------------------------
    # MODEL 1: BASIC (3D SCATTER)
    # ---------------------------------------------------------
    def run_basic_model(self):
        params = {
            "r": 0.13, "K": 980,
            "beta": 4.8e-6, "delta": 0.1,
            "p": 2.25e6, "c": 0.803
        }

        y0 = [100, 0, 2.25e4]
        t_eval = np.linspace(0, 30, 300)

        sim = simulator("one_cell_one_virus", params, y0, (0, 30), t_eval)
        sol = sim.run()
        T, I, V = sol.y

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(T, I, V, s=20)

        ax.set_xlabel("T(t)")
        ax.set_ylabel("I(t)")
        ax.set_zlabel("V(t)")
        ax.set_title("Basic OV Model")

        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------------
    # MODEL 2: TWO-CELL (2 × 3 SUBPLOTS)
    # ---------------------------------------------------------
    def run_two_cell_model(self):
        params = {
            "rc": 0.13, "Kc": 980, "beta_c": 4.8e-6, "delta_c": 0.1,
            "rn": 0.05, "Kn": 500, "beta_n": 1e-6, "delta_n": 0.1,
            "p_c": 2.25e6, "p_n": 2.25e6,
            "c": 0.803
        }

        y0 = [100, 0, 500, 0, 2.25e4]
        t_eval = np.linspace(0, 30, 300)

        sim = simulator("two_cell_one_virus", params, y0, (0, 30), t_eval)
        sol = sim.run()
        Uc, Ic, Un, In, V = sol.y
        t = sol.t

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        axes = axes.flatten()

        labels = ["Uc(t)", "Ic(t)", "Un(t)", "In(t)", "V(t)"]
        data = [Uc, Ic, Un, In, V]

        for ax, label, series in zip(axes, labels, data):
            ax.plot(t, series, lw=2)
            ax.set_title(label)
            ax.grid(True)

        axes[-1].axis("off")
        fig.suptitle("Two-Cell OV Model", fontsize=16)
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------------
    # MODEL 3: TWO-CELL, TWO-VIRUS (3 × 3 SUBPLOTS)
    # ---------------------------------------------------------
    def run_two_cell_two_virus_model(self):
        params = {
            "rc": 0.13, "Kc": 980,

            "beta_cw": 5e-6,
            "beta_cm": 4e-6,
            "beta_nw": 5e-9,
            "beta_nm": 1e-9,

            "delta_cw": 0.1, "delta_cm": 0.1,
            "delta_nw": 0.1, "delta_nm": 0.1,

            "rn": 0.2,
            "Kn": 500,

            "mu_c": 0.001,
            "mu_n": 0.001,

            "p_w": 2.25e6,
            "p_m": 2.25e6,

            "eta": 0.01,

            "c_w": 0.803,
            "c_m": 0.803
        }

        y0 = [
            100, 0, 0,
            500, 0, 0,
            2.25e4, 0
        ]

        t_eval = np.linspace(0, 30, 300)

        sim = simulator("two_cell_two_virus", params, y0, (0, 30), t_eval)
        sol = sim.run()

        (
            Uc, Ic_w, Ic_m,
            Un, In_w, In_m,
            Vw, Vm
        ) = sol.y

        t = sol.t

        fig, axes = plt.subplots(3, 3, figsize=(14, 10))
        axes = axes.flatten()

        labels = [
            "Uc(t)", "Ic_w(t)", "Ic_m(t)",
            "Un(t)", "In_w(t)", "In_m(t)",
            "Vw(t)", "Vm(t)"
        ]

        data = [
            Uc, Ic_w, Ic_m,
            Un, In_w, In_m,
            Vw, Vm
        ]

        for ax, label, series in zip(axes, labels, data):
            ax.plot(t, series, lw=2)
            ax.set_title(label)
            ax.grid(True)

        axes[-1].axis("off")
        fig.suptitle("Two-Cell, Two-Virus OV Model", fontsize=16)
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------------
    # MODEL 4: SINGLE-CELL MODEL + EXPERIMENTAL DATA (Figure 2)
    # ---------------------------------------------------------
    def run_basic_model_with_data(self):
        plotter = plot(
            control_file=r"C:\Steven\Oncolytic_Viruses\OncolyticVirusAnalysis1\Data\control.dat",
            treated_file=r"C:\Steven\Oncolytic_Viruses\OncolyticVirusAnalysis1\Data\treated.dat",
            virus_file=r"C:\Steven\Oncolytic_Viruses\OncolyticVirusAnalysis1\Data\virus.dat"
        )
        plotter.load_data()

        idx = np.argsort(plotter.time_control)
        time_sorted = plotter.time_control[idx]
        tumor_sorted = plotter.tumor_control[idx]

        params = {
            "r": 0.130,
            "K": 980,
            "beta": 4.80e-6,
            "delta": 0.100,
            "p": 2.25e6,
            "c": 0.803
        }

        y0 = [218, 0, 2.25e4]

        t_eval = time_sorted

        sim = simulator("one_cell_one_virus", params, y0, (t_eval[0], t_eval[-1]), t_eval)
        sol = sim.run()

        T = sol.y[0]
        I = sol.y[1]
        V = sol.y[2]

        tumor_volume = T + I

        plotter.time_control = time_sorted
        plotter.tumor_control = tumor_sorted

        plotter.plot_figure2(
            model_control=tumor_volume,
            model_treated=tumor_volume,
            model_virus=V
        )


if __name__ == "__main__":
    app = main()

    # Choose which model to run:
    # app.run_basic_model()
    # app.run_two_cell_model()
    # app.run_two_cell_two_virus_model()
    app.run_basic_model_with_data()