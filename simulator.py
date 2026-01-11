# simulator.py
import numpy as np
from scipy.integrate import solve_ivp

class simulator:
    def __init__(self, model_type, params, y0, t_span, t_eval=None):
        self.model_type = model_type
        self.params = params
        self.y0 = y0
        self.t_span = t_span
        self.t_eval = t_eval

    # ---------------------------------------------------------
    # MODEL 1: SINGLE-CELL MODEL (Figure 2)
    # ---------------------------------------------------------
    def model_one_cell_one_virus(self, t, y):
        T, I, V = y
        p = self.params

        dT = p["r"] * T * (1 - T / p["K"]) - p["beta"] * T * V
        dI = p["beta"] * T * V - p["delta"] * I

        # Correct virus equation from the paper
        dV = p["p"] * I - p["c"] * V

        return [dT, dI, dV]

    # ---------------------------------------------------------
    # MODEL 2: TWO-CELL MODEL
    # ---------------------------------------------------------
    def model_two_cell_one_virus(self, t, y):
        Uc, Ic, Un, In, V = y
        p = self.params

        dUc = p["rc"] * Uc * (1 - (Uc + Ic) / p["Kc"]) - p["beta_c"] * Uc * V
        dIc = p["beta_c"] * Uc * V - p["delta_c"] * Ic

        dUn = p["rn"] * Un * (1 - (Un + In) / p["Kn"]) - p["beta_n"] * Un * V
        dIn = p["beta_n"] * Un * V - p["delta_n"] * In

        dV = p["p_c"] * Ic + p["p_n"] * In - p["c"] * V

        return [dUc, dIc, dUn, dIn, dV]

    # ---------------------------------------------------------
    # MODEL 3: TWO-CELL, TWO-VIRUS MODEL
    # ---------------------------------------------------------
    def model_two_cell_two_virus(self, t, y):
        (
            Uc, Ic_w, Ic_m,
            Un, In_w, In_m,
            Vw, Vm
        ) = y

        p = self.params

        dUc = (
            p["rc"] * Uc * (1 - (Uc + Ic_w + Ic_m) / p["Kc"])
            - p["beta_cw"] * Uc * Vw
            - p["beta_cm"] * Uc * Vm
        )

        dIc_w = (
            p["beta_cw"] * Uc * Vw
            - p["delta_cw"] * Ic_w
            - p["mu_c"] * Ic_w
        )

        dIc_m = (
            p["beta_cm"] * Uc * Vm
            + p["mu_c"] * Ic_w
            - p["delta_cm"] * Ic_m
        )

        dUn = (
            p["rn"] * Un * (1 - (Un + In_w + In_m) / p["Kn"])
            - p["beta_nw"] * Un * Vw
            - p["beta_nm"] * Un * Vm
        )

        dIn_w = (
            p["beta_nw"] * Un * Vw
            - p["delta_nw"] * In_w
            - p["mu_n"] * In_w
        )

        dIn_m = (
            p["beta_nm"] * Un * Vm
            + p["mu_n"] * In_w
            - p["delta_nm"] * In_m
        )

        dVw = (
            (1 - p["eta"]) * p["p_w"] * Ic_w +
            (1 - p["eta"]) * p["p_w"] * In_w -
            p["c_w"] * Vw
        )

        dVm = (
            p["p_m"] * Ic_m +
            p["p_m"] * In_m +
            p["eta"] * p["p_w"] * Ic_w +
            p["eta"] * p["p_w"] * In_w -
            p["c_m"] * Vm
        )

        return [
            dUc, dIc_w, dIc_m,
            dUn, dIn_w, dIn_m,
            dVw, dVm
        ]

    # ---------------------------------------------------------
    # RUN SIMULATION
    # ---------------------------------------------------------
    def run(self):
        if self.model_type == "one_cell_one_virus":
            model = self.model_one_cell_one_virus
        elif self.model_type == "two_cell_one_virus":
            model = self.model_two_cell_one_virus
        elif self.model_type == "two_cell_two_virus":
            model = self.model_two_cell_two_virus
        else:
            raise ValueError("Unknown model type")

        sol = solve_ivp(
            fun=model,
            t_span=self.t_span,
            y0=self.y0,
            t_eval=self.t_eval,
            dense_output=True
        )
        return sol