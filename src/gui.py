"""
src/gui.py
Presentation Layer - Tkinter GUI that binds all three serialised models
into a unified interactive application.

Run from the project root: python src/gui.py
"""

import os
import sys
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import predict_all, ZONE_GUIDANCE
from src.utils import load_metrics

# Paths
SCALER_PATH  = os.path.join("models", "scaler.joblib")
ENCODER_PATH = os.path.join("models", "label_encoder.joblib")

FEAT_IMP_IMG  = os.path.join("results", "feature_importance.png")
CLUSTER_IMG   = os.path.join("results", "cluster_scatter.png")
RESIDUAL_IMG  = os.path.join("results", "residual_plot.png")

# Color palette
BG        = "#1B2631"
PANEL     = "#212F3C"
ACCENT    = "#1ABC9C"
ACCENT2   = "#3498DB"
TEXT      = "#ECF0F1"
TEXT_DIM  = "#95A5A6"
SUCCESS   = "#2ECC71"
WARNING   = "#F39C12"
ERROR     = "#E74C3C"

FONT_H1   = ("Segoe UI", 18, "bold")
FONT_H2   = ("Segoe UI", 13, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_MONO = ("Consolas", 10)


class SmartAgriApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Smart Agriculture Decision Support System")
        self.configure(bg=BG)
        self.state("zoomed")  # maximise on start

        # Load artifacts
        if not os.path.exists(SCALER_PATH):
            messagebox.showerror(
                "Models Not Found",
                "Run train_all.py first to train and serialise the models."
            )
            self.destroy()
            return

        self.scaler = joblib.load(SCALER_PATH)
        self.le     = joblib.load(ENCODER_PATH)
        self.metrics = load_metrics()

        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Header bar
        header = tk.Frame(self, bg=ACCENT, height=56)
        header.pack(fill="x")
        tk.Label(header, text="Smart Agriculture Decision Support System",
                 font=FONT_H1, bg=ACCENT, fg="white").pack(side="left", padx=20, pady=10)
        tk.Label(header, text="AI Lab - Bahria University",
                 font=FONT_BODY, bg=ACCENT, fg="white").pack(side="right", padx=20)

        # Main area: left sidebar + right notebook
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=10, pady=10)

        self._build_sidebar(main)
        self._build_notebook(main)

    def _build_sidebar(self, parent):
        sidebar = tk.Frame(parent, bg=PANEL, width=300)
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="Input Parameters", font=FONT_H2,
                 bg=PANEL, fg=ACCENT).pack(pady=(15, 5), padx=10, anchor="w")
        tk.Label(sidebar, text="Enter soil and climatic values below",
                 font=FONT_BODY, bg=PANEL, fg=TEXT_DIM).pack(padx=10, anchor="w")

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=10, pady=10)

        self.inputs = {}
        fields = [
            ("N",           "Nitrogen (kg/ha)",      0,   140),
            ("P",           "Phosphorous (kg/ha)",   5,   145),
            ("K",           "Potassium (kg/ha)",     5,   205),
            ("temperature", "Temperature (°C)",      8,   44),
            ("humidity",    "Humidity (%)",          14,  100),
            ("ph",          "Soil pH",               3.5, 9.9),
            ("rainfall",    "Rainfall (mm)",         20,  300),
        ]

        for key, label, lo, hi in fields:
            frame = tk.Frame(sidebar, bg=PANEL)
            frame.pack(fill="x", padx=12, pady=4)

            tk.Label(frame, text=label, font=FONT_BODY,
                     bg=PANEL, fg=TEXT).pack(anchor="w")

            row = tk.Frame(frame, bg=PANEL)
            row.pack(fill="x")

            var = tk.DoubleVar(value=round((lo + hi) / 2, 1))
            self.inputs[key] = var

            slider = ttk.Scale(row, from_=lo, to=hi, variable=var,
                               orient="horizontal", length=170,
                               command=lambda _, k=key: self._update_entry(k))
            slider.pack(side="left")

            entry = tk.Entry(row, textvariable=var, width=7,
                             bg="#2C3E50", fg=TEXT, font=FONT_MONO,
                             insertbackground=TEXT, relief="flat")
            entry.pack(side="left", padx=(6, 0))
            entry.bind("<Return>", lambda _: self._predict())

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=10, pady=12)

        # Predict button
        pred_btn = tk.Button(
            sidebar, text="Run Prediction", font=("Segoe UI", 12, "bold"),
            bg=ACCENT, fg="white", relief="flat", cursor="hand2",
            activebackground="#17A589", activeforeground="white",
            command=self._predict
        )
        pred_btn.pack(fill="x", padx=12, pady=4)

        # Reset button
        reset_btn = tk.Button(
            sidebar, text="Reset Defaults", font=FONT_BODY,
            bg="#2C3E50", fg=TEXT_DIM, relief="flat", cursor="hand2",
            command=self._reset
        )
        reset_btn.pack(fill="x", padx=12, pady=2)

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=10, pady=10)

        # Results panel
        tk.Label(sidebar, text="Results", font=FONT_H2,
                 bg=PANEL, fg=ACCENT).pack(anchor="w", padx=12)

        self.result_text = tk.Text(
            sidebar, height=12, bg="#0D1B2A", fg=SUCCESS,
            font=FONT_MONO, relief="flat", wrap="word",
            state="disabled", padx=8, pady=8
        )
        self.result_text.pack(fill="x", padx=12, pady=6)

        # Model metrics summary
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=10, pady=6)
        tk.Label(sidebar, text="Model Metrics", font=FONT_H2,
                 bg=PANEL, fg=ACCENT).pack(anchor="w", padx=12)
        self._build_metrics_labels(sidebar)

    def _build_metrics_labels(self, parent):
        m = self.metrics
        lines = []
        if "decision_tree" in m:
            dt = m["decision_tree"]
            lines.append(f"Decision Tree  Acc: {dt.get('accuracy', 0):.3f}  F1: {dt.get('f1', 0):.3f}")
        if "clustering" in m:
            cl = m["clustering"]
            lines.append(f"KMeans         Sil: {cl.get('silhouette_test', 0):.3f}")
        if "linear_regression" in m:
            lr = m["linear_regression"]
            lines.append(f"Linear Reg     R2:  {lr.get('R2', 0):.3f}  RMSE: {lr.get('RMSE', 0):.3f}")

        for line in lines:
            tk.Label(parent, text=line, font=("Consolas", 9),
                     bg=PANEL, fg=TEXT_DIM).pack(anchor="w", padx=14, pady=1)

    def _build_notebook(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(side="left", fill="both", expand=True)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",        background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",    background=PANEL, foreground=TEXT,
                        padding=[12, 6], font=FONT_BODY)
        style.map("TNotebook.Tab",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", "white")])

        # Tab 1: Feature Importance
        tab1 = tk.Frame(nb, bg=BG)
        nb.add(tab1, text=" Feature Importance ")
        self._embed_plot(tab1, FEAT_IMP_IMG, "Decision Tree - Feature Importance")

        # Tab 2: Cluster Scatter
        tab2 = tk.Frame(nb, bg=BG)
        nb.add(tab2, text=" Soil Cluster Map ")
        self._embed_plot(tab2, CLUSTER_IMG, "KMeans - Soil Profile Clusters")

        # Tab 3: Residual Plot
        tab3 = tk.Frame(nb, bg=BG)
        nb.add(tab3, text=" Residual Analysis ")
        self._embed_plot(tab3, RESIDUAL_IMG, "Linear Regression - Residuals")

        # Tab 4: Live Prediction Chart
        tab4 = tk.Frame(nb, bg=BG)
        nb.add(tab4, text=" Live Input Radar ")
        self._build_radar_tab(tab4)

        self.nb = nb

    def _embed_plot(self, parent, img_path: str, title: str):
        if not os.path.exists(img_path):
            tk.Label(parent,
                     text=f"Plot not found.\nRun train_all.py first.\n\n({img_path})",
                     font=FONT_BODY, bg=BG, fg=WARNING).pack(expand=True)
            return

        img = plt.imread(img_path)
        fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
        ax.imshow(img)
        ax.axis("off")
        fig.tight_layout(pad=0)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_radar_tab(self, parent):
        tk.Label(parent,
                 text="Live Input Visualisation (updates on each prediction)",
                 font=FONT_BODY, bg=BG, fg=TEXT_DIM).pack(pady=(8, 2))

        self.radar_fig, self.radar_ax = plt.subplots(
            subplot_kw={"projection": "polar"},
            figsize=(6, 5), facecolor=BG
        )
        self.radar_fig.patch.set_facecolor(BG)
        self.radar_canvas = FigureCanvasTkAgg(self.radar_fig, master=parent)
        self.radar_canvas.draw()
        self.radar_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_radar(None)

    def _draw_radar(self, values):
        labels = ["N", "P", "K", "Temp", "Humidity", "pH", "Rainfall"]
        n = len(labels)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]

        ax = self.radar_ax
        ax.clear()
        ax.set_facecolor(PANEL)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, color=TEXT, fontsize=10)
        ax.tick_params(axis="y", colors=TEXT_DIM)

        if values is not None:
            # Normalise each to [0,1] using rough known ranges
            ranges = [(0,140),(5,145),(5,205),(8,44),(14,100),(3.5,9.9),(20,300)]
            norm = [(v - lo) / (hi - lo) for v, (lo, hi) in zip(values, ranges)]
            norm += norm[:1]
            ax.plot(angles, norm, color=ACCENT, linewidth=2)
            ax.fill(angles, norm, color=ACCENT, alpha=0.25)

        self.radar_canvas.draw()

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    def _update_entry(self, key):
        pass  # sliders auto-update DoubleVar

    def _reset(self):
        defaults = {
            "N": 50, "P": 50, "K": 50,
            "temperature": 25, "humidity": 60,
            "ph": 6.5, "rainfall": 100
        }
        for k, v in defaults.items():
            self.inputs[k].set(v)

    def _predict(self):
        try:
            vals = [
                self.inputs["N"].get(),
                self.inputs["P"].get(),
                self.inputs["K"].get(),
                self.inputs["temperature"].get(),
                self.inputs["humidity"].get(),
                self.inputs["ph"].get(),
                self.inputs["rainfall"].get(),
            ]
        except Exception as e:
            messagebox.showerror("Input Error", str(e))
            return

        input_array = np.array([vals])
        try:
            result = predict_all(input_array, self.scaler, self.le)
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))
            return

        self._display_result(result)
        self._draw_radar(vals)
        self.nb.select(3)  # jump to live radar tab

    def _display_result(self, r: dict):
        text = (
            f"CROP RECOMMENDATION\n"
            f"  Recommended Crop : {r['crop']}\n\n"
            f"SOIL CLUSTER\n"
            f"  Assigned Zone    : {r['zone']}\n"
            f"  Guidance         : {r['zone_guidance']}\n\n"
            f"YIELD PREDICTION\n"
            f"  Predicted Yield  : {r['yield_pred']} t/ha\n"
            f"  Confidence Range : [{r['yield_low']} - {r['yield_high']}] t/ha\n"
        )
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("end", text)
        self.result_text.configure(state="disabled")


def main():
    # Make sure we run from project root
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root_dir)
    app = SmartAgriApp()
    app.mainloop()


if __name__ == "__main__":
    main()
