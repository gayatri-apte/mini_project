# ============================================================
#   F1 PODIUM PREDICTOR - GUI Dashboard
#   DSBDA Mini Project — Tkinter Edition
# ============================================================
#   pip install pandas numpy matplotlib seaborn scikit-learn pillow
#   Run: python f1_podium_gui.py
# ============================================================

import tkinter as tk
from tkinter import ttk, messagebox, font as tkfont
import threading
import time
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ─────────────────────────────────────────────
#  GLOBAL COLOUR PALETTE  (F1 dark theme)
# ─────────────────────────────────────────────
C = {
    "bg":        "#0A0A0A",   # near-black background
    "panel":     "#141414",   # slightly lighter panels
    "card":      "#1C1C1C",   # card surface
    "border":    "#2A2A2A",   # subtle border
    "red":       "#E8002D",   # F1 official red
    "red_dark":  "#B00020",   # darker red for hover
    "red_glow":  "#FF1744",   # bright red accent
    "white":     "#F5F5F5",   # primary text
    "silver":    "#C0C0C0",   # secondary text
    "grey":      "#707070",   # muted text
    "gold":      "#FFD700",   # P1 gold
    "silver2":   "#C0C0C0",   # P2 silver
    "bronze":    "#CD7F32",   # P3 bronze
    "green":     "#00E676",   # success / podium
    "green_dk":  "#00C853",
    "amber":     "#FFB300",   # warning / close call
    "blue":      "#2979FF",   # info
    "btn_ghost": "#252525",   # ghost button bg
    "progress":  "#E8002D",   # progress bar fill
}

FONT_TITLE  = ("Helvetica", 28, "bold")
FONT_SUB    = ("Helvetica", 11)
FONT_LABEL  = ("Helvetica", 10, "bold")
FONT_BODY   = ("Helvetica", 10)
FONT_SMALL  = ("Helvetica", 8)
FONT_RESULT = ("Helvetica", 22, "bold")
FONT_METRIC = ("Helvetica", 13, "bold")
FONT_BTN    = ("Helvetica", 10, "bold")
FONT_MONO   = ("Courier", 9)

CSV_FILE = "F1 Races 2020-2024.csv"


# ════════════════════════════════════════════════════════════
#   1.  DATA LOADING & MODEL TRAINING  (background thread)
# ════════════════════════════════════════════════════════════
class F1ModelEngine:
    """Loads the CSV, preprocesses, trains all three models."""

    def __init__(self):
        self.df         = None
        self.TARGET     = None
        self.FEATURES   = []
        self.scaler     = None
        self.models     = {}
        self.results    = {}
        self.importances= None
        self.X_test     = None
        self.y_test     = None
        self.X_test_sc  = None
        self.loaded     = False
        self.error      = None

    # ── main pipeline ─────────────────────────────────────
    def run(self):
        try:
            self._load()
            self._preprocess()
            self._train()
            self.loaded = True
        except Exception as exc:
            self.error = str(exc)

    def _load(self):
        self.df = pd.read_csv(CSV_FILE)

    def _preprocess(self):
        df = self.df

        # Detect target
        candidates = [c for c in df.columns if 'top 3' in c.lower() or 'podium' in c.lower()]
        self.TARGET = next((c for c in candidates if df[c].nunique() <= 2), candidates[0])

        # Missing values
        for col in df.select_dtypes(include='number'):
            df[col].fillna(df[col].median(), inplace=True)
        for col in df.select_dtypes(include='object'):
            df[col].fillna(df[col].mode()[0], inplace=True)

        # Drop date
        df.drop(columns=[c for c in ['date'] if c in df.columns], inplace=True)

        # Encode categoricals
        for col in df.select_dtypes(include='object').columns:
            df[col] = pd.Categorical(df[col]).codes

        # Drop leaky columns
        leaky = ['points', 'statusId', 'raceId',
                 'Weighted_Top_3_Probability', 'Weighted_Top_3_Prob_Length']
        df.drop(columns=[c for c in leaky if c in df.columns], inplace=True)

        self.FEATURES = [c for c in df.columns if c != self.TARGET]
        X = df[self.FEATURES]
        y = df[self.TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.scaler   = StandardScaler()
        X_train_sc    = self.scaler.fit_transform(X_train)
        self.X_test_sc= self.scaler.transform(X_test)
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        self.X_train_sc = X_train_sc
        self.df = df

    def _train(self):
        mdefs = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree"      : DecisionTreeClassifier(max_depth=8, random_state=42),
            "Random Forest"      : RandomForestClassifier(n_estimators=150, max_depth=10,
                                                          random_state=42, n_jobs=-1),
        }
        for name, m in mdefs.items():
            Xtr = self.X_train_sc if name == "Logistic Regression" else self.X_train
            Xte = self.X_test_sc  if name == "Logistic Regression" else self.X_test
            m.fit(Xtr, self.y_train)
            yp  = m.predict(Xte)
            self.models[name]  = m
            self.results[name] = {
                "Accuracy" : accuracy_score (self.y_test, yp),
                "Precision": precision_score(self.y_test, yp, zero_division=0),
                "Recall"   : recall_score   (self.y_test, yp, zero_division=0),
                "F1 Score" : f1_score       (self.y_test, yp, zero_division=0),
                "Predictions": yp,
            }
        rf = self.models["Random Forest"]
        self.importances = pd.Series(rf.feature_importances_, index=self.FEATURES)
        self.best_name   = max(self.results, key=lambda k: self.results[k]["F1 Score"])

    # ── inference ─────────────────────────────────────────
    def predict(self, input_dict, model_name=None):
        if model_name is None:
            model_name = self.best_name
        model = self.models[model_name]
        row   = [input_dict.get(f, 0) for f in self.FEATURES]
        X     = np.array(row).reshape(1, -1)
        if model_name == "Logistic Regression":
            X = self.scaler.transform(X)
        pred     = int(model.predict(X)[0])
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(X)[0][1])
        else:
            prob = float(pred)
        return pred, prob


# ════════════════════════════════════════════════════════════
#   2.  SPLASH SCREEN
# ════════════════════════════════════════════════════════════
class SplashScreen(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.overrideredirect(True)
        self.configure(bg=C["bg"])
        self._center(520, 300)
        self._build()

    def _center(self, w, h):
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _build(self):
        # Racing stripe at top
        stripe = tk.Frame(self, bg=C["red"], height=6)
        stripe.pack(fill="x")

        # F1 logo area
        logo_frame = tk.Frame(self, bg=C["bg"])
        logo_frame.pack(fill="x", pady=(30, 5))

        tk.Label(logo_frame, text="F1", font=("Helvetica", 64, "bold"),
                 fg=C["red"], bg=C["bg"]).pack()

        tk.Label(self, text="PODIUM PREDICTOR", font=("Helvetica", 18, "bold"),
                 fg=C["white"], bg=C["bg"]).pack()

        tk.Label(self, text="DSBDA Mini Project  ·  Machine Learning Dashboard",
                 font=("Helvetica", 9), fg=C["grey"], bg=C["bg"]).pack(pady=(4, 20))

        # Progress bar
        self.pbar = ttk.Progressbar(self, length=320, mode="determinate",
                                    style="Splash.Horizontal.TProgressbar")
        self.pbar.pack()

        self.status = tk.Label(self, text="Initialising engine...",
                               font=FONT_SMALL, fg=C["silver"], bg=C["bg"])
        self.status.pack(pady=8)

        # Bottom stripe
        tk.Frame(self, bg=C["red"], height=4).pack(side="bottom", fill="x")

        # Style for progress bar
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Splash.Horizontal.TProgressbar",
                        troughcolor=C["panel"], background=C["red"],
                        bordercolor=C["border"], lightcolor=C["red"],
                        darkcolor=C["red_dark"])

    def set_progress(self, val, msg=""):
        self.pbar["value"] = val
        if msg:
            self.status.config(text=msg)
        self.update_idletasks()


# ════════════════════════════════════════════════════════════
#   3.  HELPER WIDGETS
# ════════════════════════════════════════════════════════════
class HoverButton(tk.Button):
    """Button with smooth hover colour change."""
    def __init__(self, master, hover_bg=None, hover_fg=None, **kw):
        self._default_bg = kw.get("bg", C["btn_ghost"])
        self._default_fg = kw.get("fg", C["white"])
        self._hover_bg   = hover_bg or C["red"]
        self._hover_fg   = hover_fg or C["white"]
        super().__init__(master, **kw)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, _):
        self.config(bg=self._hover_bg, fg=self._hover_fg)

    def _on_leave(self, _):
        self.config(bg=self._default_bg, fg=self._default_fg)


class SectionHeader(tk.Frame):
    def __init__(self, master, title, icon="", **kw):
        super().__init__(master, bg=C["panel"], **kw)
        tk.Frame(self, bg=C["red"], width=4, height=28).pack(side="left", padx=(0, 10))
        tk.Label(self, text=f"{icon}  {title}".strip(), font=FONT_LABEL,
                 fg=C["white"], bg=C["panel"]).pack(side="left", pady=8)


class InputRow(tk.Frame):
    """Label + widget in one row."""
    def __init__(self, master, label, widget_fn, **kw):
        super().__init__(master, bg=C["card"], **kw)
        tk.Label(self, text=label, font=FONT_BODY, fg=C["silver"],
                 bg=C["card"], width=28, anchor="w").pack(side="left", padx=(12, 4), pady=4)
        self.widget = widget_fn(self)
        self.widget.pack(side="left", padx=(0, 12))


# ════════════════════════════════════════════════════════════
#   4.  ANALYTICS WINDOWS  (pop-up matplotlib charts)
# ════════════════════════════════════════════════════════════
class AnalyticsWindow(tk.Toplevel):
    def __init__(self, parent, engine: F1ModelEngine, chart_type: str):
        super().__init__(parent)
        self.title(f"F1 Analytics — {chart_type}")
        self.configure(bg=C["bg"])
        self.resizable(True, True)
        self._engine = engine
        self._build(chart_type)

    def _build(self, chart_type):
        # Title bar
        tk.Frame(self, bg=C["red"], height=5).pack(fill="x")
        tk.Label(self, text=chart_type, font=("Helvetica", 14, "bold"),
                 fg=C["white"], bg=C["bg"]).pack(pady=10)

        fig = self._make_figure(chart_type)
        canvas = FigureCanvasTkAgg(fig, master=self)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        tk.Frame(self, bg=C["red"], height=4).pack(fill="x")

    def _make_figure(self, chart_type):
        eng = self._engine
        plt.rcParams.update({
            "figure.facecolor": "#141414",
            "axes.facecolor":   "#1C1C1C",
            "axes.edgecolor":   "#2A2A2A",
            "text.color":       "#F5F5F5",
            "axes.labelcolor":  "#C0C0C0",
            "xtick.color":      "#707070",
            "ytick.color":      "#707070",
            "grid.color":       "#2A2A2A",
        })

        if chart_type == "Feature Importance":
            return self._fig_importance(eng)
        elif chart_type == "Model Accuracy":
            return self._fig_accuracy(eng)
        elif chart_type == "Dataset Insights":
            return self._fig_eda(eng)
        elif chart_type == "Confusion Matrices":
            return self._fig_confusion(eng)

    # ── Feature Importance ────────────────────────────────
    @staticmethod
    def _fig_importance(eng):
        imp = eng.importances.sort_values(ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(9, 6), facecolor="#141414")
        bars = ax.barh(imp.index, imp.values,
                       color=[C["red"] if v >= imp.quantile(0.75) else "#2979FF"
                              for v in imp.values],
                       edgecolor="#0A0A0A", alpha=0.9)
        for bar, val in zip(bars, imp.values):
            ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", fontsize=8, color=C["silver"])
        ax.set_xlabel("Gini Importance")
        ax.set_title("Top 15 Feature Importances — Random Forest",
                     fontsize=13, fontweight="bold", color=C["white"], pad=12)
        ax.axvline(imp.quantile(0.75), color=C["red"], linestyle="--", alpha=0.5,
                   label="Top-25% threshold")
        ax.legend(facecolor="#1C1C1C", edgecolor="#2A2A2A")
        ax.set_facecolor("#1C1C1C")
        fig.tight_layout()
        return fig

    # ── Model Accuracy bar chart ──────────────────────────
    @staticmethod
    def _fig_accuracy(eng):
        metrics     = ["Accuracy", "Precision", "Recall", "F1 Score"]
        model_names = list(eng.results.keys())
        x     = np.arange(len(metrics))
        width = 0.22
        colors= [C["red"], "#2979FF", C["green"]]
        fig, ax = plt.subplots(figsize=(10, 5), facecolor="#141414")
        for i, (name, color) in enumerate(zip(model_names, colors)):
            vals = [eng.results[name][m] for m in metrics]
            bars = ax.bar(x + i * width, vals, width, label=name,
                          color=color, edgecolor="#0A0A0A", alpha=0.88)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.005,
                        f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7.5, color=C["white"])
        ax.set_xticks(x + width)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.15)
        ax.set_title("Model Performance Comparison",
                     fontsize=13, fontweight="bold", color=C["white"], pad=12)
        ax.legend(facecolor="#1C1C1C", edgecolor="#2A2A2A")
        ax.axhline(0.8, color=C["amber"], linestyle="--", alpha=0.4)
        ax.set_facecolor("#1C1C1C")
        fig.tight_layout()
        return fig

    # ── EDA 6-panel ───────────────────────────────────────
    @staticmethod
    def _fig_eda(eng):
        df     = eng.df
        TARGET = eng.TARGET
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor="#141414")
        fig.suptitle("Dataset Insights — Exploratory Data Analysis",
                     fontsize=14, fontweight="bold", color=C["white"])

        # P1: Class distribution
        ax = axes[0, 0]
        counts = df[TARGET].value_counts()
        ax.bar(["Not Podium", "Podium"], counts.values,
               color=[C["red"], C["green"]], edgecolor="#0A0A0A")
        ax.set_title("Class Distribution", color=C["white"])
        ax.set_facecolor("#1C1C1C")

        # P2: Grid vs Podium rate
        ax = axes[0, 1]
        if "grid" in df.columns:
            gd = df[df["grid"].between(1, 20)].groupby("grid")[TARGET].mean()
            ax.bar(gd.index, gd.values, color=C["red"], edgecolor="#0A0A0A", alpha=0.85)
            ax.set_title("Grid Position vs Podium Rate", color=C["white"])
            ax.set_xlabel("Grid Position")
        ax.set_facecolor("#1C1C1C")

        # P3: Wins vs Podium
        ax = axes[0, 2]
        if "wins" in df.columns:
            bins   = pd.cut(df["wins"], bins=[-1,0,5,15,30,999],
                            labels=["0","1-5","6-15","16-30","30+"])
            wr     = df.groupby(bins, observed=True)[TARGET].mean()
            ax.bar(wr.index.astype(str), wr.values,
                   color="#2979FF", edgecolor="#0A0A0A", alpha=0.85)
            ax.set_title("Career Wins vs Podium Rate", color=C["white"])
        ax.set_facecolor("#1C1C1C")

        # P4: Championship points dist
        ax = axes[1, 0]
        if "points_driver_champ" in df.columns:
            ax.hist(df[df[TARGET]==0]["points_driver_champ"],
                    bins=40, alpha=0.6, color=C["red"],   label="No Podium", density=True)
            ax.hist(df[df[TARGET]==1]["points_driver_champ"],
                    bins=40, alpha=0.6, color=C["green"], label="Podium",    density=True)
            ax.set_title("Championship Points Dist.", color=C["white"])
            ax.legend(facecolor="#1C1C1C", edgecolor="#2A2A2A")
        ax.set_facecolor("#1C1C1C")

        # P5: Constructor performance
        ax = axes[1, 1]
        if "constructorId" in df.columns:
            tc = (df.groupby("constructorId")[TARGET].mean()
                    .sort_values(ascending=False).head(10))
            ax.barh(tc.index.astype(str), tc.values,
                    color=C["amber"], edgecolor="#0A0A0A", alpha=0.85)
            ax.set_title("Top 10 Constructors by Podium Rate", color=C["white"])
        ax.set_facecolor("#1C1C1C")

        # P6: Correlation heatmap
        ax = axes[1, 2]
        corr_w  = df.corr(numeric_only=True)[TARGET].drop(TARGET).abs().sort_values(ascending=False)
        top_c   = corr_w.head(8).index.tolist() + [TARGET]
        cm      = df[top_c].corr(numeric_only=True)
        mask    = np.triu(np.ones_like(cm, dtype=bool))
        sns.heatmap(cm, mask=mask, ax=ax, annot=True, fmt=".2f",
                    cmap="RdYlGn", center=0, linewidths=0.5,
                    annot_kws={"size": 7})
        ax.set_title("Correlation Heatmap", color=C["white"])
        ax.set_facecolor("#1C1C1C")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(C["silver"])
            lbl.set_fontsize(6.5)

        fig.tight_layout()
        return fig

    # ── Confusion matrices ────────────────────────────────
    @staticmethod
    def _fig_confusion(eng):
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor="#141414")
        fig.suptitle("Confusion Matrices — All Models",
                     fontsize=13, fontweight="bold", color=C["white"])
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "f1", [C["panel"], C["red"]])
        for ax, (name, res) in zip(axes, eng.results.items()):
            Xte = eng.X_test_sc if name == "Logistic Regression" else eng.X_test
            cm  = confusion_matrix(eng.y_test, res["Predictions"])
            disp= ConfusionMatrixDisplay(cm, display_labels=["Not Podium","Podium"])
            disp.plot(ax=ax, cmap=cmap, colorbar=False)
            ax.set_title(name, color=C["white"])
            ax.set_facecolor("#1C1C1C")
            for txt in ax.texts:
                txt.set_color(C["white"])
        fig.tight_layout()
        return fig


# ════════════════════════════════════════════════════════════
#   5.  MAIN APPLICATION WINDOW
# ════════════════════════════════════════════════════════════
class F1PodiumApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.withdraw()                   # hide until splash done
        self.title("F1 Podium Predictor — DSBDA Mini Project")
        self.configure(bg=C["bg"])
        self.resizable(True, True)

        self.engine      = F1ModelEngine()
        self._inputs     = {}             # StringVar / IntVar for each feature
        self._anim_id    = None
        self._prob_val   = tk.DoubleVar(value=0.0)

        self._show_splash()

    # ── Splash & background loading ───────────────────────
    def _show_splash(self):
        self.splash = SplashScreen(self)
        self.splash.set_progress(5, "Loading dataset...")
        self._load_thread = threading.Thread(target=self._load_in_bg, daemon=True)
        self._load_thread.start()
        self._poll_load()

    def _load_in_bg(self):
        self.engine.run()

    def _poll_load(self):
        if self._load_thread.is_alive():
            val = self.splash.pbar["value"]
            steps = {10:"Loading CSV...",30:"Preprocessing data...",
                     55:"Training Logistic Regression...",
                     70:"Training Decision Tree...",
                     88:"Training Random Forest...",
                     95:"Evaluating models..."}
            for v, msg in steps.items():
                if val < v:
                    self.splash.set_progress(v, msg)
                    break
            self.after(300, self._poll_load)
        else:
            self.splash.set_progress(100, "Ready!")
            self.after(600, self._launch_main)

    def _launch_main(self):
        if self.engine.error:
            messagebox.showerror("Load Error",
                f"Could not load dataset/model:\n{self.engine.error}\n\n"
                f"Make sure '{CSV_FILE}' is in the same folder.",
                parent=self.splash)
            self.splash.destroy()
            self.quit()
            return
        self.splash.destroy()
        self._build_ui()
        self._center_window(1200, 780)
        self.deiconify()
        self.lift()

    def _center_window(self, w, h):
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    # ── UI Construction ───────────────────────────────────
    def _build_ui(self):
        self._build_header()
        self._build_body()
        self._build_statusbar()

    # ─ Header ────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=C["bg"], height=80)
        hdr.pack(fill="x", pady=0)

        # Top racing stripe
        tk.Frame(hdr, bg=C["red"], height=5).pack(fill="x")

        inner = tk.Frame(hdr, bg=C["bg"])
        inner.pack(fill="x", padx=24, pady=8)

        # Left – title block
        left = tk.Frame(inner, bg=C["bg"])
        left.pack(side="left")

        tk.Label(left, text="F1", font=("Helvetica", 40, "bold"),
                 fg=C["red"], bg=C["bg"]).pack(side="left", padx=(0, 10))

        titles = tk.Frame(left, bg=C["bg"])
        titles.pack(side="left", anchor="s")
        tk.Label(titles, text="PODIUM PREDICTOR",
                 font=("Helvetica", 18, "bold"), fg=C["white"], bg=C["bg"]).pack(anchor="w")
        tk.Label(titles, text="DSBDA Mini Project  ·  Machine Learning Dashboard",
                 font=("Helvetica", 9), fg=C["grey"], bg=C["bg"]).pack(anchor="w")

        # Right – model info badge
        right = tk.Frame(inner, bg=C["bg"])
        right.pack(side="right")
        best = self.engine.best_name
        bm   = self.engine.results[best]
        badge = tk.Frame(right, bg=C["card"],
                         highlightbackground=C["red"], highlightthickness=1)
        badge.pack(padx=8, pady=4)
        tk.Label(badge, text="BEST MODEL", font=("Helvetica", 7, "bold"),
                 fg=C["red"], bg=C["card"]).pack(padx=12, pady=(6, 0))
        tk.Label(badge, text=best, font=("Helvetica", 10, "bold"),
                 fg=C["white"], bg=C["card"]).pack(padx=12)
        stats = tk.Frame(badge, bg=C["card"])
        stats.pack(padx=12, pady=(2, 8))
        for k in ["Accuracy","F1 Score"]:
            tk.Label(stats, text=f"{k}: {bm[k]:.3f}",
                     font=("Helvetica", 8), fg=C["silver"], bg=C["card"]).pack(side="left", padx=6)

        # Bottom thin stripe
        tk.Frame(hdr, bg=C["border"], height=1).pack(fill="x")

    # ─ Body (two-column layout) ───────────────────────────
    def _build_body(self):
        body = tk.Frame(self, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=16, pady=8)

        # LEFT column — inputs + analytics
        left = tk.Frame(body, bg=C["bg"])
        left.pack(side="left", fill="y", padx=(0, 8))

        # RIGHT column — prediction output
        right = tk.Frame(body, bg=C["bg"])
        right.pack(side="left", fill="both", expand=True)

        self._build_input_panel(left)
        self._build_analytics_panel(left)
        self._build_output_panel(right)

    # ─ Input panel ────────────────────────────────────────
    def _build_input_panel(self, parent):
        SectionHeader(parent, "RACE INPUTS", "◈").pack(fill="x", pady=(0, 4))

        card = tk.Frame(parent, bg=C["card"],
                        highlightbackground=C["border"], highlightthickness=1)
        card.pack(fill="x")

        eng = self.engine
        df  = eng.df

        # Collect feature metadata
        self._sv = {}   # str vars

        # We expose key features as proper controls; rest as entry boxes
        KEY_FEATURES = {
            "grid"               : ("Grid Position (1-20)", "spin", 1, 20),
            "wins"               : ("Career Wins",          "spin", 0, 200),
            "points_driver_champ": ("Driver Champ Points",  "entry", None, None),
            "prom_points_10"     : ("Promo Points (10-race)","entry", None, None),
            "constructorId"      : ("Constructor ID",       "entry", None, None),
            "driverRef"          : ("Driver Ref (encoded)", "entry", None, None),
            "circuitId"          : ("Circuit ID",           "entry", None, None),
            "year"               : ("Race Year",            "spin", 2000, 2024),
            "round"              : ("Race Round",           "spin", 1, 24),
        }

        row_count = 0
        for feat in eng.FEATURES:
            if feat not in self._sv:
                self._sv[feat] = tk.StringVar(value="0")

            meta = KEY_FEATURES.get(feat)
            label = meta[0] if meta else feat.replace("_"," ").title()
            wtype = meta[1] if meta else "entry"
            lo    = meta[2] if meta else 0
            hi    = meta[3] if meta else 9999

            row = tk.Frame(card, bg=C["card"])
            row.pack(fill="x", padx=4, pady=1)

            tk.Label(row, text=label, font=FONT_BODY, fg=C["silver"],
                     bg=C["card"], width=26, anchor="w").pack(side="left", padx=(8,2))

            if wtype == "spin":
                w = tk.Spinbox(row, from_=lo, to=hi, textvariable=self._sv[feat],
                               width=8, font=FONT_BODY,
                               bg=C["panel"], fg=C["white"],
                               buttonbackground=C["btn_ghost"],
                               relief="flat", highlightthickness=0,
                               insertbackground=C["white"])
            else:
                w = tk.Entry(row, textvariable=self._sv[feat], width=10,
                             font=FONT_BODY, bg=C["panel"], fg=C["white"],
                             relief="flat", highlightthickness=1,
                             highlightcolor=C["red"],
                             highlightbackground=C["border"],
                             insertbackground=C["white"])

            # Set a smart default from dataset median
            try:
                med = float(df[feat].median())
                self._sv[feat].set(str(int(med) if med == int(med) else round(med,2)))
            except Exception:
                pass

            w.pack(side="left", padx=4, pady=2)
            row_count += 1

        # Model selector
        sep = tk.Frame(card, bg=C["border"], height=1)
        sep.pack(fill="x", padx=8, pady=4)

        mrow = tk.Frame(card, bg=C["card"])
        mrow.pack(fill="x", padx=4, pady=(2, 8))
        tk.Label(mrow, text="Select Model", font=FONT_BODY, fg=C["silver"],
                 bg=C["card"], width=26, anchor="w").pack(side="left", padx=(8,2))

        self._model_var = tk.StringVar(value=eng.best_name)
        combo = ttk.Combobox(mrow, textvariable=self._model_var,
                             values=list(eng.models.keys()),
                             width=22, font=FONT_BODY, state="readonly")
        combo.pack(side="left", padx=4)

        # Style combo
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                        fieldbackground=C["panel"], background=C["panel"],
                        foreground=C["white"], selectbackground=C["red"],
                        selectforeground=C["white"], arrowcolor=C["red"])

    # ─ Analytics panel ────────────────────────────────────
    def _build_analytics_panel(self, parent):
        SectionHeader(parent, "ANALYTICS", "▣").pack(fill="x", pady=(12, 4))

        card = tk.Frame(parent, bg=C["card"],
                        highlightbackground=C["border"], highlightthickness=1)
        card.pack(fill="x")

        charts = [
            ("📊  Feature Importance",  "Feature Importance"),
            ("📈  Model Accuracy",       "Model Accuracy"),
            ("🔍  Dataset Insights",     "Dataset Insights"),
            ("🧮  Confusion Matrices",   "Confusion Matrices"),
        ]
        for label, ctype in charts:
            btn = HoverButton(card, text=label, font=FONT_BTN,
                              bg=C["btn_ghost"], fg=C["silver"],
                              hover_bg=C["red"], hover_fg=C["white"],
                              relief="flat", cursor="hand2",
                              command=lambda t=ctype: self._open_chart(t))
            btn.pack(fill="x", padx=8, pady=3, ipady=6)

    # ─ Output panel ───────────────────────────────────────
    def _build_output_panel(self, parent):
        # ── Result card ───────────────────────────────────
        SectionHeader(parent, "PREDICTION OUTPUT", "◉").pack(fill="x", pady=(0, 4))

        out_card = tk.Frame(parent, bg=C["card"],
                            highlightbackground=C["border"], highlightthickness=1)
        out_card.pack(fill="both", expand=True)

        # Top bar accent
        tk.Frame(out_card, bg=C["red"], height=3).pack(fill="x")

        # Big result label
        res_frame = tk.Frame(out_card, bg=C["card"])
        res_frame.pack(expand=True, fill="both", pady=20)

        self._result_icon = tk.Label(res_frame, text="🏎", font=("Helvetica", 48),
                                     fg=C["silver"], bg=C["card"])
        self._result_icon.pack(pady=(20, 4))

        self._result_label = tk.Label(res_frame,
                                      text="Enter values & press PREDICT",
                                      font=("Helvetica", 16, "bold"),
                                      fg=C["grey"], bg=C["card"], wraplength=400)
        self._result_label.pack()

        self._result_sub = tk.Label(res_frame, text="",
                                    font=("Helvetica", 10), fg=C["grey"], bg=C["card"])
        self._result_sub.pack(pady=2)

        # Probability meter
        meter_frame = tk.Frame(out_card, bg=C["card"])
        meter_frame.pack(fill="x", padx=40, pady=(0, 10))

        tk.Label(meter_frame, text="PODIUM PROBABILITY",
                 font=("Helvetica", 8, "bold"), fg=C["grey"], bg=C["card"]).pack()

        self._prob_label = tk.Label(meter_frame, text="— %",
                                    font=("Helvetica", 36, "bold"),
                                    fg=C["silver"], bg=C["card"])
        self._prob_label.pack()

        # Custom progress bar (canvas)
        self._bar_canvas = tk.Canvas(meter_frame, width=500, height=28,
                                     bg=C["panel"], highlightthickness=0)
        self._bar_canvas.pack(pady=4)
        self._bar_bg  = self._bar_canvas.create_rectangle(
            0, 0, 500, 28, fill=C["panel"], outline="")
        self._bar_fill= self._bar_canvas.create_rectangle(
            0, 0, 0, 28, fill=C["red"], outline="")
        self._bar_txt = self._bar_canvas.create_text(
            250, 14, text="", fill=C["white"],
            font=("Helvetica", 9, "bold"))

        # Podium positions display
        podium_frame = tk.Frame(out_card, bg=C["card"])
        podium_frame.pack(pady=(4, 8))
        positions = [("P1", C["gold"]), ("P2", C["silver2"]), ("P3", C["bronze"])]
        for pos, col in positions:
            p = tk.Frame(podium_frame, bg=C["card"])
            p.pack(side="left", padx=12)
            tk.Label(p, text=pos, font=("Helvetica", 14, "bold"),
                     fg=col, bg=C["card"]).pack()
            dot = tk.Label(p, text="●", font=("Helvetica", 8),
                           fg=C["border"], bg=C["card"])
            dot.pack()
            setattr(self, f"_dot_{pos.lower()}", dot)

        # Metrics row
        sep = tk.Frame(out_card, bg=C["border"], height=1)
        sep.pack(fill="x", padx=20, pady=4)

        met_row = tk.Frame(out_card, bg=C["card"])
        met_row.pack(pady=8)
        self._metric_labels = {}
        for met in ["Accuracy", "Precision", "Recall", "F1 Score"]:
            col = tk.Frame(met_row, bg=C["card"])
            col.pack(side="left", padx=18)
            lbl_v = tk.Label(col, text="—", font=FONT_METRIC,
                             fg=C["silver"], bg=C["card"])
            lbl_v.pack()
            tk.Label(col, text=met, font=FONT_SMALL,
                     fg=C["grey"], bg=C["card"]).pack()
            self._metric_labels[met] = lbl_v

        # ── Action buttons ────────────────────────────────
        btn_frame = tk.Frame(parent, bg=C["bg"])
        btn_frame.pack(fill="x", pady=(8, 4))

        buttons = [
            ("🏁  PREDICT PODIUM",    C["red"],       C["white"], self._predict),
            ("📊  PROBABILITIES",     C["btn_ghost"], C["white"], self._predict_prob),
            ("↺  RESET",             C["btn_ghost"], C["silver"], self._reset),
            ("✕  EXIT",              "#1a0000",      C["red"],    self.quit),
        ]
        for text, bg, fg, cmd in buttons:
            HoverButton(btn_frame, text=text, font=FONT_BTN,
                        bg=bg, fg=fg, hover_bg=C["red_glow"], hover_fg=C["white"],
                        relief="flat", cursor="hand2", command=cmd,
                        pady=10, padx=16).pack(
                side="left", padx=4, expand=True, fill="x")

    # ─ Status bar ─────────────────────────────────────────
    def _build_statusbar(self):
        bar = tk.Frame(self, bg=C["panel"],
                       highlightbackground=C["border"], highlightthickness=1)
        bar.pack(fill="x", side="bottom")

        tk.Frame(bar, bg=C["red"], width=4, height=20).pack(side="left")

        self._status_var = tk.StringVar(value=f"✔  Dataset loaded  ·  "
                                               f"{len(self.engine.df)} records  ·  "
                                               f"{len(self.engine.FEATURES)} features  ·  "
                                               f"Best model: {self.engine.best_name}")
        tk.Label(bar, textvariable=self._status_var,
                 font=FONT_SMALL, fg=C["silver"], bg=C["panel"]).pack(
                 side="left", padx=8, pady=3)

        # Loading spinner (hidden by default)
        self._spinner_var = tk.StringVar(value="")
        self._spinner_lbl = tk.Label(bar, textvariable=self._spinner_var,
                                     font=FONT_SMALL, fg=C["amber"], bg=C["panel"])
        self._spinner_lbl.pack(side="right", padx=8)

    # ── Predict actions ───────────────────────────────────
    def _get_input_dict(self):
        d = {}
        for feat in self.engine.FEATURES:
            try:
                d[feat] = float(self._sv[feat].get())
            except ValueError:
                messagebox.showerror("Invalid Input",
                    f"'{feat}' must be a number.\n"
                    "Please enter a valid numeric value.")
                return None
        return d

    def _predict(self):
        inp = self._get_input_dict()
        if inp is None:
            return
        self._start_spinner("Predicting...")
        self.after(80, lambda: self._do_predict(inp))

    def _do_predict(self, inp):
        model_name = self._model_var.get()
        pred, prob = self.engine.predict(inp, model_name)
        self._stop_spinner()
        self._update_output(pred, prob, model_name)

    def _predict_prob(self):
        inp = self._get_input_dict()
        if inp is None:
            return
        self._start_spinner("Computing probabilities...")
        self.after(80, lambda: self._do_all_probs(inp))

    def _do_all_probs(self, inp):
        lines = []
        for name in self.engine.models:
            p, prob = self.engine.predict(inp, name)
            lines.append(f"{name:.<30} {prob*100:5.1f}%")
        self._stop_spinner()
        messagebox.showinfo("Podium Probabilities",
                            "Podium Probability by Model:\n\n" + "\n".join(lines))

    def _reset(self):
        df = self.engine.df
        for feat in self.engine.FEATURES:
            try:
                med = float(df[feat].median())
                self._sv[feat].set(str(int(med) if med == int(med) else round(med, 2)))
            except Exception:
                self._sv[feat].set("0")
        self._result_icon.config(text="🏎", fg=C["silver"])
        self._result_label.config(text="Enter values & press PREDICT", fg=C["grey"])
        self._result_sub.config(text="")
        self._prob_label.config(text="— %", fg=C["silver"])
        self._bar_canvas.coords(self._bar_fill, 0, 0, 0, 28)
        self._bar_canvas.itemconfig(self._bar_txt, text="")
        for met, lbl in self._metric_labels.items():
            lbl.config(text="—", fg=C["silver"])
        for pos in ["p1", "p2", "p3"]:
            getattr(self, f"_dot_{pos}").config(fg=C["border"])
        self._set_status("Inputs reset to dataset medians.")

    # ── Output update ─────────────────────────────────────
    def _update_output(self, pred, prob, model_name):
        res   = self.engine.results[model_name]
        is_podium = pred == 1

        # Icon + text
        if is_podium:
            icon   = "🏆"
            msg    = "LIKELY PODIUM FINISH!"
            sub    = f"Model predicts a Top-3 finish  ·  Used: {model_name}"
            fg_res = C["green"]
        else:
            icon   = "❌"
            msg    = "NOT LIKELY PODIUM"
            sub    = f"Model predicts outside Top-3  ·  Used: {model_name}"
            fg_res = C["red"]

        self._result_icon.config(text=icon, fg=fg_res)
        self._result_label.config(text=msg, fg=fg_res)
        self._result_sub.config(text=sub, fg=C["grey"])

        # Animate probability bar
        self._animate_bar(prob)

        # Metrics
        for met, lbl in self._metric_labels.items():
            val = res[met]
            color = C["green"] if val >= 0.85 else C["amber"] if val >= 0.7 else C["red"]
            lbl.config(text=f"{val:.3f}", fg=color)

        # Podium dots
        for pos in ["p1", "p2", "p3"]:
            dot = getattr(self, f"_dot_{pos}")
            colors = {"p1": C["gold"], "p2": C["silver2"], "p3": C["bronze"]}
            dot.config(fg=colors[pos] if is_podium else C["border"])

        status_emoji = "✔" if is_podium else "✖"
        self._set_status(f"{status_emoji}  Prediction complete  ·  Model: {model_name}  "
                         f"·  Probability: {prob*100:.1f}%")

    def _animate_bar(self, target_prob, step=0, steps=40):
        """Smooth animated progress bar fill."""
        if step > steps:
            return
        progress     = target_prob * (step / steps)
        bar_width    = int(500 * progress)
        pct_text     = f"{progress*100:.1f}%"
        fill_color   = (C["green"] if target_prob >= 0.6
                        else C["amber"] if target_prob >= 0.35
                        else C["red"])
        self._bar_canvas.coords(self._bar_fill, 0, 0, bar_width, 28)
        self._bar_canvas.itemconfig(self._bar_fill, fill=fill_color)
        self._bar_canvas.itemconfig(self._bar_txt, text=pct_text)
        self._prob_label.config(text=f"{progress*100:.1f}%", fg=fill_color)
        self.after(18, lambda: self._animate_bar(target_prob, step+1, steps))

    # ── Chart opener ──────────────────────────────────────
    def _open_chart(self, chart_type):
        win = AnalyticsWindow(self, self.engine, chart_type)
        win.geometry("960x640")

    # ── Spinner ───────────────────────────────────────────
    _SPINNER_FRAMES = ["◐","◓","◑","◒"]

    def _start_spinner(self, msg=""):
        self._spinning   = True
        self._spin_frame = 0
        self._set_status(msg)
        self._tick_spinner()

    def _tick_spinner(self):
        if not self._spinning:
            return
        f = self._SPINNER_FRAMES[self._spin_frame % 4]
        self._spinner_var.set(f"  {f}")
        self._spin_frame += 1
        self._anim_id = self.after(120, self._tick_spinner)

    def _stop_spinner(self):
        self._spinning = False
        self._spinner_var.set("")
        if self._anim_id:
            self.after_cancel(self._anim_id)

    def _set_status(self, msg):
        self._status_var.set(f"  {msg}")


# ════════════════════════════════════════════════════════════
#   6.  ENTRY POINT
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = F1PodiumApp()
    app.mainloop()