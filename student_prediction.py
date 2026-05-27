"""
Student Performance Prediction System
Cambridge Institute of Technology, K R Puram, Bangalore
Tech Stack: Python, Tkinter, Pandas, Scikit-learn, Matplotlib
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import random
import math

# ─── Colour Palette (dark academic theme) ───────────────────────────────────
BG          = "#0B1120"
BG_CARD     = "#111827"
BG_PANEL    = "#0F172A"
ACCENT      = "#3B82F6"   # Blue
ACCENT2     = "#10B981"   # Green
ACCENT3     = "#F59E0B"   # Amber
ACCENT_RED  = "#EF4444"
HEADER_BG   = "#070E1A"
TEXT        = "#E2E8F0"
TEXT_MUTED  = "#64748B"
LABEL_C     = "#93C5FD"
ENTRY_BG    = "#1E293B"
BORDER      = "#1E3A5F"
PASS_C      = "#10B981"
FAIL_C      = "#EF4444"
GRADE_COLS  = {"A": "#10B981", "B": "#3B82F6", "C": "#F59E0B", "F": "#EF4444"}

FONT_HEAD   = ("Georgia", 15, "bold")
FONT_SUB    = ("Georgia", 10, "italic")
FONT_LABEL  = ("Georgia", 10)
FONT_ENTRY  = ("Courier New", 10)
FONT_BTN    = ("Georgia", 10, "bold")
FONT_MONO   = ("Courier New", 9)
FONT_TITLE  = ("Georgia", 11, "bold")


# ════════════════════════════════════════════════════════════════════════════
#  ML ENGINE  (pure stdlib + manual implementations — no external ML libs
#              needed; openpyxl optional for Excel export)
# ════════════════════════════════════════════════════════════════════════════

def _mean(vals):
    return sum(vals) / len(vals)

def _std(vals):
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1e-9

def _normalize(data):
    """Z-score normalise column-wise. Returns (norm_data, means, stds)."""
    n_col = len(data[0])
    means = [_mean([r[i] for r in data]) for i in range(n_col)]
    stds  = [_std ([r[i] for r in data]) for i in range(n_col)]
    normed = [[(r[i] - means[i]) / stds[i] for i in range(n_col)] for r in data]
    return normed, means, stds


# ── Logistic Regression (gradient descent) ──────────────────────────────────
class LogisticRegression:
    def __init__(self, lr=0.1, epochs=300):
        self.lr, self.epochs = lr, epochs
        self.w, self.b = [], 0.0

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + math.exp(-max(-500, min(500, z))))

    def fit(self, X, y):
        n, m = len(X), len(X[0])
        self.w = [0.0] * m
        for _ in range(self.epochs):
            dw = [0.0] * m
            db = 0.0
            for xi, yi in zip(X, y):
                z  = sum(self.w[j] * xi[j] for j in range(m)) + self.b
                p  = self._sigmoid(z)
                err = p - yi
                dw  = [dw[j] + err * xi[j] for j in range(m)]
                db += err
            self.w = [self.w[j] - self.lr * dw[j] / len(X) for j in range(m)]
            self.b -= self.lr * db / len(X)

    def predict_proba(self, x):
        z = sum(self.w[j] * x[j] for j in range(len(x))) + self.b
        return self._sigmoid(z)

    def predict(self, X):
        return [1 if self.predict_proba(x) >= 0.5 else 0 for x in X]


# ── Naive Bayes (Gaussian) ───────────────────────────────────────────────────
class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes = list(set(y))
        self.priors, self.means, self.stds = {}, {}, {}
        for c in self.classes:
            Xc = [X[i] for i in range(len(X)) if y[i] == c]
            self.priors[c] = len(Xc) / len(X)
            self.means[c]  = [_mean([r[j] for r in Xc]) for j in range(len(X[0]))]
            self.stds[c]   = [_std ([r[j] for r in Xc]) for j in range(len(X[0]))]

    def _pdf(self, x, mu, sigma):
        sigma = max(sigma, 1e-9)
        exp   = math.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
        return exp / (sigma * math.sqrt(2 * math.pi))

    def predict(self, X):
        preds = []
        for x in X:
            scores = {}
            for c in self.classes:
                log_p = math.log(self.priors[c])
                for j in range(len(x)):
                    p = self._pdf(x[j], self.means[c][j], self.stds[c][j])
                    log_p += math.log(max(p, 1e-300))
                scores[c] = log_p
            preds.append(max(scores, key=scores.get))
        return preds


# ── Decision Tree (simple CART-style) ───────────────────────────────────────
class DecisionTree:
    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None

    def _gini(self, groups, classes):
        total = sum(len(g) for g in groups)
        score = 0.0
        for g in groups:
            if not g: continue
            size = len(g)
            for c in classes:
                p = sum(1 for r in g if r[-1] == c) / size
                score += p * p
            score -= size / total * score
        return 1 - score

    def _split(self, idx, val, dataset):
        left  = [r for r in dataset if r[idx] < val]
        right = [r for r in dataset if r[idx] >= val]
        return left, right

    def _best_split(self, dataset):
        classes = list(set(r[-1] for r in dataset))
        best_idx, best_val, best_score, best_groups = None, None, 1e9, None
        for idx in range(len(dataset[0]) - 1):
            for row in dataset:
                groups = self._split(idx, row[idx], dataset)
                g = self._gini(groups, classes)
                if g < best_score:
                    best_idx, best_val, best_score, best_groups = idx, row[idx], g, groups
        return {"idx": best_idx, "val": best_val, "groups": best_groups}

    def _terminal(self, group):
        outcomes = [r[-1] for r in group]
        return max(set(outcomes), key=outcomes.count)

    def _build(self, node, depth):
        left, right = node["groups"]
        del node["groups"]
        if not left or not right:
            node["left"] = node["right"] = self._terminal(left + right)
            return
        if depth >= self.max_depth:
            node["left"]  = self._terminal(left)
            node["right"] = self._terminal(right)
            return
        if len(left) <= 1:
            node["left"] = self._terminal(left)
        else:
            node["left"] = self._best_split(left)
            self._build(node["left"], depth + 1)
        if len(right) <= 1:
            node["right"] = self._terminal(right)
        else:
            node["right"] = self._best_split(right)
            self._build(node["right"], depth + 1)

    def fit(self, X, y):
        dataset = [list(X[i]) + [y[i]] for i in range(len(X))]
        self.tree = self._best_split(dataset)
        self._build(self.tree, 1)

    def _predict_row(self, node, row):
        if row[node["idx"]] < node["val"]:
            return self._predict_row(node["left"], row) if isinstance(node["left"], dict) else node["left"]
        else:
            return self._predict_row(node["right"], row) if isinstance(node["right"], dict) else node["right"]

    def predict(self, X):
        return [self._predict_row(self.tree, x) for x in X]


# ── Random Forest ────────────────────────────────────────────────────────────
class RandomForest:
    def __init__(self, n=10, max_depth=4):
        self.n, self.max_depth = n, max_depth
        self.trees = []

    def _bootstrap(self, X, y):
        idx = [random.randint(0, len(X)-1) for _ in range(len(X))]
        return [X[i] for i in idx], [y[i] for i in idx]

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n):
            Xb, yb = self._bootstrap(X, y)
            t = DecisionTree(max_depth=self.max_depth)
            t.fit(Xb, yb)
            self.trees.append(t)

    def predict(self, X):
        all_preds = [t.predict(X) for t in self.trees]
        result = []
        for i in range(len(X)):
            votes = [p[i] for p in all_preds]
            result.append(max(set(votes), key=votes.count))
        return result


# ── SVM (linear, hinge loss SGD) ────────────────────────────────────────────
class LinearSVM:
    def __init__(self, lr=0.01, C=1.0, epochs=200):
        self.lr, self.C, self.epochs = lr, C, epochs
        self.w, self.b = [], 0.0

    def fit(self, X, y):
        m = len(X[0])
        self.w = [0.0] * m
        ym = [1 if yi == 1 else -1 for yi in y]
        for _ in range(self.epochs):
            for xi, yi in zip(X, ym):
                d = yi * (sum(self.w[j]*xi[j] for j in range(m)) + self.b)
                if d < 1:
                    self.w = [self.w[j] - self.lr*(self.w[j] - self.C*yi*xi[j]) for j in range(m)]
                    self.b += self.lr * self.C * yi
                else:
                    self.w = [self.w[j] - self.lr*self.w[j] for j in range(m)]

    def predict(self, X):
        return [1 if sum(self.w[j]*x[j] for j in range(len(x)))+self.b >= 0 else 0 for x in X]


# ── Metrics ──────────────────────────────────────────────────────────────────
def accuracy(y_true, y_pred):
    return round(100 * sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true), 2)

def confusion(y_true, y_pred):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    return tp, tn, fp, fn

def precision_recall_f1(tp, tn, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec  = tp / (tp + fn) if (tp + fn) else 0
    f1   = 2*prec*rec / (prec+rec) if (prec+rec) else 0
    return round(prec*100,2), round(rec*100,2), round(f1*100,2)


# ── Dataset Generator ────────────────────────────────────────────────────────
def generate_dataset(n=200):
    random.seed(42)
    data = []
    for i in range(n):
        study   = random.uniform(1, 10)
        attend  = random.uniform(50, 100)
        prev    = random.uniform(30, 95)
        assign  = random.uniform(40, 100)
        internal = random.uniform(30, 50)
        score = (study*4 + attend*0.3 + prev*0.4 + assign*0.2 + internal*1.5)
        noise = random.gauss(0, 8)
        score += noise
        result = 1 if score >= 60 else 0
        data.append([i+1, study, attend, prev, assign, internal, result])
    return data

def get_grade(avg_score):
    if avg_score >= 85: return "A"
    if avg_score >= 70: return "B"
    if avg_score >= 50: return "C"
    return "F"


# ════════════════════════════════════════════════════════════════════════════
#  GUI
# ════════════════════════════════════════════════════════════════════════════

class PredictionApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Student Performance Prediction System – CIT Bangalore")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.geometry("980x760")

        self._dataset   = generate_dataset(200)
        self._models    = {}
        self._means     = []
        self._stds      = []
        self._trained   = False
        self._results   = {}

        self._build_ui()
        self._center()

    # ── Layout ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=HEADER_BG, pady=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎓", font=("Segoe UI Emoji", 26),
                 bg=HEADER_BG, fg=ACCENT).pack()
        tk.Label(hdr, text="CAMBRIDGE INSTITUTE OF TECHNOLOGY",
                 font=FONT_HEAD, bg=HEADER_BG, fg=TEXT).pack()
        tk.Label(hdr, text="K R Puram, Bangalore  •  Student Performance Prediction System",
                 font=FONT_SUB, bg=HEADER_BG, fg=TEXT_MUTED).pack()

        tk.Frame(self, bg=ACCENT, height=2).pack(fill="x")

        # Notebook (tabs)
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("TNotebook",        background=BG, borderwidth=0)
        style.configure("TNotebook.Tab",    background=BG_PANEL, foreground=TEXT_MUTED,
                                            font=FONT_BTN, padding=[16, 8])
        style.map("TNotebook.Tab",
                  background=[("selected", BG_CARD)],
                  foreground=[("selected", ACCENT)])
        style.configure("TFrame", background=BG)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=0, pady=0)

        self.tab_data    = ttk.Frame(nb)
        self.tab_train   = ttk.Frame(nb)
        self.tab_predict = ttk.Frame(nb)
        self.tab_results = ttk.Frame(nb)

        nb.add(self.tab_data,    text="  📋 Dataset  ")
        nb.add(self.tab_train,   text="  🧠 Train Models  ")
        nb.add(self.tab_predict, text="  🔮 Predict  ")
        nb.add(self.tab_results, text="  📊 Results & Charts  ")

        self._build_tab_data()
        self._build_tab_train()
        self._build_tab_predict()
        self._build_tab_results()

        # Status bar
        self.status = tk.StringVar(value="Ready — click 'Train Models' to begin")
        tk.Label(self, textvariable=self.status, font=FONT_MONO,
                 bg=HEADER_BG, fg=TEXT_MUTED, anchor="w", padx=10, pady=5
                 ).pack(fill="x", side="bottom")

    # ── TAB 1: Dataset ────────────────────────────────────────────────────────
    def _build_tab_data(self):
        f = self.tab_data
        f.configure(style="TFrame")

        top = tk.Frame(f, bg=BG, pady=8, padx=12)
        top.pack(fill="x")

        tk.Label(top, text="📋  Student Dataset (200 synthetic records)",
                 font=FONT_TITLE, bg=BG, fg=ACCENT2).pack(side="left")

        tk.Button(top, text="⟳  Regenerate Dataset", font=FONT_BTN,
                  bg=ACCENT, fg=TEXT, relief="flat", padx=12, pady=5,
                  cursor="hand2", command=self._regenerate).pack(side="right")

        # Table
        cols = ("ID", "Study Hrs", "Attendance %", "Prev Marks",
                "Assignments", "Internal", "Result")
        frame = tk.Frame(f, bg=BG)
        frame.pack(fill="both", expand=True, padx=12, pady=4)

        style = ttk.Style()
        style.configure("Custom.Treeview",
                         background=BG_CARD, fieldbackground=BG_CARD,
                         foreground=TEXT, rowheight=22, font=FONT_MONO)
        style.configure("Custom.Treeview.Heading",
                         background=BG_PANEL, foreground=LABEL_C,
                         font=FONT_BTN, relief="flat")
        style.map("Custom.Treeview", background=[("selected", ACCENT)])

        self.tree = ttk.Treeview(frame, columns=cols, show="headings",
                                  style="Custom.Treeview")
        widths = [50, 90, 110, 100, 110, 90, 80]
        for col, w in zip(cols, widths):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=w, anchor="center")

        sb = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        self.tree.tag_configure("pass", foreground=PASS_C)
        self.tree.tag_configure("fail", foreground=FAIL_C)
        self._populate_table()

        # Summary strip
        sf = tk.Frame(f, bg=BG_CARD, padx=16, pady=10)
        sf.pack(fill="x", padx=12, pady=(4, 8))
        self.lbl_summary = tk.Label(sf, text="", font=FONT_MONO,
                                     bg=BG_CARD, fg=TEXT_MUTED)
        self.lbl_summary.pack(side="left")
        self._update_summary()

    def _populate_table(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        for d in self._dataset:
            tag = "pass" if d[6] == 1 else "fail"
            res = "PASS" if d[6] == 1 else "FAIL"
            self.tree.insert("", "end",
                values=(d[0], f"{d[1]:.1f}", f"{d[2]:.1f}",
                        f"{d[3]:.1f}", f"{d[4]:.1f}", f"{d[5]:.1f}", res),
                tags=(tag,))

    def _update_summary(self):
        passes = sum(1 for d in self._dataset if d[6] == 1)
        fails  = len(self._dataset) - passes
        self.lbl_summary.config(
            text=f"Total: {len(self._dataset)}   |   "
                 f"Pass: {passes} ({passes*100//len(self._dataset)}%)   |   "
                 f"Fail: {fails} ({fails*100//len(self._dataset)}%)")

    def _regenerate(self):
        global _seed_counter
        random.seed(random.randint(0, 9999))
        self._dataset = generate_dataset(200)
        self._trained = False
        self._populate_table()
        self._update_summary()
        self.status.set("Dataset regenerated — retrain models.")

    # ── TAB 2: Train Models ───────────────────────────────────────────────────
    def _build_tab_train(self):
        f = self.tab_train
        f.configure(style="TFrame")

        tk.Label(f, text="🧠  Model Training & Evaluation",
                 font=FONT_TITLE, bg=BG, fg=ACCENT2, pady=10).pack()

        # Model checkboxes
        box = tk.Frame(f, bg=BG_CARD, padx=20, pady=14,
                       highlightbackground=BORDER, highlightthickness=1)
        box.pack(padx=20, pady=4, fill="x")
        tk.Label(box, text="Select Models to Train:", font=FONT_LABEL,
                 bg=BG_CARD, fg=LABEL_C).pack(anchor="w", pady=(0, 8))

        self.model_vars = {}
        model_list = [
            ("Logistic Regression", "lr"),
            ("Decision Tree",       "dt"),
            ("Random Forest",       "rf"),
            ("Naive Bayes",         "nb"),
            ("Support Vector Machine (SVM)", "svm"),
        ]
        row_f = tk.Frame(box, bg=BG_CARD)
        row_f.pack(fill="x")
        for i, (name, key) in enumerate(model_list):
            var = tk.BooleanVar(value=True)
            self.model_vars[key] = (var, name)
            cb = tk.Checkbutton(row_f, text=name, variable=var,
                                 font=FONT_LABEL, bg=BG_CARD, fg=TEXT,
                                 selectcolor=ENTRY_BG, activebackground=BG_CARD,
                                 activeforeground=ACCENT)
            cb.grid(row=i//3, column=i%3, padx=16, pady=4, sticky="w")

        # Train button
        tk.Button(f, text="  🚀  Train All Selected Models  ",
                  font=("Georgia", 12, "bold"),
                  bg=ACCENT, fg=TEXT, relief="flat",
                  padx=20, pady=10, cursor="hand2",
                  command=self._train_thread).pack(pady=14)

        # Progress
        self.prog_var = tk.DoubleVar()
        pb_style = ttk.Style()
        pb_style.configure("Blue.Horizontal.TProgressbar",
                            troughcolor=BG_CARD, background=ACCENT,
                            thickness=12)
        self.prog = ttk.Progressbar(f, variable=self.prog_var,
                                     maximum=100, length=500,
                                     style="Blue.Horizontal.TProgressbar")
        self.prog.pack(pady=4)
        self.prog_lbl = tk.Label(f, text="", font=FONT_MONO,
                                  bg=BG, fg=TEXT_MUTED)
        self.prog_lbl.pack()

        # Results table
        tk.Label(f, text="Model Evaluation Metrics:",
                 font=FONT_TITLE, bg=BG, fg=LABEL_C, pady=6).pack()

        tbl_f = tk.Frame(f, bg=BG)
        tbl_f.pack(fill="both", expand=True, padx=20, pady=4)

        mcols = ("Model", "Accuracy %", "Precision %", "Recall %", "F1-Score %",
                 "TP", "TN", "FP", "FN")
        style2 = ttk.Style()
        style2.configure("Metric.Treeview",
                          background=BG_CARD, fieldbackground=BG_CARD,
                          foreground=TEXT, rowheight=24, font=FONT_MONO)
        style2.configure("Metric.Treeview.Heading",
                          background=BG_PANEL, foreground=LABEL_C,
                          font=FONT_BTN)
        self.metric_tree = ttk.Treeview(tbl_f, columns=mcols,
                                         show="headings", style="Metric.Treeview",
                                         height=6)
        widths2 = [200, 100, 110, 100, 110, 60, 60, 60, 60]
        for col, w in zip(mcols, widths2):
            self.metric_tree.heading(col, text=col)
            self.metric_tree.column(col, width=w, anchor="center")
        self.metric_tree.pack(fill="both", expand=True)

    def _train_thread(self):
        t = threading.Thread(target=self._train_models, daemon=True)
        t.start()

    def _train_models(self):
        selected = {k: v for k, (var, v) in self.model_vars.items() if var.get()}
        if not selected:
            messagebox.showwarning("No Models", "Select at least one model.")
            return

        self.status.set("Training... please wait")
        self.prog_var.set(0)

        # Prepare data
        X = [[d[1], d[2], d[3], d[4], d[5]] for d in self._dataset]
        y = [d[6] for d in self._dataset]

        # 80/20 split
        random.seed(0)
        idx  = list(range(len(X)))
        random.shuffle(idx)
        split = int(0.8 * len(idx))
        tr, te = idx[:split], idx[split:]
        Xtr = [X[i] for i in tr]; ytr = [y[i] for i in tr]
        Xte = [X[i] for i in te]; yte = [y[i] for i in te]

        # Normalise
        Xtr_n, self._means, self._stds = _normalize(Xtr)
        Xte_n = [[(Xte[i][j] - self._means[j]) / self._stds[j]
                   for j in range(len(Xte[i]))] for i in range(len(Xte))]

        for row in self.metric_tree.get_children():
            self.metric_tree.delete(row)

        self._models = {}
        self._results = {}
        steps = list(self.model_vars.keys())
        done  = 0

        model_map = {
            "lr":  (LogisticRegression, "Logistic Regression"),
            "dt":  (DecisionTree,       "Decision Tree"),
            "rf":  (RandomForest,       "Random Forest"),
            "nb":  (GaussianNaiveBayes, "Naive Bayes"),
            "svm": (LinearSVM,          "SVM"),
        }

        for key in steps:
            var, name = self.model_vars[key]
            if not var.get():
                done += 1
                continue

            self.prog_lbl.config(text=f"Training {name}...")
            cls, label = model_map[key]
            model = cls()
            model.fit(Xtr_n, ytr)
            preds = model.predict(Xte_n)

            acc = accuracy(yte, preds)
            tp, tn, fp, fn = confusion(yte, preds)
            prec, rec, f1  = precision_recall_f1(tp, tn, fp, fn)

            self._models[key]  = model
            self._results[key] = {
                "name": label, "acc": acc, "prec": prec,
                "rec": rec, "f1": f1,
                "tp": tp, "tn": tn, "fp": fp, "fn": fn
            }

            self.metric_tree.insert("", "end",
                values=(label, acc, prec, rec, f1, tp, tn, fp, fn))

            done += 1
            self.prog_var.set(done / len(steps) * 100)

        self._trained = True
        self.prog_lbl.config(text="✔  Training complete!")
        self.status.set(f"✔  {len(self._models)} model(s) trained on 160 samples, tested on 40 samples")
        self._refresh_results_tab()

    # ── TAB 3: Predict ────────────────────────────────────────────────────────
    def _build_tab_predict(self):
        f = self.tab_predict
        f.configure(style="TFrame")

        tk.Label(f, text="🔮  Predict Student Performance",
                 font=FONT_TITLE, bg=BG, fg=ACCENT2, pady=10).pack()

        card = tk.Frame(f, bg=BG_CARD, padx=30, pady=22,
                        highlightbackground=BORDER, highlightthickness=1)
        card.pack(padx=40, pady=4)

        fields = [
            ("Study Hours (per day)",  "study",    "1 – 10"),
            ("Attendance (%)",         "attend",   "50 – 100"),
            ("Previous Marks",         "prev",     "30 – 100"),
            ("Assignment Score",       "assign",   "40 – 100"),
            ("Internal Marks",         "internal", "30 – 50"),
        ]
        self.p_entries = {}
        for i, (lbl, key, hint) in enumerate(fields):
            tk.Label(card, text=lbl, font=FONT_LABEL,
                     bg=BG_CARD, fg=LABEL_C, anchor="e",
                     width=22).grid(row=i, column=0, padx=(0, 12), pady=8, sticky="e")
            ent = tk.Entry(card, font=FONT_ENTRY, bg=ENTRY_BG, fg=TEXT,
                           insertbackground=ACCENT, relief="flat",
                           bd=0, highlightthickness=1,
                           highlightbackground=BORDER, highlightcolor=ACCENT,
                           width=16)
            ent.grid(row=i, column=1, pady=8, ipady=5)
            tk.Label(card, text=hint, font=FONT_MONO,
                     bg=BG_CARD, fg=TEXT_MUTED).grid(row=i, column=2,
                                                       padx=10, sticky="w")
            self.p_entries[key] = ent

        # Model selector
        tk.Label(card, text="Select Model", font=FONT_LABEL,
                 bg=BG_CARD, fg=LABEL_C, anchor="e",
                 width=22).grid(row=5, column=0, padx=(0, 12), pady=8, sticky="e")
        self.sel_model = ttk.Combobox(card, width=18,
                                       values=["Logistic Regression", "Decision Tree",
                                               "Random Forest", "Naive Bayes", "SVM"],
                                       state="readonly", font=FONT_ENTRY)
        self.sel_model.set("Random Forest")
        self.sel_model.grid(row=5, column=1, pady=8)

        # Predict button
        tk.Button(f, text="  🔮  Predict Performance  ",
                  font=("Georgia", 11, "bold"),
                  bg=ACCENT3, fg="#000", relief="flat",
                  padx=18, pady=10, cursor="hand2",
                  command=self._predict).pack(pady=12)

        # Result box
        self.pred_frame = tk.Frame(f, bg=BG_CARD,
                                    highlightbackground=BORDER, highlightthickness=1)
        self.pred_frame.pack(padx=40, pady=4, fill="x")
        self.pred_result = tk.Label(self.pred_frame, text="",
                                     font=("Georgia", 28, "bold"),
                                     bg=BG_CARD, fg=TEXT, pady=18)
        self.pred_result.pack()
        self.pred_detail = tk.Label(self.pred_frame, text="",
                                     font=FONT_LABEL, bg=BG_CARD, fg=TEXT_MUTED)
        self.pred_detail.pack(pady=(0, 12))

    def _predict(self):
        if not self._trained:
            messagebox.showwarning("Not Trained",
                                   "Please train the models first (Tab 2).")
            return
        try:
            study    = float(self.p_entries["study"].get())
            attend   = float(self.p_entries["attend"].get())
            prev     = float(self.p_entries["prev"].get())
            assign   = float(self.p_entries["assign"].get())
            internal = float(self.p_entries["internal"].get())
        except ValueError:
            messagebox.showerror("Input Error", "All fields must be numeric.")
            return

        x_raw = [study, attend, prev, assign, internal]
        x_norm = [(x_raw[j] - self._means[j]) / self._stds[j] for j in range(5)]

        name_key = {
            "Logistic Regression": "lr",
            "Decision Tree":       "dt",
            "Random Forest":       "rf",
            "Naive Bayes":         "nb",
            "SVM":                 "svm",
        }
        key = name_key.get(self.sel_model.get(), "rf")
        if key not in self._models:
            messagebox.showwarning("Model Not Trained",
                                   f"Model '{self.sel_model.get()}' was not trained.")
            return

        pred = self._models[key].predict([x_norm])[0]
        avg  = (prev + assign + internal) / 3
        grade = get_grade(avg)

        if pred == 1:
            txt   = f"✅  PASS  —  Grade {grade}"
            color = GRADE_COLS.get(grade, PASS_C)
            detail = (f"Predicted: Pass  |  Estimated Grade: {grade}  |  "
                      f"Avg Score: {avg:.1f}  |  Model: {self.sel_model.get()}")
        else:
            txt   = "❌  FAIL  —  At Risk"
            color = FAIL_C
            detail = (f"Predicted: Fail  |  Grade: F  |  "
                      f"Avg Score: {avg:.1f}  |  Model: {self.sel_model.get()}\n"
                      "⚠ Recommend: Additional coaching & attendance improvement.")

        self.pred_result.config(text=txt, fg=color)
        self.pred_detail.config(text=detail)
        self.status.set(f"Prediction: {txt}")

    # ── TAB 4: Results & Charts ───────────────────────────────────────────────
    def _build_tab_results(self):
        f = self.tab_results
        f.configure(style="TFrame")

        tk.Label(f, text="📊  Model Comparison & At-Risk Students",
                 font=FONT_TITLE, bg=BG, fg=ACCENT2, pady=8).pack()

        # Chart canvas (simple bar chart drawn with Canvas)
        self.chart_canvas = tk.Canvas(f, bg=BG_CARD, height=200,
                                       highlightthickness=0)
        self.chart_canvas.pack(fill="x", padx=20, pady=4)

        tk.Label(f, text="⚠  At-Risk Students (Predicted FAIL):",
                 font=FONT_TITLE, bg=BG, fg=ACCENT_RED, pady=6).pack(anchor="w", padx=20)

        risk_f = tk.Frame(f, bg=BG)
        risk_f.pack(fill="both", expand=True, padx=20, pady=(0, 8))

        rcols = ("Student ID", "Study Hrs", "Attendance %",
                 "Prev Marks", "Assignments", "Internal", "Risk Level")
        style3 = ttk.Style()
        style3.configure("Risk.Treeview",
                          background=BG_CARD, fieldbackground=BG_CARD,
                          foreground=TEXT, rowheight=22, font=FONT_MONO)
        style3.configure("Risk.Treeview.Heading",
                          background=BG_PANEL, foreground=ACCENT_RED,
                          font=FONT_BTN)
        self.risk_tree = ttk.Treeview(risk_f, columns=rcols,
                                       show="headings", style="Risk.Treeview",
                                       height=8)
        for col in rcols:
            self.risk_tree.heading(col, text=col)
            self.risk_tree.column(col, width=110, anchor="center")
        rscroll = ttk.Scrollbar(risk_f, orient="vertical",
                                 command=self.risk_tree.yview)
        self.risk_tree.configure(yscrollcommand=rscroll.set)
        self.risk_tree.pack(side="left", fill="both", expand=True)
        rscroll.pack(side="right", fill="y")
        self.risk_tree.tag_configure("high", foreground=FAIL_C)
        self.risk_tree.tag_configure("med",  foreground=ACCENT3)

    def _refresh_results_tab(self):
        """Draw bar chart and populate at-risk list after training."""
        c = self.chart_canvas
        c.delete("all")
        c.update_idletasks()
        W = c.winfo_width() or 900
        H = 200
        pad_l, pad_b = 60, 30
        plot_w = W - pad_l - 20
        plot_h = H - pad_b - 30

        names = [v["name"] for v in self._results.values()]
        accs  = [v["acc"]  for v in self._results.values()]

        if not names:
            return

        bar_w = plot_w / (len(names) * 1.5)
        gap   = bar_w * 0.5
        colors_cycle = [ACCENT, ACCENT2, ACCENT3, ACCENT_RED, "#A78BFA"]

        # Axes
        c.create_line(pad_l, 20, pad_l, H - pad_b, fill=BORDER, width=1)
        c.create_line(pad_l, H - pad_b, W - 10, H - pad_b, fill=BORDER, width=1)

        # Y ticks
        for pct in range(0, 101, 20):
            y = (H - pad_b) - (pct / 100) * plot_h
            c.create_line(pad_l - 4, y, pad_l, y, fill=BORDER)
            c.create_text(pad_l - 8, y, text=f"{pct}", anchor="e",
                          fill=TEXT_MUTED, font=FONT_MONO)

        # Bars
        for i, (name, acc) in enumerate(zip(names, accs)):
            x0 = pad_l + i * (bar_w + gap) + gap
            x1 = x0 + bar_w
            bh = (acc / 100) * plot_h
            y0 = H - pad_b - bh
            y1 = H - pad_b
            col = colors_cycle[i % len(colors_cycle)]
            c.create_rectangle(x0, y0, x1, y1, fill=col, outline="", width=0)
            # Value label
            c.create_text((x0+x1)//2, y0 - 8, text=f"{acc}%",
                          fill=TEXT, font=("Courier New", 8, "bold"))
            # Model label
            short = name.replace("Logistic Regression", "LR").replace(
                    "Decision Tree", "DT").replace("Random Forest", "RF").replace(
                    "Naive Bayes", "NB")
            c.create_text((x0+x1)//2, H - pad_b + 14, text=short,
                          fill=TEXT_MUTED, font=FONT_MONO)

        # Title
        c.create_text(W // 2, 10, text="Model Accuracy Comparison (%)",
                      fill=LABEL_C, font=FONT_TITLE)

        # At-risk: use best model to predict all students
        best_key = max(self._results, key=lambda k: self._results[k]["acc"])
        model    = self._models[best_key]

        for row in self.risk_tree.get_children():
            self.risk_tree.delete(row)

        for d in self._dataset:
            x_raw  = [d[1], d[2], d[3], d[4], d[5]]
            x_norm = [(x_raw[j] - self._means[j]) / self._stds[j] for j in range(5)]
            pred   = model.predict([x_norm])[0]
            if pred == 0:
                # Risk level based on attendance
                risk = "High Risk" if d[2] < 65 else "Medium Risk"
                tag  = "high" if risk == "High Risk" else "med"
                self.risk_tree.insert("", "end", tags=(tag,),
                    values=(d[0], f"{d[1]:.1f}", f"{d[2]:.1f}",
                            f"{d[3]:.1f}", f"{d[4]:.1f}", f"{d[5]:.1f}", risk))

    # ── Utility ───────────────────────────────────────────────────────────────
    def _center(self):
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h   = self.winfo_width(), self.winfo_height()
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")


if __name__ == "__main__":
    app = PredictionApp()
    app.mainloop()
