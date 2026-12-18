import os
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from scipy import stats

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    roc_curve,
    auc,
    roc_auc_score,
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. DATA LOADING & EXTRACTION
# ==============================================================================
DATA_DIR = "./data"
OUTPUT_DIR = "./outputs"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

for fname in os.listdir(DATA_DIR):
    if fname.endswith(".zip"):
        with zipfile.ZipFile(os.path.join(DATA_DIR, fname), "r") as zref:
            zref.extractall(DATA_DIR)

csv_paths = {}
for root, _, files in os.walk(DATA_DIR):
    for f in files:
        if f.endswith(".csv"):
            csv_paths[f] = os.path.join(root, f)

df1 = pd.read_csv(csv_paths["dataset.csv"])
df2 = pd.read_csv(csv_paths["Dengue Hematology Dataset_bd.csv"])

df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()

# ==============================================================================
# 2. DATA PRE-PROCESSING, MISSINGNESS AUDIT & FEATURE ENGINEERING
# ==============================================================================
for drop_col in ["SN", "Unnamed: 12"]:
    if drop_col in df2.columns:
        df2 = df2.drop(columns=[drop_col])

if df2["Dengue NS1"].dtype == "object":
    df2["Target"] = (
        df2["Dengue NS1"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"positive": 1, "yes": 1, "1": 1, "negative": 0, "no": 0, "0": 0})
    )
else:
    df2["Target"] = df2["Dengue NS1"]

df2 = df2.dropna(subset=["Target"]).copy()
df2["Sex_Enc"] = (
    df2["Sex"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"male": 1, "m": 1, "female": 0, "f": 0})
)

print("=== Missing Values Audit (Derivation Cohort, n = 1,329) ===")
print(df2.isnull().sum()[df2.isnull().sum() > 0])

EPS = 1e-5
df2["NLR"] = df2["Neut %"] / (df2["Lymph %"] + EPS)
df2["PLR"] = df2["PLT"] / (df2["Lymph %"] + EPS)
df2["De_Ritis_Ratio"] = df2["AST"] / (df2["ALT"] + EPS)
df2["APRI"] = ((df2["AST"] / 40.0) / (df2["PLT"] + EPS)) * 100.0

d1 = pd.DataFrame({
    "Age": df1["Age"],
    "Sex": df1["Gender"].astype(str).str.strip().str.lower().map({"male": 1, "female": 0}),
    "PLT": df1["Platelet_Count"] / 1000.0 if df1["Platelet_Count"].median() > 1000 else df1["Platelet_Count"],
    "WBC": df1["WBC_Count"] / 1000.0 if df1["WBC_Count"].median() > 1000 else df1["WBC_Count"],
    "Target": df1["Outcome"],
}).dropna()
d1["PLT_WBC_Ratio"] = d1["PLT"] / (d1["WBC"] + EPS)

d2 = pd.DataFrame({
    "Age": df2["Age"],
    "Sex": df2["Sex_Enc"],
    "PLT": df2["PLT"] / 1000.0 if df2["PLT"].median() > 1000 else df2["PLT"],
    "WBC": df2["WBC"] / 1000.0 if df2["WBC"].median() > 1000 else df2["WBC"],
    "Target": df2["Target"],
}).dropna()
d2["PLT_WBC_Ratio"] = d2["PLT"] / (d2["WBC"] + EPS)

# ==============================================================================
# 3. TABLE 1: CROSS-COHORT BASELINE COMPARISON
# ==============================================================================
def summarize_cohort(df_sub, label):
    n = len(df_sub)
    pos_n = int(df_sub["Target"].sum())
    male_n = int((df_sub["Sex"] == 1).sum())
    return {
        "Metric": [
            "Total Sample Size (n)",
            "Dengue Positive, n (%)",
            "Male Sex, n (%)",
            "Age (years), Median (IQR)",
            "Platelet (x10^3/uL), Median (IQR)",
            "WBC (x10^3/uL), Median (IQR)",
            "Platelet-to-WBC Ratio, Median (IQR)",
        ],
        label: [
            f"{n}",
            f"{pos_n} ({pos_n / n * 100:.1f}%)",
            f"{male_n} ({male_n / n * 100:.1f}%)",
            f"{df_sub['Age'].median():.1f} ({df_sub['Age'].quantile(0.25):.1f}-{df_sub['Age'].quantile(0.75):.1f})",
            f"{df_sub['PLT'].median():.1f} ({df_sub['PLT'].quantile(0.25):.1f}-{df_sub['PLT'].quantile(0.75):.1f})",
            f"{df_sub['WBC'].median():.2f} ({df_sub['WBC'].quantile(0.25):.2f}-{df_sub['WBC'].quantile(0.75):.2f})",
            f"{df_sub['PLT_WBC_Ratio'].median():.2f} ({df_sub['PLT_WBC_Ratio'].quantile(0.25):.2f}-{df_sub['PLT_WBC_Ratio'].quantile(0.75):.2f})",
        ],
    }

t_hosp = pd.DataFrame(summarize_cohort(d2, "Derivation Cohort (Hospital, n=1329)"))
t_comm = pd.DataFrame(summarize_cohort(d1, "Validation Cohort (Community, n=1000)"))

_, p_age = stats.mannwhitneyu(d2["Age"], d1["Age"])
_, p_plt = stats.mannwhitneyu(d2["PLT"], d1["PLT"])
_, p_wbc = stats.mannwhitneyu(d2["WBC"], d1["WBC"])
_, p_pwr = stats.mannwhitneyu(d2["PLT_WBC_Ratio"], d1["PLT_WBC_Ratio"])
_, p_pos, _, _ = stats.chi2_contingency([
    [d2["Target"].sum(), len(d2) - d2["Target"].sum()],
    [d1["Target"].sum(), len(d1) - d1["Target"].sum()],
])
_, p_sex, _, _ = stats.chi2_contingency([
    [(d2["Sex"] == 1).sum(), (d2["Sex"] == 0).sum()],
    [(d1["Sex"] == 1).sum(), (d1["Sex"] == 0).sum()],
])

table1 = pd.merge(t_hosp, t_comm, on="Metric")
table1["p-value"] = ["-", f"{p_pos:.3e}", f"{p_sex:.3f}", f"{p_age:.3e}", f"{p_plt:.3e}", f"{p_wbc:.3e}", f"{p_pwr:.3e}"]
print("\n=== TABLE 1: CROSS-COHORT BASELINE COMPARISON ===")
print(table1.to_string(index=False))

# ==============================================================================
# 4. TABLE 2 & TABLE 3: BIOMARKER COMPARISON & YOUDEN'S J CUT-OFFS (n = 1,329)
# ==============================================================================
print("\n=== TABLE 2: BIOMARKER COMPARISON BY DENGUE NS1 STATUS (n = 1,329) ===")
biomarker_cols = [
    "Age", "PLT", "WBC", "HCT", "Lymph %", "Neut %",
    "NLR", "ALT", "AST", "De_Ritis_Ratio", "APRI"
]
for col in biomarker_cols:
    pos = df2[df2["Target"] == 1][col].dropna()
    neg = df2[df2["Target"] == 0][col].dropna()
    _, p_val = stats.mannwhitneyu(pos, neg)
    print(
        f"{col:15s} | NS1+: {pos.median():6.2f} ({pos.quantile(0.25):5.1f}-{pos.quantile(0.75):5.1f}) | "
        f"NS1-: {neg.median():6.2f} ({neg.quantile(0.25):5.1f}-{neg.quantile(0.75):5.1f}) | p={p_val:.3e}"
    )

def compute_youden_cutoff(y_true, y_score, inverse=False):
    scores = -y_score if inverse else y_score
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    best_idx = np.argmax(tpr - fpr)
    cutoff = -thresholds[best_idx] if inverse else thresholds[best_idx]
    return cutoff, tpr[best_idx], 1.0 - fpr[best_idx], auc(fpr, tpr)

print("\n=== TABLE 3: OPTIMAL DIAGNOSTIC CUT-OFF THRESHOLDS (YOUDEN'S J INDEX) ===")
for col, inv in [("PLT", True), ("WBC", True), ("NLR", True)]:
    valid = df2[["Target", col]].dropna()
    th, sens, spec, roc_auc = compute_youden_cutoff(valid["Target"], valid[col], inverse=inv)
    sign = "<" if inv else ">"
    print(f"{col:10s} | Cut-off: {sign} {th:6.2f} | Sens: {sens:.3f} | Spec: {spec:.3f} | AUC: {roc_auc:.3f}")

hepatic_df = df2[df2["Target"] == 1].dropna(subset=["ALT", "AST", "PLT"]).copy()
r_ast, p_ast = stats.spearmanr(hepatic_df["AST"], hepatic_df["PLT"])
r_alt, p_alt = stats.spearmanr(hepatic_df["ALT"], hepatic_df["PLT"])
print(f"\nHepatic Sub-Analysis (NS1+ complete cases, n={len(hepatic_df)}): "
      f"AST r={r_ast:.3f} (p={p_ast:.3e}), ALT r={r_alt:.3f} (p={p_alt:.3e})")

# ==============================================================================
# 5. TABLE 4 & FIGURE 1: INTERNAL 10-FOLD CV & SHAP EXPLAINABILITY (n = 1,329)
# ==============================================================================
cbc_features = ["Sex_Enc", "Age", "PLT", "WBC", "RBC", "HCT", "Lymph %", "Neut %", "NLR", "PLR"]
ml_df = df2.dropna(subset=cbc_features + ["Target"]).copy()
X_int = ml_df[cbc_features]
y_int = ml_df["Target"]

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    "LightGBM": LGBMClassifier(random_state=42, verbose=-1),
    "CatBoost": CatBoostClassifier(verbose=0, random_state=42),
}

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

print("\n=== TABLE 4: INTERNAL 10-FOLD STRATIFIED CROSS-VALIDATION (n = 1,329) ===")
for name, model in models.items():
    scores = cross_validate(
        model, X_int, y_int, cv=cv, scoring=["accuracy", "roc_auc", "f1", "recall", "precision"]
    )
    print(
        f"{name:20s} | Acc: {scores['test_accuracy'].mean():.3f} +/- {scores['test_accuracy'].std():.3f} | "
        f"AUC: {scores['test_roc_auc'].mean():.3f} +/- {scores['test_roc_auc'].std():.3f} | "
        f"F1: {scores['test_f1'].mean():.3f} | Sens: {scores['test_recall'].mean():.3f}"
    )

xgb_shap_model = XGBClassifier(eval_metric="logloss", random_state=42).fit(X_int, y_int)
explainer = shap.TreeExplainer(xgb_shap_model)
shap_values = explainer.shap_values(X_int)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_int, show=False)
plt.title("SHAP Summary Plot: Hematological Predictors of Dengue NS1 Positivity", fontsize=12)
plt.tight_layout()
Use code with caution.
plt.savefig(os.path.join(OUTPUT_DIR, "Fig1_SHAP_Summary.png"), dpi=300)
plt.close()

==============================================================================


6. TABLE 5, FIGURE 2 & FIGURE 3: BIDIRECTIONAL EXTERNAL VALIDATION


==============================================================================

core_features = ["Age", "Sex", "PLT", "WBC", "PLT_WBC_Ratio"]
def run_external_validation(train_df, test_df, title, fig_name):
print(f"\n=== {title} ===")
X_tr, y_tr = train_df[core_features], train_df["Target"]
X_te, y_te = test_df[core_features], test_df["Target"]
plt.figure(figsize=(8, 6))
for name, model in models.items():
model.fit(X_tr, y_tr)
preds = model.predict(X_te)
probs = model.predict_proba(X_te)[:, 1]
auc_val = roc_auc_score(y_te, probs)
acc = accuracy_score(y_te, preds)
f1 = f1_score(y_te, preds)
sens = recall_score(y_te, preds)
print(f"{name:20s} | Ext-AUC: {auc_val:.3f} | Acc: {acc:.3f} | F1: {f1:.3f} | Sens: {sens:.3f}")
fpr, tpr, _ = roc_curve(y_te, probs)
plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11)
plt.title(title, fontsize=11)
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, fig_name), dpi=300)
plt.close()
run_external_validation(
d2, d1,
"External Validation: Hospital Cohort (n=1329) -> Community Cohort (n=1000)",
"Fig2_ExtVal_D2_to_D1.png",
)
run_external_validation(
d1, d2,
"Reverse Validation: Community Cohort (n=1000) -> Hospital Cohort (n=1329)",
"Fig3_ExtVal_D1_to_D2.png",
)

==============================================================================


7. FIGURE 4: INTERNAL CV ROC CURVES & EXTERNAL CALIBRATION CURVE


==============================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
for name, model in models.items():
tprs, aucs = [], []
mean_fpr = np.linspace(0, 1, 100)
for train_idx, val_idx in cv.split(X_int, y_int):
model.fit(X_int.iloc[train_idx], y_int.iloc[train_idx])
probs = model.predict_proba(X_int.iloc[val_idx])[:, 1]
fpr, tpr, _ = roc_curve(y_int.iloc[val_idx], probs)
tprs.append(np.interp(mean_fpr, fpr, tpr))
aucs.append(auc(fpr, tpr))
mean_tpr = np.mean(tprs, axis=0)
mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
ax1.plot(mean_fpr, mean_tpr, linewidth=2, label=f"{name} (Mean AUC = {np.mean(aucs):.3f})")
ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
ax1.set_title("A. Internal 10-Fold CV ROC Curves (n = 1,329)", fontsize=12)
ax1.set_xlabel("False Positive Rate (1 - Specificity)")
ax1.set_ylabel("True Positive Rate (Sensitivity)")
ax1.legend(loc="lower right")
ax1.grid(alpha=0.3)
for name in ["Logistic Regression", "CatBoost", "LightGBM"]:
m = models[name].fit(d2[core_features], d2["Target"])
probs = m.predict_proba(d1[core_features])[:, 1]
prob_true, prob_pred = calibration_curve(d1["Target"], probs, n_bins=10)
ax2.plot(prob_pred, prob_true, marker="o", linewidth=2, label=name)
ax2.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
ax2.set_title("B. External Calibration Curve (Cohort 2 -> Cohort 1)", fontsize=12)
ax2.set_xlabel("Mean Predicted Probability")
ax2.set_ylabel("Fraction of Positives")
ax2.legend(loc="upper left")
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Fig4_Internal_ROC_and_Calibration.png"), dpi=300)
plt.close()

==============================================================================


8. FIGURE 5: DECISION CURVE ANALYSIS (DCA) & SHAP DEPENDENCE PLOT


==============================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
y_true = d1["Target"].values
lr_ext = LogisticRegression().fit(d2[core_features], d2["Target"])
cb_ext = CatBoostClassifier(verbose=0, random_state=42).fit(d2[core_features], d2["Target"])
probs_lr = lr_ext.predict_proba(d1[core_features])[:, 1]
probs_cb = cb_ext.predict_proba(d1[core_features])[:, 1]
thresholds = np.linspace(0.05, 0.90, 85)
nb_lr, nb_cb, nb_all = [], [], []
n_total = len(y_true)
prevalence = np.mean(y_true)
for pt in thresholds:
nb_all.append(prevalence - (1.0 - prevalence) * (pt / (1.0 - pt)))
tp_lr = np.sum((probs_lr >= pt) & (y_true == 1))
fp_lr = np.sum((probs_lr >= pt) & (y_true == 0))
nb_lr.append((tp_lr / n_total) - (fp_lr / n_total) * (pt / (1.0 - pt)))
tp_cb = np.sum((probs_cb >= pt) & (y_true == 1))
fp_cb = np.sum((probs_cb >= pt) & (y_true == 0))
nb_cb.append((tp_cb / n_total) - (fp_cb / n_total) * (pt / (1.0 - pt)))
ax1.plot(thresholds, nb_lr, label="Logistic Regression Model", linewidth=2.5, color="#1f77b4")
ax1.plot(thresholds, nb_cb, label="CatBoost Ensemble Model", linewidth=2.5, color="#9467bd")
ax1.plot(thresholds, nb_all, linestyle="--", label="Test/Treat All Patients", color="gray")
ax1.axhline(0, linestyle=":", label="Test/Treat None", color="black")
ax1.set_ylim(-0.05, prevalence + 0.05)
ax1.set_xlabel("Threshold Probability ($p_t$)", fontsize=11)
ax1.set_ylabel("Net Clinical Benefit", fontsize=11)
ax1.set_title("A. Clinical Decision Curve Analysis (External Cohort)", fontsize=12)
ax1.legend(loc="upper right")
ax1.grid(alpha=0.3)
shap.dependence_plot("PLT", shap_values, X_int, interaction_index="HCT", ax=ax2, show=False)
ax2.axvline(166.0, color="red", linestyle="--", linewidth=1.5, label="Youden Cut-off (166 K/uL)")
ax2.axhline(0, color="black", linestyle=":", linewidth=1)
ax2.set_title("B. Non-Linear SHAP Dependence: Platelet & HCT Interaction", fontsize=12)
ax2.set_xlabel("Platelet Count (x10^3/uL)", fontsize=11)
ax2.set_ylabel("SHAP Value for PLT (Risk Contribution)", fontsize=11)
ax2.legend(loc="upper right")
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Fig5_DCA_and_SHAP_Dependence.png"), dpi=300)
plt.close()

==============================================================================


9. TABLE 6: SOCIO-ENVIRONMENTAL SUBGROUP FAIRNESS AUDIT (n = 1,000)


==============================================================================

sub_df = d1.copy()
sub_df["AreaType"] = df1.loc[d1.index, "AreaType"].str.strip()
sub_df["HouseType"] = df1.loc[d1.index, "HouseType"].str.strip()
sub_df["Prob_LR"] = probs_lr
sub_df["Pred_LR"] = lr_ext.predict(d1[core_features])
sub_df["Prob_CB"] = probs_cb
subgroup_rows = []
for group_col in ["AreaType", "HouseType"]:
for val, grp in sub_df.groupby(group_col):
subgroup_rows.append({
"Stratification Variable": group_col,
"Subgroup": val,
"n (%)": f"{len(grp)} ({len(grp) / len(sub_df) * 100:.1f}%)",
"Dengue+ (%)": f"{grp['Target'].mean() * 100:.1f}%",
"Median PLT (x10^3/uL)": f"{grp['PLT'].median():.1f}",
"LR Ext-AUC": f"{roc_auc_score(grp['Target'], grp['Prob_LR']):.3f}",
"LR Sensitivity": f"{recall_score(grp['Target'], grp['Pred_LR']):.3f}",
"CatBoost Ext-AUC": f"{roc_auc_score(grp['Target'], grp['Prob_CB']):.3f}",
})
table6 = pd.DataFrame(subgroup_rows)
print("\n=== TABLE 6: SOCIO-ENVIRONMENTAL SUBGROUP FAIRNESS (n = 1,000) ===")
print(table6.to_string(index=False))
