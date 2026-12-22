"""
Program 5: Correlation & Regression Analysis
Covers Pearson Correlation Coefficient (r), Lines of Regression (Y on X & X on Y),
OLS Summary via statsmodels, Spearman Rank Correlation (with and without ties),
Pearson vs. Spearman comparisons, and an 8-panel visualization dashboard.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)


# ============================================================
# SECTION A: PEARSON CORRELATION COEFFICIENT
# ============================================================
# Formula: r = Σ(x_i - x̄)(y_i - ȳ) / sqrt(Σ(x_i - x̄)² * Σ(y_i - ȳ)²)
# Range: [-1, 1] | Measures linear association; scale-invariant.
print("=" * 60)
print("PEARSON COEFFICIENT OF CORRELATION")
print("=" * 60)

# Study hours vs Exam marks
study_hours = np.array([2, 3, 5, 6, 7, 8, 9, 10, 11, 12])
exam_marks = np.array([45, 50, 60, 65, 70, 75, 78, 82, 88, 92])

n = len(study_hours)
x_bar = np.mean(study_hours)
y_bar = np.mean(exam_marks)

# Manual computation
num = np.sum((study_hours - x_bar) * (exam_marks - y_bar))
den_x = np.sqrt(np.sum((study_hours - x_bar) ** 2))
den_y = np.sqrt(np.sum((exam_marks - y_bar) ** 2))
r_manual = num / (den_x * den_y)

r_scipy, p_value = stats.pearsonr(study_hours, exam_marks)

print("
Data: Study Hours vs Exam Marks")
print(f"  x̄ = {x_bar:.2f}, ȳ = {y_bar:.2f}")
print(f"  Σ(x-x̄)(y-ȳ) = {num:.4f}")
print(f"  Manual r = {r_manual:.6f}")
print(f"  SciPy  r = {r_scipy:.6f}")
print(f"  p-value  = {p_value:.6f}")
print(
    f"  Interpretation: {'Strong Positive' if r_manual > 0.8 else 'Moderate Positive'} Correlation"
)


# ============================================================
# SECTION B: LINES OF REGRESSION
# ============================================================
# Regression Y on X: y - ȳ = b_yx(x - x̄), where b_yx = r * (σ_y / σ_x)
# Regression X on Y: x - x̄ = b_xy(y - ȳ), where b_xy = r * (σ_x / σ_y)
# Property: r² = b_yx * b_xy, and both lines intersect at (x̄, ȳ).
print("
" + "=" * 60)
print("LINES OF REGRESSION")
print("=" * 60)

byx = r_manual * (den_y / den_x)
bxy = r_manual * (den_x / den_y)

print("
Regression Coefficients:")
print(f"  byx (Y on X) = r × (σy/σx) = {byx:.4f}")
print(f"  bxy (X on Y) = r × (σx/σy) = {bxy:.4f}")
print(f"  r² = byx × bxy = {byx * bxy:.4f} (should ≈ r²={r_manual**2:.4f})")

# Equations
c_yx = y_bar - byx * x_bar
c_xy = x_bar - bxy * y_bar
print(f"
  Regression Y on X: y = {byx:.4f}x + {c_yx:.4f}")
print(f"  Regression X on Y: x = {bxy:.4f}y + {c_xy:.4f}")
print(f"
  Both lines pass through (x̄, ȳ) = ({x_bar:.2f}, {y_bar:.2f})")

# Prediction
x_pred_val = 7.5
y_predicted = byx * x_pred_val + c_yx
print(f"
  Prediction: For study hours = {x_pred_val}:")
print(f"  Expected marks = {y_predicted:.2f}")

# OLS using statsmodels
X_ols = sm.add_constant(study_hours)
model = sm.OLS(exam_marks, X_ols).fit()
print("
  OLS Model Summary (key stats):")
print(f"  Intercept = {model.params[0]:.4f}")
print(f"  Slope     = {model.params[1]:.4f}")
print(f"  R²        = {model.rsquared:.4f}")
print(f"  F-stat    = {model.fvalue:.4f} (p={model.f_pvalue:.6f})")


# ============================================================
# SECTION C: SPEARMAN RANK CORRELATION
# ============================================================
# Without ties: ρ = 1 - (6 * Σd_i²) / (n * (n² - 1))
# With ties: Pearson correlation applied directly to average ranks.
print("
" + "=" * 60)
print("SPEARMAN RANK CORRELATION")
print("=" * 60)

# Without Tied Ranks
judge_A = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
judge_B = np.array([3, 4, 2, 1, 5, 8, 7, 6, 9, 10])
d = judge_A - judge_B
d_sq = d**2
n_r = len(judge_A)
rs_manual = 1 - (6 * np.sum(d_sq)) / (n_r * (n_r**2 - 1))
rs_scipy, _ = stats.spearmanr(judge_A, judge_B)

print("
Without Tied Ranks:")
print(f"  d values: {d}")
print(f"  Σd² = {np.sum(d_sq)}")
print(f"  ρ (manual)  = 1 - 6Σd²/n(n²-1) = {rs_manual:.4f}")
print(f"  ρ (scipy)   = {rs_scipy:.4f}")

# With Repeated Ranks
scores_A = np.array([15, 20, 20, 30, 35, 40, 40, 40, 50, 60])
scores_B = np.array([40, 35, 35, 60, 50, 55, 70, 75, 65, 80])
rs_rep, _ = stats.spearmanr(scores_A, scores_B)
print("
With Tied Ranks (SciPy handles ties):")
print(f"  ρ = {rs_rep:.4f}")

# Comparison: Pearson vs Spearman
print("
" + "=" * 60)
print("PEARSON vs SPEARMAN — COMPARISON")
print("=" * 60)
datasets = {
    "Linear": (np.arange(10), np.arange(10) + np.random.normal(0, 1, 10)),
    "Monotone": (np.arange(10), np.exp(np.arange(10) * 0.3)),
    "With Outlier": (np.append(np.arange(9), 100), np.append(np.arange(9), 50)),
}
print(f"
{'Dataset':<20} {'Pearson r':<15} {'Spearman ρ':<15}")
print("-" * 50)
for name, (x_d, y_d) in datasets.items():
    r_p, _ = stats.pearsonr(x_d, y_d)
    r_s, _ = stats.spearmanr(x_d, y_d)
    print(f"{name:<20} {r_p:<15.4f} {r_s:<15.4f}")


# ============================================================
# VISUALIZATION
# ============================================================
fig, axes = plt.subplots(2, 4, figsize=(22, 12))
fig.suptitle(
    "Correlation Analysis & Regression Lines", fontsize=16, fontweight="bold"
)

x_range = np.linspace(study_hours.min() - 0.5, study_hours.max() + 0.5, 200)

# 1. Scatter + Regression Y on X
axes[0, 0].scatter(study_hours, exam_marks, s=80, color="blue", zorder=5, label="Data")
axes[0, 0].plot(x_range, byx * x_range + c_yx, "r-", linewidth=2, label="Y on X")
axes[0, 0].axvline(x_bar, color="gray", linestyle=":", alpha=0.7)
axes[0, 0].axhline(y_bar, color="gray", linestyle=":", alpha=0.7)
axes[0, 0].plot(
    x_bar,
    y_bar,
    "k*",
    markersize=15,
    label=f"(x̄,ȳ)=({x_bar:.1f},{y_bar:.1f})",
)
axes[0, 0].set_title(f"Regression Y on X
r={r_manual:.4f}")
axes[0, 0].legend(fontsize=8)

# 2. Both Regression Lines
y_range = np.linspace(exam_marks.min() - 2, exam_marks.max() + 2, 200)
x_from_y = bxy * y_range + c_xy
axes[0, 1].scatter(study_hours, exam_marks, s=80, color="blue", zorder=5)
axes[0, 1].plot(x_range, byx * x_range + c_yx, "r-", linewidth=2, label="Y on X")
axes[0, 1].plot(x_from_y, y_range, "g-", linewidth=2, label="X on Y")
axes[0, 1].plot(x_bar, y_bar, "k*", markersize=15, label="Intersection")
axes[0, 1].set_title("Both Lines of Regression")
axes[0, 1].legend(fontsize=8)

# 3. Residual Plot
y_fit = byx * study_hours + c_yx
residuals = exam_marks - y_fit
axes[0, 2].scatter(y_fit, residuals, color="purple", s=60)
axes[0, 2].axhline(0, color="red", linestyle="--", linewidth=2)
axes[0, 2].set_xlabel("Fitted Values")
axes[0, 2].set_ylabel("Residuals")
axes[0, 2].set_title("Residual Plot")

# 4. Correlation Types
for name, (xd, yd) in datasets.items():
    r_p, _ = stats.pearsonr(xd, yd)
    axes[0, 3].scatter(xd, yd, label=f"{name}
r={r_p:.2f}", alpha=0.7, s=40)
axes[0, 3].set_title("Scatter Plots — Various Correlations")
axes[0, 3].legend(fontsize=7)

# 5. Rank Correlation Visualization
ranks_A = stats.rankdata(judge_A)
ranks_B = stats.rankdata(judge_B)
axes[1, 0].scatter(ranks_A, ranks_B, color="green", s=80)
axes[1, 0].plot([1, 10], [1, 10], "r--", linewidth=2, label="Perfect Rank Match")
axes[1, 0].set_title(f"Spearman Rank Plot
ρ={rs_manual:.4f}")
axes[1, 0].legend(fontsize=8)

# 6. Correlation Heatmap
np.random.seed(42)
df_corr = pd.DataFrame(
    {
        "Study Hours": study_hours,
        "Exam Marks": exam_marks,
        "Sleep Hrs": np.random.uniform(5, 9, 10),
        "Practice": np.random.uniform(1, 5, 10),
    }
)
sns.heatmap(
    df_corr.corr(),
    annot=True,
    fmt=".3f",
    cmap="RdBu_r",
    ax=axes[1, 1],
    vmin=-1,
    vmax=1,
    linewidths=0.5,
)
axes[1, 1].set_title("Correlation Heatmap")

# 7. r² Visualization
ss_tot = np.sum((exam_marks - y_bar) ** 2)
ss_res = np.sum(residuals**2)
ss_reg = ss_tot - ss_res
axes[1, 2].bar(
    ["SS Total", "SS Regression", "SS Residual"],
    [ss_tot, ss_reg, ss_res],
    color=["steelblue", "green", "salmon"],
    edgecolor="black",
    alpha=0.8,
)
axes[1, 2].set_title(f"Variance Decomposition
R²={r_manual**2:.4f}")
axes[1, 2].set_ylabel("Sum of Squares")

# 8. Prediction Confidence Band
x_pred_range = np.linspace(study_hours.min(), study_hours.max(), 100)
y_pred_range = byx * x_pred_range + c_yx
std_err = np.std(residuals)
axes[1, 3].scatter(study_hours, exam_marks, color="blue", s=60, zorder=5)
axes[1, 3].plot(x_pred_range, y_pred_range, "r-", linewidth=2, label="Fitted Line")
axes[1, 3].fill_between(
    x_pred_range,
    y_pred_range - 1.96 * std_err,
    y_pred_range + 1.96 * std_err,
    alpha=0.2,
    color="red",
    label="95% Prediction Band",
)
axes[1, 3].set_title("Regression with Prediction Band")
axes[1, 3].legend(fontsize=8)

plt.tight_layout()
plt.savefig("P5_correlation_regression.png", dpi=150, bbox_inches="tight")
plt.show()
print("
Program 5 Completed Successfully.")
