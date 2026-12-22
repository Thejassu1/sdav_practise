"""
Program 2: Discrete Probability Distributions & Moments Analysis
Covers Binomial, Poisson, and Geometric distributions, including theoretical
formulas, Monte Carlo simulations, ML contexts, and visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set random seed for reproducibility
np.random.seed(42)


def print_distribution_stats(name, data, dist):
    """Prints theoretical vs. simulated statistics and moments."""
    print(f"\n--- {name} ---")
    print(f"  Theoretical Mean     : {dist.mean():.4f}")
    print(f"  Simulated Mean       : {np.mean(data):.4f}")
    print(f"  Theoretical Variance : {dist.var():.4f}")
    print(f"  Simulated Variance   : {np.var(data):.4f}")
    print(f"  Theoretical Std Dev  : {dist.std():.4f}")
    print(f"  E[X²] (2nd Moment)   : {dist.moment(2):.4f}")
    print(f"  Skewness (γ1)        : {dist.stats('s'):.4f}")
    print(f"  Excess Kurtosis (γ2) : {dist.stats('k'):.4f}")


# ============================================================
# SECTION A: BINOMIAL DISTRIBUTION B(n, p)
# ============================================================
# Mean: np | Variance: np(1-p) | E[X²]: np(1-p) + n²p²
print("=" * 60)
print("BINOMIAL DISTRIBUTION  B(n, p)")
print("=" * 60)

n, p = 20, 0.35
binom_dist = stats.binom(n, p)
binom_data = np.random.binomial(n, p, 5000)
x_binom = np.arange(0, n + 1)

print_distribution_stats("Binomial(n=20, p=0.35)", binom_data, binom_dist)

# CDF & PMF Values
print("\n  CDF & PMF Values:")
for k in [5, 10, 15]:
    print(f"  P(X ≤ {k:2d}) = {binom_dist.cdf(k):.6f}  |  P(X = {k:2d}) = {binom_dist.pmf(k):.6f}")

# ML Context: Classification accuracy
print("\n  ML Context — Binary Classification:")
print(f"  If model has accuracy p={p}, tested on n={n} samples:")
print(f"  P(≥15 correct)      = {1 - binom_dist.cdf(14):.4f}")
print(f"  P(exactly 7 correct) = {binom_dist.pmf(7):.4f}")


# ============================================================
# SECTION B: POISSON DISTRIBUTION P(λ)
# ============================================================
# Mean: λ | Variance: λ | E[X²]: λ + λ² | Skewness: 1/√λ | Kurtosis: 1/λ
print("\n" + "=" * 60)
print("POISSON DISTRIBUTION  P(λ)")
print("=" * 60)

lambdas = [1, 3, 5, 10]
for lam in lambdas:
    pois_dist = stats.poisson(lam)
    pois_data = np.random.poisson(lam, 5000)
    print(
        f"\n  λ = {lam:2d}: Mean={pois_dist.mean():.2f}, "
        f"Var={pois_dist.var():.2f}, "
        f"Sim.Mean={np.mean(pois_data):.2f}, "
        f"Sim.Var={np.var(pois_data):.2f}"
    )

lam_main = 5
pois_main = stats.poisson(lam_main)
pois_data_main = np.random.poisson(lam_main, 5000)
x_pois = np.arange(0, 20)

print(f"\n  ML Context — Defect Detection (λ={lam_main}):")
print(f"  P(no defects in batch)   = {pois_main.pmf(0):.6f}")
print(f"  P(more than 8 defects)   = {1 - pois_main.cdf(8):.6f}")
print(f"  P(exactly 5 defects)     = {pois_main.pmf(5):.6f}")


# ============================================================
# SECTION C: GEOMETRIC DISTRIBUTION Geo(p)
# ============================================================
# Trials until 1st success (X ∈ {1, 2, ...}):
# Mean: 1/p | Variance: (1-p)/p²
print("\n" + "=" * 60)
print("GEOMETRIC DISTRIBUTION  Geo(p)")
print("=" * 60)

p_geo = 0.3
geo_dist = stats.geom(p_geo)
geo_data = np.random.geometric(p_geo, 5000)
x_geo = np.arange(1, 20)

print_distribution_stats("Geometric(p=0.3)", geo_data, geo_dist)

print("\n  ML Context — Hyperparameter Tuning:")
print(f"  If each trial has {p_geo*100:.0f}% chance of finding good config:")
print(f"  P(First success on trial 3) = {geo_dist.pmf(3):.4f}")
print(f"  P(Need more than 5 trials)  = {1 - geo_dist.cdf(5):.4f}")
print(f"  Expected trials needed      = {geo_dist.mean():.2f}")


# ============================================================
# SECTION D: EXPECTATION & MOMENTS ANALYSIS
# ============================================================
print("\n" + "=" * 60)
print("EXPECTATION & MOMENTS ANALYSIS")
print("=" * 60)

distributions = {
    "Binomial(20, 0.35)": stats.binom(20, 0.35),
    "Poisson(5)": stats.poisson(5),
    "Geometric(0.3)": stats.geom(0.3),
}

for name, dist in distributions.items():
    mean = dist.mean()
    var = dist.var()
    e_x2 = dist.moment(2)
    print(f"\n{name}:")
    print(f"  E[X]         = {mean:.4f}")
    print(f"  E[X²]        = {e_x2:.4f}")
    print(f"  Var(X)       = E[X²] - (E[X])² = {e_x2:.4f} - {mean**2:.4f} = {var:.4f}")
    print(f"  σ (Std Dev)  = {np.sqrt(var):.4f}")


# ============================================================
# VISUALIZATION
# ============================================================
fig, axes = plt.subplots(3, 3, figsize=(18, 15))
fig.suptitle(
    "Discrete Probability Distributions — PMF, CDF & Moments",
    fontsize=16,
    fontweight="bold",
)

# Row 1: Binomial
axes[0, 0].bar(
    x_binom, binom_dist.pmf(x_binom), color="steelblue", edgecolor="black", alpha=0.8
)
axes[0, 0].axvline(
    binom_dist.mean(),
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Mean={binom_dist.mean():.1f}",
)
axes[0, 0].set_title(f"Binomial PMF (n={n}, p={p})")
axes[0, 0].set_xlabel("k (Number of Successes)")
axes[0, 0].set_ylabel("P(X=k)")
axes[0, 0].legend()

axes[0, 1].step(
    x_binom, binom_dist.cdf(x_binom), color="steelblue", linewidth=2, where="post"
)
axes[0, 1].set_title(f"Binomial CDF (n={n}, p={p})")
axes[0, 1].set_xlabel("k")
axes[0, 1].set_ylabel("P(X≤k)")

for p_val in [0.2, 0.4, 0.6, 0.8]:
    axes[0, 2].plot(
        x_binom,
        stats.binom.pmf(x_binom, 20, p_val),
        marker="o",
        markersize=4,
        label=f"p={p_val}",
        linewidth=1.5,
    )
axes[0, 2].set_title("Binomial PMF — Effect of p (n=20)")
axes[0, 2].set_xlabel("k")
axes[0, 2].legend()

# Row 2: Poisson
for lam in lambdas:
    axes[1, 0].plot(
        x_pois,
        stats.poisson.pmf(x_pois, lam),
        marker="o",
        markersize=4,
        label=f"λ={lam}",
        linewidth=1.5,
    )
axes[1, 0].set_title("Poisson PMF — Effect of λ")
axes[1, 0].set_xlabel("k")
axes[1, 0].set_ylabel("P(X=k)")
axes[1, 0].legend()

axes[1, 1].bar(
    x_pois, pois_main.pmf(x_pois), color="salmon", edgecolor="black", alpha=0.8
)
axes[1, 1].axvline(
    lam_main,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"λ=Mean={lam_main}",
)
axes[1, 1].set_title(f"Poisson PMF (λ={lam_main})")
axes[1, 1].set_xlabel("k")
axes[1, 1].set_ylabel("P(X=k)")
axes[1, 1].legend()

axes[1, 2].step(
    x_pois, pois_main.cdf(x_pois), color="salmon", linewidth=2, where="post"
)
axes[1, 2].set_title(f"Poisson CDF (λ={lam_main})")
axes[1, 2].set_xlabel("k")
axes[1, 2].set_ylabel("P(X≤k)")

# Row 3: Geometric & Moments
axes[2, 0].bar(
    x_geo, geo_dist.pmf(x_geo), color="green", edgecolor="black", alpha=0.8
)
axes[2, 0].axvline(
    geo_dist.mean(),
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Mean={geo_dist.mean():.1f}",
)
axes[2, 0].set_title(f"Geometric PMF (p={p_geo})")
axes[2, 0].set_xlabel("k (Trial of First Success)")
axes[2, 0].set_ylabel("P(X=k)")
axes[2, 0].legend()

axes[2, 1].bar(
    x_binom[:15] - 0.3,
    binom_dist.pmf(x_binom[:15]),
    width=0.3,
    label="Binomial",
    alpha=0.7,
    color="steelblue",
    edgecolor="black",
)
axes[2, 1].bar(
    x_pois[:15],
    pois_main.pmf(x_pois[:15]),
    width=0.3,
    label="Poisson",
    alpha=0.7,
    color="salmon",
    edgecolor="black",
)
axes[2, 1].set_title("Binomial vs Poisson PMF Comparison")
axes[2, 1].set_xlabel("k")
axes[2, 1].legend()

dist_names = ["Binomial\n(20,0.35)", "Poisson\n(5)", "Geometric\n(0.3)"]
means = [binom_dist.mean(), pois_main.mean(), geo_dist.mean()]
stdevs = [binom_dist.std(), pois_main.std(), geo_dist.std()]
x_pos = np.arange(len(dist_names))

axes[2, 2].bar(
    x_pos - 0.2,
    means,
    width=0.35,
    label="Mean E[X]",
    color="steelblue",
    edgecolor="black",
    alpha=0.8,
)
axes[2, 2].bar(
    x_pos + 0.2,
    stdevs,
    width=0.35,
    label="Std Dev σ",
    color="salmon",
    edgecolor="black",
    alpha=0.8,
)
axes[2, 2].set_xticks(x_pos)
axes[2, 2].set_xticklabels(dist_names)
axes[2, 2].set_title("Mean & Std Dev Comparison")
axes[2, 2].legend()

plt.tight_layout()
plt.savefig("P2_discrete_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nProgram 2 Completed Successfully.")
